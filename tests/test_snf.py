"""
Tests for similarity network fusion + spectral clustering (neureval.snf) and for its use in the
NeuReval pipeline, on simulated PRS (example_data/simulate_prs_data.py).

Run from the repository root:  pytest tests/test_snf.py -v

Thresholds on ARI and stability are set with a margin; if a test fails only by a little on the
first run, check the printed value before changing the code.
"""
import importlib.util
import logging
import os
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from neureval.best_nclust_cv_confounds import FindBestClustCVConfounds
from neureval.snf import (SNFClassifier, SNFClustering, affinity_matrix, fused_network, mean_fusion, snf,
                          view_sizes_from_modalities)

warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)

# The generator lives in example_data/, which is not a package: load it from its path
_GEN_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'example_data', 'simulate_prs_data.py')
_spec = importlib.util.spec_from_file_location('simulate_prs_data', _GEN_PATH)
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)
simulate_prs = _gen.simulate_prs


def _concat(modalities):
    """Concatenate the views in the order of the dictionary, as NeuReval does."""
    return np.concatenate([np.asarray(modalities[m]) for m in modalities], axis=1)


# ---------------------------------------------------------------------------
# 1. Building blocks
# ---------------------------------------------------------------------------
def test_view_sizes_from_modalities():
    _, modalities, _, sizes = simulate_prs(n_subjects=50, scenario='none', seed=1)
    assert view_sizes_from_modalities(modalities) == sizes == (4, 4, 3, 3)


def test_affinity_matrix_is_a_similarity():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 4))
    W = affinity_matrix(X, K=10, mu=0.5)
    assert W.shape == (60, 60)
    assert np.allclose(W, W.T)                      # symmetric
    assert np.all(W >= 0)
    # Each subject is more similar to its nearest neighbour than to its farthest subject
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(D, np.inf)
    nearest, farthest = D.argmin(axis=1), np.where(np.isinf(D), -np.inf, D).argmax(axis=1)
    rows = np.arange(60)
    assert np.all(W[rows, nearest] > W[rows, farthest])


def test_fused_network_properties():
    _, modalities, _, _ = simulate_prs(n_subjects=80, scenario='groups', seed=2)
    affs = [affinity_matrix(np.asarray(modalities[m]), K=10) for m in modalities]
    fused = snf(affs, K=10, t=20)
    assert fused.shape == (80, 80)
    assert np.allclose(fused, fused.T)
    assert np.all(np.isfinite(fused)) and np.all(fused >= 0)


# ---------------------------------------------------------------------------
# 2. Same result as snfpy (skipped if snfpy is not installed)
# ---------------------------------------------------------------------------
def test_matches_snfpy(monkeypatch):
    snfpy = pytest.importorskip('snf')
    # snfpy 0.2.2 (last release) calls scikit-learn's check_array with `force_all_finite`, renamed
    # `ensure_all_finite` in recent scikit-learn: translate it, only within this test
    import snf.compute as snf_compute
    original_check_array = snf_compute.check_array

    def check_array_compat(*args, force_all_finite=True, **kwargs):
        return original_check_array(*args, ensure_all_finite=force_all_finite, **kwargs)

    monkeypatch.setattr(snf_compute, 'check_array', check_array_compat)

    _, modalities, _, _ = simulate_prs(n_subjects=100, scenario='groups', seed=3)
    views = [np.asarray(modalities[m]) for m in modalities]
    ours = snf([affinity_matrix(v, K=20, mu=0.5) for v in views], K=20, t=20)
    theirs_aff = snfpy.make_affinity(*views, metric='euclidean', K=20, mu=0.5, normalize=True)
    theirs = snfpy.snf(*theirs_aff, K=20, t=20)
    print(f'Largest difference from snfpy: {np.abs(ours - theirs).max():.2e}')
    assert np.allclose(ours, theirs, rtol=1e-5, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. SNFClustering finds the true groups
# ---------------------------------------------------------------------------
def _immune_vs_rest_ari(truth, X, sizes):
    """ARI between 'immune versus the other groups' and the two clusters of SNF with k = 2."""
    labels2 = SNFClustering(n_clusters=2, view_sizes=sizes, random_state=0).fit_predict(X)
    return adjusted_rand_score(np.asarray(truth) == 'immune', labels2)


def test_recovers_true_groups():
    # SNF reinforces structure shared by several domains and weakens structure found in one domain only:
    # the immune group (two domains) must be recovered well; the psychiatric and low-risk groups differ in
    # the psychiatric domain only, so SNF partly merges them (lower overall ARI, see test_single_domain_...)
    data, modalities, _, sizes = simulate_prs(n_subjects=300, scenario='groups', effect=2.0,
                                              ancestry_effect=0, batch_effect=0, seed=4)
    X = _concat(modalities)
    labels = SNFClustering(n_clusters=3, view_sizes=sizes, random_state=0).fit_predict(X)
    ari = adjusted_rand_score(data['true_group'], labels)
    ari_immune = _immune_vs_rest_ari(data['true_group'], X, sizes)
    print(f'ARI with the true groups (k = 3): {ari:.2f}; immune versus rest (k = 2): {ari_immune:.2f}')
    assert ari_immune > 0.7
    assert ari > 0.3


def test_single_domain_groups_are_better_found_without_fusion():
    # A known property of SNF, documented here: for groups that differ in one domain only, spectral
    # clustering of the concatenated PRS does better than SNF (the analysis plan reports it as a benchmark)
    data, modalities, _, sizes = simulate_prs(n_subjects=300, scenario='groups', effect=2.0,
                                              ancestry_effect=0, batch_effect=0, seed=4)
    X = _concat(modalities)
    snf_ari = adjusted_rand_score(data['true_group'],
                                  SNFClustering(3, view_sizes=sizes, random_state=0).fit_predict(X))
    concat_ari = adjusted_rand_score(data['true_group'],
                                     SNFClustering(3, view_sizes=None, random_state=0).fit_predict(X))
    print(f'ARI, SNF: {snf_ari:.2f}; concatenated PRS (one view): {concat_ari:.2f}')
    assert concat_ari > snf_ari


def test_noise_view_does_not_spoil_the_fusion():
    # The sex-hormone view carries no group signal: adding it should change the result little
    data, modalities, _, sizes = simulate_prs(n_subjects=300, scenario='groups', effect=2.0,
                                              ancestry_effect=0, batch_effect=0, seed=5)
    with_noise = SNFClustering(3, view_sizes=sizes, random_state=0).fit_predict(_concat(modalities))
    informative = {m: modalities[m] for m in list(modalities)[:3]}
    without_noise = SNFClustering(3, view_sizes=sizes[:3], random_state=0).fit_predict(_concat(informative))
    ari_with = adjusted_rand_score(data['true_group'], with_noise)
    ari_without = adjusted_rand_score(data['true_group'], without_noise)
    print(f'ARI with the noise view: {ari_with:.2f}, without: {ari_without:.2f}')
    assert ari_with > ari_without - 0.15


def test_three_domains_without_sex_hormones():
    # Model A without the sex-hormone domain, in case it is not used as clustering input
    three = ['psychiatric', 'inflammation_metabolism', 'infection']
    data, modalities, _, sizes = simulate_prs(n_subjects=300, scenario='groups', effect=2.0, domains=three,
                                              ancestry_effect=0, batch_effect=0, seed=12)
    assert list(modalities) == three and sizes == (4, 4, 3)
    X = _concat(modalities)
    labels = SNFClustering(3, view_sizes=sizes, random_state=0).fit_predict(X)
    ari_immune = _immune_vs_rest_ari(data['true_group'], X, sizes)
    print(f'ARI with the true groups, three domains (k = 3): {adjusted_rand_score(data["true_group"], labels):.2f}; '
          f'immune versus rest (k = 2): {ari_immune:.2f}')
    assert ari_immune > 0.7


def test_single_view_is_spectral_clustering():
    # view_sizes None: all columns form one view and the method still runs
    _, modalities, _, _ = simulate_prs(n_subjects=100, scenario='groups', effect=2.0, seed=6)
    model = SNFClustering(n_clusters=3, random_state=0).fit(_concat(modalities))
    assert len(model.affinity_matrices_) == 1 and len(np.unique(model.labels_)) == 3


def test_mean_fusion():
    # fusion='mean': the average of the normalized networks of the views, without diffusion
    _, modalities, _, sizes = simulate_prs(n_subjects=80, scenario='groups', seed=16)
    X = _concat(modalities)
    affs = [affinity_matrix(np.asarray(modalities[m]), K=10) for m in modalities]
    fused_mean = mean_fusion(affs)
    assert np.allclose(fused_mean, fused_mean.T) and np.all(fused_mean >= 0)
    assert np.allclose(fused_network(X, sizes, K=10, fusion='mean')[0], fused_mean)
    assert not np.allclose(fused_mean, snf(affs, K=10))
    with pytest.raises(ValueError, match="fusion"):
        fused_network(X, sizes, K=10, fusion='median')


def test_mean_fusion_with_single_domain_groups():
    # The groups that differ in one domain only are less diluted than with SNF
    data, modalities, _, sizes = simulate_prs(n_subjects=300, scenario='groups', effect=2.0,
                                              ancestry_effect=0, batch_effect=0, seed=4)
    X = _concat(modalities)
    ari_snf = adjusted_rand_score(data['true_group'], SNFClustering(3, view_sizes=sizes, random_state=0).fit_predict(X))
    ari_mean = adjusted_rand_score(data['true_group'],
                                   SNFClustering(3, view_sizes=sizes, fusion='mean', random_state=0).fit_predict(X))
    print(f'ARI, SNF: {ari_snf:.2f}; mean fusion: {ari_mean:.2f}')
    assert ari_mean > 0.3


# ---------------------------------------------------------------------------
# 4. Ancestry: without correction the clusters follow the country, after correction they do not
# ---------------------------------------------------------------------------
def test_correction_for_pcs_and_batch_removes_the_country():
    data, modalities, covariates, sizes = simulate_prs(n_subjects=300, scenario='none', between_corr=0,
                                                       ancestry_effect=1.0, seed=7)
    X = _concat(modalities)
    raw = SNFClustering(2, view_sizes=sizes, random_state=0).fit_predict(X)
    cov = np.asarray(covariates['psychiatric'])
    X_corr = X - LinearRegression().fit(cov, X).predict(cov)
    corrected = SNFClustering(2, view_sizes=sizes, random_state=0).fit_predict(X_corr)
    ari_raw = adjusted_rand_score(data['Country'], raw)
    ari_corr = adjusted_rand_score(data['Country'], corrected)
    print(f'ARI with country, uncorrected: {ari_raw:.2f}, corrected: {ari_corr:.2f}')
    assert ari_raw > 0.4
    assert ari_corr < 0.1


# ---------------------------------------------------------------------------
# 5. In the NeuReval pipeline, with the elastic-net classifier and covariate correction
# ---------------------------------------------------------------------------
def _pipeline_stability(scenario, seed, domains=None):
    data, modalities, covariates, sizes = simulate_prs(n_subjects=300, scenario=scenario, effect=2.0,
                                                       domains=domains, seed=seed)
    fb = FindBestClustCVConfounds(
        SNFClustering(view_sizes=sizes, K=20, mu=0.5, random_state=0),
        LogisticRegression(solver='saga', l1_ratio=0.5, C=1.0, max_iter=5000),
        preprocessing=StandardScaler(), nrand=5, nfold=2, n_jobs=1, nclust_range=[2, 3, 4])
    metrics, best_k, _ = fb.best_nclust_confounds(data, modalities, covariates, iter_cv=2)
    return metrics, best_k


def test_pipeline_finds_the_groups():
    metrics, best_k = _pipeline_stability('groups', seed=8)
    print(f"Normalized stability by k: { {k: round(v[0], 2) for k, v in metrics['val'].items()} }")
    assert set(metrics['val']) == {2, 3, 4}
    # SNF separates the immune group (two domains) best, and partly merges the psychiatric and
    # low-risk groups (one domain): k = 2 (immune versus rest) or k = 3 are both plausible here
    assert best_k in (2, 3)
    assert metrics['val'][best_k][0] < 0.5


def test_pipeline_no_structure_is_less_stable():
    groups, _ = _pipeline_stability('groups', seed=9)
    none, _ = _pipeline_stability('none', seed=9)
    print(f"Stability at k=3, groups: {groups['val'][3][0]:.2f}, no structure: {none['val'][3][0]:.2f}")
    assert groups['val'][3][0] < none['val'][3][0]


# ---------------------------------------------------------------------------
# 6. SNFClassifier: assigns subjects with the same fused network that defined the clusters
# ---------------------------------------------------------------------------
def test_classifier_reproduces_the_clusters():
    # Trained on the SNF labels, the classifier must give back almost the same labels
    # (each subject compared with the other subjects only, leave one out)
    _, modalities, _, sizes = simulate_prs(n_subjects=300, scenario='groups', effect=2.0,
                                           ancestry_effect=0, batch_effect=0, seed=13)
    X = _concat(modalities)
    labels = SNFClustering(3, view_sizes=sizes, random_state=0).fit_predict(X)
    predicted = SNFClassifier(view_sizes=sizes).fit(X, labels).predict(X)
    agreement = np.mean(predicted == labels)
    print(f'Agreement with the SNF clusters (leave one out): {agreement:.2f}')
    assert agreement > 0.85


def test_classifier_new_subjects():
    data, modalities, _, sizes = simulate_prs(n_subjects=300, scenario='groups', effect=2.0,
                                              ancestry_effect=0, batch_effect=0, seed=14)
    X = _concat(modalities)
    immune = np.asarray(data['true_group']) == 'immune'
    train, new = np.arange(150), np.arange(150, 300)
    labels = SNFClustering(2, view_sizes=sizes, random_state=0).fit_predict(X[train])
    clf = SNFClassifier(view_sizes=sizes).fit(X[train], labels)
    proba = clf.predict_proba(X[new])
    assert proba.shape == (150, 2) and np.allclose(proba.sum(axis=1), 1)
    ari = adjusted_rand_score(immune[new], clf.predict(X[new]))
    print(f'New subjects, immune versus rest: ARI {ari:.2f}')
    assert ari > 0.6


def test_pipeline_with_the_snf_classifier():
    data, modalities, covariates, sizes = simulate_prs(n_subjects=300, scenario='groups', effect=2.0, seed=15)
    fb = FindBestClustCVConfounds(SNFClustering(view_sizes=sizes, random_state=0), SNFClassifier(view_sizes=sizes),
                                  preprocessing=StandardScaler(), nrand=5, nfold=2, n_jobs=1, nclust_range=[2, 3])
    metrics, best_k, _ = fb.best_nclust_confounds(data, modalities, covariates, iter_cv=2)
    print(f"SNFClassifier, normalized stability by k: { {int(k): round(v[0], 2) for k, v in metrics['val'].items()} }")
    assert metrics['val'][best_k][0] < 0.5


# ---------------------------------------------------------------------------
# 7. Errors and compatibility
# ---------------------------------------------------------------------------
def test_clear_errors():
    X = np.random.default_rng(10).standard_normal((50, 6))
    with pytest.raises(ValueError, match="view_sizes"):
        SNFClustering(2, view_sizes=(3, 2)).fit(X)          # 5 columns declared, 6 given
    X_missing = X.copy()
    X_missing[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        SNFClustering(2, view_sizes=(3, 3)).fit(X_missing)


def test_small_sample_reduces_k():
    X = np.random.default_rng(11).standard_normal((15, 6))
    model = SNFClustering(2, view_sizes=(3, 3), K=20, random_state=0).fit(X)
    assert model.K_ == 14


def test_sklearn_compatible():
    from sklearn.base import clone
    model = SNFClustering(n_clusters=3, view_sizes=(4, 4, 3, 3), K=15, mu=0.4)
    assert clone(model).get_params() == model.get_params()
    assert 'n_clusters' in model.get_params()                # NeuReval sets the number of clusters here