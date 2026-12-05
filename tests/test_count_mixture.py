"""
Tests for the group-based trajectory model for counts (neureval.count_mixture) and for modalities
without confound correction (covariates None) in the NeuReval pipeline.

Run from the repository root:  pytest tests/test_count_mixture.py -v
"""
import logging
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

from neureval.best_nclust_cv_confounds import FindBestClustCVConfounds
from neureval.count_mixture import (ConditionalPoissonMixture, CountTrajectoryClassifier,
                                    CountTrajectoryMixture)
from neureval.internal_baselines_confounds import select_best_bic_aic
from neureval.relative_validation_confounds import RelativeValidationConfounds

warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)

# Age windows of the MoBa analysis plan (length in years) and three true shapes (mean 1)
WINDOW_YEARS = np.array([0.5, 1.0, 1.5, 3.0, 4.0, 3.0])
TRUE_SHAPES = np.array([[1.5, 2.0, 1.5, 0.6, 0.3, 0.2],     # early
                        [0.8, 1.0, 1.0, 1.0, 0.9, 0.8],     # persistent
                        [0.4, 0.6, 0.8, 1.4, 1.6, 1.4]])    # late
TRUE_SHAPES = TRUE_SHAPES / TRUE_SHAPES.mean(axis=1, keepdims=True)


def simulate(n_per_group=300, rate=10.0, level_sd=0.5, missing=0.0, partial=0.0, level_factor=None, seed=0):
    """
    Counts generated from the model: events ~ Poisson(level x shape of the group x observed years).
    rate: average events per year (high = much information per subject). missing / partial: share of
    windows not observed / observed for half of their length. level_factor: extra multiplicative level
    of each subject (e.g. a confounder). Unobserved windows: NaN counts and NaN exposure.
    """
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(TRUE_SHAPES)), n_per_group)
    n = len(labels)
    level = rate * np.exp(rng.normal(0, level_sd, n))
    if level_factor is not None:
        level = level * level_factor
    exposure = np.tile(WINDOW_YEARS, (n, 1))
    exposure[rng.random(exposure.shape) < partial] *= 0.5
    gone = rng.random(exposure.shape) < missing
    gone[:, 3] = False                                       # every subject keeps at least one window
    exposure[gone] = np.nan
    counts = rng.poisson(level[:, None] * TRUE_SHAPES[labels] * np.nan_to_num(exposure)).astype(float)
    counts[gone] = np.nan
    return counts, exposure, labels


def matched_shapes(model_shapes, model_labels, true_labels):
    """Estimated shapes in the order of the true groups (the group numbers of a mixture are arbitrary)."""
    table = pd.crosstab(model_labels, true_labels).to_numpy()
    rows, cols = linear_sum_assignment(-table)
    order = rows[np.argsort(cols)]
    return model_shapes[order]


def as_X(counts, exposure):
    """One table for NeuReval: counts of each window, then observed time (unobserved = 0 and 0)."""
    return np.c_[np.nan_to_num(counts), np.nan_to_num(exposure)]


# ---------------------------------------------------------------------------
# 1. The model recovers the true shapes and groups
# ---------------------------------------------------------------------------
def test_recovers_shapes_and_groups():
    counts, exposure, labels = simulate()
    model = ConditionalPoissonMixture(n_components=3, n_init=5, random_state=0).fit(counts, exposure)
    predicted = model.predict(counts, exposure)
    assert adjusted_rand_score(labels, predicted) > 0.8
    np.testing.assert_allclose(matched_shapes(model.shapes_, predicted, labels), TRUE_SHAPES, atol=0.1)
    np.testing.assert_allclose(np.sort(model.weights_), [1 / 3] * 3, atol=0.05)
    np.testing.assert_allclose(model.shapes_.mean(axis=1), 1.0)


def test_bic_prefers_the_true_number_of_groups():
    counts, exposure, _ = simulate()
    bic = {k: ConditionalPoissonMixture(n_components=k, n_init=5, random_state=0).fit(counts, exposure)
           .bic(counts, exposure) for k in (2, 3)}
    assert bic[3] < bic[2]


# ---------------------------------------------------------------------------
# 2. The level of a subject does not decide its group
# ---------------------------------------------------------------------------
def test_more_events_same_group():
    counts, exposure, _ = simulate(n_per_group=100)
    model = ConditionalPoissonMixture(n_components=3, n_init=3, random_state=0).fit(counts, exposure)
    model.weights_ = np.full(3, 1 / 3)       # equal group sizes: only the timing of the events counts
    np.testing.assert_array_equal(model.predict(5 * counts, exposure), model.predict(counts, exposure))
    # the log-likelihood of each group is simply multiplied: more events = more certainty, same order
    y, e = model._check(counts, exposure)
    np.testing.assert_allclose(model._loglik_groups(5 * y, e, model.shapes_),
                               5 * model._loglik_groups(y, e, model.shapes_))


def test_confounder_of_the_level_needs_no_correction():
    rng = np.random.default_rng(1)
    boys = rng.integers(0, 2, 900)
    counts, exposure, labels = simulate(level_factor=np.where(boys == 1, 1.5, 1.0), seed=1)
    model = ConditionalPoissonMixture(n_components=3, n_init=5, random_state=0).fit(counts, exposure)
    predicted = model.predict(counts, exposure)
    assert adjusted_rand_score(labels, predicted) > 0.8
    np.testing.assert_allclose(matched_shapes(model.shapes_, predicted, labels), TRUE_SHAPES, atol=0.1)
    # the groups do not depend on the confounder
    assert abs(adjusted_rand_score(boys, predicted)) < 0.02


# ---------------------------------------------------------------------------
# 3. Missing and partially observed windows
# ---------------------------------------------------------------------------
def test_missing_as_nan_or_zero_time_is_the_same():
    counts, exposure, _ = simulate(n_per_group=100, missing=0.3, seed=2)
    with_nan = ConditionalPoissonMixture(n_components=3, n_init=3, random_state=0).fit(counts, exposure)
    with_zero = ConditionalPoissonMixture(n_components=3, n_init=3, random_state=0).fit(
        np.nan_to_num(counts), np.nan_to_num(exposure))
    np.testing.assert_allclose(with_nan.shapes_, with_zero.shapes_)
    np.testing.assert_allclose(with_nan.predict_proba(counts, exposure),
                               with_zero.predict_proba(np.nan_to_num(counts), np.nan_to_num(exposure)))


def test_missing_and_partial_windows_do_not_bias_the_shapes():
    counts, exposure, labels = simulate(missing=0.3, partial=0.3, seed=3)
    model = ConditionalPoissonMixture(n_components=3, n_init=5, random_state=0).fit(counts, exposure)
    predicted = model.predict(counts, exposure)
    assert adjusted_rand_score(labels, predicted) > 0.7
    np.testing.assert_allclose(matched_shapes(model.shapes_, predicted, labels), TRUE_SHAPES, atol=0.1)


# ---------------------------------------------------------------------------
# 4. The classifier is a multinomial naive Bayes (with observed time)
# ---------------------------------------------------------------------------
def test_classifier_same_as_multinomial_naive_bayes():
    """With the same observed time for every subject, the classifier is scikit-learn's MultinomialNB."""
    counts, exposure, labels = simulate(n_per_group=200, rate=3.0, seed=4)
    train, test = np.arange(0, 600, 2), np.arange(1, 600, 2)
    ours = CountTrajectoryClassifier().fit(as_X(counts[train], exposure[train]), labels[train])
    reference = MultinomialNB(alpha=1e-10, force_alpha=True).fit(counts[train], labels[train])
    X_test = as_X(counts[test], exposure[test])
    np.testing.assert_array_equal(ours.predict(X_test), reference.predict(counts[test]))
    np.testing.assert_allclose(ours.predict_proba(X_test), reference.predict_proba(counts[test]), atol=1e-6)


def test_classifier_keeps_the_label_values():
    counts, exposure, labels = simulate(n_per_group=50, seed=5)
    names = np.array(['early', 'persistent', 'late'])[labels]
    clf = CountTrajectoryClassifier().fit(as_X(counts, exposure), names)
    assert set(clf.predict(as_X(counts, exposure))) <= set(names)
    assert (clf.predict(as_X(counts, exposure)) == names).mean() > 0.8


# ---------------------------------------------------------------------------
# 5. Modalities without confound correction (covariates None) in the pipeline
# ---------------------------------------------------------------------------
def test_covariates_none_uses_the_data_as_they_are():
    rng = np.random.default_rng(6)
    A = rng.normal(size=(80, 4))
    B = rng.normal(size=(80, 3)) + rng.normal(size=(80, 1))
    cov_B = pd.DataFrame({'age': rng.normal(50, 10, 80), 'sex': rng.integers(0, 2, 80)})
    tr, val = np.arange(0, 80, 2), np.arange(1, 80, 2)
    reval = RelativeValidationConfounds(GaussianMixture(), SVC())
    train, test = reval.GLMcorrection_confounds({'a': A, 'b': B}, {'a': None, 'b': cov_B}, tr, val)
    assert list(train) == ['a', 'b'] and list(test) == ['a', 'b']        # order of the modalities kept
    np.testing.assert_array_equal(train['a'], A[tr])
    np.testing.assert_array_equal(test['a'], A[val])
    # the other modality is corrected exactly as on its own
    train_b, test_b = reval.GLMcorrection_confounds({'b': B}, {'b': cov_B}, tr, val)
    np.testing.assert_array_equal(train['b'], train_b['b'])
    np.testing.assert_array_equal(test['b'], test_b['b'])


def test_neureval_with_the_count_mixture():
    counts, exposure, labels = simulate(n_per_group=150, seed=7)
    X = pd.DataFrame(as_X(counts, exposure))
    fb = FindBestClustCVConfounds(CountTrajectoryMixture(n_init=3, random_state=0), CountTrajectoryClassifier(),
                                  preprocessing=None, nfold=2, nrand=5, n_jobs=1, nclust_range=[2, 3, 4])
    metrics, bestncl, tr_lab = fb.best_nclust_confounds(X, {'traj': X}, {'traj': None}, iter_cv=2)
    assert set(metrics['val']) == {2, 3, 4}
    assert metrics['val'][3][0] < 0.5                    # the true number of groups is clearly replicable
    fb3 = FindBestClustCVConfounds(CountTrajectoryMixture(n_init=3, random_state=0), CountTrajectoryClassifier(),
                                   preprocessing=None, nfold=2, nrand=5, n_jobs=1, nclust_range=[3])
    _, _, tr_lab3 = fb3.best_nclust_confounds(X, {'traj': X}, {'traj': None}, iter_cv=2)
    assert adjusted_rand_score(labels, tr_lab3) > 0.8


def test_internal_measures_with_the_count_mixture():
    counts, exposure, _ = simulate(n_per_group=100, seed=8)
    X = pd.DataFrame(as_X(counts, exposure))
    _, best, labels = select_best_bic_aic(X, {'traj': X}, {'traj': None},
                                          CountTrajectoryMixture(n_init=3, random_state=0),
                                          score='bic', nclust_range=[2, 3])
    assert len(labels) == len(X)


# ---------------------------------------------------------------------------
# 6. Errors and compatibility with scikit-learn
# ---------------------------------------------------------------------------
def test_clear_errors():
    counts, exposure, _ = simulate(n_per_group=10, seed=9)
    with pytest.raises(ValueError, match="even number of columns"):
        CountTrajectoryMixture().fit(as_X(counts, exposure)[:, :-1])
    bad = counts.copy()
    bad[0, 0] = -1
    with pytest.raises(ValueError, match="negative"):
        ConditionalPoissonMixture().fit(bad, exposure)
    none_observed = exposure.copy()
    none_observed[0] = np.nan
    with pytest.raises(ValueError, match="no observed window"):
        ConditionalPoissonMixture().fit(counts, none_observed)
    with pytest.raises(ValueError, match="same shape"):
        ConditionalPoissonMixture().fit(counts, exposure[:, :3])


def test_clone_keeps_the_parameters():
    mixture = CountTrajectoryMixture(n_components=3, n_init=2, max_iter=50, tol=1e-4, random_state=1)
    assert clone(mixture).get_params() == mixture.get_params()
    classifier = CountTrajectoryClassifier(max_iter=10, tol=1e-6)
    assert clone(classifier).get_params() == classifier.get_params()
    mixture.set_params(n_components=4)
    assert mixture.n_components == 4


def test_logsumexp_rows_matches_scipy():
    """The numpy log-sum-exp used in the EM gives the same values as scipy's, also with -inf entries."""
    from scipy.special import logsumexp
    from neureval.count_mixture import _logsumexp_rows
    rng = np.random.default_rng(0)
    a = rng.normal(scale=50, size=(200, 4))
    a[0, :] = -np.inf
    a[1, 2] = -np.inf
    np.testing.assert_allclose(_logsumexp_rows(a), logsumexp(a, axis=1))


def test_small_em_reaches_the_same_solution():
    """Small EM (default) and full EM from every start reach the same likelihood and the same groups,
    with fewer iterations."""
    counts, exposure, labels = simulate(n_per_group=200, rate=3.0, missing=0.2, seed=3)
    small = ConditionalPoissonMixture(n_components=3, n_init=10, random_state=0).fit(counts, exposure)
    full = ConditionalPoissonMixture(n_components=3, n_init=10, random_state=0, init_iter=None).fit(counts, exposure)
    assert small.loglik_ >= full.loglik_ - 1e-3 * abs(full.loglik_)
    assert adjusted_rand_score(small.predict(counts, exposure), full.predict(counts, exposure)) > 0.95
    assert CountTrajectoryMixture(init_iter=None, n_best=1).get_params()['n_best'] == 1