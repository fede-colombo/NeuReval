"""
Tests for the check of missing values (NaN, None, infinite) in the main pipeline: cross-validation
(best_nclust_confounds), grid search (ParamSelectionConfounds.fit), external validation
(evaluate_confounds) and exported models (export_model, load_model().evaluate / predict). The error must name the table, the rows and the columns, before any computation.

Run from the repository root:  pytest tests/test_missing_values.py -v
"""
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

from neureval.best_nclust_cv_confounds import FindBestClustCVConfounds, _check_missing
from neureval.export import export_model, load_model
from neureval.param_selection_confounds import ParamSelectionConfounds

warnings.filterwarnings('ignore')


def clustered_data(n=120, seed=0):
    """3 clusters, an age effect; two modalities as DataFrames, covariates per modality."""
    rng = np.random.default_rng(seed)
    y = rng.choice(3, size=n)
    centers = np.zeros((3, 8))
    for k in range(3):
        centers[k, k] = 5
    X = centers[y] + rng.normal(0, 1, (n, 8))
    age = rng.normal(50, 10, n)
    sex = rng.integers(0, 2, n).astype(float)
    X += np.outer(age - 50, rng.normal(0.05, 0.02, 8))
    data = pd.DataFrame(X, columns=[f'f{i}' for i in range(8)])
    cov = pd.DataFrame({'age': age, 'sex': sex})
    modalities = {'mri': data.iloc[:, :5].copy(), 'dti': data.iloc[:, 5:].copy()}
    covariates = {'mri': cov.copy(), 'dti': cov[['age']].copy()}
    return data, modalities, covariates


def finder():
    return FindBestClustCVConfounds(KMeans(n_init=3, random_state=0), LogisticRegression(max_iter=500),
                                    preprocessing=None, nrand=2, nfold=2, n_jobs=1, nclust_range=[2, 3])


# ---------------------------------------------------------------------------
# Cross-validation: clear error before any computation
# ---------------------------------------------------------------------------
def test_nan_in_features_named():
    data, modalities, covariates = clustered_data()
    modalities['mri'].iloc[[5, 17], 2] = np.nan
    msg = re.escape("modalities['mri'] contains missing (NaN) or infinite values in 2 row(s), "
                    "at row positions [5, 17], in 1 column(s): ['f2']")
    with pytest.raises(ValueError, match=msg):
        finder().best_nclust_confounds(data, modalities, covariates, iter_cv=1)


def test_nan_in_covariates_named():
    data, modalities, covariates = clustered_data()
    covariates['dti'].iloc[3, 0] = np.nan
    msg = re.escape("covariates['dti'] contains missing (NaN) or infinite values in 1 row(s), "
                    "at row positions [3], in 1 column(s): ['age']")
    with pytest.raises(ValueError, match=msg):
        finder().best_nclust_confounds(data, modalities, covariates, iter_cv=1)


@pytest.mark.parametrize('bad', [np.inf, -np.inf, None])
def test_infinite_and_none(bad):
    data, modalities, covariates = clustered_data()
    mri = modalities['mri'].astype(object) if bad is None else modalities['mri']
    mri.iloc[8, 0] = bad
    modalities['mri'] = mri
    with pytest.raises(ValueError, match=r"modalities\['mri'\].*row positions \[8\]"):
        finder().best_nclust_confounds(data, modalities, covariates, iter_cv=1)


def test_nullable_dtype_with_pd_na():
    data, modalities, covariates = clustered_data()
    covariates['mri']['sex'] = covariates['mri']['sex'].astype('Int64')
    covariates['mri'].loc[10, 'sex'] = pd.NA
    with pytest.raises(ValueError, match=r"covariates\['mri'\].*\[10\].*\['sex'\]"):
        finder().best_nclust_confounds(data, modalities, covariates, iter_cv=1)


def test_index_labels_reported():
    """With subject IDs as index, the message gives them too (no data values)."""
    data, modalities, covariates = clustered_data()
    ids = [f'S{i:03d}' for i in range(len(data))]
    modalities = {k: v.set_axis(ids) for k, v in modalities.items()}
    covariates = {k: v.set_axis(ids) for k, v in covariates.items()}
    modalities['dti'].iloc[4, 1] = np.nan
    with pytest.raises(ValueError, match=re.escape("at row positions [4] (index ['S004'])")):
        finder().best_nclust_confounds(data, modalities, covariates, iter_cv=1)


def test_many_rows_shortened():
    data, modalities, covariates = clustered_data()
    modalities['mri'].iloc[:15, 0] = np.nan
    with pytest.raises(ValueError, match=re.escape("in 15 row(s), at row positions "
                                                   "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]...")):
        finder().best_nclust_confounds(data, modalities, covariates, iter_cv=1)


def test_text_in_covariates():
    data, modalities, covariates = clustered_data()
    covariates['mri']['sex'] = np.where(covariates['mri']['sex'] == 1, 'F', 'M')
    with pytest.raises(ValueError, match=r"covariates\['mri'\] contains non-numeric values"):
        finder().best_nclust_confounds(data, modalities, covariates, iter_cv=1)


def test_arrays_instead_of_dataframes():
    data, modalities, covariates = clustered_data()
    arrays = {k: v.to_numpy(copy=True) for k, v in modalities.items()}   # copy: writable (pandas >= 3)
    arrays['dti'][6, 2] = np.nan
    with pytest.raises(ValueError, match=re.escape("row positions [6], in 1 column(s): ['column 2']")):
        finder().best_nclust_confounds(data, arrays, covariates, iter_cv=1)


def test_covariates_none_checks_features_only():
    data, modalities, covariates = clustered_data()
    covariates = {'mri': None, 'dti': covariates['dti']}
    finder().best_nclust_confounds(data, modalities, covariates, iter_cv=1)       # runs
    modalities['mri'].iloc[2, 1] = np.nan
    with pytest.raises(ValueError, match=r"modalities\['mri'\]"):
        finder().best_nclust_confounds(data, modalities, covariates, iter_cv=1)


def test_site_and_harmonization_covariates():
    _, modalities, covariates = clustered_data()
    site = np.repeat(['A', 'B'], 60).astype(object)
    site[7] = None
    with pytest.raises(ValueError, match=re.escape("site contains missing values in 1 row(s), "
                                                   "at row positions [7]")):
        _check_missing(modalities, covariates, site=site)
    hcov = covariates['mri'][['age']].copy()
    hcov.iloc[9, 0] = np.nan
    with pytest.raises(ValueError, match=r"harmonize_covariates contains missing.*\[9\]"):
        _check_missing(modalities, covariates, harmonize_covariates=hcov)
    with pytest.raises(ValueError, match=r"harmonize_covariates\['dti'\]"):
        _check_missing(modalities, covariates, harmonize_covariates={'mri': None, 'dti': hcov})


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------
def test_grid_search():
    data, modalities, covariates = clustered_data()
    modalities['dti'].iloc[11, 0] = np.nan
    grid = ParamSelectionConfounds({'c': {}, 's': {'C': [0.1, 1.0]}}, cv=2,
                                   c=KMeans(n_init=3, random_state=0), s=LogisticRegression(max_iter=500),
                                   preprocessing=None, nrand=2, n_jobs=1, iter_cv=1, clust_range=[2, 3])
    with pytest.raises(ValueError, match=r"modalities\['dti'\].*row positions \[11\]"):
        grid.fit(data, modalities, covariates)


# ---------------------------------------------------------------------------
# External validation: only the subjects used are checked
# ---------------------------------------------------------------------------
def test_evaluate_checks_only_rows_used():
    data, modalities, covariates = clustered_data()
    tr, val = np.arange(0, 80), np.arange(80, 110)            # rows 110-119 not used
    modalities['mri'].iloc[115, 0] = np.nan
    res = finder().evaluate_confounds(data, modalities, covariates, tr, val, nclust=3)
    assert res is not None                                     # NaN in a row not used: no error
    covariates['mri'].iloc[95, 0] = np.nan                     # validation subject
    with pytest.raises(ValueError, match=r"covariates\['mri'\].*row positions \[95\]"):
        finder().evaluate_confounds(data, modalities, covariates, tr, val, nclust=3)


# ---------------------------------------------------------------------------
# Export (training centre) and loaded model (external centre)
# ---------------------------------------------------------------------------
def test_export_model(tmp_path):
    data, modalities, covariates = clustered_data()
    modalities['dti'].iloc[21, 1] = np.nan
    with pytest.raises(ValueError, match=r"modalities\['dti'\].*row positions \[21\]"):
        export_model(tmp_path / 'model.json', finder(), modalities, covariates, nclust=3)
    assert not (tmp_path / 'model.json').exists()


def test_loaded_model(tmp_path):
    data, modalities, covariates = clustered_data()
    tr, val = np.arange(0, 80), np.arange(80, 120)
    m_tr = {k: v.iloc[tr].reset_index(drop=True) for k, v in modalities.items()}
    c_tr = {k: v.iloc[tr].reset_index(drop=True) for k, v in covariates.items()}
    export_model(tmp_path / 'model.json', finder(), m_tr, c_tr, nclust=3)
    model = load_model(tmp_path / 'model.json')
    m_val = {k: v.iloc[val].reset_index(drop=True) for k, v in modalities.items()}
    c_val = {k: v.iloc[val].reset_index(drop=True) for k, v in covariates.items()}
    c_val['mri'].iloc[2, 1] = np.nan
    for method in (model.evaluate, model.predict):
        with pytest.raises(ValueError, match=r"covariates\['mri'\].*row positions \[2\].*\['sex'\]"):
            method(m_val, c_val)


# ---------------------------------------------------------------------------
# Complete data: results unchanged
# ---------------------------------------------------------------------------
def test_complete_data_unchanged():
    """The check does not modify the inputs; two runs give the same results."""
    data, modalities, covariates = clustered_data()
    before = {k: v.copy() for k, v in modalities.items()}
    m1, k1, _ = finder().best_nclust_confounds(data, modalities, covariates, iter_cv=2)
    m2, k2, _ = finder().best_nclust_confounds(data, modalities, covariates, iter_cv=2)
    assert k1 == k2 and m1['val'] == m2['val']
    for k in modalities:
        pd.testing.assert_frame_equal(modalities[k], before[k])