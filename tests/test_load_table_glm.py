"""
Tests for load_table (neureval.utils) and for the confound correction (GLM) of the pipeline, compared
with an independent implementation (LinearRegression of scikit-learn).

Run from the repository root:  pytest tests/test_load_table_glm.py -v
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression

from neureval.export import GLMCorrection
from neureval.relative_validation_confounds import RelativeValidationConfounds
from neureval.utils import load_table

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# load_table
# ---------------------------------------------------------------------------
@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    return pd.DataFrame({'sub_id': [f'S{i:03d}' for i in range(20)],
                         'age': rng.normal(40, 10, 20).round(2),
                         'sex': rng.integers(0, 2, 20),
                         'f1': rng.normal(0, 1, 20)})


def test_csv(table, tmp_path):
    path = tmp_path / 'data.csv'
    table.to_csv(path, index=False)
    pd.testing.assert_frame_equal(load_table(str(path)), table)


def test_path_object_and_upper_case_extension(table, tmp_path):
    """A pathlib.Path works too, and the extension is not case sensitive."""
    path = tmp_path / 'DATA.CSV'
    table.to_csv(path, index=False)
    pd.testing.assert_frame_equal(load_table(path), table)


def test_excel_first_sheet_by_default(table, tmp_path):
    pytest.importorskip('openpyxl')
    path = tmp_path / 'data.xlsx'
    with pd.ExcelWriter(path) as writer:
        table.to_excel(writer, sheet_name='patients', index=False)
        table.head(5).to_excel(writer, sheet_name='other', index=False)
    pd.testing.assert_frame_equal(load_table(str(path)), table)


@pytest.mark.parametrize('sheet', ['other', 1])
def test_excel_sheet_name(table, tmp_path, sheet):
    """sheet_name selects the sheet, by name or by position."""
    pytest.importorskip('openpyxl')
    path = tmp_path / 'data.XLSX'
    with pd.ExcelWriter(path) as writer:
        table.to_excel(writer, sheet_name='patients', index=False)
        table.head(5).to_excel(writer, sheet_name='other', index=False)
    pd.testing.assert_frame_equal(load_table(str(path), sheet_name=sheet), table.head(5))


def test_xls_goes_to_read_excel(monkeypatch):
    """.xls files are passed to pandas.read_excel with the sheet (pandas cannot write .xls to test it)."""
    calls = {}

    def fake_read_excel(path, sheet_name=0):
        calls.update(path=path, sheet_name=sheet_name)
        return pd.DataFrame({'a': [1]})

    monkeypatch.setattr(pd, 'read_excel', fake_read_excel)
    out = load_table('old_file.xls', sheet_name='visits')
    assert calls == {'path': 'old_file.xls', 'sheet_name': 'visits'}
    pd.testing.assert_frame_equal(out, pd.DataFrame({'a': [1]}))


@pytest.mark.parametrize('name, ext', [('data.txt', '.txt'), ('data.parquet', '.parquet'),
                                       ('data.csv.gz', '.gz'), ('data', '')])
def test_unsupported_extension(tmp_path, name, ext):
    path = tmp_path / name
    path.write_text('a,b\n1,2\n')
    with pytest.raises(ValueError, match=f"Unsupported file format: {ext}\\. Use .csv, .xlsx or .xls"):
        load_table(str(path))


# ---------------------------------------------------------------------------
# Confound correction: same results as LinearRegression of scikit-learn
# ---------------------------------------------------------------------------
# The pipeline z-scores features and covariates with the training means and SDs, then removes the
# least-squares fit of the covariates estimated on the training subjects. This is the same as fitting,
# on the raw training data, a linear regression of each feature on the covariates WITH an intercept,
# taking the residuals (training and test, with the training coefficients) and dividing them by the
# training SD of the feature:
#     corrected = (X - LinearRegression().fit(C_train, X_train).predict(C)) / SD(X_train)
def simulate(n=150, n_features=6, seed=1):
    rng = np.random.default_rng(seed)
    age = rng.normal(45, 12, n)
    sex = rng.integers(0, 2, n).astype(float)
    tiv = rng.normal(1500, 120, n)                      # a covariate on a large scale
    C = pd.DataFrame({'age': age, 'sex': sex, 'tiv': tiv})
    effects = rng.normal(0, 1, (3, n_features)) * np.array([[0.05], [0.8], [0.003]])
    X = 10 + C.to_numpy() @ effects + rng.normal(0, 1, (n, n_features))
    idx = rng.permutation(n)
    return X, C, idx[:100], idx[100:]


def reference(X, C, tr, val):
    C = np.asarray(C, dtype=float)
    C = C.reshape(-1, 1) if C.ndim == 1 else C
    lr = LinearRegression().fit(C[tr], X[tr])
    sd = X[tr].std(axis=0)                              # population SD, as StandardScaler
    return (X[tr] - lr.predict(C[tr])) / sd, (X[val] - lr.predict(C[val])) / sd


def pipeline():
    return RelativeValidationConfounds(c=KMeans(2, n_init=3), s=LogisticRegression())


def test_glm_same_as_linear_regression():
    X, C, tr, val = simulate()
    train_ref, test_ref = reference(X, C, tr, val)
    train_cor, test_cor = pipeline().GLMcorrection_confounds({'mri': X}, {'mri': C}, tr, val)
    np.testing.assert_allclose(train_cor['mri'], train_ref, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(test_cor['mri'], test_ref, rtol=1e-9, atol=1e-9)


def test_glm_residuals_uncorrelated_with_covariates_in_training():
    """After the correction, no linear trace of the covariates is left in the training subjects."""
    X, C, tr, val = simulate(seed=2)
    train_cor, _ = pipeline().GLMcorrection_confounds({'mri': X}, {'mri': C}, tr, val)
    Cs = (C.to_numpy()[tr] - C.to_numpy()[tr].mean(axis=0))
    np.testing.assert_allclose(Cs.T @ train_cor['mri'], 0, atol=1e-8)
    np.testing.assert_allclose(train_cor['mri'].mean(axis=0), 0, atol=1e-12)


def test_glm_two_modalities_with_their_own_covariates():
    """Each modality is corrected only for its own covariates (e.g. TIV only for grey matter)."""
    X, C, tr, val = simulate(n_features=8, seed=3)
    mods = {'gm': X[:, :5], 'wm': X[:, 5:]}
    covs = {'gm': C, 'wm': C[['age', 'sex']]}
    train_cor, test_cor = pipeline().GLMcorrection_confounds(mods, covs, tr, val)
    for mod in mods:
        train_ref, test_ref = reference(mods[mod], covs[mod], tr, val)
        np.testing.assert_allclose(train_cor[mod], train_ref, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(test_cor[mod], test_ref, rtol=1e-9, atol=1e-9)


def test_glm_single_covariate_and_single_feature():
    """One-dimensional inputs (a Series of covariates, one feature) are handled as columns."""
    X, C, tr, val = simulate(seed=4)
    x1, age = X[:, 0], C['age']
    train_cor, test_cor = pipeline().GLMcorrection_confounds({'x': x1}, {'x': age}, tr, val)
    train_ref, test_ref = reference(x1.reshape(-1, 1), age, tr, val)
    np.testing.assert_allclose(train_cor['x'], train_ref, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(test_cor['x'], test_ref, rtol=1e-9, atol=1e-9)


def test_glmcorrection_same_as_linear_regression():
    """GLMCorrection (used by export_model) gives the same results as LinearRegression too."""
    X, C, tr, val = simulate(seed=5)
    train_ref, test_ref = reference(X, C, tr, val)
    glm = GLMCorrection().fit(X[tr], C.iloc[tr])
    np.testing.assert_allclose(glm.transform(X[tr], C.iloc[tr]), train_ref, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(glm.transform(X[val], C.iloc[val]), test_ref, rtol=1e-9, atol=1e-9)
