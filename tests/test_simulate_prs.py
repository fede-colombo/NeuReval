"""
Tests of the options of example_data/simulate_prs_data.py added for the simulations with the real
dimensions of model A: domain sizes, block correlation within a domain, effect on part of a domain.
"""

import importlib.util
import os

import numpy as np
import pytest

_GEN_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'example_data', 'simulate_prs_data.py')
_spec = importlib.util.spec_from_file_location('simulate_prs_data', _GEN_PATH)
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)
simulate_prs = _gen.simulate_prs

DOMAINS = ['psychiatric', 'inflammation_metabolism', 'infection']
SIZES = {'psychiatric': 6, 'inflammation_metabolism': 40, 'infection': 6}
BLOCKS = {'inflammation_metabolism': {'n_blocks': 4, 'in_block': 0.4, 'between_blocks': 0.1}}


def test_domain_sizes():
    data, modalities, covariates, sizes = simulate_prs(n_subjects=100, scenario='none', domains=DOMAINS,
                                                       domain_sizes=SIZES, seed=0)
    assert sizes == (6, 40, 6)
    assert [modalities[d].shape[1] for d in DOMAINS] == [6, 40, 6]
    assert set(covariates) == set(DOMAINS)


def test_block_correlation():
    # Without ancestry and batch effects the PRS correlate as requested (large sample)
    _, modalities, _, _ = simulate_prs(n_subjects=20000, scenario='none', domains=DOMAINS, domain_sizes=SIZES,
                                       block_corr=BLOCKS, ancestry_effect=0, batch_effect=0, seed=1)
    R = np.corrcoef(modalities['inflammation_metabolism'].to_numpy(), rowvar=False)
    in_block = R[:10, :10][np.triu_indices(10, 1)].mean()
    between_blocks = R[:10, 10:20].mean()
    assert in_block == pytest.approx(0.4, abs=0.03)
    assert between_blocks == pytest.approx(0.1, abs=0.03)
    # Different domains still correlate between_corr (0.1)
    other = np.corrcoef(modalities['inflammation_metabolism'].iloc[:, 0], modalities['psychiatric'].iloc[:, 0])[0, 1]
    assert other == pytest.approx(0.1, abs=0.03)


def test_effect_fraction():
    # The first group differs only in the first 10 of the 40 cytokines
    default = _gen.GROUP_PATTERN
    _gen.GROUP_PATTERN = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    try:
        data, modalities, _, _ = simulate_prs(n_subjects=6000, scenario='groups', effect=1.0, domains=DOMAINS,
                                              domain_sizes=SIZES, effect_fraction={'inflammation_metabolism': 0.25},
                                              ancestry_effect=0, batch_effect=0, seed=2)
    finally:
        _gen.GROUP_PATTERN = default            # restore the default pattern for the other tests
    first = (data['true_group'] == _gen.GROUP_NAMES[0]).to_numpy()
    cyt = modalities['inflammation_metabolism'].to_numpy()
    diff = cyt[first].mean(axis=0) - cyt[~first].mean(axis=0)
    assert np.all(diff[:10] > 0.5)              # shifted cytokines
    assert np.all(np.abs(diff[10:]) < 0.15)     # not shifted


def test_wrong_options():
    with pytest.raises(ValueError):
        simulate_prs(domains=DOMAINS, domain_sizes={'sex_hormones': 3})
    with pytest.raises(ValueError):
        simulate_prs(domains=DOMAINS, domain_sizes=SIZES,
                     block_corr={'inflammation_metabolism': {'n_blocks': 4, 'in_block': 0.05,
                                                             'between_blocks': 0.1}})
