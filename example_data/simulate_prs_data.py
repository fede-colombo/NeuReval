"""
Simulated polygenic risk scores (PRS) for the Belgian-Italian project, to test SNFClustering, the
covariate correction and the dimensional analysis before the real data are available.

Domains (views) as in model A of the analysis plan, with at least three PRS each:
psychiatric, inflammation and metabolism, infection susceptibility, sex hormones.

Each patient also has a cohort (two Belgian, one Italian), a diagnosis, sex, a genotyping batch and
10 genetic principal components (PCs). As in real data, the PRS differ between countries through
ancestry (captured by PC1) and slightly between genotyping batches. These differences are NOT
subtypes: the pipeline corrects the PRS for the 10 PCs and for batch, and after correction the
clusters must not follow the cohort (low ARI between clusters and cohort, as in the analysis plan).

Three scenarios for the structure between patients:
- 'none':        no structure (no stable clusters, no dimensions should be found);
- 'groups':      three true groups that differ in the mean PRS of some domains
                 (an immune group, a psychiatric group and a low-risk group);
- 'dimensional': two continuous latent axes and no groups (two dimensions should be found).

In every scenario, the PRS of the same domain are correlated (they share part of their genetic
signal), and PRS of different domains are weakly correlated, because part of the genetic liability is
shared across traits (a general genetic factor; set between_corr=0 for independent domains).

Usage from the repository root:
    python example_data/simulate_prs_data.py
writes one CSV file per scenario in simulated_belgium/ (excluded from git, as simulated_moba/).
"""

import os

import numpy as np
import pandas as pd

# Number of PRS in each domain (view), in the order used for view_sizes
DOMAINS = {
    'psychiatric': 4,
    'inflammation_metabolism': 4,
    'infection': 3,
    'sex_hormones': 3,
}

# Cohorts used for clustering: country, share of patients and diagnoses (with their shares).
# Shares are approximate: update them from Table 1 of the analysis plan.
COHORTS = {
    'TransD':   {'country': 'Belgium', 'share': 0.35,
                 'diagnoses': {'MDD': 0.5, 'BD': 0.2, 'BPD': 0.2, 'Anxiety': 0.1}},
    'Remotion': {'country': 'Belgium', 'share': 0.25,
                 'diagnoses': {'MDD': 0.6, 'BPD': 0.2, 'Anxiety': 0.2}},
    'MODD_MI':  {'country': 'Italy',   'share': 0.40,
                 'diagnoses': {'MDD': 0.5, 'BD': 0.5}},
}
N_PCS = 10

# Group means (in standard deviations of the PRS) for the 'groups' scenario:
# one row per group, one column per domain, multiplied by `effect`.
# The sex-hormone domain carries no group signal: it is a noise view, as may happen in real data.
GROUP_PATTERN = np.array([
    # psych  infl  infect  sex
    [0.0,    1.0,  1.0,    0.0],   # immune: high inflammatory and infection liability
    [1.0,    0.0,  0.0,    0.0],   # psychiatric: high psychiatric liability
    [0.0,    0.0,  0.0,    0.0],   # low risk
])
GROUP_NAMES = ['immune', 'psychiatric', 'low_risk']

# Loadings of the two latent axes on each domain, for the 'dimensional' scenario
AXIS_PATTERN = np.array([
    # psych  infl  infect  sex
    [1.0,    0.0,  0.0,    0.0],   # axis 1: psychiatric liability
    [0.0,    1.0,  1.0,    0.0],   # axis 2: immune liability
])


def _simulate_patients(n_subjects, rng):
    """Cohort, country, diagnosis, sex, genotyping batch and genetic PCs of each patient."""
    names = list(COHORTS)
    shares = np.array([COHORTS[c]['share'] for c in names])
    cohort = rng.choice(names, size=n_subjects, p=shares / shares.sum())
    country = np.array([COHORTS[c]['country'] for c in cohort])
    diagnosis = np.empty(n_subjects, dtype=object)
    for c in names:
        idx = np.where(cohort == c)[0]
        dx = COHORTS[c]['diagnoses']
        p = np.array(list(dx.values()))
        diagnosis[idx] = rng.choice(list(dx), size=len(idx), p=p / p.sum())
    sex = rng.choice(['F', 'M'], size=n_subjects, p=[0.6, 0.4])
    # Two genotyping batches per country
    batch = np.array([f'{ctry[:2].upper()}{b}' for ctry, b in zip(country, rng.integers(1, 3, n_subjects))])
    # Genetic PCs: PC1 separates the two countries (ancestry), the others are noise
    pcs = rng.standard_normal((n_subjects, N_PCS))
    pcs[:, 0] += np.where(country == 'Italy', 1.5, -1.0)
    patients = pd.DataFrame({'Cohort': cohort, 'Country': country, 'Diagnosis': diagnosis,
                             'Sex': sex, 'Batch': batch})
    for j in range(N_PCS):
        patients[f'PC{j + 1}'] = pcs[:, j]
    return patients


def simulate_prs(n_subjects=385, scenario='groups', effect=1.0, within_corr=0.3, between_corr=0.1,
                 ancestry_effect=0.4, batch_effect=0.15, domains=None, seed=0):
    """
    Simulate standardized PRS in four domains, with cohort, diagnosis, sex, batch and genetic PCs.

    Each PRS = general genetic factor (shared by all domains) + domain factor (shared within the
    domain) + its own signal + group mean or latent axes + ancestry (PC1) and batch effects.
    Before the group, ancestry and batch effects, PRS of the same domain correlate `within_corr`
    and PRS of different domains `between_corr`.

    :param n_subjects: number of patients (about 385 in the analysis plan, before duplicates).
    :type n_subjects: int
    :param scenario: 'none', 'groups' or 'dimensional'.
    :type scenario: str
    :param effect: size of the group differences or of the axes, in standard deviations.
        About 1.0 gives clearly separable groups; 0.3-0.5 is closer to real PRS.
    :type effect: float
    :param within_corr: correlation between PRS of the same domain. Default 0.3.
    :type within_corr: float
    :param between_corr: correlation between PRS of different domains (general genetic factor).
        Default 0.1; 0 gives independent domains. Must not exceed within_corr.
    :type between_corr: float
    :param ancestry_effect: change of each PRS per unit of PC1 (country differences through
        ancestry). Default 0.4; 0 removes it.
    :type ancestry_effect: float
    :param batch_effect: standard deviation of the shift of each PRS between genotyping batches.
        Default 0.15; 0 removes it.
    :type batch_effect: float
    :param domains: domains to simulate, among the keys of DOMAINS, in this order. Default None:
        all four. E.g. ['psychiatric', 'inflammation_metabolism', 'infection'] without sex hormones.
    :type domains: list of str
    :param seed: random seed.
    :type seed: int
    :return: data (one row per patient: ID, cohort and covariates, true group or axes, PRS),
        modalities (one DataFrame of PRS per domain), covariates (one DataFrame per domain with the
        10 PCs and batch dummies, as NeuReval expects) and view sizes.
    :rtype: DataFrame, dict, dict, tuple
    """
    if scenario not in ('none', 'groups', 'dimensional'):
        raise ValueError("scenario must be 'none', 'groups' or 'dimensional'.")
    domains = list(DOMAINS) if domains is None else list(domains)
    unknown = [d for d in domains if d not in DOMAINS]
    if unknown or not domains:
        raise ValueError(f"domains must be among {list(DOMAINS)}; got {domains}.")
    # Columns of the group and axis patterns for the chosen domains
    cols = [list(DOMAINS).index(d) for d in domains]
    if not 0 <= between_corr <= within_corr < 1:
        raise ValueError("Correlations must satisfy 0 <= between_corr <= within_corr < 1.")
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({'ID': [f'S{i:04d}' for i in range(n_subjects)]})
    data = pd.concat([data, _simulate_patients(n_subjects, rng)], axis=1)

    # Structure shared by the PRS of each domain: group means or latent axes
    domain_mean = np.zeros((n_subjects, len(domains)))
    if scenario == 'groups':
        group = rng.integers(0, len(GROUP_NAMES), size=n_subjects)
        domain_mean = effect * GROUP_PATTERN[group][:, cols]
        data['true_group'] = np.array(GROUP_NAMES)[group]
    elif scenario == 'dimensional':
        axes = rng.standard_normal((n_subjects, AXIS_PATTERN.shape[0]))
        domain_mean = effect * axes @ AXIS_PATTERN[:, cols]
        for a in range(axes.shape[1]):
            data[f'true_axis{a + 1}'] = axes[:, a]

    general = rng.standard_normal((n_subjects, 1))              # genetic factor shared by all domains
    batches = np.unique(data['Batch'])
    batch_idx = np.searchsorted(batches, data['Batch'])
    modalities = {}
    for d, domain in enumerate(domains):
        n_prs = DOMAINS[domain]
        shared = rng.standard_normal((n_subjects, 1))          # signal common to the domain
        own = rng.standard_normal((n_subjects, n_prs))          # signal of each PRS
        prs = (np.sqrt(between_corr) * general + np.sqrt(within_corr - between_corr) * shared
               + np.sqrt(1 - within_corr) * own + domain_mean[:, [d]])
        # Not subtypes: ancestry (through PC1) and genotyping batch
        prs += ancestry_effect * data[['PC1']].to_numpy()
        prs += (batch_effect * rng.standard_normal((len(batches), n_prs)))[batch_idx]
        prs = (prs - prs.mean(axis=0)) / prs.std(axis=0)       # standardized, as real PRS
        columns = [f'{domain}_PRS{j + 1}' for j in range(n_prs)]
        modalities[domain] = pd.DataFrame(prs, columns=columns)
        data[columns] = prs

    # Covariates removed within the pipeline: 10 PCs and genotyping batch (one dummy per batch but one)
    cov = pd.concat([data[[f'PC{j + 1}' for j in range(N_PCS)]],
                     pd.get_dummies(data['Batch'], prefix='Batch', drop_first=True, dtype=float)], axis=1)
    covariates = {domain: cov for domain in domains}
    view_sizes = tuple(DOMAINS[d] for d in domains)
    return data, modalities, covariates, view_sizes


if __name__ == '__main__':
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, 'simulated_belgium')
    os.makedirs(out_dir, exist_ok=True)
    for scenario in ('none', 'groups', 'dimensional'):
        data, _, _, sizes = simulate_prs(scenario=scenario, effect=1.0, seed=2027)
        path = os.path.join(out_dir, f'prs_{scenario}.csv')
        data.to_csv(path, index=False)
        print(f'{scenario}: {len(data)} patients, view sizes {sizes} -> {path}')