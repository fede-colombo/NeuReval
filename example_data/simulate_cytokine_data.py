"""
Simulated plasma cytokines (Bio-Plex 48-plex, pg/ml) in the format of the single file that collects all
the experiments of the Belgian-Italian project: one row per sample, values = mean of the duplicates.

Columns of the file: sub_id, diagnosis, cohort, country, age, sex, BMI, experiment, plate, draw_date,
experiment_date, then the 48 analytes in pg/ml. Missing values (NaN) = analyte not quantifiable ("-").
The inter-plate control CTRL*11334 (the same plasma on every plate of every experiment) appears as one
row per plate, with diagnosis and cohort 'interplate_control'.

Patients: MODD-MI (Italy, 189, three experiments) and Trans-D (Belgium, 154, one experiment, together
with the 190 Trans-D healthy controls). Plate and experiment therefore overlap with the country.

Model of each analyte j of sample i, on the log scale and in standard deviations:
    z_ij = general_loading * G_i + module_loading * M_i,m(j) + sqrt(1 - both loadings^2) * e_ij
- G_i: general inflammation factor ("level"), shared by all analytes;
- M_i,m: factor of the module m of analyte j (4 blocks of 12 analytes), shared within the module;
- e_ij: analyte-specific signal and noise.
With the defaults (0.6 and 0.5) analytes of the same module correlate 0.61, others 0.36.
Then: covariates (BMI, age) on the level, country (shift of the mean of each analyte, larger spread in
Belgium), storage time, gross errors; on the log(pg/ml) scale, experiment and plate effects (also on
the inter-plate control, with inter-assay CV of about 15%).

Scenarios for the patients (healthy controls never have groups):
- 'none':        no groups (null);
- 'level_tail':  right-skewed level (an "inflamed tail"), no groups: must NOT be found as clusters;
- 'level_group': one third of the patients with the level shifted by `effect` ("high in everything"):
                 should end up in the level, not in profile clusters;
- 'profile':     three groups with different module means (PROFILE_PATTERN) and the same level.

The correlation structure is hypothetical; it can be replaced by the one estimated on the Trans-D
healthy controls (not used for clustering).
"""

import os

import numpy as np
import pandas as pd

# The 48 analytes of the Bio-Plex Pro Human Cytokine Screening panel (simple names)
ANALYTES = ['FGF-basic', 'Eotaxin', 'G-CSF', 'GM-CSF', 'IFN-g', 'IL-1b', 'IL-1ra', 'IL-1a', 'IL-2Ra', 'IL-3',
            'IL-12p40', 'IL-16', 'IL-2', 'IL-4', 'IL-5', 'IL-6', 'IL-7', 'IL-8', 'IL-9', 'GRO-a', 'HGF', 'IFN-a2',
            'LIF', 'MCP-3', 'IL-10', 'IL-12p70', 'IL-13', 'IL-15', 'IL-17A', 'IP-10', 'MCP-1', 'MIG', 'b-NGF',
            'SCF', 'SCGF-b', 'SDF-1a', 'MIP-1a', 'MIP-1b', 'PDGF-BB', 'RANTES', 'TNF-a', 'VEGF', 'CTACK', 'MIF',
            'TRAIL', 'IL-18', 'M-CSF', 'TNF-b']
CONTROL_ID = 'CTRL*11334'
COHORTS = {  # cohort: (country, number of patients, diagnoses, experiments)
    'MODD-MI': ('Italy', 189, ['BD', 'MDD'], ['IT_exp1', 'IT_exp2', 'IT_exp3']),
    'Trans-D': ('Belgium', 154, ['MDD', 'BD', 'BPD', 'anxiety'], ['BE_exp1']),
}
N_HEALTHY = 190                     # Trans-D healthy controls, in the Belgian experiment
SAMPLES_PER_PLATE = 38              # 96 wells, duplicates, standards and the inter-plate control
EXPERIMENT_DATES = {'IT_exp1': '2022-03-15', 'IT_exp2': '2022-11-10', 'IT_exp3': '2023-06-20',
                    'BE_exp1': '2024-02-05'}
GROUP_NAMES = ['profile_A', 'profile_B', 'reference']
# Mean of each simulated group on each module factor (rows: groups, columns: modules), in SD.
# Each row sums to zero, so the groups differ in profile, not in level.
PROFILE_PATTERN = np.array([[1.0, -1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, -1.0],
                            [0.0, 0.0, 0.0, 0.0]])


def _std(x):
    return (x - x.mean()) / x.std()


def _modules(n_analytes, n_modules, rng):
    """Module of each analyte: random assignment to blocks of (almost) equal size."""
    module = np.empty(n_analytes, dtype=int)
    for m, idx in enumerate(np.array_split(rng.permutation(n_analytes), n_modules)):
        module[idx] = m
    return module


def simulate_cytokines(scenario='none', effect=1.0, general_loading=0.6, module_loading=0.5,
                       healthy_level=-0.3, bmi_effect=0.3, age_effect=0.15, storage_effect=0.05,
                       country_shift=0.5, country_scale=1.2, experiment_sd=0.15, plate_sd=0.05,
                       control_noise_sd=0.05, n_high_na=6, high_na_share=0.4, na_share=0.0,
                       outlier_fraction=0.01, include_healthy=True, seed=0):
    """
    Simulate the single cytokine file of the project.

    :param scenario: 'none', 'level_tail', 'level_group' or 'profile' (see the module docstring).
    :param effect: size of the structure in SD: shift of the high-level group ('level_group'), scale of
        PROFILE_PATTERN ('profile'), share of skewness of the level ('level_tail', 1 = fully skewed).
    :param general_loading: loading of every analyte on the general factor (level).
    :param module_loading: loading of every analyte on its module factor.
    :param healthy_level: mean level of the healthy controls relative to the patients, in SD.
    :param bmi_effect: change of the level per SD of BMI (removed only in model B).
    :param age_effect: change of the level per SD of age.
    :param storage_effect: SD across analytes of the change per year of storage (on the log scale, in SD).
    :param country_shift: SD across analytes of the Belgium-Italy difference in mean, in SD of the
        analyte (pre-analytical handling and biology; NOT seen by the inter-plate control).
    :param country_scale: ratio of the SD in Belgium to the SD in Italy (not removed by a country covariate).
    :param experiment_sd: SD of the experiment effect of each analyte on the natural-log scale (seen by
        the inter-plate control); 0.15 is an inter-assay CV of about 15%.
    :param plate_sd: SD of the plate effect of each analyte within an experiment, natural-log scale.
    :param control_noise_sd: measurement noise of the inter-plate control, natural-log scale.
    :param n_high_na: analytes with many non-quantifiable values (to be excluded by the 20-30% rule).
    :param high_na_share: share of NaN in those analytes.
    :param na_share: share of NaN in all the other analytes (0 = none, as long as NeuReval cannot impute).
    :param outlier_fraction: share of single values with a gross error (+4 SD).
    :param include_healthy: include the 190 Trans-D healthy controls.
    :param seed: random seed.
    :return: the file (DataFrame with the columns described above), the true structure of each sample
        (sub_id, true_group, true_level) and one row per analyte (module, share of NaN).
    :rtype: DataFrame, DataFrame, DataFrame
    """
    if scenario not in ('none', 'level_tail', 'level_group', 'profile'):
        raise ValueError("scenario must be 'none', 'level_tail', 'level_group' or 'profile'.")
    if general_loading ** 2 + module_loading ** 2 >= 1:
        raise ValueError('general_loading^2 + module_loading^2 must be below 1.')
    rng = np.random.default_rng(seed)
    n_analytes = len(ANALYTES)
    n_modules = PROFILE_PATTERN.shape[1]

    # Samples: patients of each cohort and Trans-D healthy controls, assigned to experiments and plates
    rows = []
    for cohort, (country, n, diagnoses, experiments) in COHORTS.items():
        for i in range(n):
            rows.append(dict(cohort=cohort, country=country, diagnosis=rng.choice(diagnoses),
                             experiment=experiments[i % len(experiments)], patient=True))
        if cohort == 'Trans-D' and include_healthy:
            rows += [dict(cohort=cohort, country=country, diagnosis='healthy', experiment=experiments[0],
                          patient=False) for _ in range(N_HEALTHY)]
    s = pd.DataFrame(rows)
    s = s.sample(frac=1, random_state=seed).reset_index(drop=True)          # random plate layout
    s['plate'] = ''
    for exp, idx in s.groupby('experiment').groups.items():
        s.loc[idx, 'plate'] = [f'{exp}_P{k // SAMPLES_PER_PLATE + 1}' for k in range(len(idx))]
    n = len(s)
    s.insert(0, 'sub_id', [f'S{i:04d}' for i in range(n)])
    s['age'] = np.clip(rng.normal(40, 12, n), 18, 70).round(1)
    s['sex'] = rng.choice(['F', 'M'], n, p=[0.65, 0.35])
    s['BMI'] = np.clip(rng.normal(26, 5, n), 16, 50).round(1)
    s['experiment_date'] = pd.to_datetime(s['experiment'].map(EXPERIMENT_DATES))
    start = np.where(s['country'] == 'Belgium', 2*365 + 30, 365)             # Belgium: older samples
    days = (start + rng.uniform(0, 5 * 365, n)).astype(int)
    s['draw_date'] = s['experiment_date'] - pd.to_timedelta(days, unit='D')
    storage = (s['experiment_date'] - s['draw_date']).dt.days.to_numpy() / 365.25
    patient = s['patient'].to_numpy()
    belgium = (s['country'] == 'Belgium').to_numpy().astype(float)

    # Level and module factors, with the structure of the scenario (patients only)
    G = rng.standard_normal(n)
    if scenario == 'level_tail':
        G = _std((1 - effect) * G + effect * rng.lognormal(0, 0.8, n))
    M = rng.standard_normal((n, n_modules))
    true_group = np.where(patient, 'none', 'healthy').astype(object)
    if scenario == 'level_group':
        high = patient & (rng.random(n) < 1 / 3)
        G = G + effect * high
        true_group[patient] = np.where(high[patient], 'high_level', 'rest')
    elif scenario == 'profile':
        group = rng.integers(0, len(GROUP_NAMES), n)
        M = M + effect * PROFILE_PATTERN[group] * patient[:, None]
        true_group[patient] = np.array(GROUP_NAMES)[group[patient]]
    G = G + healthy_level * (~patient)
    G = G + bmi_effect * _std(s['BMI'].to_numpy()) + age_effect * _std(s['age'].to_numpy())

    module = _modules(n_analytes, n_modules, rng)
    unique = np.sqrt(1 - general_loading ** 2 - module_loading ** 2)
    z = (general_loading * G[:, None] + module_loading * M[:, module]
         + unique * rng.standard_normal((n, n_analytes)))
    # Country (not seen by the inter-plate control): larger spread and shifted means in Belgium
    z = np.where(belgium[:, None] == 1, country_scale * z, z)
    z = z + belgium[:, None] * rng.normal(0, country_shift, n_analytes)
    # Storage: each analyte changes with the years of storage
    z = z + storage[:, None] * rng.normal(0, storage_effect, n_analytes)
    # Gross errors in single values
    z = z + (rng.random(z.shape) < outlier_fraction) * 4

    # From SD to log(pg/ml): each analyte with its own log-mean and log-SD
    log_mean = rng.normal(np.log(20), 1.2, n_analytes)
    log_sd = rng.uniform(0.5, 1.2, n_analytes)
    # Experiment and plate effects on the log scale (seen by the inter-plate control)
    exp_eff = {e: rng.normal(0, experiment_sd, n_analytes) for e in EXPERIMENT_DATES}
    plate_eff = {p: exp_eff[p.rsplit('_P', 1)[0]] + rng.normal(0, plate_sd, n_analytes)
                 for p in s['plate'].unique()}
    conc = np.exp(log_mean + log_sd * z + np.vstack([plate_eff[p] for p in s['plate']]))

    # Non-quantifiable values ("-" in the file): many in a few analytes, few or none in the others
    na_share_j = np.full(n_analytes, na_share)
    na_share_j[rng.choice(n_analytes, size=n_high_na, replace=False)] = high_na_share
    conc[rng.random(conc.shape) < na_share_j] = np.nan

    # Inter-plate control: the same plasma (fixed true values) + plate effect + measurement noise
    ctrl_true = log_mean + log_sd * rng.normal(0, 0.5, n_analytes)          # log(pg/ml) of the plasma
    ctrl_rows = []
    for p in sorted(s['plate'].unique()):
        exp = p.rsplit('_P', 1)[0]
        log_c = ctrl_true + plate_eff[p] + rng.normal(0, control_noise_sd, n_analytes)
        ctrl_rows.append({'sub_id': CONTROL_ID, 'diagnosis': 'interplate_control',
                          'cohort': 'interplate_control', 'country': np.nan, 'age': np.nan, 'sex': np.nan,
                          'BMI': np.nan, 'experiment': exp, 'plate': p, 'draw_date': pd.NaT,
                          'experiment_date': pd.Timestamp(EXPERIMENT_DATES[exp]),
                          **dict(zip(ANALYTES, np.maximum(np.exp(log_c), 0.01).round(2)))})

    cols = ['sub_id', 'diagnosis', 'cohort', 'country', 'age', 'sex', 'BMI', 'experiment', 'plate',
            'draw_date', 'experiment_date']
    # Two decimals as in the laboratory file, never below 0.01 pg/ml: a very low value rounded to 0.00
    # would become NaN at the log step (the software reports extrapolated low values, not zeros)
    file = pd.concat([s[cols], pd.DataFrame(np.maximum(conc, 0.01).round(2), columns=ANALYTES)], axis=1)
    file = pd.concat([file, pd.DataFrame(ctrl_rows)], ignore_index=True)
    for c in ('draw_date', 'experiment_date'):
        file[c] = pd.to_datetime(file[c]).dt.date
    truth = pd.DataFrame({'sub_id': s['sub_id'], 'true_group': true_group, 'true_level': G.round(3)})
    analytes = pd.DataFrame({'analyte': ANALYTES, 'module': module + 1,
                             'share_na': np.isnan(conc).mean(axis=0).round(3)})
    return file, truth, analytes


if __name__ == '__main__':
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'simulated_belgium')
    os.makedirs(out_dir, exist_ok=True)
    for scen in ('none', 'level_tail', 'level_group', 'profile'):
        file, truth, analytes = simulate_cytokines(scenario=scen, seed=1)
        path = os.path.join(out_dir, f'cytokines_{scen}.csv')
        file.to_csv(path, index=False)
        truth.to_csv(os.path.join(out_dir, f'cytokines_{scen}_truth.csv'), index=False)
        n_ctrl = (file['sub_id'] == CONTROL_ID).sum()
        print(f'{scen}: {len(file) - n_ctrl} samples + {n_ctrl} inter-plate controls, '
              f'{(analytes["share_na"] > 0.3).sum()} analytes with > 30% NaN -> {path}')