"""
@author: Federica Colombo
         Psychiatry and Clinical Psychobiology Unit, Division of Neuroscience,
         IRCCS San Raffaele Scientific Institute, Milan, Italy
"""

### TIMING TEST OF THE TRAJECTORY ANALYSIS (script 05, count mixture)
# How long does the main MoBa analysis take with many children? This script runs the expensive parts of
# 05_longitudinal_trajectories.py with FEW repetitions, measures the time of each part, and projects it to the
# settings of the analysis plan (100 x 2-fold, k = 2-5, null test with 39 or 99 data sets):
#   0. Settings
#   1. Data: the same selection as script 05 (main cohort, >= 4 windows, children without episodes out,
#      training set)
#   2. Final estimate of each k on all training children (full EM)
#   3. Cross-validation: a few repetitions of the 2-fold cross-validation of script 05
#   4. Null test: a few null data sets (no groups), each with the same cross-validation
#   5. Projection to the settings of the analysis plan
# Script 05 is not changed. Run from the NeuReval root, after
#   python example_data/simulate_moba_data.py --n_families 12000 --folder simulated_moba_large
#   01_prepare_kuhr.py and 02_split_families.py with sim_folder = 'simulated_moba_large'

import os
import time
import numpy as np
import pandas as pd
from neureval.best_nclust_cv_confounds import FindBestClustCVConfounds
from neureval.count_mixture import CountTrajectoryMixture, CountTrajectoryClassifier
from neureval.longitudinal import to_wide, level_shape_features
from neureval.utils import load_table


### 0. SETTINGS

data_path = os.path.join('simulated_moba_large', 'prepared', 'models')
counts_file, subject_file, training_ids_file = 'counts.csv', 'subject_data.csv', 'training_ids.csv'

# Same settings as script 05 for MoBa
id_col, family_col, birth_year_col = 'Subject_ID', 'Family_ID', 'Birth_year'
cohort_years = list(range(2006, 2010))
time_col, mixture_col, exposure_col = 'Window', 'Total', 'Observed_years'
time_order = ['0-6m', '6-18m', '18m-3y', '3-6y', '6-10y', '10-13y']
time_points = [0.25, 1.0, 2.25, 4.5, 8.0, 11.5]
min_observed = 4
nclust_range = [2, 3, 4, 5]            # analysis plan: k = 2-5
n_jobs = -1                            # all the processors, as in script 05

# Repetitions used HERE (few, to measure the time); the projection uses the values of the plan
iter_cv_test = 3                       # repetitions of the 2-fold cross-validation (plan: 100)
n_null_test = 2                        # null data sets (plan: 39 or 99)

# Settings of the analysis plan for the projection
iter_cv_plan = 100
n_null_plan = (39, 99)
iter_cv_null_options = (100, 20)       # repetitions of the cross-validation inside each null data set
# Number of children of the main cohort in the real training set, if known (None: per 10,000 children)
n_real = None

rng = np.random.default_rng(2026)
times = {}


def timer(name, start):
    times[name] = time.perf_counter() - start
    print(f"  {name}: {times[name] / 60:.1f} min")


### 1. DATA (same selection as script 05)

counts_data = load_table(os.path.join(data_path, counts_file))
subject_data = load_table(os.path.join(data_path, subject_file)).set_index(id_col)
wide = to_wide(counts_data[id_col], counts_data[time_col], counts_data[mixture_col], time_order=time_order)
feat = level_shape_features(np.log1p(wide), degree=2, time_points=time_points, min_observed=min_observed)
complete = feat.notna().all(axis=1)
complete &= feat.index.map(subject_data[birth_year_col]).isin(cohort_years)
no_episodes = complete & (feat['level'] == 0)
subjects = feat.index[complete & ~no_episodes]
training_ids = load_table(os.path.join(data_path, training_ids_file))[id_col]
subjects_tr = subjects[np.isin(subjects, training_ids)]

years = to_wide(counts_data[id_col], counts_data[time_col], counts_data[exposure_col], time_order=time_order)
events = wide * years                  # counts are episodes per year: back to the number of episodes
X_tr = pd.concat([events.add_suffix('_events'), years.add_suffix('_time')], axis=1)
X_tr = X_tr.loc[subjects_tr].fillna(0).reset_index(drop=True)
groups_tr = subject_data.loc[subjects_tr, family_col].to_numpy()
n_tr = len(X_tr)
print(f"Training children clustered (main cohort): {n_tr}; families: {len(np.unique(groups_tr))}")


def null_data(X):
    """Null data set: every child keeps its total episodes and observed time, and its episodes are spread over
    the windows with ONE common shape (no groups), estimated on all children (parametric bootstrap)."""
    n_w = X.shape[1] // 2
    E, T = X.iloc[:, :n_w].to_numpy(), X.iloc[:, n_w:].to_numpy()
    rate = E.sum(axis=0) / T.sum(axis=0)                  # common rate of each window
    p = rate * T
    p = p / p.sum(axis=1, keepdims=True)
    E_null = rng.multinomial(np.round(E.sum(axis=1)).astype(int), p)
    return pd.DataFrame(np.hstack([E_null, T]), columns=X.columns)


def cross_validation(X, iter_cv):
    c = CountTrajectoryMixture(n_init=10, random_state=42)                 # small EM (init_iter=50)
    fb = FindBestClustCVConfounds(c, CountTrajectoryClassifier(), preprocessing=None, nfold=2, nrand=10,
                                  n_jobs=n_jobs, nclust_range=nclust_range)
    return fb.best_nclust_confounds(X, {'traj': X}, {'traj': None}, iter_cv=iter_cv, groups=groups_tr)


### 2. FINAL ESTIMATE OF EACH k (full EM on all training children)

print("Final estimate of each k with the full EM (init_iter=None):")
t0 = time.perf_counter()
for k in nclust_range:
    CountTrajectoryMixture(n_components=k, n_init=10, init_iter=None, random_state=42).fit(X_tr)
timer('final_estimate_all_k', t0)


### 3. CROSS-VALIDATION

print(f"Cross-validation, {iter_cv_test} repetitions x 2-fold, k = {nclust_range}:")
t0 = time.perf_counter()
metrics, best_k, _ = cross_validation(X_tr, iter_cv_test)
timer('cv', t0)
print(f"  best k = {best_k}; normalized stability "
      + ", ".join(f"k={k}: {m[0]:.3f}" for k, m in metrics['val'].items()))


### 4. NULL TEST

print(f"Null test, {n_null_test} null data sets, each with {iter_cv_test} repetitions:")
t0 = time.perf_counter()
for _ in range(n_null_test):
    m_null, _, _ = cross_validation(null_data(X_tr), iter_cv_test)
timer('null', t0)
print("  last null data set, normalized stability "
      + ", ".join(f"k={k}: {m[0]:.3f}" for k, m in m_null['val'].items()))


### 5. PROJECTION TO THE SETTINGS OF THE ANALYSIS PLAN

per_iter = times['cv'] / iter_cv_test                       # one repetition of the cross-validation
per_null_iter = times['null'] / (n_null_test * iter_cv_test)
scale = (n_real / n_tr) if n_real else (10000 / n_tr)       # time grows about linearly with the children
label = f"{n_real} children" if n_real else "10,000 children"
rows = []
for b in n_null_plan:
    for it_null in iter_cv_null_options:
        hours = (times['final_estimate_all_k'] + per_iter * iter_cv_plan + per_null_iter * it_null * b) / 3600
        rows.append({'null_data_sets': b, 'cv_repetitions_in_each_null': it_null,
                     f'hours_with_{n_tr}_children': round(hours, 1),
                     f'hours_with_{label.replace(" ", "_")}': round(hours * scale, 1)})
proj = pd.DataFrame(rows)
print(f"\nOne repetition of the cross-validation: {per_iter:.0f} s with {n_tr} children "
      f"(null data sets: {per_null_iter:.0f} s)")
print(f"Projected time of the main analysis (final estimate + {iter_cv_plan} x 2-fold + null test), "
      f"without section 2b and the hold-out (about one more cross-validation with one k for each cluster):")
print(proj.to_string(index=False))
print("The projection to other numbers of children assumes that the time grows linearly with them "
      "(EM and classifier are linear in the children): check it on the real data with a short run.")
proj.to_csv('timing_projection.csv', index=False)
pd.Series(times).to_csv('timing_parts_seconds.csv', header=['seconds'])
