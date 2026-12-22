"""
@author: Federica Colombo
         Psychiatry and Clinical Psychobiology Unit, Division of Neuroscience,
         IRCCS San Raffaele Scientific Institute, Milan, Italy
"""

### LONGITUDINAL TRAJECTORIES
# Example of NeuReval application to cluster subjects by the shape of their trajectories over time, e.g.
# number of infections in each age window (one cluster per subject for the whole follow-up; to cluster
# the time points into states, see 04_longitudinal_states.py):
#   0. Import data and choose the clustering method
#   1. Trajectories: one row per subject, decomposed into level and shape; reference group
#   2. Clustering with NeuReval, with the stability of every number of clusters
#   2b. Structure inside the clusters: is a further split of a cluster replicable?
#   3. Description of the clusters, and check that they do not reflect only the level
#   4. Validation in new subjects (hold-out set, optional)
# Two clustering methods (section 0):
# - 'count_mixture' (recommended for counts): group-based trajectory model for counts, with the level of
#   each subject removed by conditioning on its total number of events and the observed time of each window
#   as offset (neureval.count_mixture). The clusters describe when the events happen, not how many there are.
# - 'shape_gmm': Gaussian mixture with QDA on the shape (linear and quadratic terms) of log(1 + events per year).
# The data have one row per subject; groups = family ID keeps siblings in the same fold.

# Make the required imports
import os
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.mixture import GaussianMixture
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from neureval.best_nclust_cv_confounds import FindBestClustCVConfounds
from neureval.count_mixture import CountTrajectoryMixture, CountTrajectoryClassifier
from neureval.longitudinal import to_wide, level_shape_features
from neureval.metrics import cv_agreement_metrics, agreement_metrics
from neureval.visualization import plot_metrics
from neureval.utils import load_table


### 0. IMPORT DATA AND CHOOSE THE CLUSTERING METHOD

# Define working directories and specify the folder 'models'
main_path = 'path/to/working/directory'
data_path = os.path.join(main_path, 'models')

# Define output folder called 'results', with a subfolder for this analysis
out_dir = os.path.join(data_path, 'results', 'longitudinal_trajectories')
os.makedirs(out_dir, exist_ok=True)
os.chdir(out_dir)

# Counts file in long format: one row per subject and observed time window (rows of windows without
# follow-up removed, not set to zero), e.g. as written by the preparation script of the MoBa project:
#   Subject_ID | Window | Observed_years | Respiratory | Ear | ... | Total
counts_file = 'counts.csv'
# Subject-level variables: one row per subject, e.g. Subject_ID | Family_ID | Sex | Birth_year | Daycare
subject_file = 'subject_data.csv'
counts_data = load_table(os.path.join(data_path, counts_file))
subject_data = load_table(os.path.join(data_path, subject_file)).set_index('Subject_ID')

id_col = 'Subject_ID'
family_col = 'Family_ID'                          # family of each child: siblings are kept in the same cross-validation fold
sex_col = 'Sex'                                   # confounder
birth_year_col = 'Birth_year'                     # confounder
daycare_col = None                                # if available
# Birth cohorts to analyse: main analysis 2006-2009. Sensitivity analysis: children born before 2006
# (fewer observed windows, as KUHR started in 2006), e.g. cohort_years = list(range(1999, 2006))
cohort_years = list(range(2006, 2010))
time_col = 'Window'                               # time window: use numbers (1, 2, 3, ...) or labels with time_order
count_cols = ['Total']                            # one trajectory for each column, e.g. ['Total'] or ['Respiratory', 'Ear']
# True if the count columns are events per year (as in the files of the MoBa preparation script),
# False if they are numbers of events
counts_are_rates = True
# Order of the time windows, if the windows are labels (None if they are numbers 1, 2, 3, ...)
time_order = ['0-6m', '6-18m', '18m-3y', '3-6y', '6-10y', '10-13y']
# Mid-point of each age window in years, in the same order as the windows. The windows of the analysis
# plan are not equally spaced, so the shape must be computed on the real ages, not on 1, 2, 3, ...
time_points = [0.25, 1.0, 2.25, 4.5, 8.0, 11.5]
# With five windows (if 0-6 months has too few episodes):
# time_order = ['6-18m', '18m-3y', '3-6y', '6-10y', '10-13y']; time_points = [1.0, 2.25, 4.5, 8.0, 11.5]

# Clustering method: 'count_mixture' (recommended for counts) or 'shape_gmm' (see the top of the script)
method = 'count_mixture'
# For 'count_mixture': column with the events to model (e.g. the total of all infections) and column with
# the time observed in each window (e.g. years)
mixture_col = 'Total'
exposure_col = 'Observed_years'
# True to save also the solution with one cluster more than the best one (section 2b), e.g. when a cluster
# of the best solution has a stable split
save_next_solution = True

# Hold-out set (optional, section 4): file with the IDs of the training subjects (column id_col).
# Leave None to use all subjects in sections 1-3.
training_ids_file = None
# training_ids_file = 'training_ids.csv'


### 1. TRAJECTORIES: LEVEL AND SHAPE

# For each count column: one row per subject and one column per window (NaN = missing window),
# log(1 + events per year) to reduce the skewness of the counts, and decomposition of each trajectory into
# - level: mean over the windows (how many infections overall)
# - linear: increase (> 0) or decrease (< 0) over time
# - quadratic: peak (< 0) or dip (> 0) in the middle windows
# The shape is the input of 'shape_gmm'; the level is used with both methods to find the children without
# events and to describe the clusters.
# degree: highest degree of the shape. With 5 or 6 windows, 2 (linear and quadratic) is usually enough; use 1 if
# only increases and decreases are expected (a quadratic term without real signal adds noise).
# min_observed: subjects with fewer observed windows are excluded (default: degree + 2).
degree = 2
min_observed = 4                                  # analysis plan: at least 4 of the 6 windows observed
levels, shapes = {}, {}
for col in count_cols:
    wide = to_wide(counts_data[id_col], counts_data[time_col], counts_data[col], time_order=time_order)
    if not counts_are_rates:
        years = to_wide(counts_data[id_col], counts_data[time_col], counts_data[exposure_col], time_order=time_order)
        wide = wide / years
    feat = level_shape_features(np.log1p(wide), degree=degree, time_points=time_points, min_observed=min_observed)
    levels[col] = feat['level']
    shapes[col] = feat.drop(columns='level').add_prefix(f'{col}_')
level = pd.DataFrame(levels)
shape = pd.concat(shapes, axis=1)
shape.columns = shape.columns.droplevel(0)

# Subjects with enough observed windows for every type
complete = shape.notna().all(axis=1) & level.notna().all(axis=1)
# Only the children of the selected birth cohorts
in_cohort = shape.index.map(subject_data[birth_year_col]).isin(cohort_years)
complete = complete & in_cohort

# Children with no episodes in any window (level 0 for every type): outside the clustering, as reference group
# (analysis plan). They all have the same trajectory (zero everywhere): in the clustering they would form a
# trivial cluster, perfectly stable but uninformative, that hides the differences in shape between the others.
no_episodes = complete & (level == 0).all(axis=1)
reference = shape.index[no_episodes]
pd.Series(reference, name=id_col).to_csv('Reference_group_no_episodes.csv', index=False)

subjects = shape.index[complete & ~no_episodes]
print(f"Subjects: {len(shape)}; in the selected cohorts with enough observed windows: {complete.sum()}; "
      f"without episodes (reference group): {len(reference)}; clustered: {len(subjects)}")

# Training and hold-out subjects
if training_ids_file is not None:
    training_ids = load_table(os.path.join(data_path, training_ids_file))[id_col].drop_duplicates()
    training = np.isin(subjects, training_ids)
else:
    training = np.ones(len(subjects), dtype=bool)
subjects_tr = subjects[training]
print(f"Training subjects: {len(subjects_tr)}; hold-out subjects: {(~training).sum()}")

# Confounders of the analysis plan (used by 'shape_gmm'): sex, birth year as dummy variables (the same columns
# for every set of subjects, as the categories are taken from the whole sample) and day care, if available.
# With 'count_mixture' no confound correction is needed: confounders that multiply the level of a child
# (e.g. sex, birth cohort) cancel out, as the model only uses how the events are spread over the windows.
birth_years = sorted(set(cohort_years) & set(subject_data[birth_year_col].dropna().unique()))

def make_covariates(ids):
    """Confounders of the given subjects, one row per subject (in the order of ids)."""
    cov = subject_data.loc[ids, [sex_col]].astype(float)
    year = pd.Categorical(subject_data.loc[ids, birth_year_col], categories=birth_years)
    dummies = pd.get_dummies(year, prefix='Year', drop_first=True, dtype=float)
    dummies.index = cov.index
    cov = pd.concat([cov, dummies], axis=1)
    if daycare_col is not None:
        cov[daycare_col] = subject_data.loc[ids, daycare_col].astype(float)
    return cov.reset_index(drop=True)


def mixture_table(ids):
    """Events of each window followed by the time observed in each window (unobserved window: 0 and 0)."""
    years = to_wide(counts_data[id_col], counts_data[time_col], counts_data[exposure_col], time_order=time_order)
    values = to_wide(counts_data[id_col], counts_data[time_col], counts_data[mixture_col], time_order=time_order)
    events = values * years if counts_are_rates else values
    table = pd.concat([events.add_suffix('_events'), years.add_suffix('_time')], axis=1)
    return table.loc[ids].fillna(0).reset_index(drop=True)


def make_inputs(ids):
    """Data, modalities and covariates of the given subjects, for the chosen method."""
    if method == 'count_mixture':
        X = mixture_table(ids)
        return X, {'traj': X}, {'traj': None}       # covariates None: no confound correction (see above)
    X = shape.loc[ids].reset_index(drop=True)
    cov = make_covariates(ids)
    # Modalities: the shape of each type (the level is not used for the clustering, so that the clusters
    # describe the timing of the infections rather than their overall number)
    return X, {col: X.filter(like=f'{col}_') for col in count_cols}, {col: cov for col in count_cols}


### 2. CLUSTERING WITH NEUREVAL

if method == 'count_mixture':
    # Count mixture with its own classifier: the same model with known groups (a multinomial naive Bayes with
    # the observed time as offset), as the Gaussian mixture with QDA below
    c = CountTrajectoryMixture(n_init=10, random_state=42)
    s = CountTrajectoryClassifier()
else:
    # Gaussian mixture with QDA as classifier, as both have quadratic boundaries (one covariance matrix per
    # cluster). reg_covar and reg_param stabilize the covariance matrices when many children have the same
    # values (e.g. no episodes in several windows): start values, to be chosen with the grid search (script 01).
    # Alternative of the plan: KMeans(n_init=10) with LogisticRegression(max_iter=1000).
    c = GaussianMixture(covariance_type='full', n_init=10, reg_covar=1e-4, random_state=42)
    s = QuadraticDiscriminantAnalysis(reg_param=0.01)
# n_jobs: number of parallel processes (-1 = all the processors of the computer)
findbestclust = FindBestClustCVConfounds(c, s, preprocessing=None, nfold=2, nrand=10, n_jobs=-1,
                                         nclust_range=list(range(2, 9)))
X_tr, modalities, covariates = make_inputs(subjects_tr)
# groups = family: siblings are always in the same fold, so that the validation folds contain only families
# not seen in training (with siblings split between folds the stability would be too optimistic)
groups_tr = subject_data.loc[subjects_tr, family_col].to_numpy()
metrics, bestncl, tr_lab = findbestclust.best_nclust_confounds(X_tr, modalities, covariates, iter_cv=10,
                                                               groups=groups_tr)
print(f"Best number of trajectory clusters: {bestncl}")
stab_mean, (_, stab_ci) = metrics['val'][bestncl]
print(f"Validation set normalized stability: {stab_mean:.3f} +/- {stab_ci:.3f} (mean +/- half-width of the 95% CI)")

# Stability of every number of clusters: report the whole profile, not only the minimum. Every solution with a
# normalized stability well below 1 is replicable; the best one is the most replicable, not necessarily the only one.
profile = pd.DataFrame([(k, m, ci) for k, (m, (_, ci)) in metrics['val'].items()],
                       columns=['n_clusters', 'normalized_stability', 'ci_half_width'])
print("Normalized stability of each number of clusters (validation folds):")
print(profile.round(3).to_string(index=False))
profile.to_csv('Stability_profile_trajectories.csv', index=False)

cv_per_fold, cv_summary = cv_agreement_metrics(findbestclust.cv_results_)
cv_per_fold.to_csv('CV_metrics_per_fold_trajectories.csv', index=False)
cv_summary.to_csv('CV_metrics_summary_trajectories.csv', index=False)
plot_metrics(metrics, color=('black', 'black'), save_fig='plot_trajectories.png')

labels = pd.Series(tr_lab, index=subjects_tr, name='Trajectory_cluster')
labels.to_csv('Trajectory_clusters_per_subject.csv', index_label=id_col)


### 2b. STRUCTURE INSIDE THE CLUSTERS

# A small number of clusters can be the most stable solution even when a cluster contains a further, less
# stable structure: stability alone does not detect a number of clusters that is too small. For each cluster
# of the best solution, test whether a split into two is replicable (same cross-validation, same families).
# A cluster with a stable split (normalized stability well below 1) suggests reporting also the solution with
# one more cluster, as a finer distinction inside that cluster. Values above 1 mean no structure (a split
# worse than chance). The split is tested on the subjects that defined the clusters: repeat the check in
# the hold-out set before drawing conclusions.
within = []
for g in np.unique(tr_lab):
    inside = np.flatnonzero(tr_lab == g)
    if len(inside) < 20:
        within.append((g, len(inside), np.nan, np.nan))       # too few subjects to test a split
        continue
    X_g = X_tr.iloc[inside].reset_index(drop=True)
    mod_g = {m: v.iloc[inside].reset_index(drop=True) for m, v in modalities.items()}
    cov_g = {m: None if v is None else v.iloc[inside].reset_index(drop=True) for m, v in covariates.items()}
    fb_g = FindBestClustCVConfounds(clone(c), clone(s), preprocessing=None, nfold=2, nrand=10, n_jobs=-1,
                                    nclust_range=[2])
    m_g, _, _ = fb_g.best_nclust_confounds(X_g, mod_g, cov_g, iter_cv=10, groups=groups_tr[inside])
    stab_g, (_, ci_g) = m_g['val'][2]
    within.append((g, len(inside), stab_g, ci_g))
within = pd.DataFrame(within, columns=['cluster', 'n_subjects', 'stability_of_a_split', 'ci_half_width'])
print("Stability of a split into two inside each cluster:")
print(within.round(3).to_string(index=False))
within.to_csv('Within_cluster_stability_trajectories.csv', index=False)

# Solution with one cluster more: NeuReval with only bestncl + 1 clusters, on the same subjects. Its stability
# can differ slightly from the profile above, as the cross-validation folds are drawn again.
# The table shows how the clusters of the best solution are divided: a stable split found above should appear
# as one cluster of the best solution divided into two clusters of the new one.
if save_next_solution:
    k_next = bestncl + 1
    fb_next = FindBestClustCVConfounds(clone(c), clone(s), preprocessing=None, nfold=2, nrand=10, n_jobs=-1,
                                       nclust_range=[k_next])
    m_next, _, lab_next = fb_next.best_nclust_confounds(X_tr, modalities, covariates, iter_cv=10, groups=groups_tr)
    stab_next, (_, ci_next) = m_next['val'][k_next]
    print(f"Solution with {k_next} clusters: normalized stability {stab_next:.3f} +/- {ci_next:.3f}")
    labels_next = pd.Series(lab_next, index=subjects_tr, name=f'Trajectory_cluster_k{k_next}')
    labels_next.to_csv(f'Trajectory_clusters_per_subject_k{k_next}.csv', index_label=id_col)
    print(f"Clusters of the best solution (rows) against the clusters of the solution with {k_next} (columns):")
    print(pd.crosstab(labels, labels_next))
    if method == 'count_mixture':
        n_windows = X_tr.shape[1] // 2
        window_names = [name[:-len('_events')] for name in X_tr.columns[:n_windows]]
        shapes_next = pd.DataFrame(CountTrajectoryClassifier().fit(X_tr, lab_next).model_.shapes_,
                                   index=np.unique(lab_next), columns=window_names)
        print(f"Shape of each cluster of the solution with {k_next} (relative rate in each window, mean 1):")
        print(shapes_next.round(2))
        shapes_next.to_csv(f'Trajectory_clusters_shapes_k{k_next}.csv', index_label='cluster')


### 3. DESCRIPTION OF THE CLUSTERS

# Mean number of infections of each type in each window, for each cluster (the typical trajectory)
long_tr = counts_data[counts_data[id_col].isin(subjects_tr)].copy()
long_tr['cluster'] = long_tr[id_col].map(labels)
mean_traj = long_tr.groupby(['cluster', time_col])[count_cols].mean()
if time_order is not None:
    mean_traj = mean_traj.reindex(pd.MultiIndex.from_product([sorted(labels.unique()), time_order]))
print("Mean number of infections of each type, by cluster and window:")
print(mean_traj.round(2))
mean_traj.to_csv('Trajectory_clusters_mean_counts.csv')

if method == 'count_mixture':
    # Shape of each cluster: relative rate in each window (mean 1 over the windows; 2 = twice the child's
    # own average), estimated with the model from the children of the cluster
    n_windows = X_tr.shape[1] // 2
    window_names = [name[:-len('_events')] for name in X_tr.columns[:n_windows]]
    cluster_shapes = pd.DataFrame(CountTrajectoryClassifier().fit(X_tr, tr_lab).model_.shapes_,
                                  index=np.unique(tr_lab), columns=window_names)
    print("Shape of each cluster (relative rate in each window, mean 1):")
    print(cluster_shapes.round(2))
    cluster_shapes.to_csv('Trajectory_clusters_shapes.csv', index_label='cluster')

# Level of each cluster (mean of log(1 + count) over the windows) and number of subjects
level_tr = level.loc[subjects_tr]
summary = level_tr.groupby(labels).mean().add_prefix('level_')
summary['n_subjects'] = labels.value_counts().sort_index()
print(summary.round(3))
summary.to_csv('Trajectory_clusters_level.csv')

# Check: do the clusters only reflect the level? Agreement with groups of the total level of the same size
# (close to 0: the clusters are not explained by the level)
total_level = level_tr.mean(axis=1)
ari_level = adjusted_rand_score(pd.qcut(total_level, bestncl, labels=False), tr_lab)
print(f"Agreement (ARI) between the clusters and groups of overall level: {ari_level:.3f}")


### 4. VALIDATION IN NEW SUBJECTS (HOLD-OUT SET, OPTIONAL)

if training_ids_file is None:
    raise Exception('Section 4 requires a hold-out set: set training_ids_file in section 0 and run all sections again')

subjects_ho = subjects[~training]
ids_all = list(subjects_tr) + list(subjects_ho)
X_all, mod_all, cov_all = make_inputs(ids_all)
groups_all = subject_data.loc[ids_all, family_col].to_numpy()
tr_idx = np.r_[np.ones(len(subjects_tr), dtype=bool), np.zeros(len(subjects_ho), dtype=bool)]
# tr_lab: the classifier learns the clusters of section 2, so that the hold-out subjects get the same numbers
out = findbestclust.evaluate_confounds(X_all, mod_all, cov_all, tr_idx, ~tr_idx,
                                       nclust=bestncl, tr_lab=tr_lab, groups=groups_all)
print(f"Hold-out normalized stability: {out.test_stability:.3f} "
      f"(0 = perfect replication, close to 1 = no better than chance)")
val_metrics, val_cm = agreement_metrics(out.test_cllab, out.test_classlab)
for name, value in val_metrics.items():
    print(f"{name:>24} = {value:.3f}" if isinstance(value, float) else f"{name:>24} = {value}")
pd.DataFrame.from_dict({'normalized_stability': out.test_stability, **val_metrics}, orient='index',
                       columns=['value']).to_csv('Val_metrics_trajectories.csv')
val_cm.to_csv('Val_confusion_matrix_trajectories.csv')
pd.Series(out.test_classlab, index=subjects_ho, name='Assigned_trajectory_cluster') \
    .to_csv('Val_trajectory_clusters_per_subject.csv', index_label=id_col)

# Solution with one cluster more (section 2b): the same validation in the hold-out set. A finer distinction
# found in the training set (e.g. a stable split inside one cluster) is reported only if it replicates here.
if save_next_solution:
    out_next = fb_next.evaluate_confounds(X_all, mod_all, cov_all, tr_idx, ~tr_idx,
                                          nclust=k_next, tr_lab=lab_next, groups=groups_all)
    print(f"Solution with {k_next} clusters, hold-out normalized stability: {out_next.test_stability:.3f}")
    val_next, val_cm_next = agreement_metrics(out_next.test_cllab, out_next.test_classlab)
    for name, value in val_next.items():
        print(f"{name:>24} = {value:.3f}" if isinstance(value, float) else f"{name:>24} = {value}")
    pd.DataFrame.from_dict({'normalized_stability': out_next.test_stability, **val_next}, orient='index',
                           columns=['value']).to_csv(f'Val_metrics_trajectories_k{k_next}.csv')
    val_cm_next.to_csv(f'Val_confusion_matrix_trajectories_k{k_next}.csv')
    labels_next_ho = pd.Series(out_next.test_classlab, index=subjects_ho, name=f'Assigned_trajectory_cluster_k{k_next}')
    labels_next_ho.to_csv(f'Val_trajectory_clusters_per_subject_k{k_next}.csv', index_label=id_col)
    # How the hold-out subjects of each cluster of the best solution are divided in the solution with one more
    # cluster: the same pattern as in the training set (section 2b) supports the hierarchical structure
    print(f"Hold-out: clusters of the best solution (rows) against the solution with {k_next} (columns):")
    print(pd.crosstab(pd.Series(out.test_classlab, index=subjects_ho, name='Assigned_trajectory_cluster'),
                      labels_next_ho))