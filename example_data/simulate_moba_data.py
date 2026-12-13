"""
Simulated data with the structure of MoBa and KUHR, to try 05_longitudinal_trajectories.py and to test
whether the trajectory analysis finds groups that are really there.

It writes two files in out_dir:
- counts.csv: one row per child and observed age window, with the episodes per year of each type of
  infection and the years observed in that window (rows of windows after emigration are missing)
- subject_data.csv: one row per child, with family, sex, birth year, day care and the true trajectory
  group (True_group: only to check the results, never to be used in the analysis)

Run from the repository root:  python example_data/simulate_moba_data.py
Larger data (e.g. for the timing test, about 18,000 children), in a separate folder:
    python example_data/simulate_moba_data.py --n_families 12000 --folder simulated_moba_large
"""
import argparse
import os
import numpy as np
import pandas as pd

# Folder for the simulated data. Script 05 reads its input from main_path/models: with this folder,
# set main_path = 'simulated_moba' in script 05.
# Options from the command line (defaults: the usual small data set in simulated_moba/models)
parser = argparse.ArgumentParser(description='Simulated MoBa/KUHR data')
parser.add_argument('--n_families', type=int, default=2500,
                    help='number of families (2500 = about 3,800 children: fast on a laptop)')
parser.add_argument('--folder', default='simulated_moba', help='output folder (the files go in <folder>/models)')
args = parser.parse_args()
out_dir = os.path.join(args.folder, 'models')
seed = 2026          # same seed = same data every time
n_families = args.n_families

# Age windows of the analysis plan: label, start and end (in years)
windows = [('0-6m', 0.0, 0.5), ('6-18m', 0.5, 1.5), ('18m-3y', 1.5, 3.0),
           ('3-6y', 3.0, 6.0), ('6-10y', 6.0, 10.0), ('10-13y', 10.0, 13.0)]

# True trajectory groups: relative rate of infections in each window (the shape of the trajectory)
# - early: many infections in the first years, then few
# - persistent: infections spread over the whole childhood
# - late: few infections in the first years, more at school age
# The three groups differ for their shape, not number of infections
shapes = {'early':      [1.5, 2.0, 1.5, 0.6, 0.3, 0.2],
          'persistent': [0.8, 1.0, 1.0, 1.0, 0.9, 0.8],
          'late':       [0.4, 0.6, 0.8, 1.4, 1.6, 1.4]}
group_probs = {'early': 0.45, 'persistent': 0.35, 'late': 0.20}

# Average episodes per year of each type, for a child with relative rate 1 (indicative values, not KUHR estimates)
base_rates = {'Respiratory': 0.8, 'Ear': 0.5, 'Gastro': 0.2}
# Birth cohort: slightly more contacts in the older cohorts (a confounder to correct for)
cohort_effect = {year: 1.0 + 0.025 * (2008 - year) for year in range(1999, 2010)}

rng = np.random.default_rng(seed)

# 1. Families and children: 1, 2 or 3 children per family
family_size = rng.choice([1, 2, 3], size=n_families, p=[0.6, 0.3, 0.1])
family_index = np.repeat(np.arange(n_families), family_size)
n_children = len(family_index)
child_id = np.array([f'child-{i:05d}' for i in range(n_children)])
family_id = np.array([f'fam-{f:05d}' for f in family_index])
sex = rng.integers(0, 2, n_children)                   # 1 = boy
# Birth years 1999-2009, as in MoBa: main cohort 2006-2009 (70% of the children here) and sensitivity cohort
# born before 2006, when KUHR did not exist yet: their first windows have no data (zeros in the MoBa file)
years = np.arange(1999, 2010)
year_weights = np.where(years >= 2006, 0.70 / 4, 0.30 / 7)
birth_year = rng.choice(years, size=n_children, p=year_weights)
daycare = rng.binomial(1, 0.7, n_children)

# True group of each child; half of the siblings have the same group as the first child of the family
group = rng.choice(list(group_probs), size=n_children, p=list(group_probs.values()))
first_child = pd.Series(np.arange(n_children)).groupby(family_index).transform('first').to_numpy()
same_as_sibling = rng.random(n_children) < 0.5
group = np.where(same_as_sibling, group[first_child], group)

# 2. Level: how many infections a child has overall. It is shared in part by siblings (family effect) and
# varies much more than the shapes, as in real data.
family_effect = rng.normal(0, 0.4, n_families)[family_index]
child_effect = rng.normal(0, 0.5, n_children)
level = np.exp(family_effect + child_effect)
# we simulate 8% of children that didn't have infections. They should not be considered in the pipeline 
# but used as a reference
never = rng.random(n_children) < 0.08
level[never] = 0.0

# 3. Emigration or death: 4% of the children leave Norway before 13 years. The registry data have no
# information on emigration: after leaving, a child simply has no contacts, so its windows look like
# windows without infections (zeros). True_leave_age is saved only to check the results.
leave_age = np.full(n_children, np.inf)
leave = rng.random(n_children) < 0.04
leave_age[leave] = rng.uniform(0, 13, leave.sum())

# End of the registry data (administrative censoring), known for every child from the date of birth:
# windows after it are missing, the window in which it falls is partially observed. Set data_end to the
# end of the KUHR extract (here mid-2021: the 2009 cohort is observed until about 12 years).
kuhr_start = 2006.0     # KUHR starts on 1 January 2006: no registry data before
data_end = 2021.5
birth_time = birth_year + rng.random(n_children)        # birth date as a decimal year
# derive birth month from birth_time and birth_year
birth_month = np.floor((birth_time - birth_year) * 12).astype(int) + 1   # 1-12, as birth_month in MoBa
follow_up_end = np.minimum(13.0, data_end - birth_time)
# Age at the start of the registry data: 0 for children born from 2006, older for children born before
follow_up_start = np.maximum(0.0, kuhr_start - birth_time)

# 4. Episodes in each observed window, as episodes per year
# For each children and window, the expected rate is  level x shape x cohort x sex x daycare
rows = []
for i in range(n_children):
    for w, (label, start, end) in enumerate(windows):
        observed = min(end, follow_up_end[i]) - max(start, follow_up_start[i])
        if observed <= 0:
            continue       # window outside the registry data (before 2006 or after the end): no row
        # Years actually spent in Norway in this window: after emigration there are no contacts,
        # but the registry does not know it and counts the whole observed time
        in_norway =max(0.0, min(end, follow_up_end[i], leave_age[i]) - max(start, follow_up_start[i]))
        row = {'Subject_ID': child_id[i], 'Window': label, 'Observed_years': round(observed, 3)}
        for infection, base in base_rates.items():
            rate = base * level[i] * shapes[group[i]][w] * cohort_effect[birth_year[i]]
            if sex[i] == 1:
                rate *= 1.1                       # boys: slightly more infections
            if daycare[i] == 1 and label in ('6-18m', '18m-3y'):
                rate *= 1.5                       # day care: more infections in the first years
            episodes = rng.poisson(rate * in_norway)     # infections only while in Norway
            row[infection] = episodes / observed         # but divided by the whole observed time
        rows.append(row)
counts = pd.DataFrame(rows)

# 5. Files
subject_data = pd.DataFrame({'Subject_ID': child_id, 'Family_ID': family_id, 'Sex': sex,
                             'Birth_year': birth_year, 'Daycare': daycare, 'True_group': group,
                             'True_leave_age': np.where(leave, leave_age, np.nan)})
os.makedirs(out_dir, exist_ok=True)
counts.to_csv(os.path.join(out_dir, 'counts.csv'), index=False)
subject_data.to_csv(os.path.join(out_dir, 'subject_data.csv'), index=False)

# Summary: what the analysis will have to deal with
windows_per_child = counts.groupby('Subject_ID').size()
all_zero = counts.groupby('Subject_ID')[list(base_rates)].sum().sum(axis=1) == 0
print(f"{n_children} children in {n_families} families; {len(counts)} rows (child x window)")
print(f"Children with no episodes in any window: {all_zero.mean():.1%}")
print(f"Children with fewer than 4 observed windows: {(windows_per_child < 4).mean():.1%}")
# True_leave_age and True_group are only used in simulated data to check if the pipeline works
# (in MoBa we don't have information about emigration)
print(f"Children who left Norway (unknown to the registry): {leave.mean():.1%}")
print(f"Children with the last window only partially observed: {(follow_up_end < 13).mean():.1%}")
print("True groups:", pd.Series(group).value_counts().to_dict())
print(f"Files written to {out_dir}")

# 6. The same data in the MoBa format, to test the preparation script: one row per child, one column per
# ICPC-2 chapter and age window with the episode COUNTS, and zero also for windows without data (after the
# end of the registry data), as in the MoBa files. The simulated types are mapped to chapters (respiratory
# = R, ear = H, gastrointestinal = D); the other chapters are all zero.

# moba_window: convert labels for time windows into MoBa format
moba_window = {'0-6m': '0_6m', '6-18m': '6_18m', '18m-3y': '18m_3y', '3-6y': '3_6yrs',
               '6-10y': '6_10yrs', '10-13y': '10_13yrs'}
# chapter_of: to which capter each infection catgery belongs to? Only infections of interest will be mapped
chapter_of = {'Respiratory': 'R', 'Ear': 'H', 'Gastro': 'D'}
all_chapters = ['A', 'B', 'D', 'F', 'H', 'K', 'L', 'N', 'R', 'S', 'T', 'U', 'X', 'Y']

# episodes_long: `counts` holds episodes per year, while the MoBa files hold the NUMBER of episodes in
# each window. We go back to the counts by multiplying the rate by the observed years (the inverse of
# the division in section 4). The table is still long (child x window); it is reshaped to wide below.
episodes_long = counts[['Subject_ID', 'Window']].copy()
for infection in base_rates:
    # back from episodes per year to the number of episodes
    episodes_long[infection] = (counts[infection] * counts['Observed_years']).round().astype(int)

# Generate MoBa dataset using the same variable names
moba = pd.DataFrame({'ID_2445': child_id, 'PREG_ID_2445': child_id, 'M_ID_2445': family_id,
                     'sex': np.where(sex == 1, 1, 2), 'birth_year': birth_year, 'birth_month': birth_month})
for window, suffix in moba_window.items():
    in_window = episodes_long[episodes_long['Window'] == window].set_index('Subject_ID')
    for chapter in all_chapters:
        column = f'{chapter}_KUHR_{suffix}'
        infection = next((inf for inf, ch in chapter_of.items() if ch == chapter), None)
        if infection is None:
            moba[column] = 0                                     # chapter not simulated
        else:
            # windows without a row (after the end of the data) get 0, as in MoBa
            moba[column] = in_window[infection].reindex(child_id).fillna(0).astype(int).to_numpy()
moba.to_csv(os.path.join(out_dir, 'moba_wide.csv'), index=False)
cohort = pd.Series(np.where(birth_year >= 2006, 'main 2006-2009', 'before 2006'), index=child_id)
print("Observed windows by birth cohort (true data, before the preparation script):")
print(pd.crosstab(cohort.reindex(windows_per_child.index), windows_per_child))
print(f"MoBa-format file: {moba.shape[0]} children, {moba.shape[1]} columns")