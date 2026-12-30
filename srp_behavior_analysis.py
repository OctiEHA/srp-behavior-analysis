# Canine Separation Anxiety: Statistical Analysis of Behavioral Data
# Complete Analysis with Normality Testing and Group Comparisons.
# Author: Octavio Hernández, 2026

"""
What do dogs with separation-related problems (SRP) do when the caregiver leaves?

Behavioral analysis of Kotianova et al. (2026), Appl. Anim. Behav. Sci. 305, 107177.
Covers the group comparison (Table 6) and the correlations (Tables 7-8, Fig. S3),
plus a time check.

The real data are not public. The script makes up 40 dogs with the same kind of data,
so do not read the numbers as results of the study.

    python srp_behavior_analysis.py

Needs numpy, pandas, scipy (>= 1.11), matplotlib and openpyxl.

Adapted from the analysis code behind the paper. See the README for authorship.
"""


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import (false_discovery_control, levene, mannwhitneyu, shapiro,
                         spearmanr, ttest_ind)

RANDOM_SEED = 2026
ALPHA = 0.05
MIN_RHO = 0.5           # reporting threshold
NOMINAL_TIME = 660      # s, if the observation time is missing
TIME_TOLERANCE = 5      # percentage points

# Okabe-Ito colorblind-friendly palette
COLORS = {
    'Control': '#0072B2',       # Blue
    'Experimental': '#D55E00'   # Vermillion
}
GROUP_LABELS = {'Control': 'Control', 'Experimental': 'SRP'}

# A dog is always in one zone and doing one of these activities
ZONES = ['Door proximity_sec', 'Free Area_sec', 'Stranger Proximity_sec', 'Bed Area_sec']
ACTIVITIES = ['Lying_sec', 'Sitting_sec', 'Standing_sec', 'Walking_sec', 'Sniffing_sec']

# _pct = % of observation time, _rate = events per minute
VAR_LABELS = {
    'Standing_pct': 'Standing',
    'Sitting_pct': 'Sitting',
    'Lying_pct': 'Lying',
    'Walking_pct': 'Locomotion',
    'Sniffing_pct': 'Exploration',
    'Panting_pct': 'Panting',
    'Lip-Lick_rate': 'Lip-licking',
    'Yawning_rate': 'Yawning',
    'Vocalization_pct': 'Vocalization',
    'Door proximity_pct': 'Door proximity',
    'Free Area_pct': 'Free area',
    'Stranger Proximity_pct': 'Unfamiliar person proximity',
}
ANALYSIS_VARS = list(VAR_LABELS)


# --- Data --------------------------------------------------------------------

def simulate_dogs(n_per_group=20):
    """One row per dog: durations in seconds, events as counts. Averages set by hand."""
    rng = np.random.default_rng(RANDOM_SEED)

    # Average share of time, in the order of ZONES and ACTIVITIES
    zone_shares = {'Control': [.10, .55, .30, .05], 'Experimental': [.30, .25, .40, .05]}
    activity_shares = {'Control': [.45, .20, .20, .10, .05],
                       'Experimental': [.30, .20, .30, .15, .05]}
    p_vocalize = {'Control': 0.3, 'Experimental': 0.6}

    dogs = []
    for group in GROUP_LABELS:
        for _ in range(n_per_group):
            time = rng.uniform(570, 710)
            arousal = rng.normal()   # drives panting and lip-licking, so they go together

            # Dirichlet: shares of time that add up to 1
            zones = time * rng.dirichlet(2.5 * np.array(zone_shares[group]))
            activities = time * rng.dirichlet(3.0 * np.array(activity_shares[group]))

            dog = {'Group': group, 'Total_time': time}
            dog.update(zip(ZONES, zones))
            dog.update(zip(ACTIVITIES, activities))
            dog['Panting_sec'] = time / (1 + np.exp(1.5 - 1.5 * arousal))
            # Many dogs stay silent
            dog['Vocalization_sec'] = time * rng.beta(0.6, 4) * (rng.random() < p_vocalize[group])
            dog['Lip-Lick_count'] = rng.poisson(0.3 * np.exp(0.8 * arousal) * time / 60)
            dog['Yawning_count'] = rng.poisson(0.12 * time / 60)
            dogs.append(dog)

    df = pd.DataFrame(dogs)
    df.insert(0, 'DogID', range(1, len(df) + 1))

    # Typical spreadsheet problems, added on purpose
    df.loc[[21, 25, 33], 'Group'] += ' '                         # extra space
    df.loc[[4, 16, 29], 'Total_time'] = np.nan                   # time not written down
    df.loc[7, 'Standing_sec'] += 250                             # time counted twice
    df.loc[df['Bed Area_sec'] < 1, 'Bed Area_sec'] = np.nan      # bed not used
    return df


def clean(df_raw):
    df = df_raw.copy()
    df['Group'] = df['Group'].str.strip()
    df['Total_time'] = df['Total_time'].fillna(NOMINAL_TIME)
    return df


def check_times(df):
    """Flag dogs whose zones or activities do not add up to 100 % of the time."""
    df = df.copy()
    df['Zones (%)'] = df[ZONES].sum(axis=1) / df['Total_time'] * 100
    df['Activities (%)'] = df[ACTIVITIES].sum(axis=1) / df['Total_time'] * 100
    error = (df[['Zones (%)', 'Activities (%)']] - 100).abs()
    df['Flagged'] = (error > TIME_TOLERANCE).any(axis=1)
    return df


def normalize(df):
    """Seconds to % of time and counts to events per minute."""
    df = df.copy()
    for var in ANALYSIS_VARS:
        if var.endswith('_pct'):
            df[var] = df[var.replace('_pct', '_sec')] / df['Total_time'] * 100
        else:
            df[var] = df[var.replace('_rate', '_count')] / (df['Total_time'] / 60)
    return df


# --- Group comparison (Table 6) ----------------------------------------------

def rank_biserial_r(U, n1, n2):
    """Effect size for Mann-Whitney U. Positive = higher in the first group."""
    return 2 * U / (n1 * n2) - 1


def cohens_d(group1, group2):
    """Effect size for the t-test. Positive = higher in the first group."""
    n1, n2 = len(group1), len(group2)
    pooled_var = ((n1 - 1) * group1.var() + (n2 - 1) * group2.var()) / (n1 + n2 - 2)
    return (group1.mean() - group2.mean()) / np.sqrt(pooled_var)


def interpret_effect(value, effect_type):
    """Cutoffs of the paper."""
    medium, large = (0.3, 0.5) if effect_type == 'r' else (0.5, 0.8)
    if abs(value) < medium:
        return 'Small'
    if abs(value) < large:
        return 'Medium'
    return 'Large'


def median_iqr(values):
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return f'{median:.2f} ({q1:.2f}-{q3:.2f})'


def run_test(exp_vals, ctrl_vals):
    """t-test or Welch if both groups look normal, Mann-Whitney U if not."""
    # Each group on its own: two normal groups that differ do not look normal together
    both_normal = shapiro(exp_vals).pvalue > ALPHA and shapiro(ctrl_vals).pvalue > ALPHA

    if both_normal:
        equal_var = levene(exp_vals, ctrl_vals).pvalue > ALPHA
        stat, p_val = ttest_ind(exp_vals, ctrl_vals, equal_var=equal_var)
        test_name = 't-test' if equal_var else 'Welch'
        effect, effect_type = cohens_d(exp_vals, ctrl_vals), 'd'
    else:
        stat, p_val = mannwhitneyu(exp_vals, ctrl_vals)
        test_name = 'M-W U'
        effect, effect_type = rank_biserial_r(stat, len(exp_vals), len(ctrl_vals)), 'r'

    return {'Test': test_name, 'Statistic': stat, 'p': p_val, 'Effect': effect,
            'Type': effect_type, 'Size': interpret_effect(effect, effect_type)}


def compare_groups(df):
    df_exp = df[df['Group'] == 'Experimental']
    df_ctrl = df[df['Group'] == 'Control']

    results = pd.DataFrame([
        {'Behavior': VAR_LABELS[var],
         'SRP Mdn (IQR)': median_iqr(df_exp[var]),
         'Control Mdn (IQR)': median_iqr(df_ctrl[var]),
         **run_test(df_exp[var], df_ctrl[var])}
        for var in ANALYSIS_VARS
    ])
    # Benjamini-Hochberg over the 12 behaviors
    p_fdr = false_discovery_control(results['p'], method='bh')
    results.insert(results.columns.get_loc('p') + 1, 'p (FDR)', p_fdr)
    return results


# --- Correlations (Tables 7-8) -----------------------------------------------

def list_correlations(rho, p):
    """One row per pair of behaviors. Exploratory, not corrected.

    Some are forced: a dog that lies more has to stand less.
    """
    labels = list(VAR_LABELS.values())
    pairs = []
    for i in range(len(labels)):
        for j in range(i):
            pairs.append([labels[j], labels[i], rho[i, j], p[i, j]])
    return pd.DataFrame(pairs, columns=['Behavior A', 'Behavior B', 'rho', 'p'])


def strong_correlations(pairs):
    """Pairs above the reporting threshold."""
    strong = pairs[(pairs['rho'].abs() >= MIN_RHO) & (pairs['p'] < ALPHA)]
    return strong.sort_values('rho', ignore_index=True)


# --- Figures -----------------------------------------------------------------

def plot_groups(df, results):
    """Box plot with every dog as a point."""
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), layout='constrained')

    for ax, var, p_fdr in zip(axes.flat, ANALYSIS_VARS, results['p (FDR)']):
        for pos, (group, color) in enumerate(COLORS.items()):
            dogs = df[df['Group'] == group]
            bp = ax.boxplot(dogs[var], positions=[pos], widths=0.55, showfliers=False,
                            patch_artist=True, medianprops={'color': 'black'})
            bp['boxes'][0].set(facecolor=color, alpha=0.3)

            # Same x position for the same dog in all panels
            x = pos + np.linspace(-0.23, 0.23, len(dogs))
            fill = np.where(dogs['Flagged'], 'white', color)
            ax.scatter(x, dogs[var], s=18, c=fill, edgecolors=color, zorder=3)

        ax.set_xticks([0, 1], [GROUP_LABELS[group] for group in COLORS])
        ax.set_ylabel('% of time' if var.endswith('_pct') else 'Events per min')
        ax.set_title(f'{VAR_LABELS[var]}\np (FDR) {format_p(p_fdr)}', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle('Synthetic data')
    fig.supxlabel('Box: median and IQR. Open points: flagged dogs.',
                  fontsize=10)
    return fig


def plot_correlations(correlations):
    """Lower half of each Spearman matrix (Fig. S3)."""
    labels = list(VAR_LABELS.values())
    n = len(labels)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), layout='constrained')

    for ax, (group, (rho, p)) in zip(axes, correlations.items()):
        upper = np.triu(np.ones((n, n), dtype=bool))
        image = ax.imshow(np.ma.masked_where(upper, rho), cmap='RdBu_r', vmin=-1, vmax=1)

        for i in range(n):
            for j in range(i):
                stars = '**' if p[i, j] < 0.01 else '*' if p[i, j] < 0.05 else ''
                strong = abs(rho[i, j]) >= MIN_RHO and p[i, j] < ALPHA
                ax.text(j, i, f'{rho[i, j]:.2f}{stars}', ha='center', va='center', fontsize=7,
                        weight='bold' if strong else 'normal',
                        color='white' if abs(rho[i, j]) >= 0.6 else 'black')

        ax.set_xticks(range(n), labels, rotation=45, ha='right')
        ax.set_yticks(range(n), labels)
        ax.set_title(GROUP_LABELS[group])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)

    fig.colorbar(image, ax=axes, shrink=0.7, label='Spearman ρ')
    fig.suptitle('Synthetic data')
    fig.supxlabel(f'* p < 0.05, ** p < 0.01, not corrected. '
                  f'Bold: |ρ| ≥ {MIN_RHO} and p < {ALPHA}.', fontsize=10)
    return fig


# --- Run ---------------------------------------------------------------------

def format_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def show(title, table):
    table = table.copy()
    for col in table.columns:
        if col.startswith('p'):
            table[col] = table[col].map(format_p)
    print(f'\n{title}')
    print(table.to_string(index=False, float_format='%.2f'))


def save_tables(path, tables):
    """One Excel sheet per table."""
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
            for column in writer.sheets[name].columns:
                is_p = column[0].value.startswith('p')
                for cell in column:
                    cell.number_format = '[<0.001]"<0.001";0.000' if is_p else '0.00'
                writer.sheets[name].column_dimensions[column[0].column_letter].width = 26


def main():
    output_dir = Path(__file__).resolve().parent / 'outputs'
    output_dir.mkdir(exist_ok=True)

    df = normalize(check_times(clean(simulate_dogs())))

    flagged = df[df['Flagged']]
    show('Flagged in the time check',
         flagged[['DogID', 'Group', 'Total_time', 'Zones (%)', 'Activities (%)']])

    # Flagged dogs stay in. Deleting them after seeing the data would be choosing the result,
    # so the comparison is repeated without them to see what depends on them.
    results = compare_groups(df)
    without_flagged = compare_groups(df[~df['Flagged']])
    show('Group comparison (positive effect = higher in SRP)', results)
    show('Without flagged dogs', without_flagged)
    tables = {'Group comparison': results, 'Without flagged dogs': without_flagged}

    correlations = {}
    for group, label in GROUP_LABELS.items():
        rho, p = spearmanr(df.loc[df['Group'] == group, ANALYSIS_VARS])
        correlations[group] = (rho, p)
        pairs = list_correlations(rho, p)
        show(f'Correlations, {label}', strong_correlations(pairs))
        tables[f'Spearman {label}'] = pairs

    save_tables(output_dir / 'results.xlsx', tables)
    plot_groups(df, results).savefig(output_dir / 'group_comparison.png', dpi=200)
    plot_correlations(correlations).savefig(output_dir / 'correlations.png', dpi=200)


if __name__ == '__main__':
    main()
