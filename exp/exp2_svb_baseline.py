"""Experiment 2: SVB baseline – quarterly clearing outcomes across b values."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.svb_quarterly import load_svb_quarterly, build_balance_sheet
from src.balance_sheet import ModelParams
from src.clearing_engine import algorithm1_minimal, classify_outcome
from src.pricing import f_demand

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

LAMBDA_MAX = 7.5
ALPHA = 1.0
P = 1.0
B_VALUES = [0.0001, 0.0002, 0.0005, 0.001, 0.002]

REGIME_COLORS = {
    'no_sales':    'green',
    'run_no_htm':  'yellow',
    'run_htm':     'orange',
    'illiquidity': 'red',
    'insolvency':  'darkred',
}

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


def run_quarter(row, b):
    """Run algorithm1_minimal for a single quarter and b value."""
    bs = build_balance_sheet(row, p=P)
    params = ModelParams(lambda_max=LAMBDA_MAX, alpha=ALPHA, b=b)

    gamma_max = bs.s + ALPHA * bs.h
    if gamma_max > 0:
        f_end = f_demand(gamma_max, P, b)
        admissible = f_end > 0
    else:
        admissible = True

    result = algorithm1_minimal(bs, params)
    clf = classify_outcome(result['w'], result['gamma'], bs, params)

    return {
        'quarter':    row['quarter'],
        'b':          b,
        'w':          result['w'],
        'gamma':      result['gamma'],
        'step':       result['step'],
        'subcase':    result['subcase'],
        'regime':     clf['regime'],
        'solvent':    clf['solvent'],
        'illiquid':   clf['illiquid'],
        'htm_remark': clf['htm_remark'],
        'admissible': admissible,
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_svb_quarterly()
    records = []

    for _, row in df.iterrows():
        for b in B_VALUES:
            records.append(run_quarter(row, b))

    results = pd.DataFrame(records)
    results.to_csv(os.path.join(RESULTS_DIR, 'exp2_svb_baseline.csv'), index=False)

    # ------------------------------------------------------------------ Figure
    quarters = df['quarter'].tolist()
    n_b = len(B_VALUES)
    n_cols = 3
    n_rows = int(np.ceil(n_b / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows), sharey=False)
    axes = np.array(axes).flatten()

    for idx, b in enumerate(B_VALUES):
        ax = axes[idx]
        sub = results[results['b'] == b].copy()
        sub = sub.set_index('quarter').reindex(quarters)

        bar_colors = [REGIME_COLORS.get(r, 'gray') for r in sub['regime']]
        x_pos = np.arange(len(quarters))
        ax.bar(x_pos, sub['w'].values, color=bar_colors, edgecolor='black', linewidth=0.4)

        ax.set_title(f'b = {b}', fontsize=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(quarters, rotation=45, ha='right', fontsize=7)
        ax.set_ylabel('w (withdrawals, $bn)')
        ax.set_xlabel('Quarter')

    # Turn off unused axes
    for j in range(n_b, len(axes)):
        axes[j].set_visible(False)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, edgecolor='black', label=r)
                       for r, c in REGIME_COLORS.items()]
    fig.legend(handles=legend_elements, loc='lower right', fontsize=8,
               title='Regime', framealpha=0.9)

    fig.suptitle('Experiment 2: SVB Baseline – Quarterly Clearing Outcomes', fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(RESULTS_DIR, 'fig_exp2_svb_baseline.png'), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ Verify
    sub_check = results[(results['quarter'] == '2022Q1') & (np.isclose(results['b'], 0.0005))]
    if not sub_check.empty:
        print('2022Q1 regime for b=0.0005:', sub_check.iloc[0]['regime'])
    else:
        print('2022Q1 / b=0.0005 not found in results')

    print(f'Results saved to {RESULTS_DIR}')


if __name__ == '__main__':
    main()
