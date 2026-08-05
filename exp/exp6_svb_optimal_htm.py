"""Experiment 6: SVB optimal HtM allocation (Proposition 5.2)."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.svb_quarterly import load_svb_quarterly
from src.htm_optimizer import optimal_htm, check_admissibility

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

SNAPSHOTS = ['2021Q4', '2022Q4']
LAMBDA_GRID = np.arange(6.5, 9.61, 0.1)
P1_VALUES = [0.7, 0.8, 0.9, 1.0]
B = 0.0002

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

P1_COLORS = {0.7: 'red', 0.8: 'orange', 0.9: 'steelblue', 1.0: 'darkgreen'}


def process_snapshot(row):
    """Run optimal_htm across all lambda_max and p1 values for one quarter."""
    quarter = row['quarter']
    bar_A = float(row['s']) + float(row['h'])
    x    = float(row['x'])
    ell  = float(row['ell'])
    L_I  = float(row['L_I'])
    L_U  = float(row['L_U'])
    L    = float(row['L'])
    h_rep = float(row['h'])

    records = []
    for lam in LAMBDA_GRID:
        for p1 in P1_VALUES:
            admissible = check_admissibility(lam, B, bar_A) if bar_A > 0 else True
            result = optimal_htm(bar_A, x, ell, L_I, L_U, L, lam, B, p1)
            h_star = result['h_star']
            records.append({
                'quarter':        quarter,
                'lambda_max':     lam,
                'p1':             p1,
                'admissible':     admissible,
                'h_star':         h_star,
                's_star':         result['s_star'],
                'case':           result['case'],
                'h_reported':     h_rep,
                'bar_A':          bar_A,
                'excessive_htm':  h_rep > h_star + 1e-6,
            })
    return pd.DataFrame(records)


def plot_snapshot(df_snap, quarter, save_path):
    """Plot h* vs lambda_max for each p1, with horizontal reported HtM line."""
    h_rep = df_snap['h_reported'].iloc[0]
    bar_A = df_snap['bar_A'].iloc[0]

    fig, ax = plt.subplots(figsize=(9, 5))

    for p1 in P1_VALUES:
        sub = df_snap[np.isclose(df_snap['p1'], p1)].sort_values('lambda_max')
        color = P1_COLORS.get(p1, 'gray')
        ax.plot(sub['lambda_max'], sub['h_star'], label=f'p1={p1}', color=color, lw=1.8)

    ax.axhline(h_rep, color='black', linestyle='--', lw=1.4, label=f'Reported HtM = {h_rep:.1f}bn')
    ax.axhline(bar_A, color='gray',  linestyle=':',  lw=1.0, label=f'bar_A = {bar_A:.1f}bn')

    ax.set_xlabel('lambda_max')
    ax.set_ylabel('Optimal h* ($bn)')
    ax.set_title(f'Experiment 6: Optimal HtM – {quarter} (b={B})')
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_svb_quarterly()

    all_records = []
    for quarter in SNAPSHOTS:
        row = df[df['quarter'] == quarter].iloc[0]
        df_snap = process_snapshot(row)
        all_records.append(df_snap)

        q_slug = quarter.lower().replace('q', 'q')
        plot_snapshot(df_snap, quarter,
                      os.path.join(RESULTS_DIR, f'fig_exp6_{q_slug}.png'))

        # Summary
        exc = df_snap['excessive_htm'].mean() * 100
        print(f'{quarter}: {exc:.1f}% of (lambda, p1) pairs show excessive HtM')

    df_all = pd.concat(all_records, ignore_index=True)
    df_all.to_csv(os.path.join(RESULTS_DIR, 'exp6_svb_optimal_htm.csv'), index=False)
    print(f'Results saved to {RESULTS_DIR}')


if __name__ == '__main__':
    main()
