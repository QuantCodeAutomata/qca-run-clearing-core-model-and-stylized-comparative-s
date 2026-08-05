"""Experiment 3: SVB sensitivity – heatmaps over alpha (Panel A) and lambda_max (Panel B)."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from data.svb_quarterly import load_svb_quarterly, build_balance_sheet
from src.balance_sheet import ModelParams
from src.clearing_engine import algorithm1_minimal, classify_outcome

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

B_BASELINE = 0.0002
LAMBDA_BASELINE = 7.5
ALPHA_BASELINE = 1.0
P = 1.0

ALPHA_VALUES = [1.00, 0.98, 0.96, 0.94]
LAMBDA_VALUES = [7.1, 7.3, 7.5, 7.7, 7.9]

SEVERITY = {
    'no_sales':    0,
    'run_no_htm':  1,
    'run_htm':     2,
    'illiquidity': 3,
    'insolvency':  4,
}

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

CMAP = mcolors.LinearSegmentedColormap.from_list(
    'regime',
    ['green', 'yellow', 'orange', 'red', 'darkred'],
    N=5,
)


def run_params(df, params_list, param_label):
    """Run algorithm1_minimal for all quarters × parameter values.

    params_list: list of ModelParams
    param_label: name of the varying parameter (for column label).
    """
    records = []
    for params in params_list:
        param_val = getattr(params, param_label)
        for _, row in df.iterrows():
            bs = build_balance_sheet(row, p=P)
            result = algorithm1_minimal(bs, params)
            clf = classify_outcome(result['w'], result['gamma'], bs, params)
            records.append({
                'quarter':   row['quarter'],
                param_label: param_val,
                'w':         result['w'],
                'gamma':     result['gamma'],
                'step':      result['step'],
                'regime':    clf['regime'],
                'severity':  SEVERITY.get(clf['regime'], -1),
                'solvent':   clf['solvent'],
                'illiquid':  clf['illiquid'],
            })
    return pd.DataFrame(records)


def plot_heatmap(pivot, title, xlabel, save_path):
    """Plot a severity heatmap from a pivot DataFrame."""
    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.2), 5))
    im = ax.imshow(pivot.values, aspect='auto', cmap=CMAP, vmin=0, vmax=4,
                   interpolation='nearest')

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(c) for c in pivot.columns], rotation=30, ha='right', fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist(), fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Quarter')
    ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3, 4])
    cbar.ax.set_yticklabels(['no_sales', 'run_no_htm', 'run_htm', 'illiquidity', 'insolvency'],
                             fontsize=7)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_svb_quarterly()
    quarters = df['quarter'].tolist()

    # ----------------------------------------------------------------- Panel A
    params_a = [ModelParams(lambda_max=LAMBDA_BASELINE, alpha=a, b=B_BASELINE)
                for a in ALPHA_VALUES]
    df_a = run_params(df, params_a, 'alpha')
    df_a.to_csv(os.path.join(RESULTS_DIR, 'exp3_panel_a_alpha.csv'), index=False)

    pivot_a = df_a.pivot(index='quarter', columns='alpha', values='severity')
    pivot_a = pivot_a.reindex(quarters)
    plot_heatmap(pivot_a,
                 f'Panel A: Severity by alpha (lambda_max={LAMBDA_BASELINE}, b={B_BASELINE})',
                 'alpha',
                 os.path.join(RESULTS_DIR, 'fig_exp3_panel_a.png'))

    # ----------------------------------------------------------------- Panel B
    params_b = [ModelParams(lambda_max=lam, alpha=ALPHA_BASELINE, b=B_BASELINE)
                for lam in LAMBDA_VALUES]
    df_b = run_params(df, params_b, 'lambda_max')
    df_b.to_csv(os.path.join(RESULTS_DIR, 'exp3_panel_b_lambda.csv'), index=False)

    pivot_b = df_b.pivot(index='quarter', columns='lambda_max', values='severity')
    pivot_b = pivot_b.reindex(quarters)
    plot_heatmap(pivot_b,
                 f'Panel B: Severity by lambda_max (alpha={ALPHA_BASELINE}, b={B_BASELINE})',
                 'lambda_max',
                 os.path.join(RESULTS_DIR, 'fig_exp3_panel_b.png'))

    # ------------------------------------------------------- Turning-point check
    turning = '2022Q1'
    for label, df_panel, param_col in [('Panel A', df_a, 'alpha'), ('Panel B', df_b, 'lambda_max')]:
        pre  = df_panel[df_panel['quarter'] == '2021Q4']
        post = df_panel[df_panel['quarter'] == turning]
        print(f'\n{label} – regimes at 2021Q4 vs {turning}:')
        for param_val in df_panel[param_col].unique():
            r_pre  = pre[np.isclose(pre[param_col], param_val)]['regime'].values
            r_post = post[np.isclose(post[param_col], param_val)]['regime'].values
            r_pre  = r_pre[0]  if len(r_pre)  else 'N/A'
            r_post = r_post[0] if len(r_post) else 'N/A'
            print(f'  {param_col}={param_val:.2f}: 2021Q4={r_pre}, {turning}={r_post}')

    print(f'\nResults saved to {RESULTS_DIR}')


if __name__ == '__main__':
    main()
