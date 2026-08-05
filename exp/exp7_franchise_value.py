"""Experiment 7: Franchise-value extension of the run-clearing model (Section 3.1).

Tests how positive franchise value (delta > 0) alters the effective depositor
leverage threshold, changing withdrawal pressures, liquidation, and solvency
outcomes relative to the baseline (delta=0) model on the stylized balance sheet.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.balance_sheet import BalanceSheet, ModelParams
from src.clearing_engine import algorithm1_minimal, classify_outcome
from src.franchise_engine import (
    compute_kappa,
    compute_hat_lambda,
    solve_franchise,
    franchise_sensitivity,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Stylized balance sheet
# ---------------------------------------------------------------------------
BS_STYLIZED = BalanceSheet(x=5.0, s=10.0, h=10.0, ell=10.0, L_I=5.0, L_U=22.0, p=1.0)

SCENARIOS = [
    {'lambda_max': 4.5, 'b': 0.01, 'alpha': 1.0, 'label': 'λ=4.5, b=0.01'},
    {'lambda_max': 3.5, 'b': 0.01, 'alpha': 1.0, 'label': 'λ=3.5, b=0.01'},
    {'lambda_max': 2.5, 'b': 0.01, 'alpha': 1.0, 'label': 'λ=2.5, b=0.01'},
]

DELTA_VALUES = [0.0, 0.01, 0.02, 0.05, 0.10]

REGIME_ORDER = {
    'no_sales': 0,
    'run_no_htm': 1,
    'run_htm': 2,
    'illiquidity': 3,
    'insolvency': 4,
    'kappa_gte_1': -1,
}

REGIME_COLORS = {
    'no_sales':    '#2ca02c',
    'run_no_htm':  '#ff7f0e',
    'run_htm':     '#d62728',
    'illiquidity': '#9467bd',
    'insolvency':  '#1f1f1f',
    'kappa_gte_1': '#aaaaaa',
}


def run_all_scenarios() -> pd.DataFrame:
    """Run franchise-value experiments for all scenarios and delta values.

    Returns
    -------
    DataFrame with one row per (scenario, delta) combination.
    """
    rows = []
    for sc in SCENARIOS:
        lam = sc['lambda_max']
        b = sc['b']
        alpha = sc['alpha']
        label = sc['label']

        for delta in DELTA_VALUES:
            params = ModelParams(lambda_max=lam, alpha=alpha, b=b, delta=delta)
            sol = solve_franchise(BS_STYLIZED, params)

            kappa = compute_kappa(lam, delta)
            hat_lam = compute_hat_lambda(lam, delta) if kappa < 1.0 else np.nan

            if sol['step'] >= 0 and not np.isnan(sol.get('w', np.nan)):
                regime = sol.get('regime', 'no_sales')
                w = sol['w']
                gamma = sol['gamma']
                franchise_solvent = sol.get('franchise_solvent', None)
            else:
                regime = 'kappa_gte_1'
                w = np.nan
                gamma = np.nan
                franchise_solvent = None

            rows.append({
                'scenario': label,
                'lambda_max': lam,
                'b': b,
                'delta': delta,
                'kappa': kappa,
                'hat_lambda_max': hat_lam,
                'w': w,
                'gamma': gamma,
                'regime': regime,
                'franchise_solvent': franchise_solvent,
                'step': sol.get('step', -1),
            })

    return pd.DataFrame(rows)


def plot_results(df: pd.DataFrame) -> None:
    """Create franchise-value sensitivity plots.

    Parameters
    ----------
    df : combined results DataFrame.
    """
    scenarios = df['scenario'].unique()
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(13, 4 * len(scenarios)))
    if len(scenarios) == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle('Franchise-Value Extension – Sensitivity to δ\n'
                 '(Section 3.1 replication)', fontsize=13, fontweight='bold')

    for i, sc_label in enumerate(scenarios):
        sub = df[df['scenario'] == sc_label].copy()
        deltas = sub['delta'].values

        ax_w = axes[i, 0]
        ax_g = axes[i, 1]

        colors = [REGIME_COLORS.get(r, 'grey') for r in sub['regime'].values]
        ax_w.bar(deltas, sub['w'].fillna(0), color=colors, edgecolor='black',
                 linewidth=0.7, width=0.008)
        ax_w.axhline(BS_STYLIZED.L_U, color='navy', linestyle='--', linewidth=1.5,
                     label=f'L_U={BS_STYLIZED.L_U}')
        ax_w.set_title(f'{sc_label} – Withdrawals w*', fontsize=10)
        ax_w.set_xlabel('Franchise value δ')
        ax_w.set_ylabel('w* (model units)')
        ax_w.legend(fontsize=8)
        ax_w.grid(axis='y', alpha=0.3)

        # Annotate regime
        for _, row in sub.iterrows():
            if not np.isnan(row['w']):
                ax_w.text(row['delta'], row['w'] + 0.2, row['regime'].replace('_', '\n'),
                          ha='center', va='bottom', fontsize=7)

        ax_g.bar(deltas, sub['gamma'].fillna(0), color=colors, edgecolor='black',
                 linewidth=0.7, width=0.008)
        ax_g.axhline(BS_STYLIZED.s, color='steelblue', linestyle='--', linewidth=1.5,
                     label=f's={BS_STYLIZED.s}')
        ax_g.axhline(BS_STYLIZED.s + BS_STYLIZED.h, color='tomato', linestyle='--',
                     linewidth=1.5, label=f's+h={BS_STYLIZED.s + BS_STYLIZED.h}')
        ax_g.set_title(f'{sc_label} – Liquidation γ*', fontsize=10)
        ax_g.set_xlabel('Franchise value δ')
        ax_g.set_ylabel('γ* (model units)')
        ax_g.legend(fontsize=8)
        ax_g.grid(axis='y', alpha=0.3)

    # Regime color legend
    from matplotlib.patches import Patch
    present_regimes = set(df['regime'].dropna().unique())
    legend_patches = [Patch(facecolor=REGIME_COLORS.get(r, 'grey'), label=r)
                      for r in REGIME_COLORS if r in present_regimes]
    if legend_patches:
        fig.legend(handles=legend_patches, title='Regime', loc='lower center',
                   ncol=len(legend_patches), fontsize=8, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    out = os.path.join(RESULTS_DIR, 'fig_exp7_franchise.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved: {out}")


def print_hat_lambda_table() -> None:
    """Print hat_lambda_max values for the kappa < 1 region."""
    print("\n--- Transformed threshold hat_λ_max = (λ-κ)/(1-κ) ---")
    print(f"{'lambda_max':>10} {'delta':>8} {'kappa':>8} {'hat_lam':>10}")
    for sc in SCENARIOS:
        lam = sc['lambda_max']
        for delta in DELTA_VALUES:
            kappa = compute_kappa(lam, delta)
            if kappa < 1.0:
                hat_lam = compute_hat_lambda(lam, delta)
                print(f"{lam:10.1f} {delta:8.3f} {kappa:8.4f} {hat_lam:10.4f}")
            else:
                print(f"{lam:10.1f} {delta:8.3f} {kappa:8.4f}  {'kappa>=1':>10}")


def main() -> None:
    """Run franchise-value sensitivity analysis and save results."""
    print("\n" + "="*70)
    print(" EXP 7 – Franchise-Value Extension (Section 3.1)")
    print("="*70)
    print(f"\nBalance sheet: x={BS_STYLIZED.x}, s={BS_STYLIZED.s}, h={BS_STYLIZED.h}, "
          f"ell={BS_STYLIZED.ell}, L_U={BS_STYLIZED.L_U}, L_I={BS_STYLIZED.L_I}")

    print_hat_lambda_table()

    df = run_all_scenarios()

    print("\n--- Results by scenario and delta ---")
    print(df[['scenario', 'delta', 'kappa', 'hat_lambda_max', 'w', 'gamma', 'regime',
               'franchise_solvent']].to_string(index=False))

    # Save CSV
    csv_path = os.path.join(RESULTS_DIR, 'exp7_franchise.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved: {csv_path}")

    # Plot
    plot_results(df)

    # Qualitative check: franchise value should generally reduce withdrawal pressure
    print("\n--- Qualitative checks ---")
    for sc in SCENARIOS:
        lam = sc['lambda_max']
        sub = df[df['lambda_max'] == lam].copy()
        deltas = sub['delta'].values
        ws = sub['w'].values

        non_nan = ~np.isnan(ws)
        if non_nan.sum() > 1:
            w_at_0 = sub[sub['delta'] == 0.0]['w'].values
            w_at_max = sub[sub['delta'] == DELTA_VALUES[-1]]['w'].values
            if len(w_at_0) and len(w_at_max) and not np.isnan(w_at_0[0]) and not np.isnan(w_at_max[0]):
                improved = w_at_max[0] <= w_at_0[0]
                print(f"  {sc['label']}: w*(δ=0)={w_at_0[0]:.3f}, "
                      f"w*(δ={DELTA_VALUES[-1]})={w_at_max[0]:.3f}  "
                      f"{'franchise helps' if improved else 'franchise does not help'}")


if __name__ == '__main__':
    main()
