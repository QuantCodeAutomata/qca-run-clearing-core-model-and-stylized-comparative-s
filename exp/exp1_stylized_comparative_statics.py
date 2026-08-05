"""Experiment 1: Run-clearing core model – stylized comparative statics (Figure 2).

Reproduces the paper's four parameter scenarios on the synthetic balance sheet
x=5, s=10, h=10, ell=10, L_U=22, L_I=5, p=1, alpha=1, verifying regime
distinctions (no sales / run without HtM / run with HtM / illiquidity /
insolvency) and the qualitative severity ordering.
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
from src.clearing_engine import (
    algorithm1_minimal,
    classify_outcome,
    realized_assets_liquid,
    verify_fixed_point,
    Phi_w,
    Phi_gamma,
)
from src.pricing import f_demand, bar_f, validate_demand

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Stylized balance sheet (model units, paper notation)
# ---------------------------------------------------------------------------
BS_STYLIZED = BalanceSheet(x=5.0, s=10.0, h=10.0, ell=10.0, L_I=5.0, L_U=22.0, p=1.0)

SCENARIOS = [
    {'label': 'S1: λ=4.5, b=0.01', 'lambda_max': 4.5, 'b': 0.01, 'alpha': 1.0},
    {'label': 'S2: λ=3.5, b=0.01', 'lambda_max': 3.5, 'b': 0.01, 'alpha': 1.0},
    {'label': 'S3: λ=2.5, b=0.01', 'lambda_max': 2.5, 'b': 0.01, 'alpha': 1.0},
    {'label': 'S4: λ=2.5, b=0.015', 'lambda_max': 2.5, 'b': 0.015, 'alpha': 1.0},
]

REGIME_COLORS = {
    'no_sales':    '#2ca02c',
    'run_no_htm':  '#ff7f0e',
    'run_htm':     '#d62728',
    'illiquidity': '#9467bd',
    'insolvency':  '#1f1f1f',
}


def run_scenario(bs: BalanceSheet, sc: dict) -> dict:
    """Run one scenario and return full diagnostics.

    Parameters
    ----------
    bs : stylized balance sheet.
    sc : scenario dict with lambda_max, b, alpha, label.

    Returns
    -------
    dict of computed metrics and classifications.
    """
    params = ModelParams(lambda_max=sc['lambda_max'], alpha=sc['alpha'], b=sc['b'])
    gamma_max = bs.s + sc['alpha'] * bs.h

    # Validate demand positivity
    try:
        validate_demand(gamma_max, bs.p, sc['b'])
        admissible = True
    except ValueError as exc:
        admissible = False
        print(f"[WARN] {sc['label']}: {exc}")

    # Minimal clearing solution
    result = algorithm1_minimal(bs, params)
    w, gamma = result['w'], result['gamma']

    # Classification
    clf = classify_outcome(w, gamma, bs, params)

    # Fixed-point verification
    fp = verify_fixed_point(w, gamma, bs, params)

    # Asset decomposition
    A_liq = realized_assets_liquid(gamma, bs, params)
    bf_val = bar_f(gamma, bs.p, sc['b'])
    proceeds = gamma * bf_val
    cash_financed = min(bs.x, w)
    afs_in_run = min(gamma, bs.s) if gamma > 0 else 0.0
    htm_in_run = max(gamma - bs.s, 0.0) if gamma > 0 else 0.0
    fire_sale_loss = gamma * (bs.p - bf_val) if gamma > 0 else 0.0  # vs fair price
    dead_weight = 0.0  # alpha=1 in all stylized scenarios

    return {
        'label': sc['label'],
        'lambda_max': sc['lambda_max'],
        'b': sc['b'],
        'w': w,
        'gamma': gamma,
        'regime': clf['regime'],
        'solvent': clf['solvent'],
        'illiquid': clf['illiquid'],
        'htm_remark': clf['htm_remark'],
        'realized_assets': A_liq,
        'realized_leverage': A_liq / (A_liq - (bs.L - w)) if (A_liq - (bs.L - w)) > 0 else np.inf,
        'fp_residual': fp['residual'],
        'fp_ok': fp['feasible'],
        'cash_financed': cash_financed,
        'afs_sold': afs_in_run,
        'htm_sold': htm_in_run,
        'liquidation_proceeds': proceeds,
        'fire_sale_loss': fire_sale_loss,
        'dead_weight_loss': dead_weight,
        'admissible': admissible,
        'step': result['step'],
        'subcase': result['subcase'],
    }


def print_scenario_log(row: dict) -> None:
    """Pretty-print one scenario's results."""
    print(f"\n{'='*60}")
    print(f"  {row['label']}")
    print(f"{'='*60}")
    print(f"  Regime          : {row['regime']}")
    print(f"  Withdrawals w*  : {row['w']:.4f}")
    print(f"  Liquidation γ*  : {row['gamma']:.4f}")
    print(f"  Algorithm step  : {row['step']} ({row['subcase']})")
    print(f"  Realized assets : {row['realized_assets']:.4f}")
    print(f"  Realized leverage: {row['realized_leverage']:.4f}")
    print(f"  Solvent         : {row['solvent']}")
    print(f"  Illiquid        : {row['illiquid']}")
    print(f"  HtM re-marking  : {row['htm_remark']}")
    print(f"  Fixed-point res : {row['fp_residual']:.2e}  OK={row['fp_ok']}")
    print(f"  Cash financed   : {row['cash_financed']:.4f}")
    print(f"  AfS sold        : {row['afs_sold']:.4f}")
    print(f"  HtM sold        : {row['htm_sold']:.4f}")
    print(f"  Fire-sale loss  : {row['fire_sale_loss']:.4f}")


def plot_results(df: pd.DataFrame) -> None:
    """Create Figure 2-style comparative statics bar charts."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Stylized Comparative Statics – Run-Clearing Model\n(Figure 2 replication)',
                 fontsize=13, fontweight='bold')

    labels = df['label'].tolist()
    x = np.arange(len(labels))
    colors = [REGIME_COLORS.get(r, 'grey') for r in df['regime']]

    # Withdrawals
    ax = axes[0]
    bars = ax.bar(x, df['w'], color=colors, edgecolor='black', linewidth=0.8)
    ax.axhline(BS_STYLIZED.L_U, color='navy', linestyle='--', linewidth=1.5,
               label=f'L_U = {BS_STYLIZED.L_U}')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('Withdrawals w* (model units)', fontsize=10)
    ax.set_title('Panel A: Equilibrium Withdrawals')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    for bar, row in zip(bars, df.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                row.regime.replace('_', '\n'), ha='center', va='bottom', fontsize=7.5)

    # Liquidation
    ax = axes[1]
    s_bar = ax.bar(x, df['afs_sold'], color='steelblue', edgecolor='black',
                   linewidth=0.8, label='AfS sold')
    h_bar = ax.bar(x, df['htm_sold'], bottom=df['afs_sold'], color='tomato',
                   edgecolor='black', linewidth=0.8, label='HtM sold')
    ax.axhline(BS_STYLIZED.s, color='steelblue', linestyle='--', linewidth=1.5,
               label=f's = {BS_STYLIZED.s}')
    ax.axhline(BS_STYLIZED.s + BS_STYLIZED.h, color='tomato', linestyle='--',
               linewidth=1.5, label=f's+h = {BS_STYLIZED.s + BS_STYLIZED.h}')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('Liquidation γ* (model units)', fontsize=10)
    ax.set_title('Panel B: Equilibrium Liquidation')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    # Regime legend patch
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=c, label=r) for r, c in REGIME_COLORS.items()
                      if r in df['regime'].values]
    fig.legend(handles=legend_patches, title='Regime', loc='lower center',
               ncol=len(legend_patches), fontsize=8, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    out = os.path.join(RESULTS_DIR, 'fig_exp1_comparative_statics.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved: {out}")


def main() -> None:
    """Run all four stylized scenarios and save results."""
    print("\n" + "="*70)
    print(" EXP 1 – Run-Clearing Core Model: Stylized Comparative Statics")
    print("="*70)
    print(f"\nBalance sheet: x={BS_STYLIZED.x}, s={BS_STYLIZED.s}, h={BS_STYLIZED.h}, "
          f"ell={BS_STYLIZED.ell}, L_U={BS_STYLIZED.L_U}, L_I={BS_STYLIZED.L_I}, p={BS_STYLIZED.p}")
    print(f"A_book={BS_STYLIZED.A_book}, L={BS_STYLIZED.L}, E_book={BS_STYLIZED.E_book}, "
          f"leverage={BS_STYLIZED.A_book/BS_STYLIZED.E_book:.4f}")

    rows = [run_scenario(BS_STYLIZED, sc) for sc in SCENARIOS]

    for row in rows:
        print_scenario_log(row)

    df = pd.DataFrame(rows)

    # Severity ordering check
    print("\n--- Severity ordering check ---")
    print(f"S1 regime: {rows[0]['regime']} (expected: no_sales)")
    print(f"S2 regime: {rows[1]['regime']} (expected: run_no_htm)")
    print(f"S3 regime: {rows[2]['regime']} (expected: run_htm or illiquidity)")
    print(f"S4 regime: {rows[3]['regime']} (expected: worse than S3)")

    steps = [r['step'] for r in rows]
    print(f"\nAlgorithm steps: {steps}")
    severity_ok = all(steps[i] <= steps[i+1] for i in range(len(steps)-1))
    print(f"Monotone severity ordering: {'OK' if severity_ok else 'NOT satisfied'}")

    # Save CSV
    csv_path = os.path.join(RESULTS_DIR, 'exp1_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved: {csv_path}")

    # Plot
    plot_results(df)


if __name__ == '__main__':
    main()
