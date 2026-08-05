"""Experiment 5: Closed-form optimal HtM designation (Figure 8 replication).

Implements Proposition 5.2 to find the maximum prudent HtM share h* for the
stylized balance sheet under each of the four parameter scenarios, sweeping
the post-shock price p1 from 0.60 to 1.00.  Includes a numerical brute-force
validator for cross-checking the closed-form result.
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
from src.clearing_engine import algorithm1_minimal
from src.htm_optimizer import (
    optimal_htm,
    check_admissibility,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Stylized optimization inputs (model units)
# ---------------------------------------------------------------------------
BAR_A = 20.0   # total marketable securities s + h
X = 5.0
ELL = 10.0
L_U = 22.0
L_I = 5.0
L = L_U + L_I  # 27

SCENARIOS = [
    {'label': 'S1: λ=4.5, b=0.01', 'lambda_max': 4.5, 'b': 0.01},
    {'label': 'S2: λ=3.5, b=0.01', 'lambda_max': 3.5, 'b': 0.01},
    {'label': 'S3: λ=2.5, b=0.01', 'lambda_max': 2.5, 'b': 0.01},
    {'label': 'S4: λ=2.5, b=0.015', 'lambda_max': 2.5, 'b': 0.015},
]

P1_GRID = np.linspace(0.60, 1.00, 41)  # 41 points, step 0.01


def numerical_validate_htm(
    bar_A: float, x: float, ell: float, L_I: float, L_U: float,
    lambda_max: float, alpha: float, b: float, p1: float, n_grid: int = 200,
) -> dict:
    """Brute-force validator for Proposition 5.2.

    For each candidate s in [0, bar_A], build the balance sheet with
    (s AfS, bar_A-s HtM) at shocked price p1, run the minimal clearing
    solver, and check whether the liquidation satisfies gamma_down <= s
    (no HtM reclassification).

    Parameters
    ----------
    bar_A     : total marketable securities.
    x, ell    : cash and illiquid assets.
    L_I, L_U  : stable and runnable liabilities.
    lambda_max: leverage tolerance.
    alpha     : HtM retained-value factor.
    b         : price-impact coefficient.
    p1        : shocked market price.
    n_grid    : number of s candidates.

    Returns
    -------
    dict with s_max_feasible (maximum s that is not needed; equivalently
    maximum s such that gamma_down <= s), h_max_feasible = bar_A - s_min,
    and the feasibility array.
    """
    s_grid = np.linspace(0.0, bar_A, n_grid + 1)
    feasible = []
    for s_cand in s_grid:
        h_cand = bar_A - s_cand
        bs = BalanceSheet(x=x, s=s_cand, h=h_cand, ell=ell,
                          L_I=L_I, L_U=L_U, p=p1)
        params = ModelParams(lambda_max=lambda_max, alpha=alpha, b=b)
        sol = algorithm1_minimal(bs, params)
        # Feasible if liquidation does not enter HtM region
        gamma_down = sol['gamma']
        is_feasible = (gamma_down <= s_cand + 1e-8)
        feasible.append(is_feasible)

    feasible_arr = np.array(feasible)
    # Minimum s that makes the solution feasible (no HtM reclassification)
    if feasible_arr.any():
        first_feasible_idx = np.where(feasible_arr)[0][0]
        s_min_feasible = s_grid[first_feasible_idx]
        h_max_feasible = bar_A - s_min_feasible
    else:
        s_min_feasible = bar_A
        h_max_feasible = 0.0

    return {
        's_min_feasible': s_min_feasible,
        'h_max_feasible': h_max_feasible,
        'feasible_array': feasible_arr,
        's_grid': s_grid,
    }


def run_scenario_p1(sc: dict, p1_grid: np.ndarray) -> pd.DataFrame:
    """Compute optimal HtM across a p1 grid for one scenario.

    Parameters
    ----------
    sc      : scenario dict with lambda_max, b, label.
    p1_grid : array of post-shock prices to evaluate.

    Returns
    -------
    DataFrame with p1, s_star, h_star, s_PW, s_FW, case, admissible,
    h_numerical.
    """
    lambda_max = sc['lambda_max']
    b = sc['b']
    alpha = 1.0  # stylized scenarios all use alpha=1

    rows = []
    for p1 in p1_grid:
        admissible = check_admissibility(lambda_max, b, BAR_A)
        res = optimal_htm(BAR_A, X, ELL, L_I, L_U, L, lambda_max, b, p1)
        num_val = numerical_validate_htm(
            BAR_A, X, ELL, L_I, L_U, lambda_max, alpha, b, p1, n_grid=200
        )
        rows.append({
            'scenario': sc['label'],
            'lambda_max': lambda_max,
            'b': b,
            'p1': round(p1, 4),
            'admissible': admissible,
            's_star': res['s_star'],
            'h_star': res['h_star'],
            's_PW': res.get('s_PW', np.nan),
            's_FW': res.get('s_FW', np.nan),
            'case': res['case'],
            'h_numerical': num_val['h_max_feasible'],
        })
    return pd.DataFrame(rows)


def plot_results(all_dfs: list[pd.DataFrame]) -> None:
    """Create Figure 8-style optimal HtM curves by scenario.

    Parameters
    ----------
    all_dfs : list of DataFrames, one per scenario.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()
    fig.suptitle('Optimal HtM Designation – Proposition 5.2 (Figure 8 replication)',
                 fontsize=13, fontweight='bold')

    for ax, df in zip(axes, all_dfs):
        label = df['scenario'].iloc[0]
        p1 = df['p1'].values

        # Closed-form h*
        h_cf = df['h_star'].values
        # Numerical h*
        h_num = df['h_numerical'].values

        ax.plot(p1, h_cf, 'b-', linewidth=2, label='h* (Prop. 5.2 closed-form)')
        ax.plot(p1, h_num, 'r--', linewidth=1.5, label='h* (numerical validator)')
        ax.axhline(10.0, color='grey', linestyle=':', linewidth=1.5, label='Status quo h=10')
        ax.axhline(BAR_A, color='k', linestyle='-.', linewidth=1, alpha=0.5, label=f'bar_A={BAR_A}')
        ax.set_xlim(p1.min() - 0.01, p1.max() + 0.01)
        ax.set_ylim(-0.5, BAR_A + 1.5)
        ax.set_xlabel('Post-shock price p₁', fontsize=10)
        ax.set_ylabel('Optimal HtM h* (model units)', fontsize=10)
        ax.set_title(label, fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # Shade inadmissible region
        inad = df['admissible'] == False
        if inad.any():
            ax.fill_betweenx([0, BAR_A + 1], p1[inad].min(), p1[inad].max(),
                             alpha=0.08, color='red', label='Inadmissible')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(RESULTS_DIR, 'fig_exp5_optimal_htm.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved: {out}")


def main() -> None:
    """Run Proposition 5.2 optimization for all four scenarios."""
    print("\n" + "="*70)
    print(" EXP 5 – Optimal HtM Designation (Proposition 5.2)")
    print("="*70)
    print(f"bar_A={BAR_A}, x={X}, ell={ELL}, L_U={L_U}, L_I={L_I}, L={L}")
    print(f"p1 grid: {P1_GRID[0]:.2f} to {P1_GRID[-1]:.2f} ({len(P1_GRID)} points)")

    all_dfs = []
    for sc in SCENARIOS:
        print(f"\n--- {sc['label']} ---")
        adm = check_admissibility(sc['lambda_max'], sc['b'], BAR_A)
        print(f"  Admissibility (b < 1/((λ-1)*bar_A)): {adm}  "
              f"[b={sc['b']:.4f}, bound={1/((sc['lambda_max']-1)*BAR_A):.4f}]")
        df = run_scenario_p1(sc, P1_GRID)
        all_dfs.append(df)

        # Summary at p1=1.0 and p1=0.8
        for p1_tgt in [1.0, 0.8, 0.7]:
            row = df[df['p1'] == round(p1_tgt, 4)]
            if not row.empty:
                r = row.iloc[0]
                print(f"  p1={p1_tgt:.1f}: h*={r['h_star']:.2f}, s*={r['s_star']:.2f} "
                      f"(case {r['case']}), h_numerical={r['h_numerical']:.2f}")

    combined = pd.concat(all_dfs, ignore_index=True)
    csv_path = os.path.join(RESULTS_DIR, 'exp5_optimal_htm.csv')
    combined.to_csv(csv_path, index=False)
    print(f"\nResults saved: {csv_path}")

    plot_results(all_dfs)

    # Qualitative checks
    print("\n--- Qualitative checks ---")
    for sc, df in zip(SCENARIOS, all_dfs):
        at_p1 = df[df['p1'] == 1.00]
        if not at_p1.empty:
            h_val = at_p1.iloc[0]['h_star']
            print(f"  {sc['label']}: h*(p1=1.0) = {h_val:.2f}  "
                  f"({'> status quo' if h_val > 10 else '<= status quo'})")


if __name__ == '__main__':
    main()
