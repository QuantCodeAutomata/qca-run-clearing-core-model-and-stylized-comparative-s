"""Experiment 4: multiplicity of clearing solutions – minimal vs maximal."""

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
from src.clearing_engine import algorithm1_minimal
from src.multiplicity_engine import maximal_clearing, compute_multiplicity_gap

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

LAMBDA_MAX = 7.5
ALPHA = 0.9
B = 0.0005
P = 1.0

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_svb_quarterly()
    quarters = df['quarter'].tolist()

    params = ModelParams(lambda_max=LAMBDA_MAX, alpha=ALPHA, b=B)

    # ============================================================== Part 1
    # Quarterly comparison: minimal vs maximal
    records = []
    for _, row in df.iterrows():
        bs = build_balance_sheet(row, p=P)
        min_sol = algorithm1_minimal(bs, params)
        max_sol = maximal_clearing(bs, params)
        gap = compute_multiplicity_gap(min_sol, max_sol)

        records.append({
            'quarter':     row['quarter'],
            'w_min':       min_sol['w'],
            'gamma_min':   min_sol['gamma'],
            'w_max':       max_sol['w_up'],
            'gamma_max':   max_sol['gamma_up'],
            'delta_w':     gap['delta_w'],
            'delta_gamma': gap['delta_gamma'],
            'has_mult':    gap['has_multiplicity'],
            'n_feasible':  max_sol['n_feasible'],
            'step_min':    min_sol['step'],
        })

    df_q = pd.DataFrame(records)
    df_q.to_csv(os.path.join(RESULTS_DIR, 'exp4_quarterly_multiplicity.csv'), index=False)

    # ---------------------------------------------------- Figure 1
    x_pos = np.arange(len(quarters))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Panel: withdrawals w
    ax = axes[0]
    width = 0.35
    ax.bar(x_pos - width / 2, df_q['w_min'], width, label='w minimal', color='steelblue', alpha=0.8)
    ax.bar(x_pos + width / 2, df_q['w_max'], width, label='w maximal', color='coral',    alpha=0.8)
    ax.set_ylabel('w (withdrawals, $bn)')
    ax.set_title('Minimal vs Maximal Clearing Solution: Withdrawals (w)')
    ax.legend()

    # Highlight multiplicity quarters
    for i, has in enumerate(df_q['has_mult']):
        if has:
            ax.axvspan(i - 0.5, i + 0.5, color='lightyellow', zorder=0)

    # Panel: sales gamma
    ax = axes[1]
    ax.bar(x_pos - width / 2, df_q['gamma_min'], width, label='gamma minimal', color='steelblue', alpha=0.8)
    ax.bar(x_pos + width / 2, df_q['gamma_max'], width, label='gamma maximal', color='coral',    alpha=0.8)
    ax.set_ylabel('gamma (asset sales, $bn)')
    ax.set_title('Minimal vs Maximal Clearing Solution: Asset Sales (gamma)')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(quarters, rotation=45, ha='right', fontsize=8)
    ax.legend()

    for i, has in enumerate(df_q['has_mult']):
        if has:
            ax.axvspan(i - 0.5, i + 0.5, color='lightyellow', zorder=0)

    fig.suptitle(f'Experiment 4: Multiplicity (lambda_max={LAMBDA_MAX}, alpha={ALPHA}, b={B})',
                 fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'fig_exp4_minimal_maximal.png'), dpi=150)
    plt.close(fig)

    # ============================================================== Part 2
    # 2021Q4 snapshot: sweep lambda_max in [5.0, 13.0]
    row_q4 = df[df['quarter'] == '2021Q4'].iloc[0]
    bs_q4 = build_balance_sheet(row_q4, p=P)

    lambda_grid = np.arange(5.0, 13.1, 0.1)
    sweep_records = []
    for lam in lambda_grid:
        p_sweep = ModelParams(lambda_max=lam, alpha=ALPHA, b=B)
        min_s = algorithm1_minimal(bs_q4, p_sweep)
        max_s = maximal_clearing(bs_q4, p_sweep)
        gap = compute_multiplicity_gap(min_s, max_s)
        sweep_records.append({
            'lambda_max':  lam,
            'w_min':       min_s['w'],
            'gamma_min':   min_s['gamma'],
            'w_max':       max_s['w_up'],
            'gamma_max':   max_s['gamma_up'],
            'delta_w':     gap['delta_w'],
            'delta_gamma': gap['delta_gamma'],
            'has_mult':    gap['has_multiplicity'],
        })

    df_sweep = pd.DataFrame(sweep_records)
    df_sweep.to_csv(os.path.join(RESULTS_DIR, 'exp4_multiplicity_region.csv'), index=False)

    # Find multiplicity interval
    mult_mask = df_sweep['has_mult']
    if mult_mask.any():
        lam_lo = df_sweep.loc[mult_mask, 'lambda_max'].min()
        lam_hi = df_sweep.loc[mult_mask, 'lambda_max'].max()
        print(f'Multiplicity interval [lambda_lo, lambda_hi] = [{lam_lo:.1f}, {lam_hi:.1f}]')
    else:
        lam_lo, lam_hi = None, None
        print('No multiplicity detected in sweep.')

    # ---------------------------------------------------- Figure 2
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax = axes[0]
    ax.plot(df_sweep['lambda_max'], df_sweep['delta_w'], color='steelblue', lw=1.5)
    ax.set_ylabel('delta_w ($bn)')
    ax.set_title('2021Q4: Multiplicity Gap vs lambda_max')
    ax.axhline(0, color='black', lw=0.5, linestyle='--')

    ax = axes[1]
    ax.plot(df_sweep['lambda_max'], df_sweep['delta_gamma'], color='coral', lw=1.5)
    ax.set_ylabel('delta_gamma ($bn)')
    ax.set_xlabel('lambda_max')
    ax.axhline(0, color='black', lw=0.5, linestyle='--')

    # Shade multiplicity band
    if lam_lo is not None:
        for a in axes:
            a.axvspan(lam_lo, lam_hi, color='lightyellow', alpha=0.6, label='multiplicity band')
        axes[0].legend(fontsize=8)

    fig.suptitle(f'Experiment 4: Multiplicity Region (2021Q4, alpha={ALPHA}, b={B})', fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'fig_exp4_multiplicity_region.png'), dpi=150)
    plt.close(fig)

    print(f'Results saved to {RESULTS_DIR}')


if __name__ == '__main__':
    main()
