"""Pytest tests for the SVB data module and core clearing engine."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from data.svb_quarterly import load_svb_quarterly, build_balance_sheet
from src.balance_sheet import BalanceSheet, ModelParams
from src.clearing_engine import algorithm1_minimal, classify_outcome
from src.multiplicity_engine import maximal_clearing, compute_multiplicity_gap
from src.htm_optimizer import optimal_htm, check_admissibility

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def svb_df():
    return load_svb_quarterly()


# ---------------------------------------------------------------------------
# Data integrity tests
# ---------------------------------------------------------------------------

def test_svb_load_12_quarters(svb_df):
    assert len(svb_df) == 12, f'Expected 12 quarters, got {len(svb_df)}'


def test_all_columns_present(svb_df):
    required = ['L_U', 'L_I', 'L', 'x', 's', 'h', 'ell', 'E_econ']
    missing = [c for c in required if c not in svb_df.columns]
    assert not missing, f'Missing columns: {missing}'


def test_L_U_positive(svb_df):
    assert (svb_df['L_U'] > 0).all(), 'All L_U should be positive'


def test_ell_positive(svb_df):
    assert (svb_df['ell'] >= 0).all(), 'All ell should be non-negative'


def test_econ_eq_accounting(svb_df):
    """Rows with negative ugl_afs should have E_econ < E_reported."""
    neg_ugl = svb_df[svb_df['ugl_afs'] < 0]
    assert len(neg_ugl) > 0, 'Expected some rows with ugl_afs < 0'
    for _, row in neg_ugl.iterrows():
        assert row['E_econ'] < row['E_reported'], (
            f"Quarter {row['quarter']}: E_econ={row['E_econ']:.2f} should be < "
            f"E_reported={row['E_reported']:.2f} when ugl_afs={row['ugl_afs']:.2f}"
        )


# ---------------------------------------------------------------------------
# Clearing engine tests
# ---------------------------------------------------------------------------

def test_exp2_minimal_solution(svb_df):
    """2022Q1 should be a more severe regime than 2021Q4 with b=0.0005, lam=7.5."""
    SEVERITY = {'no_sales': 0, 'run_no_htm': 1, 'run_htm': 2,
                 'illiquidity': 3, 'insolvency': 4}
    params = ModelParams(lambda_max=7.5, alpha=1.0, b=0.0005)

    row_q4 = svb_df[svb_df['quarter'] == '2021Q4'].iloc[0]
    bs_q4 = build_balance_sheet(row_q4)
    res_q4 = algorithm1_minimal(bs_q4, params)
    clf_q4 = classify_outcome(res_q4['w'], res_q4['gamma'], bs_q4, params)

    row_q1 = svb_df[svb_df['quarter'] == '2022Q1'].iloc[0]
    bs_q1 = build_balance_sheet(row_q1)
    res_q1 = algorithm1_minimal(bs_q1, params)
    clf_q1 = classify_outcome(res_q1['w'], res_q1['gamma'], bs_q1, params)

    sev_q4 = SEVERITY.get(clf_q4['regime'], -1)
    sev_q1 = SEVERITY.get(clf_q1['regime'], -1)
    assert sev_q1 > sev_q4, (
        f'Expected 2022Q1 ({clf_q1["regime"]}, sev={sev_q1}) to be more severe '
        f'than 2021Q4 ({clf_q4["regime"]}, sev={sev_q4})'
    )


# ---------------------------------------------------------------------------
# Multiplicity tests
# ---------------------------------------------------------------------------

def test_maximal_geq_minimal(svb_df):
    """For 2021Q4, maximal solution must dominate minimal solution."""
    params = ModelParams(lambda_max=7.5, alpha=0.9, b=0.0005)
    row = svb_df[svb_df['quarter'] == '2021Q4'].iloc[0]
    bs = build_balance_sheet(row)

    min_sol = algorithm1_minimal(bs, params)
    max_sol = maximal_clearing(bs, params)

    assert max_sol['w_up'] >= min_sol['w'] - 1e-8, (
        f"w_up={max_sol['w_up']:.4f} should be >= w_min={min_sol['w']:.4f}"
    )
    assert max_sol['gamma_up'] >= min_sol['gamma'] - 1e-8, (
        f"gamma_up={max_sol['gamma_up']:.4f} should be >= gamma_min={min_sol['gamma']:.4f}"
    )


def test_multiplicity_gap_2021q4(svb_df):
    """2021Q4 with lam=7.5, b=0.0005, alpha=0.9 should exhibit multiplicity."""
    params = ModelParams(lambda_max=7.5, alpha=0.9, b=0.0005)
    row = svb_df[svb_df['quarter'] == '2021Q4'].iloc[0]
    bs = build_balance_sheet(row)

    min_sol = algorithm1_minimal(bs, params)
    max_sol = maximal_clearing(bs, params)
    gap = compute_multiplicity_gap(min_sol, max_sol)

    assert gap['has_multiplicity'], (
        f'Expected multiplicity gap > 1e-8 for 2021Q4; '
        f'delta_w={gap["delta_w"]:.6f}, delta_gamma={gap["delta_gamma"]:.6f}'
    )


# ---------------------------------------------------------------------------
# HtM optimizer tests
# ---------------------------------------------------------------------------

def test_htm_optimizer_case1():
    """When L_U <= x, optimal h_star = bar_A (all HtM)."""
    bar_A = 100.0
    x = 200.0       # x > L_U -> no run possible
    ell = 10.0
    L_I = 20.0
    L_U = 50.0      # L_U < x
    L = L_I + L_U
    lam = 7.5
    b = 0.0002
    p1 = 1.0

    result = optimal_htm(bar_A, x, ell, L_I, L_U, L, lam, b, p1)
    assert result['case'] == 1, f'Expected case 1, got {result["case"]}'
    assert result['s_star'] == pytest.approx(0.0, abs=1e-8)
    assert result['h_star'] == pytest.approx(bar_A, abs=1e-8)


def test_htm_admissibility_svb(svb_df):
    """For 2021Q4 with b=0.0002, admissibility condition should hold."""
    row = svb_df[svb_df['quarter'] == '2021Q4'].iloc[0]
    bar_A = float(row['s']) + float(row['h'])
    lam = 7.5
    b = 0.0002
    assert check_admissibility(lam, b, bar_A), (
        f'Admissibility failed for 2021Q4: b={b}, lam={lam}, bar_A={bar_A:.2f}'
    )
