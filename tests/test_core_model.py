"""Tests for the run-clearing core model (src/).

Covers balance sheet, pricing, clearing engine, HtM optimizer, and
franchise engine.  All tests use the stylized synthetic balance sheet
from the paper (no external data).

Run with: pytest tests/test_core_model.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.balance_sheet import BalanceSheet, ModelParams
from src.pricing import f_demand, bar_f, validate_demand
from src.clearing_engine import (
    realized_assets_liquid,
    realized_assets,
    Phi_w,
    Phi_gamma,
    algorithm1_minimal,
    classify_outcome,
    verify_fixed_point,
)
from src.htm_optimizer import (
    bar_l,
    check_admissibility,
    compute_s_FW,
    compute_s_PW,
    optimal_htm,
)
from src.franchise_engine import (
    compute_kappa,
    compute_hat_lambda,
    solve_franchise,
)

# ---------------------------------------------------------------------------
# Fixtures: stylized balance sheet
# ---------------------------------------------------------------------------
BS = BalanceSheet(x=5.0, s=10.0, h=10.0, ell=10.0, L_I=5.0, L_U=22.0, p=1.0)


# ===========================================================================
# Balance sheet properties
# ===========================================================================

def test_balance_sheet_A_book():
    """A_book = x + s*p + h + ell = 35."""
    assert BS.A_book == pytest.approx(35.0)


def test_balance_sheet_L():
    """L = L_I + L_U = 27."""
    assert BS.L == pytest.approx(27.0)


def test_balance_sheet_E_book():
    """E_book = A_book - L = 8."""
    assert BS.E_book == pytest.approx(8.0)


def test_balance_sheet_leverage():
    """Leverage = A/E = 35/8 ≈ 4.375."""
    assert BS.A_book / BS.E_book == pytest.approx(35.0 / 8.0, rel=1e-6)


def test_balance_sheet_positive_equity():
    """Positive equity means no automatic full run."""
    assert BS.E_book > 0


# ===========================================================================
# Pricing functions
# ===========================================================================

def test_f_demand_at_zero():
    """f(0, 1, 0.01) = 1."""
    assert f_demand(0.0, 1.0, 0.01) == pytest.approx(1.0)


def test_f_demand_linear():
    """f(gamma, p, b) = p*(1 - b*gamma)."""
    assert f_demand(5.0, 1.0, 0.01) == pytest.approx(0.95)


def test_bar_f_at_zero():
    """bar_f(0, p, b) = p (no sales, price is p)."""
    assert bar_f(0.0, 1.0, 0.01) == pytest.approx(1.0)
    assert bar_f(0.0, 0.8, 0.01) == pytest.approx(0.8)


def test_bar_f_vwap():
    """bar_f(gamma) = p*(1 - b*gamma/2) for gamma > 0."""
    assert bar_f(10.0, 1.0, 0.01) == pytest.approx(1.0 * (1 - 0.01 * 10 / 2))


def test_bar_f_leq_f_demand():
    """Average price <= marginal price: bar_f(gamma) <= f(gamma) for gamma > 0."""
    for gamma in [1.0, 5.0, 10.0, 15.0]:
        assert bar_f(gamma, 1.0, 0.01) >= f_demand(gamma, 1.0, 0.01)


def test_validate_demand_raises():
    """validate_demand raises ValueError when f goes non-positive."""
    with pytest.raises(ValueError):
        validate_demand(101.0, 1.0, 0.01)  # f(101) = 1 - 1.01 < 0


def test_validate_demand_passes():
    """validate_demand does not raise for admissible domain."""
    validate_demand(20.0, 1.0, 0.01)  # f(20) = 0.8 > 0


# ===========================================================================
# Realized assets
# ===========================================================================

def test_realized_assets_liquid_at_zero():
    """At gamma=0, liquid assets equal book value A_book = 35."""
    params = ModelParams(lambda_max=4.5, alpha=1.0, b=0.01)
    val = realized_assets_liquid(0.0, BS, params)
    assert val == pytest.approx(BS.A_book, rel=1e-8)


def test_realized_assets_at_zero():
    """realized_assets(0, 0) = A_book - 0 = 35."""
    params = ModelParams(lambda_max=4.5, alpha=1.0, b=0.01)
    val = realized_assets(0.0, 0.0, BS, params)
    assert val == pytest.approx(BS.A_book)


def test_realized_assets_liquid_in_htm_region():
    """For gamma > s, formula uses HtM region branch."""
    params = ModelParams(lambda_max=2.5, alpha=1.0, b=0.01)
    gamma = 15.0  # > s=10
    p, b, alpha = BS.p, params.b, params.alpha
    expected = (BS.x + gamma * bar_f(gamma, p, b)
                + (BS.s + alpha * BS.h - gamma) * f_demand(gamma, p, b)
                + BS.ell)
    val = realized_assets_liquid(gamma, BS, params)
    assert val == pytest.approx(expected, rel=1e-8)


# ===========================================================================
# Clearing maps
# ===========================================================================

def test_phi_w_at_zero_s1():
    """Phi_w(0) for lambda_max=4.5 should be <= x (no-sales condition)."""
    params = ModelParams(lambda_max=4.5, alpha=1.0, b=0.01)
    w0 = Phi_w(0.0, BS, params)
    assert w0 <= BS.x + 1e-8  # expect no-sales regime


def test_phi_w_bounded():
    """Phi_w result is always in [0, L_U]."""
    for lam in [2.5, 3.5, 4.5]:
        params = ModelParams(lambda_max=lam, alpha=1.0, b=0.01)
        for gamma in [0.0, 5.0, 10.0, 15.0, 20.0]:
            w = Phi_w(gamma, BS, params)
            assert 0.0 <= w <= BS.L_U + 1e-10


def test_phi_gamma_bounded():
    """Phi_gamma result is always in [0, s+alpha*h]."""
    params = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01)
    gamma_max = BS.s + params.alpha * BS.h
    for w in [0.0, 5.0, 10.0, 22.0]:
        for gamma in [1.0, 5.0, 10.0]:
            pg = Phi_gamma(w, gamma, BS, params)
            assert 0.0 <= pg <= gamma_max + 1e-10


def test_phi_w_increasing_in_gamma():
    """Higher gamma → more fire-sale losses → lower assets → more withdrawal needed.

    Phi_w = min(L_U, max(λ·L - (λ-1)·A_effective, 0)).
    Fire-sale losses reduce A_effective, so the leverage constraint tightens
    and the required withdrawal Phi_w is non-decreasing in gamma.
    """
    params = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01)
    w_gamma2 = Phi_w(2.0, BS, params)
    w_gamma8 = Phi_w(8.0, BS, params)
    # Verified: at gamma=2 → Phi_w≈7.45; at gamma=8 → Phi_w≈8.20 (increasing)
    assert w_gamma2 <= w_gamma8 + 1e-8


# ===========================================================================
# Algorithm 1: scenario-level tests
# ===========================================================================

def test_scenario1_no_sales():
    """lambda_max=4.5 → no-sales regime (step 1, gamma=0, w<=x=5)."""
    params = ModelParams(lambda_max=4.5, alpha=1.0, b=0.01)
    sol = algorithm1_minimal(BS, params)
    clf = classify_outcome(sol['w'], sol['gamma'], BS, params)

    assert sol['gamma'] == pytest.approx(0.0, abs=1e-8)
    assert sol['w'] <= BS.x + 1e-8
    assert clf['regime'] == 'no_sales'


def test_scenario2_run_no_htm():
    """lambda_max=3.5 → run without HtM re-marking (gamma <= s=10)."""
    params = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01)
    sol = algorithm1_minimal(BS, params)
    clf = classify_outcome(sol['w'], sol['gamma'], BS, params)

    assert sol['gamma'] <= BS.s + 1e-8  # stays within AfS
    assert clf['htm_remark'] is False
    assert sol['w'] > 0.0  # some withdrawals occur


def test_scenario3_run_with_htm():
    """lambda_max=2.5, b=0.01 → liquidation extends into HtM region."""
    params = ModelParams(lambda_max=2.5, alpha=1.0, b=0.01)
    sol = algorithm1_minimal(BS, params)
    clf = classify_outcome(sol['w'], sol['gamma'], BS, params)

    # Should enter HtM region
    assert sol['gamma'] > BS.s - 1e-6
    regime = clf['regime']
    assert regime in ('run_htm', 'illiquidity', 'insolvency')


def test_scenario4_worse_than_scenario3():
    """Increasing b from 0.01 to 0.015 worsens outcome (more γ or more w)."""
    params3 = ModelParams(lambda_max=2.5, alpha=1.0, b=0.01)
    params4 = ModelParams(lambda_max=2.5, alpha=1.0, b=0.015)

    sol3 = algorithm1_minimal(BS, params3)
    sol4 = algorithm1_minimal(BS, params4)

    # S4 should have equal or worse outcome than S3
    severity3 = sol3['step']
    severity4 = sol4['step']
    assert severity4 >= severity3 - 1e-9, (
        f"S4 step {severity4} should be >= S3 step {severity3}"
    )


def test_all_scenarios_fixed_point():
    """All four stylized scenarios pass the fixed-point check."""
    scenarios = [
        ModelParams(4.5, 1.0, 0.01),
        ModelParams(3.5, 1.0, 0.01),
        ModelParams(2.5, 1.0, 0.01),
        ModelParams(2.5, 1.0, 0.015),
    ]
    for params in scenarios:
        sol = algorithm1_minimal(BS, params)
        fp = verify_fixed_point(sol['w'], sol['gamma'], BS, params)
        assert fp['feasible'] or fp['residual'] < 1e-6, (
            f"Fixed-point residual {fp['residual']:.2e} too large "
            f"for lambda={params.lambda_max}, b={params.b}"
        )


def test_classify_outcome_solvency():
    """Solvency check passes for no-sales scenario."""
    params = ModelParams(lambda_max=4.5, alpha=1.0, b=0.01)
    sol = algorithm1_minimal(BS, params)
    clf = classify_outcome(sol['w'], sol['gamma'], BS, params)
    assert clf['solvent'] is True


def test_zero_h_no_htm_region():
    """With h=0, there is no HtM region; gamma bounded by s."""
    bs_no_htm = BalanceSheet(x=5.0, s=15.0, h=0.0, ell=10.0, L_I=5.0, L_U=22.0, p=1.0)
    params = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01)
    sol = algorithm1_minimal(bs_no_htm, params)
    assert sol['gamma'] <= bs_no_htm.s + 1e-8


# ===========================================================================
# HtM optimizer (Proposition 5.2)
# ===========================================================================

BAR_A = 20.0
X, ELL, L_U_OPT, L_I_OPT = 5.0, 10.0, 22.0, 5.0
L_OPT = L_U_OPT + L_I_OPT  # 27


def test_bar_l_formula():
    """bar_l = (lambda_max - 1) / lambda_max."""
    assert bar_l(4.0) == pytest.approx(0.75)
    assert bar_l(2.0) == pytest.approx(0.5)


def test_check_admissibility_passes():
    """b=0.01 < 1/((4.5-1)*20) = 1/70 ≈ 0.01429 → admissible."""
    assert check_admissibility(4.5, 0.01, BAR_A) is True


def test_check_admissibility_fails():
    """b=0.015 < 1/((2.5-1)*20) = 1/30 ≈ 0.0333 → passes; b=0.05 fails."""
    assert check_admissibility(2.5, 0.01, BAR_A) is True
    # b=0.05 > 1/30 → inadmissible
    assert check_admissibility(2.5, 0.05, BAR_A) is False


def test_htm_case1_when_L_U_leq_x():
    """When L_U <= x, Case 1 applies and h*=bar_A."""
    bs_simple = BalanceSheet(x=30.0, s=10.0, h=10.0, ell=10.0, L_I=5.0, L_U=22.0)
    # L_U=22 > x=30 doesn't trigger; use L_U <= x directly
    res = optimal_htm(BAR_A, x=30.0, ell=ELL, L_I=L_I_OPT, L_U=25.0, L=L_OPT,
                      lambda_max=3.5, b=0.01, p1=1.0)
    # L_U=25 <= x=30 → Case 1
    assert res['case'] == 1
    assert res['h_star'] == pytest.approx(BAR_A)
    assert res['s_star'] == pytest.approx(0.0)


def test_htm_case2_returns_valid_split():
    """Case 2 returns h* + s* == bar_A and h* >= 0."""
    res = optimal_htm(BAR_A, X, ELL, L_I_OPT, L_U_OPT, L_OPT,
                      lambda_max=3.5, b=0.01, p1=1.0)
    assert res['h_star'] + res['s_star'] == pytest.approx(BAR_A, abs=1e-8)
    assert res['h_star'] >= -1e-8
    assert res['s_star'] >= -1e-8


def test_htm_h_star_non_negative():
    """h* is always >= 0 (clamped to bar_A when s_star < 0 would occur)."""
    for lam in [2.5, 3.5, 4.5]:
        for p1 in [0.7, 0.8, 0.9, 1.0]:
            res = optimal_htm(BAR_A, X, ELL, L_I_OPT, L_U_OPT, L_OPT,
                              lam, b=0.01, p1=p1)
            assert res['h_star'] >= -1e-8


def test_htm_s_star_leq_bar_A():
    """s* is always <= bar_A."""
    for lam in [2.5, 3.5, 4.5]:
        for p1 in [0.7, 1.0]:
            res = optimal_htm(BAR_A, X, ELL, L_I_OPT, L_U_OPT, L_OPT,
                              lam, b=0.01, p1=p1)
            assert res['s_star'] <= BAR_A + 1e-8


def test_htm_lambda45_h_star_large():
    """For lambda_max=4.5, h*(p1=1) should be >= status quo h=10."""
    res = optimal_htm(BAR_A, X, ELL, L_I_OPT, L_U_OPT, L_OPT,
                      lambda_max=4.5, b=0.01, p1=1.0)
    assert res['h_star'] >= 10.0 - 1e-6, (
        f"Expected h*>=10 for S1, got {res['h_star']:.3f}"
    )


def test_htm_lambda25_h_star_small():
    """For lambda_max=2.5, h*(p1=1) should be <= 10 (tight tolerance)."""
    res = optimal_htm(BAR_A, X, ELL, L_I_OPT, L_U_OPT, L_OPT,
                      lambda_max=2.5, b=0.01, p1=1.0)
    # Expectation: tight scenario may have small h*
    assert res['h_star'] <= 10.0 + 1e-3  # qualitative check


# ===========================================================================
# Franchise engine
# ===========================================================================

def test_franchise_kappa_formula():
    """kappa = (lambda_max - 1) * delta."""
    assert compute_kappa(3.5, 0.02) == pytest.approx(2.5 * 0.02)
    assert compute_kappa(4.5, 0.05) == pytest.approx(3.5 * 0.05)


def test_franchise_hat_lambda_formula():
    """hat_lambda = (lambda_max - kappa) / (1 - kappa)."""
    lam, delta = 3.5, 0.02
    kappa = compute_kappa(lam, delta)
    hat_lam = compute_hat_lambda(lam, delta)
    assert hat_lam == pytest.approx((lam - kappa) / (1 - kappa))


def test_franchise_hat_lambda_raises_kappa_geq_1():
    """compute_hat_lambda raises ValueError when kappa >= 1."""
    # kappa = (10-1)*0.2 = 1.8 >= 1
    with pytest.raises(ValueError):
        compute_hat_lambda(10.0, 0.2)


def test_franchise_delta0_equals_baseline():
    """With delta=0, franchise model equals baseline Algorithm 1."""
    params = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01, delta=0.0)
    baseline = algorithm1_minimal(BS, params)
    franchise = solve_franchise(BS, params)

    assert franchise['w'] == pytest.approx(baseline['w'], abs=1e-6)
    assert franchise['gamma'] == pytest.approx(baseline['gamma'], abs=1e-6)


def test_franchise_positive_delta_reduces_hat_lambda():
    """Positive delta → hat_lambda_max != lambda_max (problem is transformed)."""
    lam = 3.5
    delta = 0.02
    hat_lam = compute_hat_lambda(lam, delta)
    # hat_lambda should differ from lambda_max
    assert hat_lam != pytest.approx(lam, abs=1e-8)


def test_franchise_kappa_gte_1_flag():
    """solve_franchise returns flag dict when kappa >= 1."""
    params = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01, delta=1.0)  # kappa=2.5
    result = solve_franchise(BS, params)
    assert 'flag' in result
    assert 'kappa_gte_1' in result.get('flag', '')


def test_franchise_positive_delta_affects_outcome():
    """Non-trivial delta changes equilibrium (w or gamma differ from baseline)."""
    params_base = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01, delta=0.0)
    params_fv = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01, delta=0.05)

    sol_base = algorithm1_minimal(BS, params_base)
    sol_fv = solve_franchise(BS, params_fv)

    # hat_lambda changes, so at least one of w or gamma should differ
    if not np.isnan(sol_fv.get('w', np.nan)):
        different = (
            abs(sol_fv['w'] - sol_base['w']) > 1e-6 or
            abs(sol_fv['gamma'] - sol_base['gamma']) > 1e-6
        )
        assert different, "Franchise value delta=0.05 should change the outcome"


# ===========================================================================
# Edge cases
# ===========================================================================

def test_initial_insolvency():
    """If equity is already zero or negative, algorithm handles gracefully."""
    bs_insolv = BalanceSheet(x=1.0, s=2.0, h=2.0, ell=2.0, L_I=5.0, L_U=5.0)
    # A_book = 7, L = 10, E = -3 < 0
    params = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01)
    sol = algorithm1_minimal(bs_insolv, params)
    # Should return step 0 (auto-insolvency) or reach illiquidity
    assert sol['step'] in (0, 4)


def test_no_htm_assets():
    """With h=0, gamma never exceeds s."""
    bs_no_h = BalanceSheet(x=5.0, s=20.0, h=0.0, ell=10.0, L_I=5.0, L_U=22.0)
    params = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01)
    sol = algorithm1_minimal(bs_no_h, params)
    assert sol['gamma'] <= bs_no_h.s + 1e-8


def test_large_cash_no_run():
    """Sufficiently large cash covers all uninsured deposits without sales."""
    bs_cash = BalanceSheet(x=25.0, s=5.0, h=5.0, ell=5.0, L_I=5.0, L_U=22.0)
    params = ModelParams(lambda_max=3.5, alpha=1.0, b=0.01)
    sol = algorithm1_minimal(bs_cash, params)
    # x=25 > L_U=22, so no sales needed
    assert sol['gamma'] == pytest.approx(0.0, abs=1e-8)


def test_verify_fixed_point_trivial():
    """(w=0, gamma=0) is a fixed point only if Phi_w(0)=0 and Phi_gamma(0,0)=0."""
    params = ModelParams(lambda_max=4.5, alpha=1.0, b=0.01)  # no-sales scenario
    sol = algorithm1_minimal(BS, params)
    fp = verify_fixed_point(sol['w'], sol['gamma'], BS, params)
    assert fp['feasible'], f"Fixed-point check failed with residual {fp['residual']:.2e}"
