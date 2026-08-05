"""Multiplicity engine: enumerate all clearing fixed points and find maximal solution."""

import numpy as np
from scipy.optimize import brentq

from src.balance_sheet import BalanceSheet, ModelParams
from src.clearing_engine import (
    Phi_w, Phi_gamma, realized_assets_liquid, _g, verify_fixed_point,
)
from src.pricing import bar_f


# ---------------------------------------------------------------------------
# Individual case solvers – each returns a candidate dict or None
# ---------------------------------------------------------------------------

def _make_candidate(w, gamma, case_label, bs, params):
    """Build a candidate dict and attach its fixed-point residual."""
    vfp = verify_fixed_point(w, gamma, bs, params)
    return {
        'w': w,
        'gamma': gamma,
        'case_label': case_label,
        'residual': vfp['residual'],
        'feasible': vfp['feasible'],
    }


def solve_case_1(bs: BalanceSheet, params: ModelParams):
    """Case 1: no fire sales (gamma=0).  Returns candidate or None."""
    w0 = Phi_w(0.0, bs, params)
    if w0 <= bs.x:
        return _make_candidate(w0, 0.0, 'case_1_no_sales', bs, params)
    return None


def solve_case_2_partial(bs: BalanceSheet, params: ModelParams):
    """Case 2a: partial AfS sale, gamma in (0, s).  Returns candidate or None."""
    if bs.s <= 0:
        return None
    try:
        g0 = _g(1e-12, bs, params)
        gs = _g(bs.s * (1.0 - 1e-9), bs, params)
        if g0 * gs > 0:
            return None
        gamma_star = brentq(_g, 1e-12, bs.s * (1.0 - 1e-9),
                            args=(bs, params), xtol=1e-12, rtol=1e-12)
        w_star = Phi_w(gamma_star, bs, params)
        return _make_candidate(w_star, gamma_star, 'case_2a_partial_afs', bs, params)
    except (ValueError, RuntimeError):
        return None


def solve_case_2_full(bs: BalanceSheet, params: ModelParams):
    """Case 2b: full AfS sale at kink gamma=s.  Returns candidate or None."""
    if bs.s <= 0:
        return None
    # The kink at s is a valid fixed point if g changes sign across s
    g_minus = _g(bs.s * (1.0 - 1e-9), bs, params)
    g_plus = _g(bs.s + 1e-10, bs, params) if bs.s + params.alpha * bs.h > bs.s else g_minus
    if g_minus >= 0 and g_plus <= 0:
        w_star = Phi_w(bs.s, bs, params)
        cand = _make_candidate(w_star, bs.s, 'case_2b_full_afs', bs, params)
        cand['feasible'] = True  # kink point is valid by construction
        return cand
    return None


def solve_case_3_partial(bs: BalanceSheet, params: ModelParams):
    """Case 3a: partial HtM sale, gamma in (s, s+alpha*h).  Returns candidate or None."""
    alpha = params.alpha
    gamma_max = bs.s + alpha * bs.h
    if gamma_max <= bs.s:
        return None
    lo = bs.s + 1e-12
    hi = gamma_max - 1e-12
    if hi <= lo:
        return None
    try:
        g_lo = _g(lo, bs, params)
        g_hi = _g(hi, bs, params)
        if g_lo * g_hi > 0:
            return None
        gamma_star = brentq(_g, lo, hi, args=(bs, params), xtol=1e-12, rtol=1e-12)
        w_star = Phi_w(gamma_star, bs, params)
        return _make_candidate(w_star, gamma_star, 'case_3a_partial_htm', bs, params)
    except (ValueError, RuntimeError):
        return None


def solve_case_3_full(bs: BalanceSheet, params: ModelParams):
    """Case 3b: full HtM sale at gamma=s+alpha*h.  Returns candidate or None."""
    alpha = params.alpha
    gamma_max = bs.s + alpha * bs.h
    if gamma_max <= 0:
        return None
    w_star = Phi_w(gamma_max, bs, params)
    cand = _make_candidate(w_star, gamma_max, 'case_3b_full_htm', bs, params)
    return cand if cand['feasible'] else None


def solve_case_4(bs: BalanceSheet, params: ModelParams):
    """Case 4: illiquidity at gamma=s+alpha*h.  Always returns a candidate dict."""
    alpha = params.alpha
    gamma_max = bs.s + alpha * bs.h
    w_star = Phi_w(gamma_max, bs, params)
    liquid = realized_assets_liquid(gamma_max, bs, params)
    illiquid = w_star > liquid + 1e-8
    return {
        'w': w_star,
        'gamma': gamma_max,
        'case_label': 'case_4_illiquidity',
        'residual': np.nan,
        'feasible': illiquid,  # only "feasible" as an outcome if truly illiquid
    }


# ---------------------------------------------------------------------------
# Enumerate and filter
# ---------------------------------------------------------------------------

def enumerate_all_cases(bs: BalanceSheet, params: ModelParams) -> list:
    """Call all case solvers and return list of verified fixed-point dicts."""
    solvers = [
        solve_case_1,
        solve_case_2_partial,
        solve_case_2_full,
        solve_case_3_partial,
        solve_case_3_full,
    ]
    candidates = []
    for solver in solvers:
        cand = solver(bs, params)
        if cand is not None and cand['feasible']:
            candidates.append(cand)

    # Case 4 is included only if the bank is genuinely illiquid
    c4 = solve_case_4(bs, params)
    if c4['feasible']:
        candidates.append(c4)

    return candidates


# ---------------------------------------------------------------------------
# Maximal clearing solution
# ---------------------------------------------------------------------------

def maximal_clearing(bs: BalanceSheet, params: ModelParams) -> dict:
    """Find the maximal clearing solution (largest w and gamma).

    Returns dict with: w_up, gamma_up, n_feasible, all_candidates.
    """
    candidates = enumerate_all_cases(bs, params)
    if not candidates:
        # Fall back to the full-sale endpoint
        alpha = params.alpha
        gamma_max = bs.s + alpha * bs.h
        w_max = Phi_w(gamma_max, bs, params)
        return {
            'w_up': w_max,
            'gamma_up': gamma_max,
            'n_feasible': 0,
            'all_candidates': [],
        }

    w_up = max(c['w'] for c in candidates)
    gamma_up = max(c['gamma'] for c in candidates)
    return {
        'w_up': w_up,
        'gamma_up': gamma_up,
        'n_feasible': len(candidates),
        'all_candidates': candidates,
    }


# ---------------------------------------------------------------------------
# Multiplicity gap
# ---------------------------------------------------------------------------

def compute_multiplicity_gap(min_sol: dict, max_sol: dict) -> dict:
    """Compute the gap between minimal and maximal clearing solutions.

    min_sol: output of algorithm1_minimal (has keys 'w', 'gamma').
    max_sol: output of maximal_clearing (has keys 'w_up', 'gamma_up').
    """
    delta_w = max_sol['w_up'] - min_sol['w']
    delta_gamma = max_sol['gamma_up'] - min_sol['gamma']
    has_multiplicity = max(delta_w, delta_gamma) > 1e-8
    return {
        'delta_w': delta_w,
        'delta_gamma': delta_gamma,
        'has_multiplicity': has_multiplicity,
    }
