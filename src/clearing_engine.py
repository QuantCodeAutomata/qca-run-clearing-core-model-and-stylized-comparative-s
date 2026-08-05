"""Algorithm 1: minimal clearing solution for bank fire-sale model."""

import numpy as np
from scipy.optimize import brentq

from src.balance_sheet import BalanceSheet, ModelParams
from src.pricing import bar_f, f_demand


def realized_assets_liquid(gamma: float, bs: BalanceSheet, params: ModelParams) -> float:
    """Liquid asset value after selling gamma units of securities.

    When gamma <= s (AfS only):
        x + gamma*bar_f(gamma) + (s-gamma)*f(gamma) + h + ell
    When gamma > s (AfS exhausted, partial HtM):
        x + gamma*bar_f(gamma) + (s+alpha*h-gamma)*f(gamma) + ell
    """
    p, b, alpha = bs.p, params.b, params.alpha
    bf = bar_f(gamma, p, b)
    fd = f_demand(gamma, p, b)
    if gamma <= bs.s:
        return bs.x + gamma * bf + (bs.s - gamma) * fd + bs.h + bs.ell
    else:
        return bs.x + gamma * bf + (bs.s + alpha * bs.h - gamma) * fd + bs.ell


def realized_assets(w: float, gamma: float, bs: BalanceSheet, params: ModelParams) -> float:
    """Net assets after withdrawals: liquid(gamma) - w."""
    return realized_assets_liquid(gamma, bs, params) - w


def Phi_w(gamma: float, bs: BalanceSheet, params: ModelParams) -> float:
    """Withdrawal demand given asset sales gamma.

    w = min(L_U, max(lambda_max*L - (lambda_max-1)*liquid, 0))
    """
    liquid = realized_assets_liquid(gamma, bs, params)
    return min(bs.L_U, max(params.lambda_max * bs.L - (params.lambda_max - 1) * liquid, 0.0))


def Phi_gamma(w: float, gamma: float, bs: BalanceSheet, params: ModelParams) -> float:
    """Required asset sales to fund withdrawal w, given price at gamma.

    gamma = min(s + alpha*h, max(w-x, 0) / bar_f(gamma))
    """
    bf = bar_f(gamma, bs.p, params.b)
    if bf <= 0:
        return bs.s + params.alpha * bs.h
    return min(bs.s + params.alpha * bs.h, max(w - bs.x, 0.0) / bf)


def _g(gamma: float, bs: BalanceSheet, params: ModelParams) -> float:
    """Fixed-point residual: Phi_gamma(Phi_w(gamma), gamma) - gamma."""
    w = Phi_w(gamma, bs, params)
    return Phi_gamma(w, gamma, bs, params) - gamma


def algorithm1_minimal(bs: BalanceSheet, params: ModelParams) -> dict:
    """Find the minimal (smallest gamma) clearing fixed point via Algorithm 1.

    Returns a dict with keys: w, gamma, step, subcase, feasible.
    Steps: 0=insolvency, 1=no_sales, 2=afs_run, 3=htm_run, 4=illiquidity.
    Subcases: None, 'partial', 'full', 'insolvency', 'illiquidity'.
    """
    alpha = params.alpha
    gamma_max = bs.s + alpha * bs.h

    # ------------------------------------------------------------------ Step 0
    # Bank already insolvent at book values
    if bs.A_book <= bs.L:
        return {
            'w': bs.L_U, 'gamma': gamma_max,
            'step': 0, 'subcase': 'insolvency', 'feasible': False,
        }

    # ------------------------------------------------------------------ Step 1
    # No fire sales needed: cash covers all withdrawal pressure
    w0 = Phi_w(0.0, bs, params)
    if w0 <= bs.x:
        return {
            'w': w0, 'gamma': 0.0,
            'step': 1, 'subcase': None, 'feasible': True,
        }

    # g(0) > 0 from here on (bank must sell something).

    # ------------------------------------------------------------------ Step 2
    # AfS range [0, s]
    if bs.s > 0:
        # Evaluate g just below s to avoid the kink at s
        g_s_minus = _g(bs.s * (1.0 - 1e-9), bs, params)

        if g_s_minus < 0:
            # Sign change in (0, s): partial AfS solution (Step 2a)
            gamma_star = brentq(_g, 1e-12, bs.s * (1.0 - 1e-9),
                                args=(bs, params), xtol=1e-12, rtol=1e-12)
            w_star = Phi_w(gamma_star, bs, params)
            return {
                'w': w_star, 'gamma': gamma_star,
                'step': 2, 'subcase': 'partial', 'feasible': True,
            }

        # g(s^-) >= 0: bank wants to sell s or more.
        if gamma_max > bs.s:
            # There are HtM assets; check the kink
            g_s_plus = _g(bs.s + 1e-10, bs, params)
            if g_s_plus <= 0:
                # Jump at kink resolves excess demand: gamma=s (Step 2b)
                w_star = Phi_w(bs.s, bs, params)
                return {
                    'w': w_star, 'gamma': bs.s,
                    'step': 2, 'subcase': 'full', 'feasible': True,
                }
            # else fall through to Step 3

        else:
            # No HtM; gamma_max = s
            w_star = Phi_w(bs.s, bs, params)
            liquid = realized_assets_liquid(bs.s, bs, params)
            if w_star > liquid:
                return {
                    'w': w_star, 'gamma': bs.s,
                    'step': 4, 'subcase': 'illiquidity', 'feasible': False,
                }
            return {
                'w': w_star, 'gamma': bs.s,
                'step': 3, 'subcase': 'full', 'feasible': True,
            }

    # ------------------------------------------------------------------ Step 3
    # HtM range (s, s+alpha*h]
    if bs.h > 0 and alpha > 0 and gamma_max > 0:
        lo = bs.s
        # Check whether the cap at gamma_max is binding (=> illiquidity)
        w_at_max = Phi_w(gamma_max, bs, params)
        bf_at_max = bar_f(gamma_max, bs.p, params.b)
        if bf_at_max > 0:
            uncapped = max(w_at_max - bs.x, 0.0) / bf_at_max
        else:
            uncapped = np.inf

        if uncapped >= gamma_max - 1e-12:
            # --------------------------------------------------------- Step 4
            # Selling everything still insufficient: illiquidity
            return {
                'w': w_at_max, 'gamma': gamma_max,
                'step': 4, 'subcase': 'illiquidity', 'feasible': False,
            }

        # Not cap-binding: there is a root in (lo, gamma_max)
        g_lo = _g(lo + 1e-12, bs, params)
        g_hi = _g(gamma_max - 1e-12, bs, params)

        if g_lo * g_hi <= 0:
            # Step 3a: partial HtM
            gamma_star = brentq(_g, lo + 1e-12, gamma_max - 1e-12,
                                args=(bs, params), xtol=1e-12, rtol=1e-12)
            w_star = Phi_w(gamma_star, bs, params)
            return {
                'w': w_star, 'gamma': gamma_star,
                'step': 3, 'subcase': 'partial', 'feasible': True,
            }

        # Step 3b: full HtM at boundary
        w_star = Phi_w(gamma_max, bs, params)
        return {
            'w': w_star, 'gamma': gamma_max,
            'step': 3, 'subcase': 'full', 'feasible': True,
        }

    # ------------------------------------------------------------------ Step 4
    # No assets to sell; illiquid
    w_star = Phi_w(0.0, bs, params)
    return {
        'w': w_star, 'gamma': 0.0,
        'step': 4, 'subcase': 'illiquidity', 'feasible': False,
    }


def classify_outcome(w: float, gamma: float, bs: BalanceSheet,
                     params: ModelParams) -> dict:
    """Classify a clearing solution (w, gamma) into a regime.

    Returns dict with: regime, solvent, illiquid, htm_remark.
    Regimes: no_sales, run_no_htm, run_htm, illiquidity, insolvency.
    """
    alpha = params.alpha
    gamma_max = bs.s + alpha * bs.h
    liquid = realized_assets_liquid(gamma, bs, params)

    if bs.A_book <= bs.L:
        regime = 'insolvency'
    elif gamma >= gamma_max - 1e-9 and (liquid - w) < -1e-6:
        regime = 'illiquidity'
    elif gamma > bs.s + 1e-9:
        regime = 'run_htm'
    elif gamma > 1e-9:
        regime = 'run_no_htm'
    else:
        regime = 'no_sales'

    solvent = (liquid - w) >= -1e-6
    illiquid = regime == 'illiquidity'
    htm_remark = gamma > bs.s + 1e-9

    return {
        'regime': regime,
        'solvent': solvent,
        'illiquid': illiquid,
        'htm_remark': htm_remark,
    }


def verify_fixed_point(w: float, gamma: float, bs: BalanceSheet,
                       params: ModelParams, tol: float = 1e-8) -> dict:
    """Check whether (w, gamma) satisfies the fixed-point equations.

    Returns dict with residual (max abs error) and feasible flag.
    """
    w_check = Phi_w(gamma, bs, params)
    gamma_check = Phi_gamma(w, gamma, bs, params)
    residual = max(abs(w - w_check), abs(gamma - gamma_check))
    return {'residual': residual, 'feasible': residual < tol}
