"""HtM optimizer: optimal AfS/HtM split (Proposition 5.2)."""

import numpy as np


def bar_l(lambda_max: float) -> float:
    """Minimum assets-to-liabilities ratio: (lambda_max - 1) / lambda_max."""
    return (lambda_max - 1.0) / lambda_max


def check_admissibility(lambda_max: float, b: float, bar_A: float) -> bool:
    """Return True iff the price-impact parameter satisfies the admissibility condition.

    Condition: b < 1 / ((lambda_max - 1) * bar_A)
    """
    denom = (lambda_max - 1.0) * bar_A
    if denom <= 0:
        return False
    return b < 1.0 / denom


def compute_s_FW(bar_A: float, x: float, ell: float, L_I: float, L_U: float,
                 lambda_max: float, b: float, p1: float) -> float:
    """Minimum AfS share s to prevent a full-withdrawal (FW) run.

    Returns np.inf if the condition cannot be satisfied.
    """
    bar_l_val = bar_l(lambda_max)

    # Discriminant for the quadratic (from marginal price condition)
    rhs = L_U - x
    disc = 1.0 - 2.0 * b * rhs / p1
    if disc < 0 or p1 <= 2.0 * b * rhs:
        return np.inf

    s1 = (1.0 - np.sqrt(disc)) / b

    denom = 1.0 - p1 * (1.0 - b * s1)
    if abs(denom) < 1e-12:
        return np.inf

    # Asset constraint for full withdrawal
    s2 = (bar_A + ell - p1 * s1 * (1.0 - b * s1) - L_I / bar_l_val) / denom
    s_fw = max(s1, s2)

    return s_fw if s_fw <= bar_A else np.inf


def compute_s_PW(bar_A: float, x: float, ell: float, L_I: float, L_U: float,
                 L: float, lambda_max: float, b: float, p1: float) -> float:
    """Minimum AfS share s to prevent a partial-withdrawal (PW) run.

    Returns np.inf if the condition cannot be satisfied or s_cand is out of range.
    """
    bar_l_val = bar_l(lambda_max)

    D = (p1 - bar_l_val) ** 2 - 2.0 * p1 * b * (L - x - bar_l_val * (bar_A + ell))
    if D < 0:
        return np.inf

    M = np.sqrt(D)
    s_cand = (p1 - bar_l_val - M) / (b * p1)

    if s_cand < 0 or s_cand > bar_A:
        return np.inf

    return s_cand


def optimal_htm(bar_A: float, x: float, ell: float, L_I: float, L_U: float,
                L: float, lambda_max: float, b: float, p1: float) -> dict:
    """Compute the optimal (s*, h*) split of marketable securities.

    Parameters
    ----------
    bar_A : total marketable securities (s + h).
    x     : cash.
    ell   : illiquid assets.
    L_I   : insured liabilities.
    L_U   : uninsured liabilities.
    L     : total liabilities (L_I + L_U).
    lambda_max : maximum leverage trigger.
    b     : price-impact coefficient.
    p1    : price of AfS securities.

    Returns
    -------
    dict with s_star, h_star, case, and (for case 2) s_PW, s_FW.
    """
    bar_l_val = bar_l(lambda_max)

    # Case 1: No run possible – all assets can be HtM
    no_run_condition = (L_U <= x) or (L <= x + bar_l_val * (bar_A + ell))
    if no_run_condition:
        return {'s_star': 0.0, 'h_star': bar_A, 'case': 1}

    # Case 2: Compute the minimum s needed to prevent each type of run
    s_fw = compute_s_FW(bar_A, x, ell, L_I, L_U, lambda_max, b, p1)
    s_pw = compute_s_PW(bar_A, x, ell, L_I, L_U, L, lambda_max, b, p1)

    s_star = min(s_pw, s_fw, bar_A)
    s_star = max(s_star, 0.0)  # ensure non-negative
    h_star = bar_A - s_star

    return {
        's_star': s_star,
        'h_star': h_star,
        'case': 2,
        's_PW': s_pw,
        's_FW': s_fw,
    }
