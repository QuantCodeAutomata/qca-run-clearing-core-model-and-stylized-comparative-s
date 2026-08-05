"""Franchise-value extension of the run-clearing model (Section 3.1).

When each surviving unit of deposits generates continuation value delta,
the depositor leverage threshold is effectively relaxed.  This module
implements the kappa < 1 transformation to hat_lambda_max and wraps the
existing Algorithm 1 engine.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from src.balance_sheet import BalanceSheet, ModelParams
from src.clearing_engine import (
    algorithm1_minimal,
    classify_outcome,
    realized_assets_liquid,
    verify_fixed_point,
)


def compute_kappa(lambda_max: float, delta: float) -> float:
    """Franchise-value multiplier kappa = (lambda_max - 1) * delta.

    Parameters
    ----------
    lambda_max : depositor leverage tolerance.
    delta      : franchise value per unit of surviving deposits.

    Returns
    -------
    float
        kappa value.  If kappa < 1 the problem has a standard transformed
        solution; if kappa >= 1 the franchise value dominates and run
        incentives are eliminated in a qualitatively different way.
    """
    return (lambda_max - 1.0) * delta


def compute_hat_lambda(lambda_max: float, delta: float) -> float:
    """Transformed leverage threshold hat_lambda_max = (lambda_max - kappa) / (1 - kappa).

    Valid only when kappa = (lambda_max - 1)*delta < 1.

    Parameters
    ----------
    lambda_max : base leverage tolerance.
    delta      : franchise value parameter.

    Returns
    -------
    float
        Effective leverage threshold after franchise-value adjustment.

    Raises
    ------
    ValueError
        If kappa >= 1 (use the Proposition 3.4 branch instead).
    """
    kappa = compute_kappa(lambda_max, delta)
    if kappa >= 1.0:
        raise ValueError(
            f"kappa = {kappa:.4f} >= 1.  The kappa>=1 branch (Proposition 3.4) "
            "requires manual completion from the paper and is not fully implemented."
        )
    return (lambda_max - kappa) / (1.0 - kappa)


def solve_franchise(bs: BalanceSheet, params: ModelParams) -> dict[str, Any]:
    """Solve the franchise-value-augmented clearing problem.

    For kappa < 1 the problem is equivalent to the base model run with
    hat_lambda_max in place of lambda_max, plus a franchise-adjusted
    solvency check.

    For kappa >= 1 the method returns a flag dict; full implementation
    requires the paper's Proposition 3.4 details.

    Parameters
    ----------
    bs     : balance sheet.
    params : model parameters including delta > 0.

    Returns
    -------
    dict
        All Algorithm 1 output fields plus:
        - kappa            : franchise multiplier.
        - hat_lambda_max   : effective threshold (kappa < 1 only).
        - franchise_solvent: solvency including franchise value.
        - delta            : franchise parameter used.
    """
    delta = params.delta
    kappa = compute_kappa(params.lambda_max, delta)

    if kappa >= 1.0:
        return {
            'w': np.nan,
            'gamma': np.nan,
            'kappa': kappa,
            'hat_lambda_max': np.nan,
            'franchise_solvent': None,
            'delta': delta,
            'flag': 'kappa_gte_1_branch_not_fully_implemented',
            'step': -1,
            'subcase': 'kappa_gte_1',
            'feasible': False,
        }

    hat_lam = compute_hat_lambda(params.lambda_max, delta)

    # Run Algorithm 1 with the transformed threshold and delta=0
    transformed_params = ModelParams(
        lambda_max=hat_lam,
        alpha=params.alpha,
        b=params.b,
        delta=0.0,
    )
    result = algorithm1_minimal(bs, transformed_params)

    w_star = result['w']
    gamma_star = result['gamma']

    # Franchise-adjusted solvency: realized liquid assets + franchise on surviving deposits > L
    A_liq = realized_assets_liquid(gamma_star, bs, params)
    surviving_deposits = bs.L - w_star
    franchise_solvent = (A_liq + delta * surviving_deposits) > bs.L

    # Include standard classification (regime, solvent, illiquid, htm_remark)
    clf = classify_outcome(w_star, gamma_star, bs, transformed_params)
    result.update({
        'kappa': kappa,
        'hat_lambda_max': hat_lam,
        'franchise_solvent': franchise_solvent,
        'delta': delta,
        'flag': None,
        'regime': clf['regime'],
        'solvent': clf['solvent'],
        'illiquid': clf['illiquid'],
        'htm_remark': clf['htm_remark'],
    })
    return result


def franchise_sensitivity(
    bs: BalanceSheet,
    lambda_max: float,
    alpha: float,
    b: float,
    delta_values: list[float],
) -> list[dict[str, Any]]:
    """Run the franchise-value model across a grid of delta values.

    Parameters
    ----------
    bs           : balance sheet.
    lambda_max   : base leverage tolerance.
    alpha        : HtM haircut.
    b            : price-impact coefficient.
    delta_values : list of franchise-value parameters to evaluate.

    Returns
    -------
    List of result dicts, one per delta value, with added fields delta
    and classification from the base classify_outcome.
    """
    rows = []
    for delta in delta_values:
        params = ModelParams(lambda_max=lambda_max, alpha=alpha, b=b, delta=delta)
        sol = solve_franchise(bs, params)
        if sol['step'] >= 0 and not np.isnan(sol['w']):
            clf = classify_outcome(sol['w'], sol['gamma'], bs, params)
        else:
            clf = {'regime': 'kappa_gte_1', 'solvent': None, 'illiquid': None, 'htm_remark': None}
        sol.update(clf)
        rows.append(sol)
    return rows
