"""Asset pricing functions under fire-sale pressure."""


def f_demand(gamma: float, p: float, b: float) -> float:
    """Marginal fire-sale price when selling gamma units at base price p.

    Parameters
    ----------
    gamma:
        Total quantity sold (units of securities).
    p:
        Pre-shock book / market price per unit.
    b:
        Price-impact coefficient (slope of linear demand).

    Returns
    -------
    float
        Marginal price p*(1 - b*gamma).  Can be negative at large gamma.
    """
    return p * (1.0 - b * gamma)


def bar_f(gamma: float, p: float, b: float) -> float:
    """Average fire-sale price received when selling gamma units.

    For gamma <= 0 (no sales) the price is simply p.  For gamma > 0 the
    average price under a linear demand schedule is p*(1 - b*gamma/2).

    Parameters
    ----------
    gamma:
        Total quantity sold (units of securities).
    p:
        Pre-shock book / market price per unit.
    b:
        Price-impact coefficient.

    Returns
    -------
    float
        Average receipts per unit sold.
    """
    if gamma <= 0:
        return p
    return p * (1.0 - b * gamma / 2.0)


def validate_demand(gamma_max: float, p: float, b: float) -> None:
    """Raise ValueError if the marginal price at gamma_max is non-positive.

    Parameters
    ----------
    gamma_max:
        Maximum quantity that could be sold.
    p:
        Base price per unit.
    b:
        Price-impact coefficient.

    Raises
    ------
    ValueError
        If f_demand(gamma_max, p, b) <= 0, i.e. the demand schedule
        collapses before the full portfolio can be sold.
    """
    if f_demand(gamma_max, p, b) <= 0:
        raise ValueError(
            f"f_demand({gamma_max}, {p}, {b}) = {f_demand(gamma_max, p, b):.4f} <= 0. "
            "Demand schedule collapses; reduce gamma_max or b."
        )
