from dataclasses import dataclass


@dataclass
class BalanceSheet:
    """Bank balance sheet with assets and liabilities."""

    x: float       # cash / reserves
    s: float       # available-for-sale (AfS) securities
    h: float       # held-to-maturity (HtM) securities
    ell: float     # illiquid long-term assets
    L_I: float     # insured (stable) liabilities
    L_U: float     # uninsured (run-able) liabilities
    p: float = 1.0 # current mark-to-market price of securities

    @property
    def L(self) -> float:
        """Total liabilities."""
        return self.L_I + self.L_U

    @property
    def A_book(self) -> float:
        """Book value of total assets."""
        return self.x + self.s * self.p + self.h + self.ell

    @property
    def E_book(self) -> float:
        """Book equity (assets minus liabilities)."""
        return self.A_book - self.L


@dataclass
class ModelParams:
    """Model parameters governing bank behaviour."""

    lambda_max: float   # maximum leverage ratio trigger
    alpha: float = 1.0  # HtM liquidation haircut factor (fraction recoverable)
    b: float = 0.01     # price-impact coefficient
    delta: float = 0.0  # franchise / charter value (fraction of surviving liabilities)
