"""SVB quarterly balance sheet data (2020 Q1 – 2022 Q4).

Values are in USD billions, manually transcribed from FRB (2023).
"""

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.balance_sheet import BalanceSheet

# ---------------------------------------------------------------------------
# Raw quarterly records
# ---------------------------------------------------------------------------

_RAW = [
    # quarter, deposits, insured, other_funding, capital,
    # total_assets, cash, afs, htm, ugl_htm, ugl_afs
    ('2020Q1',  60.6,  5.1, 4.7,  6.9,  71.4,  6.0, 22.0,  0.0,  0.0,  0.9),
    ('2020Q2',  75.7,  5.8, 4.8,  7.5,  87.8, 13.7, 28.0,  0.0,  0.0,  1.5),
    ('2020Q3',  90.5,  6.3, 4.5,  8.0, 103.4, 18.5, 34.0,  0.0,  0.0,  1.8),
    ('2020Q4', 102.0,  6.9, 5.0,  8.4, 115.8, 21.3, 39.0,  0.0,  0.0,  1.5),
    ('2021Q1', 124.6,  7.9, 5.2,  9.1, 143.0, 28.0, 54.0,  0.0,  0.0,  1.2),
    ('2021Q2', 149.5,  8.6, 5.5, 10.4, 166.2, 31.0, 59.0, 16.0,  0.1,  1.1),
    ('2021Q3', 168.4,  9.2, 5.3, 11.4, 191.3, 36.0, 61.0, 49.0,  0.2,  0.3),
    ('2021Q4', 189.2,  9.7, 5.8, 12.8, 211.5, 38.0, 64.0, 73.0, -0.1,  0.7),
    ('2022Q1', 198.0,  9.5, 5.4, 11.8, 220.4, 40.0, 59.0, 83.0, -7.0, -5.4),
    ('2022Q2', 189.2,  8.9, 5.5, 11.5, 211.8, 38.0, 57.0, 82.0,-10.0, -9.3),
    ('2022Q3', 173.1,  8.3, 5.2, 11.3, 211.3, 36.0, 35.0, 98.0,-13.0, -6.0),
    ('2022Q4', 173.1,  8.3, 5.2, 11.3, 211.3, 36.0, 27.0, 98.0,-15.0, -3.4),
]

_COLUMNS = [
    'quarter', 'deposits', 'insured', 'other_funding', 'capital',
    'total_assets', 'cash', 'afs', 'htm', 'ugl_htm', 'ugl_afs',
]


def load_svb_quarterly() -> pd.DataFrame:
    """Load SVB quarterly data as a DataFrame with derived columns.

    Derived columns
    ---------------
    L_U          : uninsured deposits  = deposits - insured
    L_I          : insured + other funding
    L            : total liabilities   = L_U + L_I
    x            : cash
    s            : AfS securities
    h            : HtM securities
    ell          : other assets        = total_assets - cash - afs - htm
    E_econ       : economic equity     = capital + ugl_htm + ugl_afs
    E_reported   : reported capital
    leverage_reported : total_assets / capital
    leverage_econ     : total_assets / max(E_econ, 0.01)
    """
    df = pd.DataFrame(_RAW, columns=_COLUMNS)

    df['L_U'] = df['deposits'] - df['insured']
    df['L_I'] = df['insured'] + df['other_funding']
    df['L']   = df['L_U'] + df['L_I']
    df['x']   = df['cash']
    df['s']   = df['afs']
    df['h']   = df['htm']
    df['ell'] = df['total_assets'] - df['cash'] - df['afs'] - df['htm']

    df['E_econ']     = df['capital'] + df['ugl_htm'] + df['ugl_afs']
    df['E_reported'] = df['capital']

    df['leverage_reported'] = df['total_assets'] / df['capital']
    df['leverage_econ']     = df['total_assets'] / df['E_econ'].clip(lower=0.01)

    return df


def build_balance_sheet(row: pd.Series, p: float = 1.0) -> BalanceSheet:
    """Construct a BalanceSheet from a DataFrame row produced by load_svb_quarterly."""
    return BalanceSheet(
        x=float(row['x']),
        s=float(row['s']),
        h=float(row['h']),
        ell=float(row['ell']),
        L_I=float(row['L_I']),
        L_U=float(row['L_U']),
        p=p,
    )
