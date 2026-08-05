# Bank-Run Clearing Model: Core Implementation & SVB Case Study

Deterministic implementation of a bank-run fixed-point clearing model featuring fire-sale pricing, HtM reclassification losses, and equilibrium multiplicity — applied to the Silicon Valley Bank (SVB) collapse of March 2023.

## Overview

The model solves the fixed-point system `(w*, γ*) = Φ(w*, γ*)` where:
- `w*` = equilibrium depositor withdrawals
- `γ*` = equilibrium asset liquidation volume
- `Φ_w` and `Φ_γ` = clearing maps derived from leverage constraints and financing requirements

### Key features
- **VWAP fire-sale pricing**: `f̄(γ) = p(1 − bγ/2)` with inverse demand `f(γ) = p(1 − bγ)`
- **Algorithm 1**: minimal clearing solution via sequential case analysis (no_sales → run_no_htm → run_htm → illiquidity → insolvency)
- **Equilibrium multiplicity**: enumeration of all feasible clearing solutions to find minimal and maximal
- **Proposition 5.2**: closed-form optimal HtM designation that prevents forced reclassification
- **Franchise-value extension**: transformed leverage threshold when deposits carry continuation value

## Repository Structure

```
├── src/
│   ├── balance_sheet.py       # BalanceSheet and ModelParams dataclasses
│   ├── pricing.py             # f(γ), f̄(γ), demand validation
│   ├── clearing_engine.py     # Algorithm 1 minimal clearing solver
│   ├── multiplicity_engine.py # Maximal clearing and multiplicity enumeration
│   ├── htm_optimizer.py       # Proposition 5.2 optimal HtM designation
│   └── franchise_engine.py   # Section 3.1 franchise-value extension
│
├── data/
│   └── svb_quarterly.py       # SVB quarterly snapshots 2020Q1–2022Q4 (USD bn)
│
├── exp/
│   ├── exp1_stylized_comparative_statics.py  # Fig 2 – four regime scenarios
│   ├── exp2_svb_baseline.py                  # Fig 3 – SVB quarterly baseline
│   ├── exp3_svb_sensitivity.py               # Fig 4 – α and λ_max sensitivity
│   ├── exp4_multiplicity.py                  # Fig 5/6 – multiplicity region
│   ├── exp5_optimal_htm_designation.py       # Fig 8 – stylized HtM optimum
│   ├── exp6_svb_optimal_htm.py               # Fig 9 – SVB HtM optimum
│   └── exp7_franchise_value.py               # Section 3.1 – franchise extension
│
├── tests/
│   ├── test_core_model.py   # 46 unit tests for src/ modules
│   └── test_svb.py          # 10 integration tests for SVB pipeline
│
├── results/
│   ├── RESULTS.md            # Summary of all experimental findings
│   ├── exp*.csv              # Tabular results per experiment
│   └── fig_*.png             # Figures per experiment
│
└── README.md
```

## Setup

No external data downloads required. All SVB balance-sheet data is transcribed from public sources and stored in `data/svb_quarterly.py`.

```bash
pip install numpy pandas scipy matplotlib seaborn
```

## Running Experiments

```bash
# Run all experiments
python exp/exp1_stylized_comparative_statics.py
python exp/exp2_svb_baseline.py
python exp/exp3_svb_sensitivity.py
python exp/exp4_multiplicity.py
python exp/exp5_optimal_htm_designation.py
python exp/exp6_svb_optimal_htm.py
python exp/exp7_franchise_value.py

# Run tests
python -m pytest tests/ -v
```

## Key Results

| Exp | Description | Key Finding |
|-----|-------------|-------------|
| 1 | Stylized comparative statics | Severity ordering no_sales → run_no_htm → run_htm confirmed |
| 2 | SVB baseline (2020Q1–2022Q4) | 2022Q1 is the turning-point quarter (HtM re-marking triggered) |
| 3 | Sensitivity: α and λ_max | 2022Q1 vulnerability robust across parameter ranges |
| 4 | Multiplicity region | Multiplicity interval ~[7.1, 13.0] for 2021Q4 snapshot |
| 5 | Optimal HtM (Prop 5.2) | Stressed λ=2.5 scenarios: h*→0 under any shock |
| 6 | SVB HtM optimum | 78% of (λ, p1) pairs show excessive HtM for 2021Q4 |
| 7 | Franchise-value extension | Positive δ can eliminate run for λ=3.5 at δ≥0.05 |

All 56 pytest tests pass.

## Model Notation

| Symbol | Description |
|--------|-------------|
| `x` | Cash holdings |
| `s` | Available-for-Sale (AfS) securities |
| `h` | Held-to-Maturity (HtM) securities |
| `ℓ` | Illiquid / nonmarketable assets |
| `L_U` | Uninsured runnable liabilities |
| `L_I` | Insured stable liabilities |
| `λ_max` | Maximum leverage depositors tolerate |
| `α` | Retained value factor for HtM reclassification |
| `b` | Price-impact parameter |
| `p` | Initial market price per unit |
| `δ` | Franchise value per unit of remaining deposits |
