# Project: Bank Fire-Sale / SVB Clearing Model

## Repository structure
```
src/            – core model modules (balance_sheet, pricing, clearing_engine,
                   multiplicity_engine, htm_optimizer)
data/           – SVB quarterly data (2020Q1-2022Q4, 12 rows, USD billions)
exp/            – experiment scripts (exp2, exp3, exp4, exp6)
tests/          – pytest suite (tests/test_svb.py, 10 tests)
results/        – output CSVs and PNG figures
```

## Key model facts
- `BalanceSheet(x, s, h, ell, L_I, L_U, p=1.0)`:  x=cash, s=AfS, h=HtM, ell=illiquid, L_I=insured liabilities, L_U=uninsured liabilities
- `ModelParams(lambda_max, alpha=1.0, b=0.01, delta=0.0)`:  b=price-impact, alpha=HtM liquidation factor
- `gamma_max = s + alpha*h` is the maximum sales capacity
- Pricing: `f_demand(gamma,p,b)=p*(1-b*gamma)`, `bar_f(gamma,p,b)=p*(1-b*gamma/2)` for gamma>0

## Algorithm 1 (minimal clearing) key logic
- Fixed-point residual `_g(gamma)` = `Phi_gamma(Phi_w(gamma), gamma) - gamma`
- Step 0: book insolvency (A_book <= L) → full run
- Step 1: `Phi_w(0) <= x` → no sales
- Step 2: kink at gamma=s (AfS/HtM boundary); `realized_assets_liquid` has a jump there when alpha<1 or prices depressed
- brentq searches for sign changes in `_g` on [0,s] then [s, gamma_max]
- Step 4: illiquidity when uncapped Phi_gamma >= gamma_max at gamma=gamma_max

## Multiplicity
- `enumerate_all_cases` tries all 5 case solvers + case 4; filters by `verify_fixed_point`
- `maximal_clearing` picks max-w and max-gamma from all feasible candidates
- Multiplicity gap > 1e-8 on delta_w or delta_gamma constitutes multiplicity

## HtM optimizer (Proposition 5.2)
- `bar_l(lambda_max) = (lambda_max-1)/lambda_max`
- Case 1 (no run): L_U <= x OR L <= x + bar_l*(bar_A+ell) → h*=bar_A, s*=0
- Case 2: min(s_PW, s_FW, bar_A) determines s*
- Admissibility: b < 1/((lambda_max-1)*bar_A)

## SVB data
- 2022Q1/Q2/Q3/Q4 have large negative ugl_htm (rising rates), diverging E_econ from E_reported
- `ell = total_assets - cash - afs - htm` (other/illiquid assets)
- `E_econ = capital + ugl_htm + ugl_afs`

## Running tests
```bash
cd /workspace/project && python -m pytest tests/test_svb.py -v
```
All 10 tests should pass.

## Notes
- `src/balance_sheet.py` and `src/pricing.py` were pre-created (do not recreate)
- All experiments use `matplotlib.use('Agg')` for headless rendering
- sys.path.insert(0, project_root) used in all exp/ and data/ files for import resolution
