# Quant1 – Interest Rate Shocks and Portfolio Allocation

Analysis of how NVDA, XLI and TLT behave on and after interest rate shock days
(large daily changes of the 10-year US Treasury yield, `^TNX`), and how the
Sharpe-optimal portfolio weights change across the lags after a shock.

**Paper:** [`paper/Sensitivity_Analysis_final.pdf`](paper/Sensitivity_Analysis_final.pdf)
– "Sensitivity of NVIDIA to interest rate shocks compared to industrial equities".

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The versions in `requirements.txt` are pinned to those with which the current
outputs were reproduced (Python 3.14). `jinja2` is required because the
tables are exported with `DataFrame.to_latex`.

## Structure

| Path | Content |
|---|---|
| `src/dataloader.py` | Download (Yahoo Finance) and CSV loading of the price data |
| `src/mathematical_framework.py` | Log returns, shock detection, lags, portfolio returns, Sharpe optimization |
| `src/plotting.py` | Plots |
| `notebooks/01_data_exploration.ipynb` | Prices, 10Y yield, shock days (+ lags) |
| `notebooks/02_analysis.ipynb` | Shock vs. normal comparison, eigenvalues, Sharpe optimization per lag, out-of-sample check |
| `data/prices.csv` | Price data used by both notebooks (2019-01-02 to 2026-10-30) |
| `data/prices_snapshot_2026-11-21.csv` | Original snapshot, kept for reference |
| `paper/Sensitivity_Analysis_final.pdf` | Final paper |
| `paper/latex_material/` | Tables and figures used in the paper, sorted by chapter (exported from the notebooks) |

## Data

Both notebooks read `data/prices.csv`; nothing is downloaded during a normal
run. To create a new snapshot, run the commented-out cell at the end of
notebook 01 deliberately (it overwrites `prices.csv`).

## Outputs

The notebooks write to folders **next to** the repository:

- `../Quant1_NB_01_Output_v3` – 8 PNGs from notebook 01
- `../Quant1_NB_02_Output_v3` – 111 files (LaTeX tables, PDFs, PNGs) from notebook 02

File names use `pct` instead of `%` and `_` instead of spaces (e.g.
`Sharpe_Matrix_Lag_0_RF_0pct.tex`), and `%` inside tables is escaped as `\%`,
so every table can be included directly with `\input{...}`
(requires `\usepackage{booktabs}`).

**`_v3` is the current, valid version.** It was reproduced byte-identically
from the current code and `data/prices.csv` (checked on 2026-12-12).
The folders `Quant1_NB_01_Output_v1/_v2`, `Quant1_NB_02_Output`,
`Quant1_NB_02_Output_v1` and `Quant1_NB_02_output_v2` were created before the
methodology fixes (look-ahead-free shock threshold, correct portfolio
returns, 10Y yield as risk-free rate) and contain outdated numbers.

## Methodology notes

- **Shock day:** |Δ 10Y yield| ≥ 90% quantile of all *previous* days
  (expanding window, no look-ahead). The first 252 days only serve as history
  and are dropped from the analysis.
- **Lags:** Lag 0 = shock day, Lag 1–5 = following trading days; a new shock
  restarts the chain. "Normal" = all other days.
- **Portfolio returns:** daily rebalanced; log returns are converted to simple
  returns for weighting.
- **Interpretation:** the per-lag subsets are small (76–209 days). Sharpe
  standard errors (≈ 1.1–1.8) are of the same order as the Sharpe ratios
  themselves, and the out-of-sample check shows that the lag-specific optima
  are not stable. Treat the lag-specific weights as descriptive, not as a
  robust allocation rule.
