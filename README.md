<div align="center">

<img src="output/scenario_heatmap.png" alt="Scenario P&L Heatmap" width="700"/>

#  Systematic Trading  : Rates

**End-to-end quantitative rates pipeline: curve construction, pricing, risk, alpha signals, systematic quoting, execution optimisation, and C++ kernel**

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://python.org)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://isocpp.org)
[![pybind11](https://img.shields.io/badge/pybind11-2.11-blue)](https://pybind11.readthedocs.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-LogReg-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![KDB+](https://img.shields.io/badge/KDB%2B-q-0070C0)](https://kx.com)
[![Databento](https://img.shields.io/badge/Databento-MBP--10-1a1a2e)](https://databento.com)

[Quick Start](#-quick-start) · [Architecture](#-architecture) · [Pipeline Walkthrough](#-pipeline-walkthrough) · [Data Sources](#-data-sources) · [References](#-references)

</div>

---

## Overview

Production-lite systematic trading system for **USD interest rate swaps and Treasury futures**. Bootstraps a live SOFR/Treasury discount curve from FRED, constructs a piecewise-constant forward curve at FOMC meeting dates, prices a swap portfolio with full key-rate risk, generates alpha signals from carry/momentum/mean-reversion research, runs a logistic-regression-powered auto-quoter, backtests execution against L2 order book data from Databento via KDB+, and schedules optimal execution via Almgren-Chriss impact modelling — all backed by a compiled C++17 pricing and execution kernel delivering **6x+ speedup** over pure Python.

### Key Capabilities

| Module | What it does |
|--------|-------------|
| **C++ Curve Engine** | Bootstraps discount curve with log-linear interpolation at ~0.3ms |
| **C++ Swap Pricer** | NPV, par rate, DV01, convexity for vanilla IRS |
| **C++ Execution Kernel** | TWAP/VWAP/Adaptive schedules + Almgren-Chriss impact at ~9 µs/call |
| **Monotone Convex Interpolation** | PCHIP on zero rates guaranteeing C1 continuity and non-negative forwards (Hagan & West, 2006) |
| **Piecewise Constant Forwards** | FOMC meeting-date step-function curve with L-BFGS-B calibration |
| **Risk Analytics** | DV01, key-rate DV01, convexity, full portfolio risk ladder |
| **Scenario Engine** | Parallel shifts, steepeners, flatteners, butterflies with full revaluation |
| **Carry & Rolldown** | Horizon-based carry P&L decomposition and best-trade ranking |
| **Alpha Signals** | Carry z-score, yield momentum (1M/3M/6M), mean-reversion on 2s10s/5s30s |
| **Win Probability** | Logistic regression P(hit &#124; spread, features) with decile calibration and PSI drift detection |
| **Quote Optimizer** | Grid-search E[PnL] maximisation with guardrails + alpha skew |
| **Execution Simulator** | L2 book-walking slippage backtest against Databento MBP-10 tick data |
| **Market Impact** | Almgren-Chriss with permanent + temporary + timing risk decomposition |
| **KDB+ Interface** | qpython IPC to KDB+ Personal Edition for tick storage and retrieval |
| **Databento Loader** | MBP-10 (level-10 order book) download, normalisation, and KDB+ ingestion |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build the C++ kernel (requires MSVC on Windows or GCC on Linux)
cd shared/cpp_kernel
python setup.py build_ext --inplace
cd ../..

# 3. Set API keys in .env
echo "FRED_API_KEY=your_key_here" > .env
echo "DATABENTO_API_KEY=your_key_here" >> .env

# 4. Run the full demo
python run_full_demo.py
```

All publication-ready plots are saved to `output/`.

---

## Architecture

```
C++17 (pybind11)                        Python 3.14
+-----------------------------------+   +----------------------------------------+
| curve_engine.h                    |   | module_a_curves/                       |
|   Bootstrap + DiscountCurve       |   |   data_loader.py (FRED API + cache)    |
|   Log-linear DF interpolation     |   |   curve_bootstrapper.py                |
+-----------------------------------+   |   interpolation.py (log-linear, PCHIP) |
| swap_pricer.h                     |-->|   piecewise_forward.py (FOMC steps)    |
|   NPV, par rate, DV01, convexity  |   +----------------------------------------+
+-----------------------------------+   | module_b_trading/                      |
| execution_engine.h                |   |   swap_pricer.py, risk_analytics.py    |
|   TWAP/VWAP/Adaptive              |   |   scenario_engine.py, carry_rolldown.py|
|   Almgren-Chriss engine           |   |   alpha_signals.py, quote_optimizer.py |
|   FuturesSpec (ZT/ZF/ZN/ZB)      |   |   win_probability.py, rfq_generator.py |
+-----------------------------------+   |   markout_pnl.py                       |
                                        +----------------------------------------+
                                        | module_c_execution/                    |
                                        |   market_impact.py (Almgren-Chriss)    |
                                        |   execution_scheduler.py               |
                                        |   order_simulator.py (L2 backtest)     |
                                        +----------------------------------------+
                                        | shared/                                |
                                        |   kdb_interface.py (qpython IPC)       |
                                        |   databento_loader.py (MBP-10 ingest)  |
                                        |   data_cache.py (parquet TTL cache)     |
                                        |   date_utils.py (day counts, holidays) |
                                        |   plot_style.py (institutional charts) |
                                        |   cpp_kernel/ (C++ source + bindings)  |
                                        +----------------------------------------+
```

---

## Pipeline Walkthrough

The full pipeline runs as a single script (`run_full_demo.py`). Each section below shows real output from a live run.

### 0 · Infrastructure (KDB+ & Tick Data)

Starts a KDB+ server, creates tick/trade tables, and loads Databento MBP-10 (level-10 order book) data for Treasury futures (ZT, ZF, ZN, ZB). Tick data is cached as parquet and pushed to KDB+ for L2 slippage backtesting in Step 5.

```
KDB+ started (PID 12345)
Tables created: {'rates': 0, 'rfqs': 0, 'fills': 0, 'tick_data': 0}
Downloaded 2,114,564 rows for ZN (10Y futures)
```

---

### 1 · Discount Curve Construction

Bootstrapped from live SOFR + Treasury rates via FRED API with three-tier fallback (live API → parquet cache → embedded snapshot). Swap rates are proxied from Treasury par yields with a documented SOFR-Treasury basis adjustment (Ametrano & Bianchetti, 2009).

The C++ kernel solves for discount factor nodes at each instrument maturity via iterative bootstrapping:

$$D(T) = \frac{1 - r \cdot \sum \alpha_i \cdot D(t_i)}{1 + r \cdot \alpha_n}$$

Three interpolation methods are constructed:

- **Log-Linear**: exponential interpolation on discount factors (C++ kernel)
- **Monotone Convex**: PCHIP on zero rates $r(t) = -\ln D(t)/t$ guaranteeing C1 continuity and non-negative forwards (Hagan & West, 2006)
- **FOMC Piecewise-Constant Forwards**: step-function $f(t) = r_i$ for $t \in [T_{i-1}, T_i)$ calibrated via L-BFGS-B to reprice short-end instruments, where $T_i$ are FOMC meeting dates

$$D(t) = \exp\!\left(-\sum_j r_j \cdot \delta_j\right)$$

```
Curve built: 62 nodes, max tenor = 30.0Y
Max repricing error: 0.0000 bps
Build time: 1.0 ms
```

| Tenor | Par Swap Rate | Zero Rate | Discount Factor |
|-------|--------------|-----------|-----------------|
| 2Y | 4.250% | 4.206% | 0.919320 |
| 5Y | 4.380% | 4.345% | 0.804733 |
| 10Y | 4.580% | 4.570% | 0.633165 |
| 30Y | 4.780% | 4.744% | 0.240925 |

---

### 2 · Swap Pricing

Vanilla fixed-vs-float IRS pricing via present value of cash flows:

$$\text{NPV}_{\text{fixed}} = N \cdot c \cdot \sum_{i=1}^{n} \Delta t_i \cdot D(t_i)$$

$$\text{NPV}_{\text{float}} = N \cdot \sum_{i=1}^{m} \left( \frac{D(t_{i-1})}{D(t_i)} - 1 \right) \cdot D(t_i)$$

The floating leg PV telescopes to $1 - D(T)$ for par instruments, and the par swap rate is:

$$c_{\text{par}} = \frac{1 - D(T)}{\sum \alpha_i \cdot D(t_i)}$$

| Swap | NPV ($) | Par Rate |
|------|--------:|----------|
| RCV 4.20% 2Y N=20MM | -18,983 | 4.250% |
| PAY 4.40% 5Y N=15MM | -13,374 | 4.380% |
| RCV 4.60% 10Y N=10MM | 16,019 | 4.580% |
| RCV 4.80% 30Y N=5MM | 15,880 | 4.780% |
| **TOTAL** | **-459** | |

---

### 3 · Risk Analytics (DV01, KR01, Convexity)

Key-rate DV01 via 1bp parallel and bucket bumps with full curve rebuild:

$$\text{DV01} = \frac{V(r + 1\text{bp}) - V(r - 1\text{bp})}{2}$$

$$\text{Convexity} = \frac{V(r + 1\text{bp}) + V(r - 1\text{bp}) - 2V(r)}{(1\text{bp})^2}$$

| Swap | DV01 ($) | Convexity |
|------|--------:|---------:|
| RCV 2Y N=20MM | -3,794 | 92,236,710 |
| PAY 5Y N=15MM | 6,691 | -349,069,734 |
| RCV 10Y N=10MM | -8,017 | 767,769,661 |
| RCV 30Y N=5MM | -7,959 | 1,854,673,512 |
| **Portfolio Net DV01** | **-13,079** | |

<div align="center">
<img src="output/kr01_risk_ladder.png" alt="KR01 Risk Ladder" width="700"/>

*Portfolio key-rate DV01 decomposition across instrument tenors*
</div>

---

### 4 · Scenario Analysis

Full-revaluation P&L under parallel shifts, steepeners, flatteners, and butterfly scenarios:

<div align="center">
<img src="output/scenario_heatmap.png" alt="Scenario P&L Heatmap" width="700"/>

*Portfolio P&L heatmap across standard scenarios (bps of notional)*
</div>

| Scenario | Portfolio P&L (bps) |
|----------|-------------------:|
| Parallel +100bp | -1,939 |
| Parallel -100bp | +2,371 |
| Bull steepener (2s10s +50bp) | -362 |
| Bear flattener (2s10s -50bp) | +365 |
| Bear steepener | -901 |
| Butterfly: wings up, belly down | -238 |

---

### 5 · Alpha Signals & Skew-Adjusted Quoting

Three-factor composite alpha model drives bid/ask asymmetry:

**Carry Signal** — Z-scored slope of the yield curve:

$$z_i^{\text{carry}} = \frac{\Delta r_i - \overline{\Delta r}}{\sigma_{\Delta r}}$$

**Momentum Signal** — Sign-flipped rate changes over 1M/3M/6M lookbacks:

$$S^{\text{mom}}_i = -\sum_{k} w_k \cdot z\!\left(r_i^{(t)} - r_i^{(t - L_k)}\right)$$

**Mean-Reversion** — Fade extreme spread z-scores (2s10s, 5s30s, 2s5s10s butterfly):

$$z^{\text{MR}} = \frac{s_t - \bar{s}_{63d}}{\sigma_{s,63d}}$$

**Composite Skew:**

$$\alpha = 0.40 \cdot z^{\text{carry}} + 0.35 \cdot z^{\text{mom}} + 0.25 \cdot z^{\text{MR}}, \quad \text{clipped to } \pm 2 \text{ bps}$$

```
Alpha Signal Summary:
  Carry Z-scores:
    UST_2Y:  -0.186    UST_5Y:  +1.208    UST_10Y: +0.046
    UST_20Y: +1.828    UST_30Y: -0.883

  Skew by Tenor (bps):
    UST_5Y:  +0.9666   UST_10Y: +0.0372   UST_20Y: +1.4622

Skew-Adjusted Quote Example (10Y SELL):
  Alpha skew:           +0.0372 bps
  Spread without skew:   3.86 bps
  Spread with skew:      3.82 bps
```

---

### 6 · Systematic Quoter Backtest

The auto-quoter maximises expected P&L per RFQ:

$$E[\text{PnL}](m) = P(\text{hit} \mid m, \mathbf{x}) \cdot (m - c) - \lambda \cdot \text{DV01}^2$$

where $m$ is the quoted spread, $c$ is the hedge cost, and $\lambda$ penalises inventory concentration. The win probability $P(\text{hit})$ is a logistic regression trained on 5,000 synthetic RFQs with temporal train/test split. Model stability is monitored via Brier score and PSI drift detection.

| Metric | Value |
|--------|------:|
| Win Model AUC | 0.700 |
| Win Model Accuracy | 72.5% |
| Total E[PnL] (100 RFQs) | 73.58 bps |
| Avg optimal spread | 3.43 bps |
| Avg P(hit) at optimal | 27.4% |
| Improvement vs flat 3bps | 98% of trades |

---

### 7 · P&L Markout Decomposition

Trade-level P&L decomposed into edge, carry, curve move, hedge cost, and residual:

$$\text{PnL} = \underbrace{\text{spread}/2}_{\text{edge}} + \underbrace{\Delta t \cdot \text{carry}}_{\text{carry}} + \underbrace{\text{DV01} \cdot \Delta r}_{\text{curve}} - \underbrace{\text{hedge cost}}_{\text{cost}} + \epsilon$$

| Metric | Value |
|--------|------:|
| Filled trades | 1,477 |
| Mean P&L | 3.43 bps |
| Median P&L | 2.89 bps |
| Std Dev | 7.29 bps |
| % Profitable | 79.7% |
| Sharpe Ratio | 0.47 |
| Mean Edge | 2.84 bps |
| Mean Hedge Cost | -0.33 bps |

---

### 8 · Execution Scheduling & Market Impact

**Almgren-Chriss** (Almgren & Chriss, 2001) optimal execution model decomposes market impact into permanent and temporary components:

$$\text{Cost}_{\text{perm}} = \gamma \cdot Q$$

$$\text{Cost}_{\text{temp}} = \eta \cdot \frac{Q}{T}$$

$$\text{Cost}_{\text{timing}} = \frac{1}{2} \sigma \sqrt{\frac{T}{T_{\text{day}}}}$$

where $Q$ is the order size, $T$ is the execution horizon, $\gamma$ is the permanent impact coefficient, and $\eta$ is the temporary impact coefficient.

**Optimal horizon** minimises total cost via:

$$T^* = \frac{1}{\kappa} \cosh^{-1}\!\left(1 + \frac{\kappa \, Q}{V_{\text{daily}}}\right), \quad \kappa = \sqrt{\frac{\lambda \, \sigma^2}{\eta}}$$

DV01-to-futures hedge ratios map swap risk onto Treasury futures (ZT, ZF, ZN, ZB). The execution simulator walks the L2 order book from KDB+ to compute realised slippage.

**Treasury Futures Specifications:**

| Ticker | Name | Tenor | Tick Size | Contract Size | Avg Daily Vol | Daily Vol (bps) |
|--------|------|------:|----------:|--------------:|--------------:|----------------:|
| ZT | 2-Year T-Note | 2Y | 1/128 | $200K | 800,000 | 4.5 |
| ZF | 5-Year T-Note | 5Y | 1/128 | $100K | 600,000 | 7.0 |
| ZN | 10-Year T-Note | 10Y | 1/64 | $100K | 1,200,000 | 9.5 |
| ZB | 30-Year T-Bond | 30Y | 1/32 | $100K | 350,000 | 15.0 |

```
Almgren-Chriss Impact (100 ZN contracts):
  Permanent:    1.0000 bps
  Temporary:   38.4884 bps
  Total:      100.7892 bps
  Optimal horizon: 6.5 min
  Participation:   0.50%
```

**Three execution strategies** compared: TWAP (equal slices), VWAP (CME U-shaped volume profile), Adaptive (sinh urgency trajectory with $\kappa$ parameter):

<div align="center">
<img src="output/execution_analysis.png" alt="Execution Analysis" width="700"/>

*Left: Market impact cost curve with optimal horizon. Right: TWAP vs VWAP vs Adaptive execution trajectories.*
</div>

---

### 9 · C++ Kernel Benchmark

Compiled C++17 kernel via pybind11 provides significant speedup for hot-path computations:

| Operation | Python | C++ | Speedup |
|-----------|-------:|----:|--------:|
| Curve bootstrap (62 nodes) | — | 0.33 ms | C++ only |
| Adaptive schedule (1000 contracts) | 57.1 µs | 8.6 µs | **6.6x** |
| Almgren-Chriss impact | — | 2.8 µs | C++ only |

```cpp
// Example: C++ execution engine (header-only)
namespace execution_kernel {
    struct ExecSlice {
        int slice_index;
        double time_fraction;
        int quantity;
        int cumulative_quantity;
        double weight;
    };

    // Adaptive (sinh) trajectory with urgency parameter kappa
    std::vector<ExecSlice> adaptive_schedule(
        int total_contracts, double kappa, int n_slices);
}
```

---

## Data Sources

| Data | Source | Series / Details |
|------|--------|--------|
| SOFR rates | FRED API | `SOFR`, `SOFR30DAYAVG`, `SOFR90DAYAVG` |
| Treasury yields | FRED API | `DGS1` through `DGS30` |
| Swap rates | Proxied | Treasury yields + SOFR-Treasury basis adjustment (-5 to -15 bps by tenor) |
| FOMC dates | Embedded | Federal Reserve published schedule (8 meetings/year, 2024-2026) |
| L2 tick data | Databento API | MBP-10 (level-10 order book) for ZT, ZF, ZN, ZB |
| Futures OHLC | yfinance | ZT, ZF, ZN, ZB (fallback for execution sim) |
| Tick storage | KDB+ Personal Edition | qpython IPC, tables: `rates`, `rfqs`, `fills`, `tick_data` |

Three-tier data fallback: Live FRED API → local parquet cache (24h TTL) → embedded snapshot.

---

## Tech Stack

```
Language        Purpose                            Key Libraries
──────────────  ──────────────────────────────────  ─────────────────────────
C++17           Curve bootstrap, swap pricing,     pybind11
                execution scheduling, impact model
Python 3.14     Orchestration, risk, alpha, ML     numpy, scipy, pandas
                Win probability model               scikit-learn (LogReg)
                Data ingestion                      fredapi, databento, yfinance
                Caching & serialisation              pyarrow (parquet)
                Visualisation                       matplotlib, seaborn
KDB+/q          Tick data storage & L2 replay       qpython (IPC)
```

---

## Tests

```bash
python -m pytest module_a_curves/tests/ module_b_trading/tests/ module_c_execution/tests/ -v
```

| Test Module | Tests | Coverage |
|-------------|------:|----------|
| `test_curves.py` | 11 | Curve bootstrap, interpolation, piecewise forwards |
| `test_pricing.py` | 7 | Swap pricing, NPV, Greeks |
| `test_alpha_signals.py` | 10 | Carry, momentum, mean-reversion, composite |
| `test_quoter.py` | 13 | Win model, optimizer, markout P&L, drift detection |
| `test_execution.py` | 11 | TWAP/VWAP/Adaptive, slippage simulation |
| `test_cpp_kernel.py` | 8 | C++ bindings, schedule generation, impact |
| **Total** | **60** | |

---

## Project Structure

```
Rates quoter systematic trading variant/
├── run_full_demo.py                 Full 9-step pipeline demo
├── config.py                        API keys, KDB+ connection, logging
├── requirements.txt                 Python dependencies
├── module_a_curves/
│   ├── data_loader.py               FRED API fetcher + 3-tier fallback
│   ├── curve_bootstrapper.py        C++-backed bootstrap + validation
│   ├── interpolation.py             Log-linear + monotone convex (PCHIP)
│   └── piecewise_forward.py         FOMC meeting-date step-function curve
├── module_b_trading/
│   ├── swap_pricer.py               NPV, par rate, fixed/float legs
│   ├── risk_analytics.py            DV01, KR01, convexity
│   ├── scenario_engine.py           Parallel, steepener, butterfly scenarios
│   ├── carry_rolldown.py            Carry + rolldown P&L decomposition
│   ├── alpha_signals.py             Carry, momentum, mean-reversion
│   ├── win_probability.py           Logistic regression P(hit) + PSI drift
│   ├── quote_optimizer.py           E[PnL] grid search + guardrails
│   ├── rfq_generator.py             Synthetic RFQ generation
│   └── markout_pnl.py               Trade-level P&L decomposition
├── module_c_execution/
│   ├── market_impact.py             Almgren-Chriss model
│   ├── execution_scheduler.py       TWAP / VWAP / Adaptive
│   └── order_simulator.py           L2 book-walking slippage backtest
├── shared/
│   ├── kdb_interface.py             KDB+ qpython IPC + table management
│   ├── databento_loader.py          MBP-10 download, normalisation, ingest
│   ├── data_cache.py                Parquet file cache with TTL expiry
│   ├── date_utils.py                Day counts (ACT/360, 30/360), holidays
│   ├── plot_style.py                Institutional-quality chart formatting
│   └── cpp_kernel/
│       ├── include/curve_engine.h   C++ discount curve + bootstrap
│       ├── include/swap_pricer.h    C++ swap pricing engine
│       ├── include/execution_engine.h C++ execution + impact kernel
│       ├── bindings/pybind_module.cpp  pybind11 bridge
│       └── setup.py                 Build script (MSVC / GCC)
└── output/                          Generated plots
```

---

## References

1. **Hagan, P. S. & West, G.** (2006). *Interpolation Methods for Curve Construction*. Applied Mathematical Finance, 13(2), 89-129. — Monotone convex interpolation preserving positive forward rates with C1 continuity. Used in `interpolation.py` via PCHIP approximation on zero rates.

2. **Almgren, R. & Chriss, N.** (2001). *Optimal Execution of Portfolio Transactions*. Journal of Risk, 3(2), 5-39. — Permanent + temporary market impact decomposition with risk-aversion-based optimal execution horizon. Implemented in `market_impact.py` and `execution_engine.h`.

3. **Ametrano, F. & Bianchetti, M.** (2009). *Bootstrapping the Illiquidity: Multiple Yield Curves Construction for Market Coherent Forward Rates Estimation*. SSRN Working Paper. — Multi-curve bootstrap framework for consistent discount and forward curve construction. Referenced in `piecewise_forward.py`.

4. **Henrard, M.** (2014). *Interest Rate Modelling in the Multi-Curve Framework*. Palgrave Macmillan. — Theoretical foundation for multi-curve interest rate modelling with OIS discounting. Referenced in `piecewise_forward.py`.

5. **Federal Reserve Board**. *FOMC Calendars and Meeting Minutes*. — Published FOMC meeting schedule used for piecewise-constant forward rate construction in `data_loader.py`.

---

<div align="center">

*Built with C++17, Python, and a lot of basis points.*

</div>
