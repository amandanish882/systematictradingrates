"""
Full Demo Script: Rates Curve + Pricing + Auto-Quoter
Run with:  python run_full_demo.py
"""

import sys
import time
from pathlib import Path


sys.path.insert(0, ".")

# Debug pause removed for clean run


project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # interactive backend so plots display as windows
import matplotlib.pyplot as plt

from shared.plot_style import set_jpm_style, JPM_COLORS
from config import setup_logging, get_fred_api_key
set_jpm_style()
setup_logging()

output_dir = project_root / "output"
output_dir.mkdir(exist_ok=True)


# ── Step 1: Build the Discount Curve ─────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 1: Build the Discount Curve")
print("=" * 60)

from module_a_curves.data_loader import RatesDataLoader
from module_a_curves.curve_bootstrapper import (
    CurveBootstrapper, CurveInstrument, DiscountCurve,
    InstrumentType, DayCountConvention,
)
from module_a_curves.interpolation import LogLinearInterpolator, MonotoneConvexInterpolator
from module_a_curves.piecewise_forward import PiecewiseConstantForwardCurve

loader = RatesDataLoader(fred_api_key=get_fred_api_key())
instruments = loader.get_instruments_for_date()

t0 = time.perf_counter()
bs = CurveBootstrapper(interpolation_method="log_linear")
curve = bs.bootstrap(instruments, "2024-12-31")
t_curve = time.perf_counter() - t0

validation = bs.validate(curve, instruments)
max_err = validation["error_bps"].abs().max()

print(f"Curve built: {len(curve.times)} nodes, max tenor = {curve.times[-1]:.1f}Y")
print(f"Max repricing error: {max_err:.4f} bps")
print(f"Build time: {t_curve*1000:.1f} ms")
print("\nKey rates:")
for t in [2, 5, 10, 30]:
    print(
        f"  {t}Y par: {curve.par_rate(t)*100:.3f}%  |  "
        f"zero: {curve.zero_rate(t)*100:.3f}%  |  "
        f"D({t}): {curve.df(t):.6f}"
    )


# ── Step 2: Price a Portfolio ─────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 2: Price a Portfolio")
print("=" * 60)

from module_b_trading.swap_pricer import SwapPricer, SwapSpec

pricer = SwapPricer(curve)

portfolio = [
    SwapSpec(20_000_000, 0.042, 2, direction="receive_fixed"),
    SwapSpec(15_000_000, 0.044, 5, direction="pay_fixed"),
    SwapSpec(10_000_000, 0.046, 10, direction="receive_fixed"),
    SwapSpec(5_000_000, 0.048, 30, direction="receive_fixed"),
]

print(f'{"Swap":<30} {"NPV ($)":>14} {"Par (%)":>10}')
print("=" * 58)
total_npv = 0
for swap in portfolio:
    npv = pricer.price(swap)
    par = pricer.par_rate(swap.maturity_years)
    dir_label = "RCV" if swap.direction == "receive_fixed" else "PAY"
    total_npv += npv
    print(
        f"{dir_label} {swap.fixed_rate*100:.2f}% {swap.maturity_years:.0f}Y "
        f"N={swap.notional/1e6:.0f}MM"
        f"{npv:>18,.0f} {par*100:>9.3f}%"
    )
print("=" * 58)
print(f'{"TOTAL PORTFOLIO NPV":<30} {total_npv:>14,.0f}')


# ── Step 3: Compute Risk ─────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 3: Compute Risk (DV01, KR01, Convexity)")
print("=" * 60)

from module_b_trading.risk_analytics import RiskAnalytics
from module_b_trading.scenario_engine import ScenarioEngine

ra = RiskAnalytics(bs, instruments, "2024-12-31")

print(f'{"Swap":<25} {"DV01 ($)":>12} {"Convexity":>12}')
print("-" * 52)
for swap in portfolio:
    dv01 = ra.dv01(swap)
    cvx = ra.convexity(swap)
    dir_label = "RCV" if swap.direction == "receive_fixed" else "PAY"
    print(
        f"{dir_label} {swap.maturity_years:.0f}Y N={swap.notional/1e6:.0f}MM"
        f"{dv01:>16,.0f} {cvx:>12,.0f}"
    )

port_risk = ra.portfolio_risk(portfolio)
print(f'\nPortfolio Net DV01: ${port_risk["KR01"].sum():,.0f}')

# KR01 chart
fig, ax = plt.subplots(figsize=(12, 5))
colors = [JPM_COLORS["blue"] if v >= 0 else JPM_COLORS["red"] for v in port_risk["KR01"]]
ax.bar(range(len(port_risk)), port_risk["KR01"], color=colors, alpha=0.8)
ax.set_xticks(range(len(port_risk)))
ax.set_xticklabels(
    [f"{t:.1f}Y" if t >= 1 else f"{t*12:.0f}M" for t in port_risk.index],
    rotation=45, ha="right",
)
ax.set_xlabel("Instrument Tenor")
ax.set_ylabel("KR01 ($)")
ax.set_title(f'Portfolio Key-Rate DV01 (Net DV01 = ${port_risk["KR01"].sum():,.0f})')
ax.grid(True, alpha=0.3, axis="y")
ax.axhline(y=0, color="black", linewidth=0.8)
plt.tight_layout()
fig.savefig(output_dir / "kr01_risk_ladder.png", dpi=150, bbox_inches="tight")
plt.show(block=False)
plt.pause(0.5)


# ── Step 4: Scenario Analysis ────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 4: Scenario Analysis")
print("=" * 60)

from module_b_trading.scenario_engine import STANDARD_SCENARIOS

se = ScenarioEngine(bs, instruments, "2024-12-31")

# Run all standard scenarios
scenario_pnl = se.run_all_standard(portfolio)
print("\nPortfolio P&L by Scenario (bps of notional per swap):\n")
print(scenario_pnl.to_string(float_format="{:.1f}".format))

print("\nPortfolio Total P&L by Scenario:")
print("-" * 50)
for scenario_name in scenario_pnl.index:
    total = scenario_pnl.loc[scenario_name].sum()
    print(f"  {scenario_name:<40} {total:>+8.1f} bps")

# Scenario heatmap
fig, ax = plt.subplots(figsize=(14, 7))
scen_data = scenario_pnl.values.astype(float)
im = ax.imshow(scen_data, cmap="RdYlGn", aspect="auto")
ax.set_xticks(range(len(scenario_pnl.columns)))
ax.set_xticklabels(scenario_pnl.columns, rotation=45, ha="right")
ax.set_yticks(range(len(scenario_pnl.index)))
ax.set_yticklabels(scenario_pnl.index)
ax.set_title("Portfolio Scenario P&L (bps of notional)")
ax.set_xlabel("Swap")
ax.set_ylabel("Scenario")
for i in range(scen_data.shape[0]):
    for j in range(scen_data.shape[1]):
        val = scen_data[i, j]
        color = "white" if abs(val) > 0.4 * max(abs(scen_data.min()), abs(scen_data.max())) else "black"
        ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=9, color=color)
fig.colorbar(im, ax=ax, shrink=0.8, label="P&L (bps)")
plt.tight_layout()
fig.savefig(output_dir / "scenario_heatmap.png", dpi=150, bbox_inches="tight")
plt.show(block=False)
plt.pause(0.5)

# Custom 2s5s10s butterfly
custom_pnl = se.run_custom_scenario(
    bumps_by_tenor={2: 10, 5: -20, 10: 10, 30: 5},
    portfolio=portfolio,
)
print("\nCustom 2s5s10s Butterfly Scenario (wings +10, belly -20 bps):")
print(custom_pnl[["swap", "pnl_bps"]].to_string(index=False, float_format="{:.2f}".format))
print(f"Portfolio total: {custom_pnl['pnl_bps'].sum():+.2f} bps")


# ── Step 5: Alpha Signals & Skew-Adjusted Quoting ────────────────────────────

print("\n" + "=" * 60)
print("  STEP 5: Alpha Signals & Skew-Adjusted Quoting")
print("=" * 60)

from module_b_trading.alpha_signals import CompositeAlphaModel

# Load historical rates for signal computation
rates_history = loader.fetch_history(start="2024-01-01", end="2024-12-31")
alpha_model = CompositeAlphaModel(carry_wt=0.40, mom_wt=0.35, mr_wt=0.25, max_skew_bps=2.0)
signals = alpha_model.compute_signals(rates_history)

print("\nAlpha Signal Summary:")
print("  Carry Z-scores:")
for k, v in signals["carry_z"].items():
    if not np.isnan(v):
        print(f"    {k}: {v:+.3f}")

print("  Momentum Z-scores:")
for k, v in signals["momentum_z"].items():
    if not np.isnan(v):
        print(f"    {k}: {v:+.3f}")

print("  Mean-Reversion Signals:")
for k, v in signals["mean_reversion"].items():
    print(f"    {k}: {v:+.3f}")

print("  Skew by Tenor (bps):")
for k, v in signals["skew_by_tenor"].items():
    print(f"    {k}: {v:+.4f} bps")

# Train win probability model & optimizer (needed for quoting)
from module_b_trading.rfq_generator import RFQGenerator
from module_b_trading.win_probability import WinProbabilityModel
from module_b_trading.quote_optimizer import QuoteOptimizer

gen = RFQGenerator()
rfqs = gen.generate(5000, curve, pricer, "2024-01-02", "2024-06-28", seed=42)
rfqs_model = rfqs.rename(columns={"quoted_spread_bps": "spread_bps"})
wpm = WinProbabilityModel()
metrics = wpm.train(rfqs_model)
print(f"\nWin Model: AUC={metrics['test_auc']:.3f}, Accuracy={metrics['accuracy']:.3f}")

optimizer = QuoteOptimizer(wpm, lambda_risk=1e-9)
subset = rfqs_model.head(100)

# Demonstrate skew-adjusted quoting
print("\nSkew-Adjusted Quote Example (10Y SELL):")
skew = alpha_model.skew_for_rfq(rates_history, "10Y", "SELL")
print(f"  Alpha skew: {skew:+.4f} bps")

sample_rfq = wpm.prepare_features(subset).iloc[0]
quote_no_skew = optimizer.optimal_quote(sample_rfq)
quote_with_skew = optimizer.optimal_quote(sample_rfq, alpha_skew_bps=skew)
print(f"  Spread without skew: {quote_no_skew['optimal_spread_bps']:.2f} bps")
print(f"  Spread with skew:    {quote_with_skew['optimal_spread_bps']:.2f} bps")


# ── Step 6: Systematic Quoter Backtest ───────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 6: Systematic Quoter Backtest")
print("=" * 60)

bt_stats = optimizer.backtest(subset)

print("Backtest Results (100 RFQs):")
print(f'  Total E[PnL]:         {bt_stats["total_expected_pnl"]:.2f} bps')
print(f'  Avg optimal spread:   {bt_stats["avg_spread"]:.2f} bps')
print(f'  Avg P(hit) at optimal: {bt_stats["avg_hit_prob"]*100:.1f}%')
print(f'  Guardrails triggered: {bt_stats["n_guardrails_triggered"]}/{len(subset)}')

comparison = optimizer.quote_vs_flat(subset, flat_spread_bps=3.0)
print(f"\nOptimizer vs Flat 3bps:")
print(f'  Mean improvement: {comparison["improvement_bps"].mean():.4f} bps/trade')
print(f'  % trades improved: {(comparison["improvement_bps"] > 0).mean()*100:.1f}%')


# ── Step 7: P&L Analysis ─────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 7: P&L Analysis (Markout Decomposition)")
print("=" * 60)

from module_b_trading.markout_pnl import MarkoutAnalyzer

filled = rfqs[rfqs["was_hit"] == True].copy()
analyzer = MarkoutAnalyzer(daily_rate_vol_bps=3.0)

pnl = analyzer.pnl_decomposition(filled)
report = analyzer.summary_report(pnl)

print(f'P&L Summary ({report["n_trades"]} filled trades):')
print(f'  Mean P&L:        {report["total_pnl_bps_mean"]:.2f} bps')
print(f'  Median P&L:      {report["total_pnl_bps_median"]:.2f} bps')
print(f'  Std Dev:         {report["total_pnl_bps_std"]:.2f} bps')
print(f'  % Profitable:    {report["pct_profitable"]:.1f}%')
print(f'  Sharpe Ratio:    {report["sharpe_ratio"]:.2f}')
print(f'  Mean Edge:       {report["edge_mean"]:.2f} bps')
print(f'  Mean Hedge Cost: {report["hedge_cost_mean"]:.2f} bps')


# ── Step 8: Execution Scheduling & Market Impact ─────────────────────────────

print("\n" + "=" * 60)
print("  STEP 8: Execution Scheduling & Market Impact")
print("=" * 60)

from module_c_execution.market_impact import AlmgrenChrissModel, TREASURY_FUTURES
from module_c_execution.execution_scheduler import compare_strategies

# Market impact for 100 ZN contracts
impact_model = AlmgrenChrissModel()
zn_impact = impact_model.cost_for_futures("ZN", 100)
print(f"\nAlmgren-Chriss Impact (100 ZN contracts):")
print(f"  Permanent:  {zn_impact.permanent_cost_bps:.4f} bps")
print(f"  Temporary:  {zn_impact.temporary_cost_bps:.4f} bps")
print(f"  Total:      {zn_impact.total_cost_bps:.4f} bps")
print(f"  Optimal horizon: {zn_impact.optimal_horizon_minutes:.1f} min")
print(f"  Participation:   {zn_impact.participation_rate:.4f}")

# Compare execution strategies
strategies = compare_strategies(100, kappa=1.5)
print("\nExecution Strategy Comparison (100 contracts):")
print(f"  {'Strategy':<12} {'First 3':>10} {'Last 3':>10} {'Max':>8}")
print("  " + "-" * 42)
for name, slices in strategies.items():
    first3 = sum(s.quantity for s in slices[:3])
    last3 = sum(s.quantity for s in slices[-3:])
    max_q = max(s.quantity for s in slices)
    print(f"  {name:<12} {first3:>10} {last3:>10} {max_q:>8}")

# Impact curve chart
curve_data = impact_model.impact_curve(100, TREASURY_FUTURES["ZN"]["avg_daily_volume"],
                                        TREASURY_FUTURES["ZN"]["daily_vol_bps"])
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(curve_data["horizon_minutes"], curve_data["total_cost_bps"],
             "o-", color=JPM_COLORS["blue"], linewidth=2)
axes[0].axvline(x=zn_impact.optimal_horizon_minutes, color=JPM_COLORS["red"],
                linestyle="--", label=f"Optimal={zn_impact.optimal_horizon_minutes:.0f}min")
axes[0].set_xlabel("Execution Horizon (minutes)")
axes[0].set_ylabel("Total Cost (bps)")
axes[0].set_title("ZN Market Impact Curve (100 contracts)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Execution trajectory comparison
for name, slices in strategies.items():
    cum = [s.cumulative_quantity for s in slices]
    t = [s.time_fraction for s in slices]
    axes[1].plot(t, cum, "o-", label=name, linewidth=2, markersize=4)
axes[1].set_xlabel("Time Fraction")
axes[1].set_ylabel("Cumulative Contracts")
axes[1].set_title("Execution Trajectories (100 contracts)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(output_dir / "execution_analysis.png", dpi=150, bbox_inches="tight")
plt.show(block=False)
plt.pause(0.5)


# == Step 13: C++ Execution Kernel Benchmark ==================================


# == Step 9: C++ Kernel Benchmark ==============================================

print("\n" + "=" * 60)
print("  STEP 9: C++ Kernel Benchmark (Pricing + Execution)")
print("=" * 60)

import pricing_kernel

print(f"C++ pricing_kernel loaded: {pricing_kernel.__file__}")
n_iterations = 100

t0 = time.perf_counter()
for _ in range(n_iterations):
    _ = bs.bootstrap(instruments, "2024-12-31")
t_cpp = (time.perf_counter() - t0) / n_iterations * 1000

print(f"\nBootstrap Benchmark ({n_iterations} iterations):")
print(f"  C++ kernel: {t_cpp:.2f} ms/iteration")




# == Step 11: Alpha Signals & Skew ===========================================
n_bench = 10_000

# Python execution scheduler benchmark
from module_c_execution.execution_scheduler import AdaptiveScheduler as PyAdaptive
t0 = time.perf_counter()
for _ in range(n_bench):
    PyAdaptive(kappa=1.5, n_slices=13).schedule(1000)
t_py = (time.perf_counter() - t0) / n_bench * 1e6  # microseconds

# C++ execution scheduler benchmark
t0 = time.perf_counter()
for _ in range(n_bench):
    pricing_kernel.adaptive_schedule(1000, 1.5, 13)
t_cpp = (time.perf_counter() - t0) / n_bench * 1e6

print(f"\nAdaptive Schedule Benchmark ({n_bench} iterations, 1000 contracts):")
print(f"  Python:  {t_py:.1f} us/call")
print(f"  C++:     {t_cpp:.1f} us/call")
if t_cpp > 0:
    print(f"  Speedup: {t_py / t_cpp:.1f}x")

# C++ impact model benchmark
t0 = time.perf_counter()
for _ in range(n_bench):
    pricing_kernel.AlmgrenChrissEngine().total_cost(100, 1200000, 9.5, 60.0)
t_cpp_impact = (time.perf_counter() - t0) / n_bench * 1e6

print(f"\nAlmgren-Chriss Impact ({n_bench} iterations):")
print(f"  C++: {t_cpp_impact:.1f} us/call")


# ── Done ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  DEMO COMPLETE")
print("=" * 60)
print("All modules executed successfully (C++ kernel active).")
print("All plots saved to output/ directory.")
# plt.show()  # uncomment for interactive viewing
