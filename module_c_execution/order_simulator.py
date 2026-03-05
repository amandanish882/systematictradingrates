"""
Order execution simulator with yfinance data + synthetic fallback.
Backtests TWAP/VWAP/Adaptive strategies with slippage model.
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from dataclasses import dataclass

from module_c_execution.execution_scheduler import (
    TWAPScheduler, VWAPScheduler, AdaptiveScheduler, ScheduleSlice
)
from module_c_execution.market_impact import TREASURY_FUTURES


FUTURES_TICKERS = {"ZT": "ZT=F", "ZF": "ZF=F", "ZN": "ZN=F", "ZB": "ZB=F"}


def fetch_futures_data(ticker: str = "ZN", period: str = "6mo",
                       interval: str = "1d") -> pd.DataFrame:
    yf_ticker = FUTURES_TICKERS.get(ticker, f"{ticker}=F")
    try:
        import yfinance as yf
        df = yf.download(yf_ticker, period=period, interval=interval, progress=False)
        if df is not None and len(df) > 20:
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.columns = ["open", "high", "low", "close", "volume"]
            return df
    except Exception:
        pass
    return _generate_synthetic_data(ticker, n_days=130)


def _generate_synthetic_data(ticker: str = "ZN", n_days: int = 130) -> pd.DataFrame:
    spec = TREASURY_FUTURES.get(ticker, TREASURY_FUTURES["ZN"])
    np.random.seed(42)
    base_prices = {"ZT": 104.0, "ZF": 108.0, "ZN": 110.0, "ZB": 118.0}
    p0 = base_prices.get(ticker, 110.0)
    daily_vol = spec["daily_vol_bps"] / 1e4 * p0
    returns = np.random.normal(0, daily_vol, n_days)
    close = p0 + np.cumsum(returns)
    dates = pd.bdate_range(end=pd.Timestamp.now(), periods=n_days)
    intraday_range = daily_vol * 1.5
    df = pd.DataFrame({
        "open": close + np.random.uniform(-0.5, 0.5, n_days) * intraday_range,
        "high": close + np.abs(np.random.normal(0, intraday_range, n_days)),
        "low": close - np.abs(np.random.normal(0, intraday_range, n_days)),
        "close": close,
        "volume": np.random.poisson(spec["avg_daily_volume"], n_days),
    }, index=dates)
    return df


@dataclass
class SimulationResult:
    strategy: str
    ticker: str
    num_contracts: int
    arrival_price: float
    avg_fill_price: float
    slippage_bps: float
    total_cost_usd: float
    vwap_price: float
    implementation_shortfall_bps: float


class OrderSimulator:
    """Simulates order execution across time slices with slippage model."""

    def __init__(self, volatility_mult: float = 0.5, participation_impact: float = 0.1):
        self.volatility_mult = volatility_mult
        self.participation_impact = participation_impact

    def simulate(self, schedule: List[ScheduleSlice], price_data: pd.DataFrame,
                 ticker: str = "ZN", total_contracts: int = 100) -> SimulationResult:
        spec = TREASURY_FUTURES.get(ticker, TREASURY_FUTURES["ZN"])
        n_slices = len(schedule)
        if len(price_data) < n_slices:
            price_data = _generate_synthetic_data(ticker, n_days=max(n_slices + 10, 130))
        recent = price_data.iloc[-n_slices - 1:]
        arrival_price = float(recent["close"].iloc[0])
        daily_vol = spec["daily_vol_bps"] / 1e4 * arrival_price
        fills = []
        for i, sl in enumerate(schedule):
            if sl.quantity == 0:
                continue
            idx = min(i + 1, len(recent) - 1)
            mid = float(recent["close"].iloc[idx])
            vol_slip = self.volatility_mult * daily_vol * np.random.randn() / np.sqrt(n_slices)
            adv = spec["avg_daily_volume"] / n_slices
            part_rate = sl.quantity / max(adv, 1)
            impact_slip = self.participation_impact * part_rate * daily_vol
            fill_price = mid + vol_slip + impact_slip
            fills.extend([fill_price] * sl.quantity)

        if not fills:
            return SimulationResult(
                strategy="", ticker=ticker, num_contracts=total_contracts,
                arrival_price=arrival_price, avg_fill_price=arrival_price,
                slippage_bps=0, total_cost_usd=0, vwap_price=arrival_price,
                implementation_shortfall_bps=0,
            )

        avg_fill = np.mean(fills)
        slippage_bps = (avg_fill - arrival_price) / arrival_price * 1e4
        total_cost = (avg_fill - arrival_price) * total_contracts * spec["contract_size"]
        vwap_price = float(recent["close"].iloc[1:n_slices + 1].mean())
        is_bps = (avg_fill - arrival_price) / arrival_price * 1e4

        return SimulationResult(
            strategy="",
            ticker=ticker,
            num_contracts=total_contracts,
            arrival_price=round(arrival_price, 6),
            avg_fill_price=round(avg_fill, 6),
            slippage_bps=round(slippage_bps, 4),
            total_cost_usd=round(total_cost, 2),
            vwap_price=round(vwap_price, 6),
            implementation_shortfall_bps=round(is_bps, 4),
        )

    def backtest_strategies(self, ticker: str = "ZN", num_contracts: int = 100,
                            kappa: float = 1.5, n_sims: int = 50) -> Dict[str, Dict]:
        price_data = fetch_futures_data(ticker)
        strategies = {
            "TWAP": TWAPScheduler(n_slices=13),
            "VWAP": VWAPScheduler(),
            "Adaptive": AdaptiveScheduler(kappa=kappa, n_slices=13),
        }
        results = {}
        for name, sched_cls in strategies.items():
            slippages = []
            for _ in range(n_sims):
                schedule = sched_cls.schedule(num_contracts)
                sim = self.simulate(schedule, price_data, ticker, num_contracts)
                sim.strategy = name
                slippages.append(sim.slippage_bps)
            results[name] = {
                "mean_slippage_bps": round(np.mean(slippages), 4),
                "std_slippage_bps": round(np.std(slippages), 4),
                "median_slippage_bps": round(np.median(slippages), 4),
                "p95_slippage_bps": round(np.percentile(slippages, 95), 4),
            }
        return results
