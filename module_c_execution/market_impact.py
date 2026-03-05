"""
Almgren-Chriss market impact model for Treasury futures execution.
"""
import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass, field


TREASURY_FUTURES = {
    "ZT": {"name": "2-Year T-Note", "tenor": 2, "tick_size": 1/128, "contract_size": 200_000,
            "avg_daily_volume": 800_000, "daily_vol_bps": 4.5},
    "ZF": {"name": "5-Year T-Note", "tenor": 5, "tick_size": 1/128, "contract_size": 100_000,
            "avg_daily_volume": 600_000, "daily_vol_bps": 7.0},
    "ZN": {"name": "10-Year T-Note", "tenor": 10, "tick_size": 1/64, "contract_size": 100_000,
            "avg_daily_volume": 1_200_000, "daily_vol_bps": 9.5},
    "ZB": {"name": "30-Year T-Bond", "tenor": 30, "tick_size": 1/32, "contract_size": 100_000,
            "avg_daily_volume": 350_000, "daily_vol_bps": 15.0},
}


@dataclass
class ImpactResult:
    permanent_cost_bps: float
    temporary_cost_bps: float
    total_cost_bps: float
    optimal_horizon_minutes: float
    participation_rate: float
    num_contracts: int
    ticker: str


class AlmgrenChrissModel:
    """Almgren-Chriss optimal execution with permanent + temporary impact.

    Parameters
    ----------
    gamma : float
        Permanent impact coefficient (price moves per contract).
    eta : float
        Temporary impact coefficient (cost per unit execution rate).
    sigma_scale : float
        Annualized vol scaling factor.
    risk_aversion : float
        Lambda in the Almgren-Chriss objective.
    """

    def __init__(self, gamma: float = 1e-6, eta: float = 2.5e-4,
                 sigma_scale: float = 1.0, risk_aversion: float = 1e-6):
        self.gamma = gamma
        self.eta = eta
        self.sigma_scale = sigma_scale
        self.risk_aversion = risk_aversion

    def total_cost(self, num_contracts: int, daily_volume: int,
                   daily_vol_bps: float, horizon_minutes: float = 60.0) -> Dict[str, float]:
        participation = num_contracts / (daily_volume * horizon_minutes / 390.0) if daily_volume > 0 else 1.0
        participation = min(participation, 1.0)
        sigma = daily_vol_bps * self.sigma_scale / 100.0
        permanent = self.gamma * num_contracts * 1e4
        temporary = self.eta * (num_contracts / max(horizon_minutes, 1.0)) * 1e4
        timing_risk = 0.5 * sigma * np.sqrt(horizon_minutes / 390.0) * 1e4
        return {
            "permanent_bps": round(permanent, 4),
            "temporary_bps": round(temporary, 4),
            "timing_risk_bps": round(timing_risk, 4),
            "total_bps": round(permanent + temporary + timing_risk, 4),
            "participation_rate": round(participation, 4),
        }

    def optimal_execution_horizon(self, num_contracts: int, daily_volume: int,
                                  daily_vol_bps: float) -> float:
        sigma = daily_vol_bps * self.sigma_scale
        if self.risk_aversion < 1e-15 or sigma < 1e-15:
            return 60.0
        kappa = np.sqrt(self.risk_aversion * sigma**2 / self.eta) if self.eta > 0 else 1.0
        T_star = np.arccosh(1 + kappa * num_contracts / max(daily_volume, 1)) / kappa
        T_minutes = T_star * 390.0
        return float(np.clip(T_minutes, 5.0, 390.0))

    def impact_curve(self, num_contracts: int, daily_volume: int,
                     daily_vol_bps: float, n_points: int = 20) -> Dict[str, list]:
        horizons = np.linspace(5, 390, n_points)
        costs = []
        for h in horizons:
            c = self.total_cost(num_contracts, daily_volume, daily_vol_bps, h)
            costs.append(c["total_bps"])
        return {"horizon_minutes": horizons.tolist(), "total_cost_bps": costs}

    def cost_for_futures(self, ticker: str, num_contracts: int,
                         horizon_minutes: Optional[float] = None) -> ImpactResult:
        spec = TREASURY_FUTURES.get(ticker)
        if spec is None:
            raise ValueError(f"Unknown ticker {ticker}. Choose from {list(TREASURY_FUTURES.keys())}")
        adv = spec["avg_daily_volume"]
        vol = spec["daily_vol_bps"]
        if horizon_minutes is None:
            horizon_minutes = self.optimal_execution_horizon(num_contracts, adv, vol)
        costs = self.total_cost(num_contracts, adv, vol, horizon_minutes)
        return ImpactResult(
            permanent_cost_bps=costs["permanent_bps"],
            temporary_cost_bps=costs["temporary_bps"],
            total_cost_bps=costs["total_bps"],
            optimal_horizon_minutes=round(horizon_minutes, 1),
            participation_rate=costs["participation_rate"],
            num_contracts=num_contracts,
            ticker=ticker,
        )
