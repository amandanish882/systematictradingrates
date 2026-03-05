"""
Execution scheduling: TWAP, VWAP, and Adaptive (Almgren-Chriss sinh trajectory).
Designed for CME Treasury futures (ZT, ZF, ZN, ZB).
"""
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass


# U-shaped intraday volume profile for CME Treasury futures (30-min buckets, 08:20-15:00 CT)
_INTRADAY_VOLUME_PROFILE = np.array([
    0.12, 0.09, 0.07, 0.06, 0.05, 0.05, 0.05,
    0.06, 0.07, 0.08, 0.09, 0.10, 0.11
])
_INTRADAY_VOLUME_PROFILE = _INTRADAY_VOLUME_PROFILE / _INTRADAY_VOLUME_PROFILE.sum()


@dataclass
class ScheduleSlice:
    slice_index: int
    time_fraction: float
    quantity: int
    cumulative_quantity: int
    weight: float


class TWAPScheduler:
    """Time-Weighted Average Price: equal slices over horizon."""

    def __init__(self, n_slices: int = 13):
        self.n_slices = n_slices

    def schedule(self, total_contracts: int) -> List[ScheduleSlice]:
        base = total_contracts // self.n_slices
        remainder = total_contracts % self.n_slices
        slices = []
        cumulative = 0
        for i in range(self.n_slices):
            qty = base + (1 if i < remainder else 0)
            cumulative += qty
            slices.append(ScheduleSlice(
                slice_index=i,
                time_fraction=(i + 1) / self.n_slices,
                quantity=qty,
                cumulative_quantity=cumulative,
                weight=1.0 / self.n_slices,
            ))
        return slices


class VWAPScheduler:
    """Volume-Weighted Average Price: proportional to CME volume profile."""

    def __init__(self, volume_profile: Optional[np.ndarray] = None):
        self.profile = volume_profile if volume_profile is not None else _INTRADAY_VOLUME_PROFILE
        self.n_slices = len(self.profile)

    def schedule(self, total_contracts: int) -> List[ScheduleSlice]:
        raw = self.profile * total_contracts
        quantities = np.floor(raw).astype(int)
        remainder = total_contracts - quantities.sum()
        fracs = raw - quantities
        top_idx = np.argsort(-fracs)[:int(remainder)]
        quantities[top_idx] += 1
        slices = []
        cumulative = 0
        for i in range(self.n_slices):
            qty = int(quantities[i])
            cumulative += qty
            slices.append(ScheduleSlice(
                slice_index=i,
                time_fraction=(i + 1) / self.n_slices,
                quantity=qty,
                cumulative_quantity=cumulative,
                weight=float(self.profile[i]),
            ))
        return slices


class AdaptiveScheduler:
    """Almgren-Chriss optimal trajectory: sinh-based urgency schedule.

    kappa controls urgency: higher = more front-loaded execution.
    """

    def __init__(self, kappa: float = 1.0, n_slices: int = 13):
        self.kappa = kappa
        self.n_slices = n_slices

    def _trajectory(self, n: int) -> np.ndarray:
        t = np.linspace(0, 1, n + 1)
        if abs(self.kappa) < 1e-6:
            return t
        remaining = np.sinh(self.kappa * (1 - t)) / np.sinh(self.kappa)
        executed = 1 - remaining
        return executed

    def schedule(self, total_contracts: int) -> List[ScheduleSlice]:
        traj = self._trajectory(self.n_slices)
        cum_frac = traj[1:]
        quantities = np.diff(np.round(traj * total_contracts)).astype(int)
        diff = total_contracts - quantities.sum()
        if diff != 0:
            quantities[-1] += diff
        slices = []
        cumulative = 0
        for i in range(self.n_slices):
            qty = int(quantities[i])
            cumulative += qty
            slices.append(ScheduleSlice(
                slice_index=i,
                time_fraction=float(cum_frac[i]),
                quantity=qty,
                cumulative_quantity=cumulative,
                weight=float(quantities[i]) / max(total_contracts, 1),
            ))
        return slices


def compare_strategies(total_contracts: int, kappa: float = 1.5) -> Dict[str, List[ScheduleSlice]]:
    return {
        "TWAP": TWAPScheduler(n_slices=13).schedule(total_contracts),
        "VWAP": VWAPScheduler().schedule(total_contracts),
        "Adaptive": AdaptiveScheduler(kappa=kappa, n_slices=13).schedule(total_contracts),
    }
