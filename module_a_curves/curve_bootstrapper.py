"""
Curve bootstrapper: constructs a discount factor curve from market instruments.

Takes a set of market instruments (deposits, swaps) and produces a discount
factor curve D(t) such that each instrument reprices to its market quote.

Mathematical Foundation
-----------------------
For deposits (short end, t <= 1Y):
    D(t) = 1 / (1 + r * alpha)
    where alpha is the day count fraction (ACT/360 for USD money market).

For swaps (long end, t > 1Y):
    D(t_n) = (1 - S_n * sum(alpha_j * D(t_j))) / (1 + S_n * alpha_n)
    Solved sequentially: each new maturity uses previously bootstrapped DFs.
"""

import logging
from enum import Enum
from typing import List, Optional

import numpy as np
import pandas as pd

from .interpolation import LogLinearInterpolator, MonotoneConvexInterpolator

logger = logging.getLogger(__name__)

# C++ kernel is required — ensure local debug build is found first
import sys as _sys, pathlib as _pl
_cpp_dir = str(_pl.Path(__file__).resolve().parent.parent / "shared" / "cpp_kernel")
if _cpp_dir not in _sys.path:
    _sys.path.insert(0, _cpp_dir)
import pricing_kernel as _cpp


class DayCountConvention(Enum):
    """Day count conventions used in rates markets."""
    ACT_360 = "ACT/360"
    ACT_365 = "ACT/365"
    THIRTY_360 = "30/360"
    ACT_ACT = "ACT/ACT"


class InstrumentType(Enum):
    """Types of instruments used in curve construction."""
    DEPOSIT = "deposit"
    FRA = "fra"
    FUTURE = "future"
    SWAP = "swap"


class CurveInstrument:
    """A market instrument used in curve construction.

    Parameters
    ----------
    instrument_type : type of instrument (deposit, swap, etc.)
    maturity_years : tenor in years from valuation date
    rate : market quote (annualized, decimal, e.g. 0.05 = 5%)
    day_count : day count convention
    payment_frequency : payments per year (for swaps, default 2 = semi-annual)
    start_years : forward start in years (for FRAs)
    """

    def __init__(
        self,
        instrument_type: InstrumentType,
        maturity_years: float,
        rate: float,
        day_count: DayCountConvention = DayCountConvention.ACT_360,
        payment_frequency: int = 2,
        start_years: float = 0.0,
    ):
        self.instrument_type = instrument_type
        self.maturity_years = maturity_years
        self.rate = rate
        self.day_count = day_count
        self.payment_frequency = payment_frequency
        self.start_years = start_years

    def __repr__(self) -> str:
        return (
            f"CurveInstrument({self.instrument_type.value}, "
            f"T={self.maturity_years:.2f}Y, r={self.rate:.4f})"
        )


class DiscountCurve:
    """A discount factor curve: the core object flowing through the system.

    Stores (time, discount_factor) pairs with interpolation, and provides
    methods to extract zero rates, forward rates, and instantaneous forwards.

    Parameters
    ----------
    times : times in years from valuation date
    discount_factors : D(t) values at each time
    valuation_date : YYYY-MM-DD string
    interpolation_method : 'log_linear' or 'monotone_convex'
    """

    def __init__(
        self,
        times: np.ndarray,
        discount_factors: np.ndarray,
        valuation_date: str = "2024-12-31",
        interpolation_method: str = "log_linear",
    ):
        self.times = np.asarray(times, dtype=float)
        self.discount_factors = np.asarray(discount_factors, dtype=float)
        self.valuation_date = valuation_date
        self.interpolation_method = interpolation_method

        # Build interpolator
        if interpolation_method == "monotone_convex":
            self._interp = MonotoneConvexInterpolator(self.times, self.discount_factors)
        else:
            self._interp = LogLinearInterpolator(self.times, self.discount_factors)

    def df(self, t: float) -> float:
        """Interpolated discount factor at arbitrary time t."""
        return self._interp(t)

    def df_array(self, t_array: np.ndarray) -> np.ndarray:
        """Vectorized discount factor computation."""
        return np.array([self.df(t) for t in t_array])

    def zero_rate(self, t: float) -> float:
        """Continuously compounded zero rate: r(t) = -ln(D(t)) / t."""
        if t <= 0:
            return self.zero_rate(1 / 365)
        d = self.df(t)
        if d <= 0:
            return 0.0
        return -np.log(d) / t

    def forward_rate(self, t1: float, t2: float) -> float:
        """Forward rate between t1 and t2.

        f(t1, t2) = (ln(D(t1)) - ln(D(t2))) / (t2 - t1)
        """
        if abs(t2 - t1) < 1e-10:
            return self.instantaneous_forward(t1)
        d1 = self.df(t1)
        d2 = self.df(t2)
        if d1 <= 0 or d2 <= 0:
            return 0.0
        return (np.log(d1) - np.log(d2)) / (t2 - t1)

    def instantaneous_forward(self, t: float, dt: float = 1 / 365) -> float:
        """Instantaneous forward rate: f(t) = -d/dt ln(D(t))."""
        return self._interp.forward(t, dt)

    def zero_curve(
        self, tenors: Optional[np.ndarray] = None
    ) -> pd.Series:
        """Return zero rates at given tenors (or standard tenors)."""
        if tenors is None:
            tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30])
        tenors = tenors[tenors <= self.times[-1] * 1.1]
        rates = [self.zero_rate(t) for t in tenors]
        return pd.Series(rates, index=tenors, name="zero_rate")

    def forward_curve(
        self,
        tenors: Optional[np.ndarray] = None,
        dt: float = 1 / 365,
    ) -> pd.Series:
        """Return instantaneous forward rates at given tenors."""
        if tenors is None:
            tenors = np.linspace(0.01, self.times[-1], 500)
        fwds = [self.instantaneous_forward(t, dt) for t in tenors]
        return pd.Series(fwds, index=tenors, name="forward_rate")

    def par_rate(self, maturity: float, frequency: int = 2) -> float:
        """Par swap rate for a given maturity.

        S = (1 - D(T)) / sum(alpha_i * D(t_i))
        """
        n_periods = int(maturity * frequency)
        if n_periods < 1:
            n_periods = 1
        dt = maturity / n_periods
        payment_times = np.array([(i + 1) * dt for i in range(n_periods)])
        alpha = 1.0 / frequency  # simplified day count fraction
        annuity = sum(alpha * self.df(t) for t in payment_times)
        if annuity <= 0:
            return 0.0
        return (1.0 - self.df(maturity)) / annuity

    def shift(self, shift_bps: float) -> "DiscountCurve":
        """Return a new curve with all zero rates shifted by shift_bps."""
        shift = shift_bps / 10000.0
        new_dfs = np.array([
            np.exp(-(self.zero_rate(t) + shift) * t) if t > 0 else 1.0
            for t in self.times
        ])
        return DiscountCurve(
            self.times, new_dfs, self.valuation_date, self.interpolation_method
        )

    def __repr__(self) -> str:
        return (
            f"DiscountCurve(val_date={self.valuation_date}, "
            f"nodes={len(self.times)}, "
            f"max_T={self.times[-1]:.1f}Y, "
            f"method={self.interpolation_method})"
        )


class CurveBootstrapper:
    """Bootstraps a discount curve from market instruments using the C++ kernel.

    Delegates all heavy computation to the C++ pricing_kernel for performance.

    Parameters
    ----------
    interpolation_method : 'log_linear' or 'monotone_convex'
    """

    def __init__(
        self,
        interpolation_method: str = "log_linear",
        **kwargs,
    ):
        self.interpolation_method = interpolation_method

    @staticmethod
    def _to_cpp_instruments(instruments) -> List[_cpp.CurveInstrument]:
        """Convert Python CurveInstrument or dict list to C++ CurveInstrument list."""
        dc_str_map = {
            "ACT/360": 0, "ACT/365": 1, "30/360": 2, "ACT/ACT": 1,
        }
        dc_enum_map = {
            DayCountConvention.ACT_360: 0,
            DayCountConvention.ACT_365: 1,
            DayCountConvention.THIRTY_360: 2,
            DayCountConvention.ACT_ACT: 1,
        }
        cpp_instruments = []
        for inst in instruments:
            cpp_inst = _cpp.CurveInstrument()
            if isinstance(inst, dict):
                cpp_inst.instrument_type = 0 if inst["type"] == "deposit" else 1
                cpp_inst.maturity_years = inst["maturity_years"]
                cpp_inst.rate = inst["rate"]
                cpp_inst.day_count = dc_str_map.get(inst.get("day_count", "ACT/360"), 0)
                cpp_inst.payment_frequency = inst.get("payment_frequency", 2)
            else:
                cpp_inst.instrument_type = (
                    0 if inst.instrument_type == InstrumentType.DEPOSIT else 1
                )
                cpp_inst.maturity_years = inst.maturity_years
                cpp_inst.rate = inst.rate
                cpp_inst.day_count = dc_enum_map.get(inst.day_count, 0)
                cpp_inst.payment_frequency = inst.payment_frequency
            cpp_instruments.append(cpp_inst)
        return cpp_instruments

    def bootstrap(
        self,
        instruments: List[CurveInstrument],
        valuation_date: str = "2024-12-31",
    ) -> DiscountCurve:
        """Bootstrap a discount curve from market instruments via C++ kernel.

        Parameters
        ----------
        instruments : list of CurveInstrument objects
        valuation_date : YYYY-MM-DD

        Returns
        -------
        DiscountCurve with interpolated discount factors
        """
        if not instruments:
            raise ValueError("No instruments provided for bootstrapping")

        cpp_instruments = self._to_cpp_instruments(instruments)
        cpp_curve = _cpp.bootstrap_curve(cpp_instruments)

        times = np.array(cpp_curve.times())
        dfs = np.array(cpp_curve.discount_factors())

        logger.info(
            "C++ bootstrap complete: %d nodes, max_T=%.1fY",
            len(times), times[-1],
        )

        return DiscountCurve(
            times, dfs, valuation_date, self.interpolation_method,
        )

    def validate(
        self,
        curve: DiscountCurve,
        instruments: List[CurveInstrument],
    ) -> pd.DataFrame:
        """Reprice all input instruments using the C++ kernel.

        Returns DataFrame with columns:
        [instrument, tenor, market_rate, model_rate, error_bps]
        All errors should be < 0.01 bps for a correct bootstrap.
        """
        cpp_instruments = self._to_cpp_instruments(instruments)
        cpp_curve = _cpp.DiscountCurve(
            curve.times.tolist(), curve.discount_factors.tolist()
        )
        errors_bps = _cpp.validate_curve(cpp_curve, cpp_instruments)

        results = []
        for inst, err in zip(instruments, errors_bps):
            if isinstance(inst, dict):
                inst_type = inst["type"]
                tenor = inst["maturity_years"]
                rate = inst["rate"]
            else:
                inst_type = inst.instrument_type.value
                tenor = inst.maturity_years
                rate = inst.rate
            results.append({
                "instrument": inst_type,
                "tenor": tenor,
                "market_rate": rate,
                "model_rate": rate + err / 10000.0,
                "error_bps": err,
            })

        return pd.DataFrame(results)


def build_curve_from_market_data(
    date: Optional[str] = None,
    interpolation_method: str = "log_linear",
    fred_api_key: Optional[str] = None,
) -> DiscountCurve:
    """Convenience function: fetch data and bootstrap a curve in one call.

    Parameters
    ----------
    date : valuation date (default: fallback snapshot date)
    interpolation_method : 'log_linear' or 'monotone_convex'
    fred_api_key : optional FRED API key

    Returns
    -------
    DiscountCurve bootstrapped from market data
    """
    from .data_loader import RatesDataLoader

    loader = RatesDataLoader(fred_api_key=fred_api_key)
    raw_instruments = loader.get_instruments_for_date(date)

    instruments = []
    for raw in raw_instruments:
        inst_type = InstrumentType(raw["type"])
        dc = DayCountConvention(raw["day_count"])
        instruments.append(
            CurveInstrument(
                instrument_type=inst_type,
                maturity_years=raw["maturity_years"],
                rate=raw["rate"],
                day_count=dc,
                payment_frequency=raw.get("payment_frequency", 2),
            )
        )

    bootstrapper = CurveBootstrapper(interpolation_method=interpolation_method)
    val_date = date or "2024-12-31"
    return bootstrapper.bootstrap(instruments, val_date)
