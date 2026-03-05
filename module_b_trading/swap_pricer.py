"""
Swap pricer: values interest rate swaps against a bootstrapped discount curve.

Computes present values of fixed and floating legs, par swap rates, and
generates detailed cashflow schedules for vanilla fixed-vs-float IRS.

Mathematical Foundation
-----------------------
Fixed leg PV:
    PV_fixed = N * S * sum(alpha_i * D(t_i))  for i = 1..n_fixed
    where S is the fixed coupon, alpha_i is the day count fraction for
    the i-th period, and D(t_i) is the discount factor at payment date t_i.

Float leg PV:
    PV_float = N * sum(f(t_{j-1}, t_j) * alpha_j * D(t_j))  for j = 1..n_float
    where the forward rate is derived from discount factors:
        f(t1, t2) = (D(t1) / D(t2) - 1) / alpha

Par swap rate:
    S_par = (1 - D(T)) / A(T)
    where A(T) = sum(alpha_i * D(t_i)) is the fixed-leg annuity factor.

NPV direction convention:
    receive_fixed: NPV = PV_fixed - PV_float
    pay_fixed:     NPV = PV_float - PV_fixed
"""

import sys
import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup for cross-module imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module_a_curves.curve_bootstrapper import DiscountCurve, DayCountConvention

import pricing_kernel as _cpp

logger = logging.getLogger(__name__)

# Standard tenors used for par curve output
_DEFAULT_PAR_TENORS: List[int] = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30]


# ---------------------------------------------------------------------------
# Swap specification
# ---------------------------------------------------------------------------
@dataclass
class SwapSpec:
    """Specification for a vanilla fixed-vs-float interest rate swap.

    Parameters
    ----------
    notional : float
        Trade notional in currency units (e.g. 10_000_000 for USD 10MM).
    fixed_rate : float
        Fixed coupon rate, expressed as a decimal (e.g. 0.04 = 4%).
    maturity_years : float
        Swap maturity in years from the valuation date.
    fixed_frequency : int
        Number of fixed-leg payments per year (default 2 = semi-annual).
    float_frequency : int
        Number of floating-leg payments per year (default 4 = quarterly).
    fixed_daycount : DayCountConvention
        Day count convention for the fixed leg (default 30/360).
    float_daycount : DayCountConvention
        Day count convention for the floating leg (default ACT/360).
    direction : str
        Trade direction from the perspective of the pricer:
        'receive_fixed' or 'pay_fixed'.

    Examples
    --------
    >>> spec = SwapSpec(
    ...     notional=10_000_000,
    ...     fixed_rate=0.04,
    ...     maturity_years=5,
    ...     direction="receive_fixed",
    ... )
    """

    notional: float
    fixed_rate: float
    maturity_years: float
    fixed_frequency: int = 2
    float_frequency: int = 4
    fixed_daycount: DayCountConvention = DayCountConvention.THIRTY_360
    float_daycount: DayCountConvention = DayCountConvention.ACT_360
    direction: str = "receive_fixed"

    def __post_init__(self) -> None:
        """Validate inputs after initialization."""
        if self.notional <= 0:
            raise ValueError(f"Notional must be positive, got {self.notional}")
        if self.maturity_years <= 0:
            raise ValueError(
                f"Maturity must be positive, got {self.maturity_years}"
            )
        if self.fixed_frequency < 1:
            raise ValueError(
                f"Fixed frequency must be >= 1, got {self.fixed_frequency}"
            )
        if self.float_frequency < 1:
            raise ValueError(
                f"Float frequency must be >= 1, got {self.float_frequency}"
            )
        valid_directions = ("receive_fixed", "pay_fixed")
        if self.direction not in valid_directions:
            raise ValueError(
                f"Direction must be one of {valid_directions}, "
                f"got '{self.direction}'"
            )

    def __repr__(self) -> str:
        direction_label = "RCV" if self.direction == "receive_fixed" else "PAY"
        return (
            f"SwapSpec({direction_label} {self.fixed_rate:.4%} "
            f"{self.maturity_years}Y, "
            f"N={self.notional:,.0f})"
        )


# ---------------------------------------------------------------------------
# Day count fraction helpers
# ---------------------------------------------------------------------------
def _day_count_fraction(
    period_years: float, convention: DayCountConvention
) -> float:
    """Compute the day count fraction (alpha) for a payment period.

    Parameters
    ----------
    period_years : float
        Length of the accrual period in years (e.g. 0.5 for semi-annual).
    convention : DayCountConvention
        The day count convention to apply.

    Returns
    -------
    float
        The accrual fraction alpha.

    Notes
    -----
    - 30/360:   alpha = period_years  (each 30-day month; year = 360 days)
    - ACT/360:  alpha = period_years * 365 / 360
    - ACT/365:  alpha = period_years
    - ACT/ACT:  alpha = period_years
    """
    if convention == DayCountConvention.THIRTY_360:
        return period_years
    if convention == DayCountConvention.ACT_360:
        return period_years * 365.0 / 360.0
    # ACT/365 and ACT/ACT both use actual year fraction directly
    return period_years


def _generate_payment_times(
    maturity_years: float, frequency: int
) -> np.ndarray:
    """Generate an array of payment times for a leg of the swap.

    Payment dates are evenly spaced at intervals of 1/frequency years,
    ending at the maturity date.

    Parameters
    ----------
    maturity_years : float
        Swap maturity in years.
    frequency : int
        Number of payments per year.

    Returns
    -------
    np.ndarray
        Array of payment times in years.
    """
    n_periods = max(1, int(round(maturity_years * frequency)))
    dt = maturity_years / n_periods
    return np.array([(i + 1) * dt for i in range(n_periods)])


# ---------------------------------------------------------------------------
# Swap pricer
# ---------------------------------------------------------------------------
class SwapPricer:
    """Prices vanilla interest rate swaps using a discount factor curve.

    The pricer values both fixed and floating legs of an IRS by projecting
    forward rates from the discount curve and discounting all cashflows
    back to the valuation date.

    Parameters
    ----------
    curve : DiscountCurve
        The discount curve used for both projection and discounting.
        In a single-curve framework, the same curve serves both purposes.

    Examples
    --------
    >>> pricer = SwapPricer(curve)
    >>> spec = SwapSpec(10_000_000, 0.04, 5, direction="receive_fixed")
    >>> npv = pricer.price(spec)
    >>> par = pricer.par_rate(5)
    """

    def __init__(self, curve: DiscountCurve) -> None:
        if curve is None:
            raise ValueError("DiscountCurve must not be None")
        self._curve = curve
        # Build C++ curve and pricer for delegation
        self._cpp_curve = _cpp.DiscountCurve(
            curve.times.tolist(), curve.discount_factors.tolist()
        )
        self._cpp_pricer = _cpp.SwapPricer(self._cpp_curve)
        logger.info("SwapPricer initialised with %s (C++ kernel)", curve)

    @staticmethod
    def _to_cpp_swap(swap: SwapSpec) -> _cpp.SwapSpec:
        """Convert Python SwapSpec to C++ SwapSpec."""
        dc_map = {
            DayCountConvention.ACT_360: 0,
            DayCountConvention.ACT_365: 1,
            DayCountConvention.THIRTY_360: 2,
            DayCountConvention.ACT_ACT: 1,
        }
        return _cpp.SwapSpec(
            notional=swap.notional,
            fixed_rate=swap.fixed_rate,
            maturity_years=swap.maturity_years,
            fixed_frequency=swap.fixed_frequency,
            float_frequency=swap.float_frequency,
            fixed_daycount=dc_map.get(swap.fixed_daycount, 2),
            float_daycount=dc_map.get(swap.float_daycount, 0),
            direction=swap.direction,
        )

    # ------------------------------------------------------------------
    # Core pricing (delegated to C++ kernel)
    # ------------------------------------------------------------------
    def price(self, swap: SwapSpec) -> float:
        """Compute the net present value (NPV) of a swap via C++ kernel."""
        cpp_swap = self._to_cpp_swap(swap)
        npv = self._cpp_pricer.price(cpp_swap)
        logger.debug("price | %s | npv=%.2f (C++)", swap, npv)
        return npv

    def fixed_leg_pv(self, swap: SwapSpec) -> float:
        """Present value of the fixed leg via C++ kernel."""
        cpp_swap = self._to_cpp_swap(swap)
        return self._cpp_pricer.fixed_leg_pv(cpp_swap)

    def float_leg_pv(self, swap: SwapSpec) -> float:
        """Present value of the floating leg via C++ kernel."""
        cpp_swap = self._to_cpp_swap(swap)
        return self._cpp_pricer.float_leg_pv(cpp_swap)

    # ------------------------------------------------------------------
    # Par rate (delegated to C++ kernel)
    # ------------------------------------------------------------------
    def par_rate(self, maturity: float, frequency: int = 2) -> float:
        """Compute the par swap rate for a given maturity via C++ kernel."""
        par = self._cpp_pricer.par_rate(maturity, frequency)
        logger.debug("par_rate | T=%.2f | par=%.6f (C++)", maturity, par)
        return par

    # ------------------------------------------------------------------
    # Cashflow schedule
    # ------------------------------------------------------------------
    def cashflow_schedule(self, swap: SwapSpec) -> pd.DataFrame:
        """Build a detailed cashflow schedule for the swap.

        Returns a DataFrame showing fixed and floating cashflows at each
        period, along with discount factors and present values.

        Parameters
        ----------
        swap : SwapSpec
            The swap specification.

        Returns
        -------
        pd.DataFrame
            Columns: period, time, fixed_cf, float_cf, net_cf, df, pv.
            - fixed_cf / float_cf are undiscounted cashflows.
            - net_cf follows the swap direction convention.
            - pv is the present value of net_cf.
        """
        # Generate payment schedules for both legs
        fixed_times = _generate_payment_times(
            swap.maturity_years, swap.fixed_frequency
        )
        float_times = _generate_payment_times(
            swap.maturity_years, swap.float_frequency
        )

        # Fixed leg period length and alpha
        fixed_period = swap.maturity_years / len(fixed_times)
        fixed_alpha = _day_count_fraction(fixed_period, swap.fixed_daycount)

        # Float leg period length and alpha
        float_period = swap.maturity_years / len(float_times)
        float_alpha = _day_count_fraction(float_period, swap.float_daycount)

        # Merge all payment times into a unified schedule
        all_times = sorted(set(np.round(fixed_times, 10)) |
                           set(np.round(float_times, 10)))

        fixed_set = set(np.round(fixed_times, 10))
        float_set = set(np.round(float_times, 10))

        rows: List[dict] = []
        float_idx = 0  # tracks which float period we are in

        for period_num, t in enumerate(all_times, start=1):
            t_rounded = round(t, 10)

            # Fixed cashflow at this date
            fixed_cf = 0.0
            if t_rounded in fixed_set:
                fixed_cf = swap.notional * swap.fixed_rate * fixed_alpha

            # Float cashflow at this date
            float_cf = 0.0
            if t_rounded in float_set:
                # Find the previous float payment time
                idx = list(np.round(float_times, 10)).index(t_rounded)
                t_prev = float_times[idx - 1] if idx > 0 else 0.0
                df_prev = self._curve.df(t_prev)
                df_curr = self._curve.df(t)

                if df_curr > 0:
                    fwd = (df_prev / df_curr - 1.0) / float_alpha
                else:
                    fwd = 0.0
                float_cf = swap.notional * fwd * float_alpha

            # Net cashflow depends on direction
            if swap.direction == "receive_fixed":
                net_cf = fixed_cf - float_cf
            else:
                net_cf = float_cf - fixed_cf

            df_t = self._curve.df(t)
            pv = net_cf * df_t

            rows.append({
                "period": period_num,
                "time": round(t, 6),
                "fixed_cf": round(fixed_cf, 2),
                "float_cf": round(float_cf, 2),
                "net_cf": round(net_cf, 2),
                "df": round(df_t, 8),
                "pv": round(pv, 2),
            })

        schedule = pd.DataFrame(rows)
        logger.debug(
            "cashflow_schedule | %s | %d rows", swap, len(schedule)
        )
        return schedule

    # ------------------------------------------------------------------
    # Par curve
    # ------------------------------------------------------------------
    def par_curve(
        self, tenors: Optional[List[float]] = None
    ) -> pd.Series:
        """Compute par swap rates across a range of standard tenors.

        Parameters
        ----------
        tenors : list of float, optional
            Maturities at which to compute par rates.
            Default: [1, 2, 3, 5, 7, 10, 15, 20, 25, 30].

        Returns
        -------
        pd.Series
            Par swap rates indexed by tenor, named 'par_rate'.
        """
        if tenors is None:
            tenors = [float(t) for t in _DEFAULT_PAR_TENORS]

        # Filter tenors that exceed the curve's maximum extrapolation range
        max_t = self._curve.times[-1]
        valid_tenors = [t for t in tenors if t <= max_t * 1.1]

        if len(valid_tenors) < len(tenors):
            skipped = [t for t in tenors if t > max_t * 1.1]
            logger.warning(
                "Skipping tenors beyond curve range (max %.1fY): %s",
                max_t, skipped,
            )

        rates = [self.par_rate(t) for t in valid_tenors]
        result = pd.Series(rates, index=valid_tenors, name="par_rate")
        logger.info(
            "par_curve | %d tenors | range [%.4f, %.4f]",
            len(result),
            min(rates) if rates else 0,
            max(rates) if rates else 0,
        )
        return result

    def __repr__(self) -> str:
        return f"SwapPricer(curve={self._curve})"
