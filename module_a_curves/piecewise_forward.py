"""
Piecewise Constant Forward Rate Model (Meeting-Date OIS Curve).

Models the overnight forward rate as a step function with discontinuities
at central bank (FOMC) meeting dates. Between meetings, the overnight rate
is approximately constant; at meetings, it jumps to a new level.

This is the standard approach for constructing short-end OIS curves at major
dealers. Also known as:
  - Monetary Policy Curve
  - Meeting-Date Constrained OIS Bootstrap
  - Turn Model (dealer terminology)
  - "Jumpy Curve" (vs "Smooth Curve")

References
----------
- Ametrano & Bianchetti (2009): multi-curve bootstrapping framework
- Henrard (2014): multi-curve interest rate modeling

Mathematical Foundation
-----------------------
f(t) = r_i  for t in [T_{i-1}, T_i)
where T_i are FOMC meeting dates, r_i are calibrated rate levels.

D(t) = exp(-integral_0^t f(s) ds) = exp(-sum r_j * delta_j)
"""

import datetime
import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .curve_bootstrapper import CurveInstrument, DiscountCurve

logger = logging.getLogger(__name__)


class PiecewiseConstantForwardCurve:
    """Piecewise constant forward rate model with steps at FOMC dates.

    Parameters
    ----------
    fomc_dates : list of FOMC meeting dates (datetime.date or 'YYYY-MM-DD')
    base_curve : smooth DiscountCurve used to extract initial rate structure
    valuation_date : curve valuation date
    """

    def __init__(
        self,
        fomc_dates: List,
        base_curve: DiscountCurve,
        valuation_date: Optional[str] = None,
    ):
        self.valuation_date = valuation_date or base_curve.valuation_date
        self.base_curve = base_curve
        val = self._to_date(self.valuation_date)

        # Convert FOMC dates to year fractions from valuation date
        self.fomc_dates_raw = [self._to_date(d) for d in fomc_dates]
        # Keep only future dates
        self.fomc_dates_raw = sorted(
            [d for d in self.fomc_dates_raw if d > val]
        )

        # Time grid: [0, T_1, T_2, ..., T_N]
        self.meeting_times = np.array(
            [(d - val).days / 365.25 for d in self.fomc_dates_raw]
        )

        # Build interval boundaries: [0, T_1, T_2, ..., T_N, T_max]
        self.boundaries = np.concatenate([[0.0], self.meeting_times])
        if len(self.meeting_times) > 0:
            # Extend to max of base curve
            max_t = max(self.base_curve.times[-1], self.meeting_times[-1] + 0.5)
            self.boundaries = np.concatenate([self.boundaries, [max_t]])

        # Extract initial rate levels from base curve
        self.rate_levels = self._extract_initial_rates()
        self._curve = None

    def extract_meeting_implied_rates(self) -> pd.DataFrame:
        """Extract implied overnight rate for each inter-meeting period.

        Returns DataFrame with columns:
        [meeting_date, time_years, rate_level, step_bps,
         cumulative_change_bps, implied_probability_25bp]
        """
        rows = []
        prev_rate = self.rate_levels[0] if len(self.rate_levels) > 0 else 0
        cumulative = 0.0

        for i, (date, t) in enumerate(
            zip(self.fomc_dates_raw, self.meeting_times)
        ):
            if i + 1 < len(self.rate_levels):
                rate_after = self.rate_levels[i + 1]
            else:
                rate_after = self.rate_levels[-1]

            rate_before = self.rate_levels[i] if i < len(self.rate_levels) else prev_rate
            step = (rate_after - rate_before) * 10000  # bps
            cumulative += step

            # Implied probability of a 25bp move (hike or cut)
            implied_prob = abs(step) / 25.0 if abs(step) < 25 else 1.0

            rows.append({
                "meeting_date": date,
                "time_years": t,
                "rate_level": rate_after,
                "step_bps": step,
                "cumulative_change_bps": cumulative,
                "implied_probability_25bp": implied_prob,
            })
            prev_rate = rate_after

        return pd.DataFrame(rows)

    def calibrate(self, market_instruments: List[CurveInstrument]) -> None:
        """Calibrate rate levels to reprice market instruments.

        Minimizes sum of squared repricing errors subject to the piecewise
        constant forward rate structure. Rate levels are the free parameters.
        """
        if len(market_instruments) == 0:
            return

        x0 = self.rate_levels.copy()

        def objective(rates):
            self.rate_levels = rates
            curve = self.build_curve()
            total_err = 0.0
            for inst in market_instruments:
                if inst.maturity_years > self.boundaries[-1]:
                    continue
                model_rate = curve.par_rate(
                    inst.maturity_years, inst.payment_frequency
                )
                total_err += (model_rate - inst.rate) ** 2
            return total_err * 1e8  # scale for optimizer

        result = minimize(
            objective,
            x0,
            method="Nelder-Mead",
            options={"maxiter": 5000, "xatol": 1e-10, "fatol": 1e-12},
        )

        self.rate_levels = result.x
        self._curve = None
        logger.info(
            "Calibrated piecewise forward curve: residual=%.2e", result.fun
        )

    def build_curve(self) -> DiscountCurve:
        """Construct a DiscountCurve from piecewise constant forwards.

        D(t) = exp(-sum_j r_j * (T_j - T_{j-1}) - r_k * (t - T_k))

        Returns a DiscountCurve with dense time grid for smooth interpolation.
        """
        # Build dense time grid (daily)
        max_t = self.boundaries[-1]
        n_points = max(int(max_t * 365), 100)
        t_dense = np.linspace(0, max_t, n_points)

        dfs = np.ones(n_points)
        for i, t in enumerate(t_dense):
            if t <= 0:
                continue
            dfs[i] = self._piecewise_df(t)

        self._curve = DiscountCurve(
            t_dense, dfs, self.valuation_date, "log_linear"
        )
        return self._curve

    def compare_smooth_vs_piecewise(self) -> dict:
        """Compare pricing using smooth vs piecewise constant curves.

        Returns dict with:
        - pricing_differences: DataFrame of instrument-level comparisons
        - forward_rate_comparison: DataFrame for plotting
        - max_difference_bps: worst case pricing difference
        """
        pw_curve = self.build_curve()
        t_grid = np.linspace(0.01, min(2.0, self.boundaries[-1]), 500)

        # Forward rates from both curves
        smooth_fwds = [self.base_curve.instantaneous_forward(t) for t in t_grid]
        pw_fwds = [self._piecewise_forward(t) for t in t_grid]

        fwd_comparison = pd.DataFrame({
            "time": t_grid,
            "smooth_forward": smooth_fwds,
            "piecewise_forward": pw_fwds,
            "difference_bps": [(p - s) * 10000 for s, p in zip(smooth_fwds, pw_fwds)],
        })

        # Par rate comparison at standard tenors
        tenors = [0.25, 0.5, 1.0, 2.0]
        tenors = [t for t in tenors if t <= self.boundaries[-1]]
        pricing_rows = []
        for tenor in tenors:
            smooth_par = self.base_curve.par_rate(tenor) * 100
            pw_par = pw_curve.par_rate(tenor) * 100
            pricing_rows.append({
                "tenor": tenor,
                "smooth_par_pct": smooth_par,
                "piecewise_par_pct": pw_par,
                "difference_bps": (pw_par - smooth_par) * 100,
            })

        pricing_df = pd.DataFrame(pricing_rows)
        max_diff = pricing_df["difference_bps"].abs().max() if len(pricing_df) > 0 else 0.0

        return {
            "pricing_differences": pricing_df,
            "forward_rate_comparison": fwd_comparison,
            "max_difference_bps": max_diff,
        }

    def plot_forward_rates(self, ax=None):
        """Visualize step-function forwards overlaid with smooth curve."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6))

        max_t = min(2.5, self.boundaries[-1])
        t_grid = np.linspace(0.01, max_t, 1000)

        # Smooth forward curve
        smooth_fwds = [self.base_curve.instantaneous_forward(t) * 100 for t in t_grid]
        ax.plot(t_grid, smooth_fwds, label="Smooth Forward", linewidth=1.5, alpha=0.7)

        # Piecewise constant forward curve (step function)
        pw_fwds = [self._piecewise_forward(t) * 100 for t in t_grid]
        ax.step(t_grid, pw_fwds, where="post", label="Piecewise Constant", linewidth=2)

        # Mark FOMC dates
        for t in self.meeting_times:
            if t <= max_t:
                ax.axvline(t, color="gray", linestyle="--", alpha=0.3, linewidth=0.8)

        ax.set_xlabel("Time (years)")
        ax.set_ylabel("Forward Rate (%)")
        ax.set_title("Smooth vs Piecewise Constant Forward Rates")
        ax.legend()
        ax.grid(True, alpha=0.3)

        return ax

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_initial_rates(self) -> np.ndarray:
        """Extract rate levels from the smooth base curve."""
        n_intervals = len(self.boundaries) - 1
        rates = np.zeros(n_intervals)
        for i in range(n_intervals):
            t1 = self.boundaries[i]
            t2 = self.boundaries[i + 1]
            # Average forward rate over the interval
            rates[i] = self.base_curve.forward_rate(max(t1, 1e-6), t2)
        return rates

    def _piecewise_df(self, t: float) -> float:
        """Discount factor from piecewise constant forwards.

        D(t) = exp(-sum r_j * delta_j)
        """
        if t <= 0:
            return 1.0

        integral = 0.0
        for i in range(len(self.boundaries) - 1):
            t_start = self.boundaries[i]
            t_end = self.boundaries[i + 1]

            if t <= t_start:
                break

            segment_end = min(t, t_end)
            segment_length = segment_end - t_start
            if segment_length > 0 and i < len(self.rate_levels):
                integral += self.rate_levels[i] * segment_length

            if t <= t_end:
                break

        return np.exp(-integral)

    def _piecewise_forward(self, t: float) -> float:
        """Piecewise constant forward rate at time t."""
        for i in range(len(self.boundaries) - 1):
            if self.boundaries[i] <= t < self.boundaries[i + 1]:
                if i < len(self.rate_levels):
                    return self.rate_levels[i]
        # Extrapolate flat
        return self.rate_levels[-1] if len(self.rate_levels) > 0 else 0.0

    @staticmethod
    def _to_date(d) -> datetime.date:
        if isinstance(d, str):
            return datetime.date.fromisoformat(d)
        if isinstance(d, datetime.datetime):
            return d.date()
        return d
