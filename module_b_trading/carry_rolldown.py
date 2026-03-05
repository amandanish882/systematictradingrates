"""
Carry and rolldown analysis for swap positions.

Carry: P&L from holding a position assuming rates don't change.
  The position accrues fixed coupons and pays floating — the difference
  is the carry.

Rolldown: Additional P&L from the position "aging" along the curve.
  A 5Y swap becomes a 4.75Y swap after 3 months. If the curve slopes
  upward, the fair rate drops, generating rolldown P&L.

This is what rates traders examine every morning:
  "How much do I make just by holding this position?"
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from module_a_curves.curve_bootstrapper import DiscountCurve
from module_b_trading.swap_pricer import SwapPricer, SwapSpec

logger = logging.getLogger(__name__)


class CarryRolldownCalculator:
    """Computes carry and rolldown for swap positions.

    Parameters
    ----------
    curve : the current discount curve (from Module A)
    pricer : swap pricer instance (or created internally)
    """

    def __init__(self, curve: DiscountCurve, pricer: Optional[SwapPricer] = None):
        self.curve = curve
        self.pricer = pricer or SwapPricer(curve)

    def compute(self, swap: SwapSpec, horizon_days: int = 1) -> dict:
        """Compute carry and rolldown for a single swap position.

        Parameters
        ----------
        swap : the swap to analyze
        horizon_days : holding period in days (1, 7, 30, 90 typical)

        Returns
        -------
        dict with keys:
          carry : P&L from coupon accrual (fixed - float net)
          rolldown : P&L from aging along the curve
          total : carry + rolldown
          annualized_bps : total annualized in bps of notional
        """
        horizon_years = horizon_days / 365.0

        # Current NPV
        npv_today = self.pricer.price(swap)

        # --- Carry ---
        # Carry = net coupon accrual over the horizon
        # Fixed coupon accrual: fixed_rate * notional * alpha
        # Float coupon accrual: forward_rate(0, horizon) * notional * alpha
        alpha = horizon_years  # simplified day count
        fixed_accrual = swap.fixed_rate * swap.notional * alpha
        # Forward rate from 0 to horizon
        fwd_rate = self.curve.forward_rate(0, horizon_years)
        float_accrual = fwd_rate * swap.notional * alpha

        if swap.direction == "receive_fixed":
            carry = fixed_accrual - float_accrual
        else:
            carry = float_accrual - fixed_accrual

        # --- Rolldown ---
        # Price the same swap but with reduced maturity (aged by horizon)
        # Keep the same fixed rate — the swap has "rolled down" the curve
        aged_maturity = swap.maturity_years - horizon_years
        if aged_maturity <= 0:
            rolldown = -npv_today  # swap expires
        else:
            aged_swap = SwapSpec(
                notional=swap.notional,
                fixed_rate=swap.fixed_rate,
                maturity_years=aged_maturity,
                fixed_frequency=swap.fixed_frequency,
                float_frequency=swap.float_frequency,
                direction=swap.direction,
            )
            npv_aged = self.pricer.price(aged_swap)
            # Rolldown = change in NPV from aging, excluding carry
            rolldown = npv_aged - npv_today

        total = carry + rolldown
        annualized_bps = (total / swap.notional) * (365.0 / horizon_days) * 10000

        return {
            "carry": carry,
            "rolldown": rolldown,
            "total": total,
            "annualized_bps": annualized_bps,
            "horizon_days": horizon_days,
        }

    def carry_rolldown_matrix(
        self,
        tenors: Optional[List[float]] = None,
        horizons: Optional[List[int]] = None,
        notional: float = 10_000_000,
    ) -> pd.DataFrame:
        """Carry + rolldown matrix for different tenors and horizons.

        This is the "morning sheet" a rates trader looks at daily.

        Parameters
        ----------
        tenors : swap tenors in years (default: standard tenors)
        horizons : holding periods in days (default: [1, 7, 30, 90])
        notional : notional for each swap

        Returns
        -------
        DataFrame with rows=tenors, columns=horizons, values=annualized bps
        """
        if tenors is None:
            tenors = [2, 3, 5, 7, 10, 20, 30]
        if horizons is None:
            horizons = [1, 7, 30, 90]

        results = {}
        for tenor in tenors:
            # Create at-market (par) swap
            par = self.pricer.par_rate(tenor)
            swap = SwapSpec(
                notional=notional,
                fixed_rate=par,
                maturity_years=tenor,
                direction="receive_fixed",
            )

            row = {}
            for h in horizons:
                cr = self.compute(swap, h)
                row[f"{h}d"] = cr["annualized_bps"]
            results[f"{tenor}Y"] = row

        return pd.DataFrame(results).T

    def best_carry_trades(
        self,
        tenors: Optional[List[float]] = None,
        horizon_days: int = 30,
        notional: float = 10_000_000,
    ) -> pd.DataFrame:
        """Rank tenors by carry attractiveness.

        Returns DataFrame sorted by total carry + rolldown (annualized bps).
        """
        if tenors is None:
            tenors = [2, 3, 5, 7, 10, 20, 30]

        rows = []
        for tenor in tenors:
            par = self.pricer.par_rate(tenor)
            swap = SwapSpec(
                notional=notional,
                fixed_rate=par,
                maturity_years=tenor,
                direction="receive_fixed",
            )
            cr = self.compute(swap, horizon_days)
            rows.append({
                "tenor": tenor,
                "par_rate_pct": par * 100,
                "carry_bps": cr["carry"] / notional * 10000,
                "rolldown_bps": cr["rolldown"] / notional * 10000,
                "total_bps": (cr["carry"] + cr["rolldown"]) / notional * 10000,
                "annualized_bps": cr["annualized_bps"],
            })

        df = pd.DataFrame(rows).sort_values("annualized_bps", ascending=False)
        return df.reset_index(drop=True)
