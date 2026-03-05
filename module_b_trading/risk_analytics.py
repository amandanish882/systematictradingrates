"""
Risk analytics: bump-and-revalue sensitivities for rates trading portfolios.

Computes DV01, key-rate DV01, convexity, portfolio risk aggregation, and
scenario-based P&L ladders.  Every risk metric is produced by the same
disciplined workflow:

    1. Clone the base instrument set.
    2. Bump the relevant rate(s) in the clone.
    3. Rebuild the discount curve via CurveBootstrapper.bootstrap().
    4. Reprice on the new curve via SwapPricer(new_curve).price(swap).
    5. Risk = difference in NPV.

This ensures full consistency between the curve construction and the risk
numbers -- no analytical shortcuts, no approximation of discount factor
sensitivities.

Mathematical Background
-----------------------
DV01 (Dollar Value of 01):
    DV01 = (V_up - V_down) / 2
    where V_up / V_down are swap NPVs after a +1bp / -1bp parallel bump
    of every curve instrument rate.

Key-Rate DV01 (KR01):
    KR01_i = V_bumped_i - V_base
    where instrument i is bumped individually by 1bp, and the curve is
    rebuilt.  The sum of KR01_i approximates the parallel DV01.

Convexity:
    C = (V_up + V_down - 2 * V_base) / (bump ^ 2)
    A 10bp bump is used by default for numerical stability.

Portfolio risk:
    Aggregation of KR01 vectors across swaps, with cumulative sums and
    percentage-of-total breakdowns.

Risk ladder:
    NPV under a range of parallel shifts (e.g. -100bp to +100bp),
    revealing the non-linearity (convexity) of large moves.
"""

import copy
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup -- allow standalone execution from within module_b_pricing
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from module_a_curves.curve_bootstrapper import (
    CurveBootstrapper,
    CurveInstrument,
    DayCountConvention,
    DiscountCurve,
    InstrumentType,
)
from module_b_trading.swap_pricer import SwapPricer, SwapSpec

logger = logging.getLogger(__name__)


class RiskAnalytics:
    """Bump-and-revalue risk engine for vanilla interest-rate swaps.

    All sensitivities are computed numerically by perturbing the *input
    market rates*, rebuilding the discount curve from scratch, and repricing
    on the new curve.  This is the gold-standard approach used on production
    trading desks because it naturally captures the non-linear relationship
    between instrument rates and discount factors.

    Parameters
    ----------
    bootstrapper : CurveBootstrapper
        The bootstrapper instance that knows how to turn a set of
        ``CurveInstrument`` objects into a ``DiscountCurve``.
    base_instruments : list of CurveInstrument
        Market instruments that define the base curve (deposits + swaps).
    valuation_date : str
        Valuation date in ``YYYY-MM-DD`` format.  Defaults to
        ``"2024-12-31"``.

    Attributes
    ----------
    base_curve : DiscountCurve
        Discount curve bootstrapped from ``base_instruments``.
    base_pricer : SwapPricer
        Pricer constructed on ``base_curve``.

    Examples
    --------
    >>> ra = RiskAnalytics(bootstrapper, instruments)
    >>> swap = SwapSpec(notional=10_000_000, fixed_rate=0.04,
    ...                 maturity_years=5.0)
    >>> ra.dv01(swap)
    -4523.17
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        bootstrapper: CurveBootstrapper,
        base_instruments: List[CurveInstrument],
        valuation_date: str = "2024-12-31",
    ) -> None:
        self.bootstrapper = bootstrapper
        self.base_instruments = list(base_instruments)
        self.valuation_date = valuation_date

        # Build the base curve and pricer once
        self.base_curve: DiscountCurve = self.bootstrapper.bootstrap(
            self.base_instruments, self.valuation_date
        )
        self.base_pricer: SwapPricer = SwapPricer(self.base_curve)

        logger.info(
            "RiskAnalytics initialised: %d instruments, val_date=%s",
            len(self.base_instruments),
            self.valuation_date,
        )

    # ------------------------------------------------------------------
    # Core risk metrics
    # ------------------------------------------------------------------

    def dv01(self, swap: SwapSpec) -> float:
        """Parallel DV01: dollar P&L for a 1bp parallel shift.

        All instrument rates are bumped by +1bp and -1bp simultaneously,
        the curve is rebuilt each time, and the swap is repriced.

        .. math::

            DV01 = \\frac{V_{+1bp} - V_{-1bp}}{2}

        Parameters
        ----------
        swap : SwapSpec
            Swap to compute DV01 for.

        Returns
        -------
        float
            DV01 in currency units (same as ``swap.notional``).
        """
        bump = 1.0 / 10_000  # 1bp in decimal

        # Bump ALL instruments up
        bump_map_up: Dict[int, float] = {
            i: bump for i in range(len(self.base_instruments))
        }
        curve_up = self._rebuild_with_bump(bump_map_up)
        v_up = SwapPricer(curve_up).price(swap)

        # Bump ALL instruments down
        bump_map_down: Dict[int, float] = {
            i: -bump for i in range(len(self.base_instruments))
        }
        curve_down = self._rebuild_with_bump(bump_map_down)
        v_down = SwapPricer(curve_down).price(swap)

        dv01_value = (v_up - v_down) / 2.0

        logger.debug(
            "DV01 for %.0fY swap @ %.2f%%: %.2f  (V_up=%.2f, V_down=%.2f)",
            swap.maturity_years,
            swap.fixed_rate * 100,
            dv01_value,
            v_up,
            v_down,
        )
        return dv01_value

    def key_rate_dv01(
        self, swap: SwapSpec, bump_bps: float = 1.0
    ) -> pd.Series:
        """Key-rate DV01: sensitivity to each curve instrument individually.

        Each instrument's rate is bumped one at a time by ``bump_bps``, the
        curve is rebuilt, and the swap is repriced.  This reveals *where* on
        the curve the swap has risk exposure.

        .. math::

            KR01_i = V_{bumped_i} - V_{base}

        Parameters
        ----------
        swap : SwapSpec
            Swap to analyse.
        bump_bps : float, optional
            Size of the bump in basis points.  Default ``1.0``.

        Returns
        -------
        pd.Series
            Series indexed by instrument maturity (years) with KR01 values.
            Name is ``"KR01"``.
        """
        bump = bump_bps / 10_000  # decimal
        v_base = self.base_pricer.price(swap)

        kr01: Dict[float, float] = {}
        for i, inst in enumerate(self.base_instruments):
            curve_bumped = self._rebuild_with_bump({i: bump})
            v_bumped = SwapPricer(curve_bumped).price(swap)
            tenor = inst["maturity_years"] if isinstance(inst, dict) else inst.maturity_years
            kr01[tenor] = v_bumped - v_base

        result = pd.Series(kr01, name="KR01")
        result.index.name = "tenor"
        result = result.sort_index()

        logger.debug(
            "KR01 for %.0fY swap: sum=%.2f, max_tenor=%.1fY (%.2f)",
            swap.maturity_years,
            result.sum(),
            result.abs().idxmax(),
            result.abs().max(),
        )
        return result

    def convexity(self, swap: SwapSpec, bump_bps: float = 10.0) -> float:
        """Second-order (convexity) sensitivity to a parallel rate shift.

        Uses a centred finite-difference formula with a wider bump
        (default 10bp) for numerical stability.

        .. math::

            C = \\frac{V_{+\\Delta r} + V_{-\\Delta r} - 2 V_{base}}{(\\Delta r)^2}

        Parameters
        ----------
        swap : SwapSpec
            Swap to analyse.
        bump_bps : float, optional
            Bump size in basis points.  Default ``10.0``.

        Returns
        -------
        float
            Convexity in currency units per unit rate squared.
        """
        bump = bump_bps / 10_000  # decimal

        v_base = self.base_pricer.price(swap)

        # Parallel bump up
        bump_map_up = {i: bump for i in range(len(self.base_instruments))}
        curve_up = self._rebuild_with_bump(bump_map_up)
        v_up = SwapPricer(curve_up).price(swap)

        # Parallel bump down
        bump_map_down = {i: -bump for i in range(len(self.base_instruments))}
        curve_down = self._rebuild_with_bump(bump_map_down)
        v_down = SwapPricer(curve_down).price(swap)

        convexity_value = (v_up + v_down - 2.0 * v_base) / (bump ** 2)

        logger.debug(
            "Convexity for %.0fY swap @ %.2f%%: %.2f  "
            "(V_up=%.2f, V_down=%.2f, V_base=%.2f, bump=%.0fbp)",
            swap.maturity_years,
            swap.fixed_rate * 100,
            convexity_value,
            v_up,
            v_down,
            v_base,
            bump_bps,
        )
        return convexity_value

    # ------------------------------------------------------------------
    # Portfolio-level analytics
    # ------------------------------------------------------------------

    def portfolio_risk(self, swaps: List[SwapSpec]) -> pd.DataFrame:
        """Aggregate key-rate DV01 across a portfolio of swaps.

        Computes the KR01 vector for each swap and sums them to produce
        a portfolio-level risk profile broken down by curve tenor.

        Parameters
        ----------
        swaps : list of SwapSpec
            Portfolio of swaps.

        Returns
        -------
        pd.DataFrame
            DataFrame with index = tenor (years) and columns:
            - ``KR01``: aggregated key-rate DV01 (currency units).
            - ``cumulative``: running sum across tenors.
            - ``pct_of_total``: each tenor's share of total absolute KR01.
        """
        if not swaps:
            raise ValueError("Portfolio must contain at least one swap")

        # Compute KR01 for each swap and aggregate
        total_kr01: Optional[pd.Series] = None
        for swap in swaps:
            kr01_i = self.key_rate_dv01(swap)
            if total_kr01 is None:
                total_kr01 = kr01_i.copy()
            else:
                total_kr01 = total_kr01.add(kr01_i, fill_value=0.0)

        total_kr01 = total_kr01.sort_index()

        # Build result DataFrame
        result = pd.DataFrame({"KR01": total_kr01})
        result["cumulative"] = result["KR01"].cumsum()

        abs_total = result["KR01"].abs().sum()
        if abs_total > 0:
            result["pct_of_total"] = result["KR01"].abs() / abs_total * 100.0
        else:
            result["pct_of_total"] = 0.0

        result.index.name = "tenor"

        logger.info(
            "Portfolio risk: %d swaps, total DV01=%.2f, "
            "tenors with risk: %d/%d",
            len(swaps),
            total_kr01.sum(),
            (total_kr01.abs() > 1e-6).sum(),
            len(total_kr01),
        )
        return result

    def risk_ladder(
        self,
        swap: SwapSpec,
        scenarios: Optional[List[float]] = None,
    ) -> pd.DataFrame:
        """P&L under a series of parallel rate shifts.

        For each scenario in ``scenarios`` (in basis points), all instrument
        rates are bumped, the curve is rebuilt, the swap is repriced, and
        the P&L relative to the base valuation is recorded.

        The resulting table exposes the non-linear (convexity) behaviour
        for large moves.

        Parameters
        ----------
        swap : SwapSpec
            Swap to stress-test.
        scenarios : list of float, optional
            Parallel shifts in basis points.  Defaults to
            ``[-100, -50, -25, -10, -1, 0, 1, 10, 25, 50, 100]``.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            - ``scenario_bps``: the applied shift.
            - ``pnl``: absolute P&L in currency units.
            - ``pnl_pct_notional``: P&L as a percentage of notional.
        """
        if scenarios is None:
            scenarios = [-100, -50, -25, -10, -1, 0, 1, 10, 25, 50, 100]

        v_base = self.base_pricer.price(swap)
        rows: List[Dict[str, float]] = []

        for shift_bps in scenarios:
            if shift_bps == 0:
                pnl = 0.0
            else:
                bump = shift_bps / 10_000  # decimal
                bump_map = {
                    i: bump for i in range(len(self.base_instruments))
                }
                curve_shifted = self._rebuild_with_bump(bump_map)
                v_shifted = SwapPricer(curve_shifted).price(swap)
                pnl = v_shifted - v_base

            pnl_pct = (pnl / swap.notional) * 100.0 if swap.notional != 0 else 0.0

            rows.append(
                {
                    "scenario_bps": shift_bps,
                    "pnl": pnl,
                    "pnl_pct_notional": pnl_pct,
                }
            )

        result = pd.DataFrame(rows)

        logger.info(
            "Risk ladder for %.0fY swap: %d scenarios, "
            "P&L range [%.2f, %.2f]",
            swap.maturity_years,
            len(scenarios),
            result["pnl"].min(),
            result["pnl"].max(),
        )
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _rebuild_with_bump(self, bump_map: Dict[int, float]) -> DiscountCurve:
        """Rebuild the discount curve after bumping selected instrument rates.

        Parameters
        ----------
        bump_map : dict
            Mapping of ``{instrument_index: bump_amount_decimal}``.
            For example ``{0: 0.0001}`` bumps the first instrument by +1bp.

        Returns
        -------
        DiscountCurve
            A freshly bootstrapped curve from the bumped instruments.

        Raises
        ------
        IndexError
            If any key in *bump_map* is out of range.
        """
        # Deep-copy to avoid mutating the base set
        bumped_instruments: List[CurveInstrument] = copy.deepcopy(
            self.base_instruments
        )

        for idx, bump_amount in bump_map.items():
            if idx < 0 or idx >= len(bumped_instruments):
                raise IndexError(
                    f"Instrument index {idx} out of range "
                    f"[0, {len(bumped_instruments) - 1}]"
                )
            inst = bumped_instruments[idx]
            if isinstance(inst, dict):
                inst["rate"] += bump_amount
            else:
                inst.rate += bump_amount

        return self.bootstrapper.bootstrap(
            bumped_instruments, self.valuation_date
        )
