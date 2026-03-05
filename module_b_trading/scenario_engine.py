"""
Scenario engine for rates portfolio stress testing.

Runs the curve through predefined and custom scenarios:
  1. Parallel shift: all rates +/- N bps
  2. Steepener: short end down, long end up
  3. Flattener: short end up, long end down
  4. Butterfly: wings up, belly down (or reverse)
  5. Historical replay: apply actual curve moves from a past date

Each scenario:
  1. Perturbs the input market rates
  2. Rebuilds the curve via bootstrapper
  3. Reprices all positions
  4. Returns P&L attribution
"""

import copy
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from module_a_curves.curve_bootstrapper import (
    CurveBootstrapper,
    CurveInstrument,
    DiscountCurve,
)
from module_b_trading.swap_pricer import SwapPricer, SwapSpec

logger = logging.getLogger(__name__)


# Standard scenarios used in rates trading desks
STANDARD_SCENARIOS = {
    "parallel_up_25": {
        "type": "parallel",
        "shift_bps": 25,
        "description": "Parallel +25bp",
    },
    "parallel_down_25": {
        "type": "parallel",
        "shift_bps": -25,
        "description": "Parallel -25bp",
    },
    "parallel_up_100": {
        "type": "parallel",
        "shift_bps": 100,
        "description": "Parallel +100bp",
    },
    "parallel_down_100": {
        "type": "parallel",
        "shift_bps": -100,
        "description": "Parallel -100bp",
    },
    "steepener_50": {
        "type": "twist",
        "short_bps": -25,
        "long_bps": 25,
        "description": "Bull steepener (2s10s +50bp)",
    },
    "flattener_50": {
        "type": "twist",
        "short_bps": 25,
        "long_bps": -25,
        "description": "Bear flattener (2s10s -50bp)",
    },
    "bear_steepener": {
        "type": "twist",
        "short_bps": 10,
        "long_bps": 50,
        "description": "Bear steepener (rates up, long end more)",
    },
    "butterfly_up": {
        "type": "butterfly",
        "wings_bps": 15,
        "belly_bps": -15,
        "description": "Butterfly: wings up, belly down",
    },
    "butterfly_down": {
        "type": "butterfly",
        "wings_bps": -15,
        "belly_bps": 15,
        "description": "Butterfly: wings down, belly up",
    },
}


class ScenarioEngine:
    """Runs portfolio through rate scenarios for P&L analysis.

    Parameters
    ----------
    bootstrapper : CurveBootstrapper for rebuilding curves
    base_instruments : market instruments defining the base curve
    valuation_date : valuation date for curves
    """

    def __init__(
        self,
        bootstrapper: CurveBootstrapper,
        base_instruments: List[CurveInstrument],
        valuation_date: str = "2024-12-31",
    ):
        self.bootstrapper = bootstrapper
        self.base_instruments = base_instruments
        self.valuation_date = valuation_date
        self.base_curve = bootstrapper.bootstrap(base_instruments, valuation_date)
        self.base_pricer = SwapPricer(self.base_curve)

    def apply_scenario(
        self, scenario: dict
    ) -> DiscountCurve:
        """Apply a scenario to the base instruments and rebuild the curve.

        Parameters
        ----------
        scenario : dict describing the scenario (type, shifts, etc.)

        Returns
        -------
        New DiscountCurve under the scenario
        """
        bumped = self._compute_bumps(scenario)
        bumped_instruments = []
        for i, inst in enumerate(self.base_instruments):
            if isinstance(inst, dict):
                new_inst = copy.copy(inst)
                new_inst["rate"] = inst["rate"] + bumped[i] / 10000.0
            else:
                new_inst = copy.copy(inst)
                new_inst.rate = inst.rate + bumped[i] / 10000.0
            bumped_instruments.append(new_inst)

        return self.bootstrapper.bootstrap(bumped_instruments, self.valuation_date)

    def run_scenario(
        self,
        scenario: dict,
        portfolio: List[SwapSpec],
    ) -> pd.DataFrame:
        """Run a single scenario on a portfolio.

        Returns DataFrame: [swap_label, base_pv, scenario_pv, pnl, pnl_bps]
        """
        scenario_curve = self.apply_scenario(scenario)
        scenario_pricer = SwapPricer(scenario_curve)

        rows = []
        for i, swap in enumerate(portfolio):
            base_pv = self.base_pricer.price(swap)
            scen_pv = scenario_pricer.price(swap)
            pnl = scen_pv - base_pv
            label = getattr(swap, "label", f"{swap.maturity_years:.0f}Y")

            rows.append({
                "swap": label,
                "tenor": swap.maturity_years,
                "notional": swap.notional,
                "base_pv": base_pv,
                "scenario_pv": scen_pv,
                "pnl": pnl,
                "pnl_bps": pnl / swap.notional * 10000,
            })

        return pd.DataFrame(rows)

    def run_all_standard(
        self, portfolio: List[SwapSpec]
    ) -> pd.DataFrame:
        """Run all standard scenarios on a portfolio.

        Returns pivot-style DataFrame: rows=scenarios, columns=swap labels,
        values=P&L in bps of notional.
        """
        results = {}
        for name, scenario in STANDARD_SCENARIOS.items():
            df = self.run_scenario(scenario, portfolio)
            label = scenario.get("description", name)
            results[label] = {
                row["swap"]: row["pnl_bps"] for _, row in df.iterrows()
            }

        return pd.DataFrame(results).T

    def run_custom_scenario(
        self,
        bumps_by_tenor: Dict[float, float],
        portfolio: List[SwapSpec],
    ) -> pd.DataFrame:
        """Run a custom scenario specified as {tenor: bump_bps}.

        Linearly interpolates bumps for instrument tenors not specified.
        """
        scenario = {"type": "custom", "bumps_by_tenor": bumps_by_tenor}
        return self.run_scenario(scenario, portfolio)

    def historical_replay(
        self,
        portfolio: List[SwapSpec],
        rate_changes: pd.Series,
    ) -> pd.DataFrame:
        """Apply historical rate changes to the portfolio.

        Parameters
        ----------
        rate_changes : Series indexed by tenor with rate changes in percent
            (e.g., +0.50 means +50bp move)

        Returns
        -------
        DataFrame with P&L for each swap
        """
        bumps_by_tenor = {
            tenor: change * 100  # convert pct to bps
            for tenor, change in rate_changes.items()
        }
        return self.run_custom_scenario(bumps_by_tenor, portfolio)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_bumps(self, scenario: dict) -> np.ndarray:
        """Compute per-instrument bumps (in bps) for a scenario."""
        n = len(self.base_instruments)
        tenors = np.array([
            inst["maturity_years"] if isinstance(inst, dict) else inst.maturity_years
            for inst in self.base_instruments
        ])
        bumps = np.zeros(n)

        stype = scenario["type"]

        if stype == "parallel":
            bumps[:] = scenario["shift_bps"]

        elif stype == "twist":
            # Linear interpolation between short and long bumps
            short_bps = scenario["short_bps"]
            long_bps = scenario["long_bps"]
            t_min, t_max = tenors.min(), tenors.max()
            if t_max > t_min:
                for i, t in enumerate(tenors):
                    w = (t - t_min) / (t_max - t_min)
                    bumps[i] = short_bps * (1 - w) + long_bps * w
            else:
                bumps[:] = (short_bps + long_bps) / 2

        elif stype == "butterfly":
            # Wings (short + long) move one way, belly (medium) the other
            wings_bps = scenario["wings_bps"]
            belly_bps = scenario["belly_bps"]
            t_mid = np.median(tenors)
            t_min, t_max = tenors.min(), tenors.max()
            for i, t in enumerate(tenors):
                # Distance from belly, normalized
                if t <= t_mid:
                    w = (t_mid - t) / max(t_mid - t_min, 0.01)
                else:
                    w = (t - t_mid) / max(t_max - t_mid, 0.01)
                bumps[i] = belly_bps * (1 - w) + wings_bps * w

        elif stype == "custom":
            bumps_by_tenor = scenario.get("bumps_by_tenor", {})
            if bumps_by_tenor:
                custom_tenors = sorted(bumps_by_tenor.keys())
                custom_bumps = [bumps_by_tenor[t] for t in custom_tenors]
                for i, t in enumerate(tenors):
                    bumps[i] = np.interp(t, custom_tenors, custom_bumps)

        return bumps
