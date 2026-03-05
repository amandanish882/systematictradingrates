"""
Quote optimizer: finds the optimal bid/ask margin for each RFQ.

Given a win-probability model P(hit | margin, features), the optimizer
solves for the spread that maximises expected P&L:

    E[PnL](m) = P(hit | m) * (m - cost) - risk_penalty

where:
- **m** is the quoted spread in basis points (the control variable).
- **cost** encompasses hedge slippage, transaction costs, and expected
  unwind cost.
- **risk_penalty** is a quadratic function of the portfolio DV01 impact,
  discouraging trades that increase inventory concentration.

The optimisation is performed via a dense grid search over 100 candidate
spreads from 0.5 bps to 10.0 bps.  This is intentionally simple and
transparent -- in production one would add analytical gradient-based
refinement, but the grid search is robust and auditable.

Guardrails
----------
The optimizer flags (but does not block) potentially dangerous quotes:

- ``min_spread_breach`` : optimal spread is below total cost.
- ``high_notional``     : notional exceeds USD 250 MM.
- ``low_hit_prob``      : P(hit) at optimal spread < 10%.
- ``high_risk_penalty`` : risk penalty exceeds 30% of gross margin.

These flags are collected in the ``guardrail_flags`` list returned
alongside every optimal quote.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup for cross-module imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module_b_trading.win_probability import WinProbabilityModel
from module_a_curves.curve_bootstrapper import DiscountCurve

logger = logging.getLogger(__name__)

# Liquid tenors for hedge-slippage estimation
_LIQUID_TENORS = {2, 5, 10}

# Grid search parameters
_N_GRID = 100
_SPREAD_MIN_BPS = 0.5
_SPREAD_MAX_BPS = 10.0

# Guardrail thresholds
_MAX_NOTIONAL = 250e6        # USD 250 MM
_MIN_HIT_PROB = 0.10         # 10 %
_RISK_PENALTY_WARN = 0.30    # 30 % of gross margin


class QuoteOptimizer:
    """Finds the optimal bid/ask margin for each RFQ.

    The optimizer wraps a :class:`WinProbabilityModel` and adds cost
    estimation, inventory-aware risk penalties, and guardrail checks
    to produce actionable quotes.

    Parameters
    ----------
    win_model : WinProbabilityModel
        A **trained** win-probability model.
    lambda_risk : float, optional
        Risk-aversion parameter for the quadratic inventory penalty.
        Default ``0.001``.

    Attributes
    ----------
    win_model : WinProbabilityModel
        Reference to the underlying probability model.
    lambda_risk : float
        Risk-aversion coefficient.

    Examples
    --------
    >>> optimizer = QuoteOptimizer(trained_model, lambda_risk=1e-9)
    >>> result = optimizer.optimal_quote(rfq_features)
    >>> print(f"Optimal spread: {result['optimal_spread_bps']:.2f} bps")
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        win_model: WinProbabilityModel,
        lambda_risk: float = 1e-9,
    ) -> None:
        """Store win model and risk-aversion parameter."""
        self.win_model = win_model
        self.lambda_risk = lambda_risk

    # ------------------------------------------------------------------
    # Cost estimation
    # ------------------------------------------------------------------

    def estimate_costs(
        self,
        tenor: float,
        notional: float,
    ) -> Dict[str, float]:
        """Estimate execution and hedging costs for a prospective trade.

        The cost model is intentionally simple and transparent:

        - **Hedge slippage**: 0.50 bps for liquid tenors (2Y, 5Y, 10Y),
          0.75 bps for off-the-run tenors.
        - **Transaction cost**: 0.10 bps flat (exchange/clearing fees).
        - **Unwind cost**: 0.25 * (notional / 100 MM) bps -- scales with
          trade size to reflect market-impact risk on position exit.

        Parameters
        ----------
        tenor : float
            Swap maturity in years.
        notional : float
            Trade notional in currency units (e.g. USD).

        Returns
        -------
        dict
            Keys: ``hedge_slippage_bps``, ``transaction_cost_bps``,
            ``unwind_cost_bps``, ``total_cost_bps``.
        """
        # Hedge slippage depends on liquidity of the hedging instrument
        if int(round(tenor)) in _LIQUID_TENORS:
            hedge_slippage_bps = 0.50
        else:
            hedge_slippage_bps = 0.75

        transaction_cost_bps = 0.10

        # Unwind cost scales with position size
        unwind_cost_bps = 0.25 * (notional / 100e6)

        total_cost_bps = (
            hedge_slippage_bps + transaction_cost_bps + unwind_cost_bps
        )

        return {
            "hedge_slippage_bps": hedge_slippage_bps,
            "transaction_cost_bps": transaction_cost_bps,
            "unwind_cost_bps": unwind_cost_bps,
            "total_cost_bps": total_cost_bps,
        }

    # ------------------------------------------------------------------
    # Risk penalty
    # ------------------------------------------------------------------

    def risk_penalty(
        self,
        trade_dv01: float,
        inventory_dv01: float,
    ) -> float:
        """Quadratic penalty for adding DV01 risk to the inventory.

        The penalty captures the *marginal* increase in portfolio
        variance when the trade is added:

            penalty = lambda * (inventory + trade)^2 - lambda * inventory^2

        This naturally penalises trades that increase concentration
        (same-sign DV01) and rewards trades that offset existing risk
        (opposite-sign DV01).

        Parameters
        ----------
        trade_dv01 : float
            DV01 of the prospective trade (signed).
        inventory_dv01 : float
            Current aggregate portfolio DV01 (signed).

        Returns
        -------
        float
            Risk penalty in basis-point-equivalent units.
        """
        new_total = inventory_dv01 + trade_dv01
        penalty = (
            self.lambda_risk * new_total ** 2
            - self.lambda_risk * inventory_dv01 ** 2
        )
        return penalty

    # ------------------------------------------------------------------
    # Optimal quote (core)
    # ------------------------------------------------------------------

    def optimal_quote(
        self,
        rfq_features: pd.Series,
        curve: Optional[DiscountCurve] = None,
        inventory_dv01: float = 0.0,
        alpha_skew_bps: float = 0.0,
    ) -> Dict:
        """Find the spread that maximises expected P&L for a single RFQ.

        Performs a dense grid search over 100 spread levels from 0.5 to
        10 bps.  At each candidate spread *m*:

            E[PnL](m) = P(hit | m) * (m - cost) - risk_penalty

        The spread with the highest E[PnL] is selected.

        Parameters
        ----------
        rfq_features : pd.Series
            Feature row for the RFQ, as produced by
            :meth:`WinProbabilityModel.prepare_features` (a single row).
        curve : DiscountCurve, optional
            The current discount curve (reserved for future DV01-based
            cost refinement; not required for basic operation).
        inventory_dv01 : float, optional
            Current portfolio DV01 for risk penalty computation.
            Default ``0``.
        alpha_skew_bps : float, optional
            Directional skew from alpha signals in bps. Positive values
            tighten the spread (more aggressive), negative values widen.
            Produced by ``CompositeAlphaModel.skew_for_rfq()``.
            Default ``0.0``.

        Returns
        -------
        dict
            Keys:
            - ``optimal_spread_bps`` : float
            - ``expected_pnl_bps`` : float
            - ``hit_probability`` : float -- P(hit) at optimal spread
            - ``cost_bps`` : float -- total estimated cost
            - ``alpha_skew_bps`` : float -- skew applied
            - ``guardrail_flags`` : list of str

        Raises
        ------
        RuntimeError
            If the win model has not been trained.
        """
        # --- Extract tenor and notional from features -----------------
        tenor = float(rfq_features.get("tenor", 5.0))
        log_notional = float(rfq_features.get("log_notional", np.log(50e6)))
        notional = np.exp(log_notional)

        # --- Cost estimation ------------------------------------------
        costs = self.estimate_costs(tenor, notional)
        cost_bps = costs["total_cost_bps"]

        # --- Estimate trade DV01 (simple approximation) ---------------
        # DV01 ~ notional * tenor * 1e-4  (rough linear approximation)
        trade_dv01 = notional * tenor * 1e-4

        # --- Risk penalty ---------------------------------------------
        r_penalty = self.risk_penalty(trade_dv01, inventory_dv01)
        # Normalise penalty to bps of notional for comparability
        if notional > 0:
            r_penalty_bps = r_penalty / notional * 1e4
        else:
            r_penalty_bps = 0.0

        # --- Grid search over spreads ---------------------------------
        spread_grid = np.linspace(
            _SPREAD_MIN_BPS, _SPREAD_MAX_BPS, _N_GRID
        )

        # --- Alpha skew adjustment ------------------------------------
        # Shift spread grid: positive skew tightens (lower spreads),
        # negative skew widens. Clamp to keep spreads non-negative.
        if alpha_skew_bps != 0.0:
            spread_grid = np.maximum(
                spread_grid - alpha_skew_bps, _SPREAD_MIN_BPS * 0.5
            )

        # Evaluate P(hit) across the grid
        hit_probs = self.win_model.hit_probability_curve(
            rfq_features, spread_grid
        )

        # E[PnL] = P(hit) * (spread - cost) - risk_penalty_bps
        gross_margin = spread_grid - cost_bps
        expected_pnl = hit_probs * gross_margin - r_penalty_bps

        # --- Select optimum -------------------------------------------
        best_idx = int(np.argmax(expected_pnl))
        optimal_spread = float(spread_grid[best_idx])
        best_epnl = float(expected_pnl[best_idx])
        best_hit_prob = float(hit_probs[best_idx])

        # --- Guardrails -----------------------------------------------
        guardrail_flags: List[str] = []

        if optimal_spread < cost_bps:
            guardrail_flags.append("min_spread_breach")

        if notional > _MAX_NOTIONAL:
            guardrail_flags.append("high_notional")

        if best_hit_prob < _MIN_HIT_PROB:
            guardrail_flags.append("low_hit_prob")

        if (
            gross_margin[best_idx] > 0
            and r_penalty_bps / gross_margin[best_idx] > _RISK_PENALTY_WARN
        ):
            guardrail_flags.append("high_risk_penalty")

        logger.debug(
            "optimal_quote | tenor=%.0fY | notional=%.0fMM | "
            "spread=%.2f bps | P(hit)=%.3f | E[PnL]=%.4f bps | "
            "cost=%.2f bps | skew=%.2f bps | flags=%s",
            tenor,
            notional / 1e6,
            optimal_spread,
            best_hit_prob,
            best_epnl,
            cost_bps,
            alpha_skew_bps,
            guardrail_flags,
        )

        return {
            "optimal_spread_bps": optimal_spread,
            "expected_pnl_bps": best_epnl,
            "hit_probability": best_hit_prob,
            "cost_bps": cost_bps,
            "alpha_skew_bps": alpha_skew_bps,
            "guardrail_flags": guardrail_flags,
        }

    # ------------------------------------------------------------------
    # Comparison vs. flat spread
    # ------------------------------------------------------------------

    def quote_vs_flat(
        self,
        rfqs: pd.DataFrame,
        flat_spread_bps: float = 3.0,
    ) -> pd.DataFrame:
        """Compare optimised quotes against a constant flat spread.

        For each RFQ the method computes:
        - Expected PnL under the flat spread.
        - Expected PnL under the optimised spread.
        - Improvement in bps (opt minus flat).

        Parameters
        ----------
        rfqs : pd.DataFrame
            Raw RFQ data (will be passed through
            :meth:`WinProbabilityModel.prepare_features`).
        flat_spread_bps : float, optional
            The benchmark flat spread in basis points.  Default ``3.0``.

        Returns
        -------
        pd.DataFrame
            Columns: ``rfq_index``, ``flat_spread``, ``opt_spread``,
            ``flat_epnl``, ``opt_epnl``, ``improvement_bps``.
        """
        features = self.win_model.prepare_features(rfqs)

        rows: List[Dict] = []
        for i in range(len(features)):
            row_features = features.iloc[i]

            # --- Extract tenor / notional for cost estimation ----------
            tenor = float(row_features.get("tenor", 5.0))
            log_notional = float(
                row_features.get("log_notional", np.log(50e6))
            )
            notional = np.exp(log_notional)
            costs = self.estimate_costs(tenor, notional)
            cost_bps = costs["total_cost_bps"]

            # --- Flat spread expected PnL -----------------------------
            flat_hit_probs = self.win_model.predict_hit_probability(
                features.iloc[[i]], flat_spread_bps
            )
            flat_hit = float(flat_hit_probs[0])
            flat_epnl = flat_hit * (flat_spread_bps - cost_bps)

            # --- Optimised spread expected PnL ------------------------
            opt_result = self.optimal_quote(row_features)
            opt_spread = opt_result["optimal_spread_bps"]
            opt_epnl = opt_result["expected_pnl_bps"]

            rows.append({
                "rfq_index": i,
                "flat_spread": flat_spread_bps,
                "opt_spread": opt_spread,
                "flat_epnl": flat_epnl,
                "opt_epnl": opt_epnl,
                "improvement_bps": opt_epnl - flat_epnl,
            })

        result = pd.DataFrame(rows)

        logger.info(
            "quote_vs_flat | n_rfqs=%d | flat_spread=%.1f bps | "
            "mean_opt_spread=%.2f bps | mean_improvement=%.4f bps",
            len(result),
            flat_spread_bps,
            result["opt_spread"].mean(),
            result["improvement_bps"].mean(),
        )

        return result

    # ------------------------------------------------------------------
    # Backtesting
    # ------------------------------------------------------------------

    def backtest(self, rfqs: pd.DataFrame) -> Dict:
        """Run the optimizer on every RFQ and return aggregate statistics.

        For each RFQ in the input DataFrame the optimal quote is computed
        and the results are aggregated to assess overall strategy quality.

        Parameters
        ----------
        rfqs : pd.DataFrame
            Historical RFQ data (passed through
            :meth:`WinProbabilityModel.prepare_features` internally).

        Returns
        -------
        dict
            Aggregate statistics:
            - ``total_expected_pnl`` : float -- sum of E[PnL] across
              all RFQs (in bps).
            - ``avg_spread`` : float -- mean optimal spread (bps).
            - ``avg_hit_prob`` : float -- mean P(hit) at optimal spread.
            - ``n_guardrails_triggered`` : int -- total number of RFQs
              that triggered at least one guardrail flag.
        """
        features = self.win_model.prepare_features(rfqs)

        total_epnl = 0.0
        spread_sum = 0.0
        hit_prob_sum = 0.0
        n_guardrails = 0

        n = len(features)
        for i in range(n):
            row_features = features.iloc[i]
            result = self.optimal_quote(row_features)

            total_epnl += result["expected_pnl_bps"]
            spread_sum += result["optimal_spread_bps"]
            hit_prob_sum += result["hit_probability"]

            if result["guardrail_flags"]:
                n_guardrails += 1

        avg_spread = spread_sum / n if n > 0 else 0.0
        avg_hit_prob = hit_prob_sum / n if n > 0 else 0.0

        stats = {
            "total_expected_pnl": total_epnl,
            "avg_spread": avg_spread,
            "avg_hit_prob": avg_hit_prob,
            "n_guardrails_triggered": n_guardrails,
        }

        logger.info(
            "backtest | n_rfqs=%d | total_E[PnL]=%.2f bps | "
            "avg_spread=%.2f bps | avg_P(hit)=%.3f | "
            "guardrails=%d/%d",
            n,
            stats["total_expected_pnl"],
            stats["avg_spread"],
            stats["avg_hit_prob"],
            n_guardrails,
            n,
        )

        return stats

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"QuoteOptimizer(win_model={self.win_model!r}, "
            f"lambda_risk={self.lambda_risk})"
        )
