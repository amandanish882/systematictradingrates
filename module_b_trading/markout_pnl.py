"""
Markout and P&L attribution for the auto-quoter.

Post-trade analysis: measures whether our quotes made money by tracking
how the market moved after each fill.

Markout: change in fair value after a trade is executed.
  markout_Nd = mid_price(T+N) - fill_price(T)
  If we buy at our bid and the market moves up, we made money.

P&L Decomposition:
  - Edge: fill_price - mid_at_trade (our bid/ask capture)
  - Carry: accrued carry over holding period
  - Market move: change in mid-price (curve moved)
  - Hedge cost: estimated cost of hedging
  - Residual: unexplained

Model Monitoring:
  - Predicted vs actual hit rates by decile
  - P&L by client segment
  - Drift detection
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logger = logging.getLogger(__name__)


class MarkoutAnalyzer:
    """Post-trade markout and P&L analysis for the auto-quoter.

    Analyzes filled trades to determine whether quotes were profitable
    and decomposes P&L into interpretable components.
    """

    def __init__(self, daily_rate_vol_bps: float = 3.0):
        """Initialize the markout analyzer.

        Parameters
        ----------
        daily_rate_vol_bps : float
            Typical daily volatility of swap rates in bps.
            Used to simulate rate movements for markout calculation.
        """
        self.daily_rate_vol_bps = daily_rate_vol_bps

    def compute_markouts(
        self,
        filled_trades: pd.DataFrame,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Compute markouts at 1d, 5d, and 20d horizons.

        Since we don't have actual subsequent market data, we simulate
        rate movements using the historical volatility. In production,
        this would use real subsequent curve snapshots.

        Parameters
        ----------
        filled_trades : DataFrame of filled trades (was_hit == True)
            Must have columns: fill_price, market_mid, quoted_spread_bps,
            tenor, notional, direction
        seed : random seed for reproducibility

        Returns
        -------
        DataFrame with original columns plus:
            markout_1d, markout_5d, markout_20d (in bps of notional)
            edge_bps (bid/ask capture at fill)
        """
        rng = np.random.default_rng(seed)
        df = filled_trades.copy()

        if len(df) == 0:
            for col in ["edge_bps", "markout_1d", "markout_5d", "markout_20d"]:
                df[col] = np.nan
            return df

        # Edge: the bid/ask spread we captured at fill
        df["edge_bps"] = df["quoted_spread_bps"]

        # Simulate subsequent rate moves
        # Positive move means rates went up (bad for receive-fixed fills)
        for horizon, col_name in [(1, "markout_1d"), (5, "markout_5d"), (20, "markout_20d")]:
            rate_move_bps = rng.normal(0, self.daily_rate_vol_bps * np.sqrt(horizon), len(df))

            # Markout = edge + market movement effect
            # For receive-fixed: rate drop = positive markout
            # For pay-fixed: rate rise = positive markout
            direction_sign = np.where(df["direction"] == "receive_fixed", -1, 1)
            market_effect = direction_sign * rate_move_bps

            # Scale by duration-like factor (longer tenor = more sensitivity)
            duration_factor = df["tenor"] / 10.0  # normalize to 10Y

            df[col_name] = df["edge_bps"] + market_effect * duration_factor

        return df

    def pnl_decomposition(
        self,
        filled_trades: pd.DataFrame,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Decompose P&L into components: edge, carry, curve_move, hedge_cost, residual.

        Parameters
        ----------
        filled_trades : DataFrame of filled trades
        seed : random seed

        Returns
        -------
        DataFrame with P&L components in bps of notional
        """
        rng = np.random.default_rng(seed)
        df = filled_trades.copy()

        if len(df) == 0:
            for col in ["edge_bps", "carry_bps", "curve_move_bps",
                         "hedge_cost_bps", "residual_bps", "total_pnl_bps"]:
                df[col] = np.nan
            return df

        # Edge: bid/ask capture
        df["edge_bps"] = df["quoted_spread_bps"]

        # Carry: proportional to tenor and rate level
        # Simplified: ~1-2 bps per month for typical positions
        df["carry_bps"] = 0.05 * df["tenor"]  # small positive carry

        # Curve move: random rate change impact
        rate_move = rng.normal(0, self.daily_rate_vol_bps * np.sqrt(5), len(df))
        direction_sign = np.where(df["direction"] == "receive_fixed", -1, 1)
        df["curve_move_bps"] = direction_sign * rate_move * df["tenor"] / 10.0

        # Hedge cost: proportional to tenor illiquidity
        liquid_tenors = {2, 5, 10}
        df["hedge_cost_bps"] = np.where(
            df["tenor"].isin(liquid_tenors), -0.25, -0.50
        )

        # Residual
        df["residual_bps"] = rng.normal(0, 0.1, len(df))

        # Total P&L
        df["total_pnl_bps"] = (
            df["edge_bps"]
            + df["carry_bps"]
            + df["curve_move_bps"]
            + df["hedge_cost_bps"]
            + df["residual_bps"]
        )

        return df

    def model_monitoring(
        self,
        rfqs: pd.DataFrame,
        predicted_probs: np.ndarray,
    ) -> dict:
        """Compare predicted vs actual hit rates for model calibration.

        Parameters
        ----------
        rfqs : full RFQ dataset (including misses)
        predicted_probs : model-predicted P(hit) for each RFQ

        Returns
        -------
        dict with:
            calibration_table: DataFrame with decile bins
            overall_hit_rate: float
            overall_predicted_rate: float
            brier_score: float
            drift_flag: bool (True if model appears miscalibrated)
        """
        df = rfqs.copy()
        df["predicted_prob"] = predicted_probs
        actual = df["was_hit"].astype(float)

        # Brier score
        brier = float(np.mean((predicted_probs - actual) ** 2))

        # Calibration by decile
        df["decile"] = pd.qcut(df["predicted_prob"], q=10, duplicates="drop", labels=False)
        cal_table = df.groupby("decile").agg(
            predicted_mean=("predicted_prob", "mean"),
            actual_mean=("was_hit", "mean"),
            count=("was_hit", "count"),
        ).reset_index()
        cal_table["gap"] = (cal_table["predicted_mean"] - cal_table["actual_mean"]).abs()

        # P&L by segment
        segment_stats = {}
        if "client_segment" in df.columns:
            seg_group = df.groupby("client_segment")
            for seg, group in seg_group:
                segment_stats[seg] = {
                    "hit_rate": float(group["was_hit"].mean()),
                    "avg_spread": float(group["quoted_spread_bps"].mean()),
                    "count": int(len(group)),
                }

        # Drift detection: flag if average calibration gap > 5%
        avg_gap = float(cal_table["gap"].mean())
        drift_flag = avg_gap > 0.05

        return {
            "calibration_table": cal_table,
            "overall_hit_rate": float(actual.mean()),
            "overall_predicted_rate": float(predicted_probs.mean()),
            "brier_score": brier,
            "avg_calibration_gap": avg_gap,
            "drift_flag": drift_flag,
            "segment_stats": segment_stats,
        }

    @staticmethod
    def summary_report(pnl_df: pd.DataFrame) -> dict:
        """Generate a summary report from P&L decomposition.

        Returns
        -------
        dict with aggregate P&L statistics
        """
        if len(pnl_df) == 0:
            return {"n_trades": 0}

        return {
            "n_trades": len(pnl_df),
            "total_pnl_bps_mean": float(pnl_df["total_pnl_bps"].mean()),
            "total_pnl_bps_median": float(pnl_df["total_pnl_bps"].median()),
            "total_pnl_bps_std": float(pnl_df["total_pnl_bps"].std()),
            "edge_mean": float(pnl_df["edge_bps"].mean()),
            "carry_mean": float(pnl_df["carry_bps"].mean()),
            "curve_move_mean": float(pnl_df["curve_move_bps"].mean()),
            "hedge_cost_mean": float(pnl_df["hedge_cost_bps"].mean()),
            "pct_profitable": float((pnl_df["total_pnl_bps"] > 0).mean() * 100),
            "sharpe_ratio": float(
                pnl_df["total_pnl_bps"].mean() / pnl_df["total_pnl_bps"].std()
                if pnl_df["total_pnl_bps"].std() > 0 else 0
            ),
        }
