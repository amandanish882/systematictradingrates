"""
Tests for Module C: Auto-Quoter Engine.

Tests cover:
1. RFQ Generation -- output schema, tenor distribution, hit-rate range, notional bounds
2. Win Probability Model -- AUC, calibration quality, prediction range
3. Quote Optimizer -- spread bounds, output schema, backtest results
4. Markout P&L -- output columns, decomposition identity, empty-input handling
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Path setup -- identical pattern to module_a tests
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from module_a_curves.curve_bootstrapper import (
    CurveBootstrapper,
    CurveInstrument,
    DayCountConvention,
    DiscountCurve,
    InstrumentType,
)
from module_b_trading.swap_pricer import SwapPricer
from module_b_trading.rfq_generator import RFQGenerator
from module_b_trading.win_probability import WinProbabilityModel
from module_b_trading.quote_optimizer import QuoteOptimizer
from module_b_trading.markout_pnl import MarkoutAnalyzer


# ======================================================================
# Shared fixtures
# ======================================================================

@pytest.fixture(scope="module")
def instruments():
    """Same instrument set as module_a tests: deposits at ON, 1M, 3M
    and swaps at 1Y through 30Y."""
    return [
        # Deposits (short end)
        CurveInstrument(InstrumentType.DEPOSIT, 1 / 360, 0.0434, DayCountConvention.ACT_360),
        CurveInstrument(InstrumentType.DEPOSIT, 1 / 12, 0.0436, DayCountConvention.ACT_360),
        CurveInstrument(InstrumentType.DEPOSIT, 3 / 12, 0.0436, DayCountConvention.ACT_360),
        # Swaps (long end)
        CurveInstrument(InstrumentType.SWAP, 1.0, 0.0422, DayCountConvention.THIRTY_360, 2),
        CurveInstrument(InstrumentType.SWAP, 2.0, 0.0424, DayCountConvention.THIRTY_360, 2),
        CurveInstrument(InstrumentType.SWAP, 3.0, 0.0418, DayCountConvention.THIRTY_360, 2),
        CurveInstrument(InstrumentType.SWAP, 5.0, 0.0438, DayCountConvention.THIRTY_360, 2),
        CurveInstrument(InstrumentType.SWAP, 7.0, 0.0452, DayCountConvention.THIRTY_360, 2),
        CurveInstrument(InstrumentType.SWAP, 10.0, 0.0457, DayCountConvention.THIRTY_360, 2),
        CurveInstrument(InstrumentType.SWAP, 20.0, 0.0485, DayCountConvention.THIRTY_360, 2),
        CurveInstrument(InstrumentType.SWAP, 30.0, 0.0478, DayCountConvention.THIRTY_360, 2),
    ]


@pytest.fixture(scope="module")
def curve(instruments):
    """Bootstrap a real discount curve from the test instruments."""
    bs = CurveBootstrapper(interpolation_method="log_linear")
    return bs.bootstrap(instruments, "2024-12-31")


@pytest.fixture(scope="module")
def pricer(curve):
    """Swap pricer backed by the bootstrapped curve."""
    return SwapPricer(curve)


@pytest.fixture(scope="module")
def rfqs(curve, pricer):
    """Generate 1 000 synthetic RFQs for reuse across tests."""
    gen = RFQGenerator()
    return gen.generate(
        n_rfqs=1000,
        curve=curve,
        pricer=pricer,
        start_date="2024-01-02",
        end_date="2024-06-28",
        seed=42,
    )


@pytest.fixture(scope="module")
def rfqs_with_spread_col(rfqs):
    """RFQ DataFrame with 'spread_bps' column added so that
    WinProbabilityModel.prepare_features can consume it directly."""
    df = rfqs.copy()
    df["spread_bps"] = df["quoted_spread_bps"]
    return df


@pytest.fixture(scope="module")
def trained_win_model(rfqs_with_spread_col):
    """A WinProbabilityModel trained on the synthetic RFQ dataset."""
    wpm = WinProbabilityModel()
    wpm.train(rfqs_with_spread_col)
    return wpm


# ======================================================================
# 1. RFQ Generation tests
# ======================================================================

class TestRFQGeneration:
    """Validates the schema and statistical properties of generated RFQs."""

    EXPECTED_COLUMNS = [
        "timestamp",
        "client_id",
        "client_segment",
        "tenor",
        "direction",
        "notional",
        "market_mid",
        "quoted_spread_bps",
        "was_hit",
        "fill_price",
        "curve_slope",
        "hour_of_day",
    ]

    def test_rfq_output_columns(self, rfqs):
        """Output DataFrame must contain exactly 12 expected columns."""
        assert set(rfqs.columns) == set(self.EXPECTED_COLUMNS), (
            f"Column mismatch.\n"
            f"  Missing : {set(self.EXPECTED_COLUMNS) - set(rfqs.columns)}\n"
            f"  Extra   : {set(rfqs.columns) - set(self.EXPECTED_COLUMNS)}"
        )
        assert len(rfqs.columns) == 12

    def test_rfq_tenor_distribution(self, rfqs):
        """All tenors should be drawn from the benchmark set {2,3,5,7,10,20,30}."""
        valid_tenors = {2, 3, 5, 7, 10, 20, 30}
        actual_tenors = set(rfqs["tenor"].unique())
        assert actual_tenors.issubset(valid_tenors), (
            f"Unexpected tenors: {actual_tenors - valid_tenors}"
        )
        # With 1 000 RFQs all tenors should appear at least once
        assert actual_tenors == valid_tenors, (
            f"Missing tenors: {valid_tenors - actual_tenors}"
        )

    def test_rfq_hit_rate_range(self, rfqs):
        """Overall hit rate should be between 20% and 80%."""
        hit_rate = rfqs["was_hit"].mean()
        assert 0.20 <= hit_rate <= 0.80, (
            f"Hit rate {hit_rate:.2%} is outside [20%, 80%]"
        )

    def test_rfq_notional_range(self, rfqs):
        """All notionals should fall within [5 MM, 500 MM]."""
        assert rfqs["notional"].min() >= 5e6, (
            f"Min notional {rfqs['notional'].min():.0f} < 5 000 000"
        )
        assert rfqs["notional"].max() <= 500e6, (
            f"Max notional {rfqs['notional'].max():.0f} > 500 000 000"
        )


# ======================================================================
# 2. Win Probability tests
# ======================================================================

class TestWinProbability:
    """Validates the logistic win-probability model."""

    def test_auc_above_threshold(self, rfqs_with_spread_col):
        """Test AUC on an independently trained model exceeds 0.60."""
        wpm = WinProbabilityModel()
        metrics = wpm.train(rfqs_with_spread_col)
        assert metrics["test_auc"] > 0.60, (
            f"Test AUC {metrics['test_auc']:.4f} <= 0.60"
        )

    def test_calibration_reasonable(self, trained_win_model, rfqs_with_spread_col):
        """Average calibration gap across deciles should be < 10%."""
        eval_result = trained_win_model.evaluate(rfqs_with_spread_col)
        calibration = eval_result["calibration"]

        # Compute average |predicted - actual| across populated bins
        gaps = []
        for entry in calibration:
            if entry["count"] > 0 and not np.isnan(entry["predicted_mean"]):
                gaps.append(
                    abs(entry["predicted_mean"] - entry["actual_mean"])
                )
        avg_gap = np.mean(gaps) if gaps else 0.0
        assert avg_gap < 0.10, (
            f"Average calibration gap {avg_gap:.4f} >= 0.10"
        )

    def test_predictions_in_range(self, trained_win_model, rfqs_with_spread_col):
        """All predicted probabilities must lie in [0, 1]."""
        features = trained_win_model.prepare_features(rfqs_with_spread_col)
        probs = trained_win_model.predict_hit_probability(features, spread_bps=3.0)
        assert np.all(probs >= 0.0), "Some predicted probabilities are < 0"
        assert np.all(probs <= 1.0), "Some predicted probabilities are > 1"


# ======================================================================
# 3. Quote Optimizer tests
# ======================================================================

class TestQuoteOptimizer:
    """Validates the quote optimisation engine."""

    # Grid search boundaries from quote_optimizer.py
    SPREAD_MIN_BPS = 0.5
    SPREAD_MAX_BPS = 10.0

    def test_optimizer_respects_min_max_spread(
        self, trained_win_model, rfqs_with_spread_col
    ):
        """All optimised spreads must fall within the grid search bounds."""
        optimizer = QuoteOptimizer(trained_win_model)
        features = trained_win_model.prepare_features(rfqs_with_spread_col)

        # Test on first 20 RFQs (grid search is expensive per row)
        for i in range(min(20, len(features))):
            result = optimizer.optimal_quote(features.iloc[i])
            spread = result["optimal_spread_bps"]
            assert self.SPREAD_MIN_BPS <= spread <= self.SPREAD_MAX_BPS, (
                f"RFQ {i}: optimal spread {spread:.4f} outside "
                f"[{self.SPREAD_MIN_BPS}, {self.SPREAD_MAX_BPS}]"
            )

    def test_optimizer_output_columns(
        self, trained_win_model, rfqs_with_spread_col
    ):
        """optimal_quote() must return all required keys."""
        optimizer = QuoteOptimizer(trained_win_model)
        features = trained_win_model.prepare_features(rfqs_with_spread_col)
        result = optimizer.optimal_quote(features.iloc[0])

        expected_keys = {
            "optimal_spread_bps",
            "expected_pnl_bps",
            "hit_probability",
            "cost_bps",
            "alpha_skew_bps",
            "guardrail_flags",
        }
        assert set(result.keys()) == expected_keys, (
            f"Key mismatch.\n"
            f"  Missing : {expected_keys - set(result.keys())}\n"
            f"  Extra   : {set(result.keys()) - expected_keys}"
        )

    def test_backtest_returns_results(
        self, trained_win_model, rfqs_with_spread_col
    ):
        """Backtest on a small slice must return non-empty aggregate stats."""
        optimizer = QuoteOptimizer(trained_win_model)

        # Use only 10 RFQs to keep the test fast
        small_rfqs = rfqs_with_spread_col.head(10).copy()
        stats = optimizer.backtest(small_rfqs)

        assert "total_expected_pnl" in stats
        assert "avg_spread" in stats
        assert "avg_hit_prob" in stats
        assert "n_guardrails_triggered" in stats
        # avg_spread should be within grid bounds
        assert stats["avg_spread"] >= self.SPREAD_MIN_BPS
        assert stats["avg_spread"] <= self.SPREAD_MAX_BPS


# ======================================================================
# 4. Markout P&L tests
# ======================================================================

class TestMarkoutPnL:
    """Validates the markout and P&L attribution engine."""

    @pytest.fixture()
    def filled_trades(self, rfqs):
        """Subset of RFQs that were actually hit (filled)."""
        return rfqs[rfqs["was_hit"]].copy()

    def test_markout_columns(self, filled_trades):
        """compute_markouts must add markout_1d, markout_5d, markout_20d, edge_bps."""
        analyzer = MarkoutAnalyzer()
        result = analyzer.compute_markouts(filled_trades, seed=42)

        for col in ["markout_1d", "markout_5d", "markout_20d", "edge_bps"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_pnl_decomposition_sums(self, filled_trades):
        """total_pnl_bps must equal edge + carry + curve_move + hedge_cost + residual."""
        analyzer = MarkoutAnalyzer()
        result = analyzer.pnl_decomposition(filled_trades, seed=42)

        reconstructed = (
            result["edge_bps"]
            + result["carry_bps"]
            + result["curve_move_bps"]
            + result["hedge_cost_bps"]
            + result["residual_bps"]
        )
        diff = (result["total_pnl_bps"] - reconstructed).abs()
        assert diff.max() < 1e-10, (
            f"Max decomposition residual: {diff.max():.2e}"
        )

    def test_empty_trades_handled(self):
        """An empty DataFrame should not crash and should return the right schema."""
        empty_df = pd.DataFrame(columns=[
            "fill_price", "market_mid", "quoted_spread_bps",
            "tenor", "notional", "direction",
        ])
        analyzer = MarkoutAnalyzer()

        # compute_markouts on empty input
        markouts = analyzer.compute_markouts(empty_df, seed=42)
        assert len(markouts) == 0
        for col in ["markout_1d", "markout_5d", "markout_20d", "edge_bps"]:
            assert col in markouts.columns, (
                f"Empty markout result missing column: {col}"
            )

        # pnl_decomposition on empty input
        pnl = analyzer.pnl_decomposition(empty_df, seed=42)
        assert len(pnl) == 0
        for col in ["edge_bps", "carry_bps", "curve_move_bps",
                     "hedge_cost_bps", "residual_bps", "total_pnl_bps"]:
            assert col in pnl.columns, (
                f"Empty P&L result missing column: {col}"
            )
