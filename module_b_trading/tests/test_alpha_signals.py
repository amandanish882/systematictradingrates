"""Tests for trading.alpha_signals."""
import numpy as np
import pandas as pd
import pytest
from module_b_trading.alpha_signals import (
    CarrySignal, MomentumSignal, MeanReversionSignal, CompositeAlphaModel
)


def _sample_rates(n=130):
    np.random.seed(42)
    dates = pd.bdate_range(end="2024-12-31", periods=n)
    return pd.DataFrame({
        "UST_2Y": 4.50 + np.cumsum(np.random.normal(0, 0.02, n)),
        "UST_5Y": 4.20 + np.cumsum(np.random.normal(0, 0.03, n)),
        "UST_10Y": 4.00 + np.cumsum(np.random.normal(0, 0.04, n)),
        "UST_30Y": 4.30 + np.cumsum(np.random.normal(0, 0.05, n)),
    }, index=dates)


class TestCarrySignal:
    def test_compute_returns_series(self):
        df = _sample_rates()
        sig = CarrySignal()
        result = sig.compute(df)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_z_scored(self):
        df = _sample_rates()
        sig = CarrySignal()
        result = sig.compute(df)
        assert abs(result.mean()) < 1.5

    def test_timeseries(self):
        df = _sample_rates()
        sig = CarrySignal()
        result = sig.compute_timeseries(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(df)


class TestMomentumSignal:
    def test_compute_returns_series(self):
        df = _sample_rates()
        sig = MomentumSignal()
        result = sig.compute(df)
        assert isinstance(result, pd.Series)

    def test_custom_lookbacks(self):
        df = _sample_rates()
        sig = MomentumSignal(lookbacks=[10, 21])
        result = sig.compute(df)
        assert len(result) > 0


class TestMeanReversionSignal:
    def test_compute_returns_dict(self):
        df = _sample_rates()
        sig = MeanReversionSignal()
        result = sig.compute(df)
        assert isinstance(result, dict)
        assert "2s10s" in result

    def test_butterfly(self):
        df = _sample_rates()
        sig = MeanReversionSignal()
        result = sig.compute(df)
        assert "2s5s10s" in result


class TestCompositeAlphaModel:
    def test_compute_signals(self):
        df = _sample_rates()
        model = CompositeAlphaModel()
        result = model.compute_signals(df)
        assert "carry_z" in result
        assert "momentum_z" in result
        assert "mean_reversion" in result
        assert "skew_by_tenor" in result

    def test_skew_bounded(self):
        df = _sample_rates()
        model = CompositeAlphaModel(max_skew_bps=2.0)
        result = model.compute_signals(df)
        for v in result["skew_by_tenor"].values():
            assert abs(v) <= 2.0

    def test_skew_for_rfq(self):
        df = _sample_rates()
        model = CompositeAlphaModel()
        skew_buy = model.skew_for_rfq(df, "10Y", "BUY")
        skew_sell = model.skew_for_rfq(df, "10Y", "SELL")
        assert skew_buy == -skew_sell
