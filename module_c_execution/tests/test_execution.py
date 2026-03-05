"""Tests for execution."""
import numpy as np
import pytest
from module_c_execution.market_impact import AlmgrenChrissModel, TREASURY_FUTURES
from module_c_execution.execution_scheduler import (
    TWAPScheduler, VWAPScheduler, AdaptiveScheduler, compare_strategies
)


class TestAlmgrenChrissModel:
    def test_total_cost(self):
        model = AlmgrenChrissModel()
        result = model.total_cost(100, 1_200_000, 9.5, 60.0)
        assert "permanent_bps" in result
        assert "temporary_bps" in result
        assert result["total_bps"] > 0

    def test_optimal_horizon(self):
        model = AlmgrenChrissModel()
        h = model.optimal_execution_horizon(100, 1_200_000, 9.5)
        assert 5.0 <= h <= 390.0

    def test_cost_for_futures(self):
        model = AlmgrenChrissModel()
        result = model.cost_for_futures("ZN", 50)
        assert result.ticker == "ZN"
        assert result.total_cost_bps > 0

    def test_impact_curve(self):
        model = AlmgrenChrissModel()
        result = model.impact_curve(100, 1_200_000, 9.5)
        assert len(result["horizon_minutes"]) == 20


class TestTWAPScheduler:
    def test_total_quantity(self):
        sched = TWAPScheduler(n_slices=13)
        slices = sched.schedule(100)
        assert sum(s.quantity for s in slices) == 100
        assert len(slices) == 13

    def test_equal_distribution(self):
        sched = TWAPScheduler(n_slices=10)
        slices = sched.schedule(100)
        assert all(s.quantity == 10 for s in slices)


class TestVWAPScheduler:
    def test_total_quantity(self):
        sched = VWAPScheduler()
        slices = sched.schedule(100)
        assert sum(s.quantity for s in slices) == 100

    def test_u_shape(self):
        sched = VWAPScheduler()
        slices = sched.schedule(1000)
        assert slices[0].quantity > slices[5].quantity
        assert slices[-1].quantity > slices[5].quantity


class TestAdaptiveScheduler:
    def test_total_quantity(self):
        sched = AdaptiveScheduler(kappa=1.5, n_slices=13)
        slices = sched.schedule(100)
        assert sum(s.quantity for s in slices) == 100

    def test_front_loaded(self):
        sched = AdaptiveScheduler(kappa=3.0, n_slices=13)
        slices = sched.schedule(100)
        first_half = sum(s.quantity for s in slices[:6])
        second_half = sum(s.quantity for s in slices[6:])
        assert first_half > second_half


class TestCompareStrategies:
    def test_returns_three(self):
        result = compare_strategies(100)
        assert set(result.keys()) == {"TWAP", "VWAP", "Adaptive"}
        for name, slices in result.items():
            assert sum(s.quantity for s in slices) == 100
