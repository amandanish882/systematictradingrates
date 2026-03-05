"""Tests for C++ execution kernel (pricing_kernel module)."""
import pytest

try:
    import pricing_kernel as pk
    HAS_KERNEL = True
except ImportError:
    HAS_KERNEL = False


@pytest.mark.skipif(not HAS_KERNEL, reason="C++ kernel not compiled")
class TestCppExecutionKernel:
    def test_twap_schedule(self):
        slices = pk.twap_schedule(100, 13)
        assert len(slices) == 13
        total = sum(s.quantity for s in slices)
        assert total == 100

    def test_vwap_schedule(self):
        slices = pk.vwap_schedule(100)
        assert len(slices) == 13
        total = sum(s.quantity for s in slices)
        assert total == 100

    def test_adaptive_schedule(self):
        slices = pk.adaptive_schedule(100, 1.5, 13)
        assert len(slices) == 13
        total = sum(s.quantity for s in slices)
        assert total == 100

    def test_almgren_chriss(self):
        engine = pk.AlmgrenChrissEngine(1e-6, 2.5e-4, 1e-6)
        cost = engine.total_cost(100, 1200000, 9.5, 60.0)
        assert cost.total_bps > 0
        assert cost.permanent_bps >= 0

    def test_optimal_horizon(self):
        engine = pk.AlmgrenChrissEngine()
        h = engine.optimal_horizon(100, 1200000, 9.5)
        assert 5.0 <= h <= 390.0

    def test_futures_specs(self):
        specs = pk.treasury_futures_specs()
        assert len(specs) == 4
        tickers = [s.ticker for s in specs]
        assert "ZN" in tickers

    def test_get_futures_spec(self):
        spec = pk.get_futures_spec("ZN")
        assert spec.tenor == 10
        assert spec.avg_daily_volume == 1200000

    def test_impact_curve(self):
        engine = pk.AlmgrenChrissEngine()
        curve = engine.impact_curve(100, 1200000, 9.5, 10)
        assert len(curve) == 10
