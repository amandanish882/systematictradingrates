"""
Alpha signal research: carry, momentum, mean-reversion for rates/SOFR.
Composite model produces directional skew for quote optimization.
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional, List, Tuple


class CarrySignal:
    """Carry signal from yield curve steepness, z-scored across tenors."""

    def __init__(self, lookback: int = 63):
        self.lookback = lookback

    def compute(self, rates_df: pd.DataFrame) -> pd.Series:
        tenors = [c for c in rates_df.columns if c.startswith("UST_") or c.startswith("SOFR_")]
        if len(tenors) < 2:
            return pd.Series(dtype=float)
        latest = rates_df[tenors].iloc[-1]
        carry_proxy = latest.diff().dropna()
        if len(carry_proxy) < 2:
            return carry_proxy
        mu = carry_proxy.mean()
        sigma = carry_proxy.std()
        if sigma < 1e-12:
            return carry_proxy * 0.0
        return (carry_proxy - mu) / sigma

    def compute_timeseries(self, rates_df: pd.DataFrame) -> pd.DataFrame:
        tenors = [c for c in rates_df.columns if c.startswith("UST_")]
        if len(tenors) < 2:
            return pd.DataFrame()
        slopes = rates_df[tenors].diff(axis=1).iloc[:, 1:]
        rolling_mu = slopes.rolling(self.lookback, min_periods=10).mean()
        rolling_std = slopes.rolling(self.lookback, min_periods=10).std()
        rolling_std = rolling_std.replace(0, np.nan)
        return (slopes - rolling_mu) / rolling_std


class MomentumSignal:
    """Yield momentum: sign-flipped rate changes over multiple lookbacks."""

    DEFAULT_LOOKBACKS = [21, 63, 126]

    def __init__(self, lookbacks: Optional[List[int]] = None, weights: Optional[List[float]] = None):
        self.lookbacks = lookbacks or self.DEFAULT_LOOKBACKS
        self.weights = weights or [1.0 / len(self.lookbacks)] * len(self.lookbacks)

    def compute(self, rates_df: pd.DataFrame) -> pd.Series:
        tenors = [c for c in rates_df.columns if c.startswith("UST_") or c.startswith("SOFR_")]
        if rates_df.empty or len(tenors) == 0:
            return pd.Series(dtype=float)
        blended = pd.Series(0.0, index=tenors)
        for lb, w in zip(self.lookbacks, self.weights):
            if len(rates_df) <= lb:
                continue
            chg = rates_df[tenors].iloc[-1] - rates_df[tenors].iloc[-lb - 1]
            z = chg
            sigma = chg.std()
            if sigma > 1e-12:
                z = (chg - chg.mean()) / sigma
            blended += -w * z  # sign-flip: falling yields = positive signal
        return blended

    def compute_timeseries(self, rates_df: pd.DataFrame) -> pd.DataFrame:
        tenors = [c for c in rates_df.columns if c.startswith("UST_")]
        results = pd.DataFrame(0.0, index=rates_df.index, columns=tenors)
        for lb, w in zip(self.lookbacks, self.weights):
            chg = rates_df[tenors].diff(lb)
            rolling_std = chg.rolling(lb, min_periods=10).std().replace(0, np.nan)
            z = (chg - chg.rolling(lb, min_periods=10).mean()) / rolling_std
            results += -w * z.fillna(0)
        return results


class MeanReversionSignal:
    """Mean-reversion on spread/butterfly: fade extreme z-scores."""

    DEFAULT_SPREADS = {"2s10s": ("UST_2Y", "UST_10Y"), "5s30s": ("UST_5Y", "UST_30Y")}
    DEFAULT_BUTTERFLIES = {"2s5s10s": ("UST_2Y", "UST_5Y", "UST_10Y")}

    def __init__(self, lookback: int = 63,
                 spreads: Optional[Dict] = None,
                 butterflies: Optional[Dict] = None):
        self.lookback = lookback
        self.spreads = spreads or self.DEFAULT_SPREADS
        self.butterflies = butterflies or self.DEFAULT_BUTTERFLIES

    def _compute_spread(self, rates_df: pd.DataFrame, short_col: str, long_col: str) -> pd.Series:
        if short_col not in rates_df.columns or long_col not in rates_df.columns:
            return pd.Series(dtype=float)
        spread = rates_df[long_col] - rates_df[short_col]
        mu = spread.rolling(self.lookback, min_periods=10).mean()
        sigma = spread.rolling(self.lookback, min_periods=10).std().replace(0, np.nan)
        z = (spread - mu) / sigma
        return -z  # fade: negative z means spread too tight, expect widening

    def _compute_butterfly(self, rates_df: pd.DataFrame,
                           short_col: str, belly_col: str, long_col: str) -> pd.Series:
        cols = [short_col, belly_col, long_col]
        if not all(c in rates_df.columns for c in cols):
            return pd.Series(dtype=float)
        bfly = rates_df[short_col] + rates_df[long_col] - 2 * rates_df[belly_col]
        mu = bfly.rolling(self.lookback, min_periods=10).mean()
        sigma = bfly.rolling(self.lookback, min_periods=10).std().replace(0, np.nan)
        z = (bfly - mu) / sigma
        return -z

    def compute(self, rates_df: pd.DataFrame) -> Dict[str, float]:
        signals = {}
        for name, (s, l) in self.spreads.items():
            ts = self._compute_spread(rates_df, s, l)
            if not ts.empty and not np.isnan(ts.iloc[-1]):
                signals[name] = float(ts.iloc[-1])
        for name, (s, b, l) in self.butterflies.items():
            ts = self._compute_butterfly(rates_df, s, b, l)
            if not ts.empty and not np.isnan(ts.iloc[-1]):
                signals[name] = float(ts.iloc[-1])
        return signals


TENOR_MAP = {"2Y": "UST_2Y", "5Y": "UST_5Y", "10Y": "UST_10Y", "30Y": "UST_30Y"}


class CompositeAlphaModel:
    """Blends carry, momentum, mean-reversion into directional skew per tenor."""

    def __init__(self, carry_wt: float = 0.40, mom_wt: float = 0.35, mr_wt: float = 0.25,
                 max_skew_bps: float = 2.0):
        self.carry_wt = carry_wt
        self.mom_wt = mom_wt
        self.mr_wt = mr_wt
        self.max_skew_bps = max_skew_bps
        self.carry = CarrySignal()
        self.momentum = MomentumSignal()
        self.mean_reversion = MeanReversionSignal()

    def compute_signals(self, rates_df: pd.DataFrame) -> Dict:
        carry_z = self.carry.compute(rates_df)
        mom_z = self.momentum.compute(rates_df)
        mr_signals = self.mean_reversion.compute(rates_df)

        tenors = [c for c in rates_df.columns if c.startswith("UST_")]
        composite = pd.Series(0.0, index=tenors)
        for t in tenors:
            if t in carry_z.index:
                composite[t] += self.carry_wt * carry_z[t]
            if t in mom_z.index:
                composite[t] += self.mom_wt * mom_z[t]

        mr_avg = np.mean(list(mr_signals.values())) if mr_signals else 0.0
        composite += self.mr_wt * mr_avg

        skew_by_tenor = {}
        for t in tenors:
            raw = composite.get(t, 0.0)
            if np.isnan(raw):
                raw = 0.0
            skew = np.clip(raw, -1.0, 1.0) * self.max_skew_bps
            skew_by_tenor[t] = round(float(skew), 4)

        return {
            "carry_z": carry_z.to_dict() if isinstance(carry_z, pd.Series) else {},
            "momentum_z": mom_z.to_dict() if isinstance(mom_z, pd.Series) else {},
            "mean_reversion": mr_signals,
            "composite": composite.to_dict(),
            "skew_by_tenor": skew_by_tenor,
        }

    def skew_for_rfq(self, rates_df: pd.DataFrame, tenor_label: str, direction: str) -> float:
        signals = self.compute_signals(rates_df)
        col = TENOR_MAP.get(tenor_label, f"UST_{tenor_label}")
        skew = signals["skew_by_tenor"].get(col, 0.0)
        if direction.upper() == "BUY":
            return -skew
        return skew
