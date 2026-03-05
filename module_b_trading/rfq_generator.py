"""
RFQ generator: produces realistic synthetic Request-for-Quote data for
interest rate swaps.

WHY SYNTHETIC
-------------
Real RFQ data is proprietary and subject to strict confidentiality
agreements.  This generator is calibrated to observable market
characteristics -- tenor concentration around benchmark maturities,
lognormal notional sizes, and client-segment-dependent hit rates --
so that downstream models (win-probability, quote optimisation, P&L
attribution) can be developed and validated without access to
dealer flow data.

Generation Process (per RFQ)
----------------------------
1.  **Timestamp**: uniform draw in [start_date, end_date], filtered to
    business hours 08:00-17:00 ET.
2.  **Client**: segment sampled from SEGMENT share weights; client_id
    drawn uniformly within a pool of 50 counterparties.
3.  **Tenor**: categorical draw from TENOR_WEIGHTS (benchmark tenors).
4.  **Direction**: pay_fixed / receive_fixed with equal probability.
5.  **Notional**: lognormal draw clipped to [min_mm, max_mm] * 1e6.
6.  **Market mid**: par swap rate from the pricer at the sampled tenor.
7.  **Quoted spread**: uniform in [1.0, 6.0] bps.
8.  **Hit probability**: logistic model whose inputs are spread, notional,
    and client price-sensitivity.
9.  **Was hit**: Bernoulli draw at P(hit).
10. **Fill price**: if hit, market_mid +/- spread / 10 000 (sign follows
    direction convention).
11. **Curve slope**: zero_rate(10) - zero_rate(2), a useful feature for
    downstream models.

Output columns
--------------
timestamp, client_id, client_segment, tenor, direction, notional,
market_mid, quoted_spread_bps, was_hit, fill_price, curve_slope,
hour_of_day
"""

import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup for cross-module imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module_a_curves.curve_bootstrapper import DiscountCurve
from module_b_trading.swap_pricer import SwapPricer

logger = logging.getLogger(__name__)


class RFQGenerator:
    """Generates realistic synthetic RFQ data for interest rate swaps.

    The generator samples each field from distributions calibrated to
    publicly known characteristics of the USD rates market.  The hit /
    miss outcome is driven by a logistic model so that downstream
    win-probability estimators have a non-trivial signal to learn from.

    Class-Level Constants
    ---------------------
    TENOR_WEIGHTS : dict[int, float]
        Probability mass by benchmark swap tenor (years).  Weights sum
        to 1.0 and reflect observed concentration around 2Y, 5Y, and 10Y.
    SIZE_DISTRIBUTION : dict[str, float]
        Parameters for the lognormal notional distribution (in millions).
    CLIENT_SEGMENTS : dict[str, dict]
        Segment-level attributes:
        - ``share``: proportion of RFQs from this segment.
        - ``price_sensitivity``: input to the logistic hit model.
        - ``base_hit_rate``: indicative unconditional hit rate (used
          only for documentation -- the actual rate emerges from the
          logistic model).

    Examples
    --------
    >>> gen = RFQGenerator()
    >>> rfqs = gen.generate(
    ...     n_rfqs=5000,
    ...     curve=curve,
    ...     pricer=pricer,
    ...     start_date="2024-01-02",
    ...     end_date="2024-06-28",
    ... )
    >>> rfqs.shape
    (5000, 12)
    """

    # ------------------------------------------------------------------
    # Calibrated constants
    # ------------------------------------------------------------------
    TENOR_WEIGHTS: Dict[int, float] = {
        2: 0.25,
        3: 0.10,
        5: 0.25,
        7: 0.08,
        10: 0.20,
        20: 0.05,
        30: 0.07,
    }

    SIZE_DISTRIBUTION: Dict[str, float] = {
        "mean_mm": 50,
        "std_mm": 80,
        "min_mm": 5,
        "max_mm": 500,
    }

    CLIENT_SEGMENTS: Dict[str, Dict[str, float]] = {
        "hedge_fund": {
            "share": 0.30,
            "price_sensitivity": 0.8,
            "base_hit_rate": 0.35,
        },
        "asset_manager": {
            "share": 0.35,
            "price_sensitivity": 0.5,
            "base_hit_rate": 0.45,
        },
        "insurance": {
            "share": 0.15,
            "price_sensitivity": 0.3,
            "base_hit_rate": 0.55,
        },
        "corporate": {
            "share": 0.10,
            "price_sensitivity": 0.2,
            "base_hit_rate": 0.60,
        },
        "bank": {
            "share": 0.10,
            "price_sensitivity": 0.9,
            "base_hit_rate": 0.30,
        },
    }

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self) -> None:
        """Initialise the RFQ generator (stateless -- all config is class-level)."""
        # Pre-compute derived arrays for efficient sampling
        self._tenors = np.array(list(self.TENOR_WEIGHTS.keys()))
        tenor_probs = np.array(list(self.TENOR_WEIGHTS.values()))
        self._tenor_probs = tenor_probs / tenor_probs.sum()

        self._segment_names = list(self.CLIENT_SEGMENTS.keys())
        seg_shares = np.array(
            [self.CLIENT_SEGMENTS[s]["share"] for s in self._segment_names]
        )
        self._segment_probs = seg_shares / seg_shares.sum()

        self._segment_sensitivity = {
            seg: attrs["price_sensitivity"]
            for seg, attrs in self.CLIENT_SEGMENTS.items()
        }

    # ------------------------------------------------------------------
    # Main generation method
    # ------------------------------------------------------------------
    def generate(
        self,
        n_rfqs: int,
        curve: DiscountCurve,
        pricer: SwapPricer,
        start_date: str,
        end_date: str,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Generate a DataFrame of synthetic RFQ records.

        Parameters
        ----------
        n_rfqs : int
            Number of RFQs to generate.
        curve : DiscountCurve
            Bootstrapped discount curve used to derive zero rates and
            the curve-slope feature.
        pricer : SwapPricer
            Swap pricer providing par swap rates (market mid).
        start_date : str
            Inclusive start of the observation window (``YYYY-MM-DD``).
        end_date : str
            Inclusive end of the observation window (``YYYY-MM-DD``).
        seed : int, optional
            Random seed for reproducibility (default 42).

        Returns
        -------
        pd.DataFrame
            DataFrame with ``n_rfqs`` rows and columns:
            ``timestamp``, ``client_id``, ``client_segment``, ``tenor``,
            ``direction``, ``notional``, ``market_mid``,
            ``quoted_spread_bps``, ``was_hit``, ``fill_price``,
            ``curve_slope``, ``hour_of_day``.

        Raises
        ------
        ValueError
            If ``n_rfqs < 1`` or ``start_date >= end_date``.
        """
        if n_rfqs < 1:
            raise ValueError(f"n_rfqs must be >= 1, got {n_rfqs}")

        rng = np.random.default_rng(seed)
        start_ts = pd.Timestamp(start_date, tz="US/Eastern")
        end_ts = pd.Timestamp(end_date, tz="US/Eastern")

        if start_ts >= end_ts:
            raise ValueError(
                f"start_date ({start_date}) must be before end_date ({end_date})"
            )

        logger.info(
            "Generating %d RFQs from %s to %s (seed=%d)",
            n_rfqs, start_date, end_date, seed,
        )

        # ----------------------------------------------------------
        # Pre-compute curve features that are constant across RFQs
        # ----------------------------------------------------------
        curve_slope = curve.zero_rate(10) - curve.zero_rate(2)

        # Cache par rates for each benchmark tenor
        par_rate_cache: Dict[int, float] = {}
        for tenor in self._tenors:
            par_rate_cache[int(tenor)] = pricer.par_rate(float(tenor))

        # ----------------------------------------------------------
        # Vectorised sampling where possible
        # ----------------------------------------------------------
        # 1. Timestamps -- uniform draw then snap to business hours
        timestamps = self._sample_timestamps(rng, start_ts, end_ts, n_rfqs)

        # 2. Client segments and IDs
        segment_indices = rng.choice(
            len(self._segment_names), size=n_rfqs, p=self._segment_probs
        )
        segments = [self._segment_names[i] for i in segment_indices]
        client_ids = [f"C{rng.integers(1, 51):03d}" for _ in range(n_rfqs)]

        # 3. Tenors
        tenors = rng.choice(self._tenors, size=n_rfqs, p=self._tenor_probs)

        # 4. Directions
        directions = rng.choice(
            ["pay_fixed", "receive_fixed"], size=n_rfqs
        )

        # 5. Notionals -- lognormal, clipped
        notionals = self._sample_notionals(rng, n_rfqs)

        # 6. Quoted spreads -- uniform [1.0, 6.0] bps
        quoted_spreads = rng.uniform(1.0, 6.0, size=n_rfqs)

        # ----------------------------------------------------------
        # Row-level derivations
        # ----------------------------------------------------------
        records: List[dict] = []
        for i in range(n_rfqs):
            tenor_i = int(tenors[i])
            segment_i = segments[i]
            direction_i = directions[i]
            notional_i = float(notionals[i])
            spread_i = float(quoted_spreads[i])
            timestamp_i = timestamps[i]

            # 6. Market mid
            market_mid = par_rate_cache[tenor_i]

            # 7. Price sensitivity for this segment
            price_sens = self._segment_sensitivity[segment_i]

            # 8. Hit probability via logistic model
            logit = (
                1.5
                - 0.5 * spread_i
                + 0.3 * np.log(notional_i / 50e6)
                - 1.0 * price_sens
            )
            p_hit = 1.0 / (1.0 + np.exp(-logit))

            # 9. Was hit?
            was_hit = bool(rng.random() < p_hit)

            # 10. Fill price (only meaningful if hit)
            if was_hit:
                spread_decimal = spread_i / 10_000.0
                if direction_i == "pay_fixed":
                    fill_price = market_mid + spread_decimal
                else:
                    fill_price = market_mid - spread_decimal
            else:
                fill_price = np.nan

            records.append(
                {
                    "timestamp": timestamp_i,
                    "client_id": client_ids[i],
                    "client_segment": segment_i,
                    "tenor": tenor_i,
                    "direction": direction_i,
                    "notional": notional_i,
                    "market_mid": market_mid,
                    "quoted_spread_bps": round(spread_i, 4),
                    "was_hit": was_hit,
                    "fill_price": fill_price,
                    "curve_slope": round(curve_slope, 6),
                    "hour_of_day": timestamp_i.hour,
                }
            )

        rfqs = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)

        logger.info(
            "Generated %d RFQs | hit rate %.2f%% | tenors %s",
            len(rfqs),
            rfqs["was_hit"].mean() * 100,
            sorted(rfqs["tenor"].unique()),
        )
        return rfqs

    # ------------------------------------------------------------------
    # Sampling helpers
    # ------------------------------------------------------------------
    def _sample_timestamps(
        self,
        rng: np.random.Generator,
        start: pd.Timestamp,
        end: pd.Timestamp,
        n: int,
    ) -> List[pd.Timestamp]:
        """Sample ``n`` timestamps uniformly in [start, end], business hours only.

        Business hours are defined as 08:00-17:00 US/Eastern, Monday
        through Friday.

        Parameters
        ----------
        rng : np.random.Generator
            Seeded random number generator.
        start : pd.Timestamp
            Timezone-aware start bound.
        end : pd.Timestamp
            Timezone-aware end bound.
        n : int
            Number of timestamps to sample.

        Returns
        -------
        list[pd.Timestamp]
            Sorted list of timezone-aware timestamps in US/Eastern.
        """
        total_seconds = int((end - start).total_seconds())
        timestamps: List[pd.Timestamp] = []

        while len(timestamps) < n:
            # Over-sample to account for rejection (weekends + off-hours)
            batch_size = max(n - len(timestamps), 1) * 3
            offsets = rng.integers(0, total_seconds, size=batch_size)
            candidates = [start + pd.Timedelta(seconds=int(s)) for s in offsets]

            for ts in candidates:
                if len(timestamps) >= n:
                    break
                # Reject weekends
                if ts.weekday() >= 5:
                    continue
                # Snap to business hours 08:00-17:00 ET
                hour = ts.hour
                if hour < 8 or hour >= 17:
                    # Re-map into [8, 17) range
                    new_hour = 8 + (hour % 9)
                    ts = ts.replace(hour=new_hour, minute=ts.minute, second=ts.second)
                timestamps.append(ts)

        return sorted(timestamps[:n])

    def _sample_notionals(
        self,
        rng: np.random.Generator,
        n: int,
    ) -> np.ndarray:
        """Sample notional amounts from a lognormal distribution.

        The lognormal parameters are derived from the class-level
        SIZE_DISTRIBUTION so that the *underlying normal* has the mean
        and standard deviation that produce the target statistics in
        dollar-million space.

        Parameters
        ----------
        rng : np.random.Generator
            Seeded random number generator.
        n : int
            Number of samples.

        Returns
        -------
        np.ndarray
            Notional amounts in currency units (e.g. USD), clipped to
            [min_mm, max_mm] * 1e6.
        """
        mean_mm = self.SIZE_DISTRIBUTION["mean_mm"]
        std_mm = self.SIZE_DISTRIBUTION["std_mm"]
        min_mm = self.SIZE_DISTRIBUTION["min_mm"]
        max_mm = self.SIZE_DISTRIBUTION["max_mm"]

        # Lognormal parameterisation: if X ~ LN(mu, sigma), then
        #   E[X] = exp(mu + sigma^2 / 2),  Var[X] = (exp(sigma^2) - 1) * E[X]^2
        # Solve for mu, sigma given target E[X] and Std[X].
        variance = std_mm ** 2
        sigma2 = np.log(1 + variance / mean_mm ** 2)
        mu = np.log(mean_mm) - sigma2 / 2
        sigma = np.sqrt(sigma2)

        raw = rng.lognormal(mean=mu, sigma=sigma, size=n)
        clipped = np.clip(raw, min_mm, max_mm)
        return clipped * 1e6

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"RFQGenerator(tenors={list(self.TENOR_WEIGHTS.keys())}, "
            f"segments={list(self.CLIENT_SEGMENTS.keys())})"
        )


# ======================================================================
# Summary statistics
# ======================================================================
def summary_stats(rfqs: pd.DataFrame) -> dict:
    """Compute summary statistics from a generated RFQ DataFrame.

    Provides aggregate metrics useful for validating the synthetic data
    and for downstream analysis / reporting.

    Parameters
    ----------
    rfqs : pd.DataFrame
        DataFrame produced by :meth:`RFQGenerator.generate`.  Expected
        columns: ``client_segment``, ``tenor``, ``direction``,
        ``notional``, ``quoted_spread_bps``, ``was_hit``, ``hour_of_day``.

    Returns
    -------
    dict
        Nested dictionary with the following keys:

        - ``overall`` : dict
            ``total_rfqs``, ``hit_rate``, ``avg_spread_bps``,
            ``avg_notional_mm``, ``total_notional_bn``.
        - ``hit_rate_by_segment`` : dict[str, float]
            Hit rate for each client segment.
        - ``hit_rate_by_tenor`` : dict[int, float]
            Hit rate for each benchmark tenor.
        - ``hit_rate_by_direction`` : dict[str, float]
            Hit rate for pay_fixed vs receive_fixed.
        - ``volume_by_tenor`` : dict[int, int]
            Number of RFQs per tenor.
        - ``volume_by_segment`` : dict[str, int]
            Number of RFQs per client segment.
        - ``notional_by_segment_mm`` : dict[str, float]
            Mean notional (in millions) per segment.
        - ``hit_rate_by_hour`` : dict[int, float]
            Hit rate by hour of day (for intraday pattern analysis).

    Examples
    --------
    >>> stats = summary_stats(rfqs)
    >>> stats["overall"]["hit_rate"]
    0.42
    >>> stats["hit_rate_by_segment"]["hedge_fund"]
    0.31
    """
    n = len(rfqs)
    if n == 0:
        return {"overall": {"total_rfqs": 0}}

    # ------------------------------------------------------------------
    # Overall
    # ------------------------------------------------------------------
    overall = {
        "total_rfqs": n,
        "hit_rate": round(float(rfqs["was_hit"].mean()), 4),
        "avg_spread_bps": round(float(rfqs["quoted_spread_bps"].mean()), 2),
        "avg_notional_mm": round(float(rfqs["notional"].mean() / 1e6), 2),
        "total_notional_bn": round(float(rfqs["notional"].sum() / 1e9), 2),
    }

    # ------------------------------------------------------------------
    # Hit rate by segment
    # ------------------------------------------------------------------
    hr_seg = (
        rfqs.groupby("client_segment")["was_hit"]
        .mean()
        .round(4)
        .to_dict()
    )

    # ------------------------------------------------------------------
    # Hit rate by tenor
    # ------------------------------------------------------------------
    hr_tenor = (
        rfqs.groupby("tenor")["was_hit"]
        .mean()
        .round(4)
        .to_dict()
    )

    # ------------------------------------------------------------------
    # Hit rate by direction
    # ------------------------------------------------------------------
    hr_dir = (
        rfqs.groupby("direction")["was_hit"]
        .mean()
        .round(4)
        .to_dict()
    )

    # ------------------------------------------------------------------
    # Volume breakdowns
    # ------------------------------------------------------------------
    vol_tenor = rfqs["tenor"].value_counts().sort_index().to_dict()
    vol_seg = rfqs["client_segment"].value_counts().to_dict()

    # ------------------------------------------------------------------
    # Mean notional by segment (in millions)
    # ------------------------------------------------------------------
    notional_seg = (
        rfqs.groupby("client_segment")["notional"]
        .mean()
        .div(1e6)
        .round(2)
        .to_dict()
    )

    # ------------------------------------------------------------------
    # Hit rate by hour of day
    # ------------------------------------------------------------------
    hr_hour = (
        rfqs.groupby("hour_of_day")["was_hit"]
        .mean()
        .round(4)
        .to_dict()
    )

    stats = {
        "overall": overall,
        "hit_rate_by_segment": hr_seg,
        "hit_rate_by_tenor": hr_tenor,
        "hit_rate_by_direction": hr_dir,
        "volume_by_tenor": vol_tenor,
        "volume_by_segment": vol_seg,
        "notional_by_segment_mm": notional_seg,
        "hit_rate_by_hour": hr_hour,
    }

    logger.info(
        "summary_stats | %d RFQs | overall hit rate %.2f%%",
        n, overall["hit_rate"] * 100,
    )
    return stats
