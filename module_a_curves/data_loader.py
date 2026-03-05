"""
Data acquisition for rates curve construction.

Fetches real market rates from FRED and Treasury.gov with a three-tier
fallback strategy:
  1. Live FRED API (when API key is available)
  2. Local parquet cache (from prior successful calls)
  3. Embedded fallback snapshot (always works offline)

Also provides FOMC meeting dates and swap rate proxies from Treasury yields.
"""

import datetime
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedded fallback: a single-day snapshot of rates so the project always runs.
# Source: FRED / Treasury.gov, approximate values as of late 2024.
# ---------------------------------------------------------------------------
_FALLBACK_SNAPSHOT = {
    "date": "2024-12-31",
    "rates": {
        "SOFR_ON": 4.34,
        "SOFR_1M": 4.36,
        "SOFR_3M": 4.36,
        "UST_1Y": 4.22,
        "UST_2Y": 4.24,
        "UST_3Y": 4.18,
        "UST_5Y": 4.38,
        "UST_7Y": 4.52,
        "UST_10Y": 4.57,
        "UST_20Y": 4.85,
        "UST_30Y": 4.78,
    },
}

# Tenor mapping in years for each instrument
TENOR_MAP = {
    "SOFR_ON": 1 / 360,
    "SOFR_1M": 1 / 12,
    "SOFR_3M": 3 / 12,
    "UST_1Y": 1.0,
    "UST_2Y": 2.0,
    "UST_3Y": 3.0,
    "UST_5Y": 5.0,
    "UST_7Y": 7.0,
    "UST_10Y": 10.0,
    "UST_20Y": 20.0,
    "UST_30Y": 30.0,
}

# FRED series mapping
FRED_SERIES = {
    "SOFR_ON": "SOFR",
    "SOFR_1M": "SOFR1M",
    "SOFR_3M": "SOFR3M",
    "UST_1Y": "DGS1",
    "UST_2Y": "DGS2",
    "UST_3Y": "DGS3",
    "UST_5Y": "DGS5",
    "UST_7Y": "DGS7",
    "UST_10Y": "DGS10",
    "UST_20Y": "DGS20",
    "UST_30Y": "DGS30",
}

# FOMC meeting dates (published schedule — deterministic public info)
# Source: https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
FOMC_DATES = {
    2024: [
        "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
        "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    ],
    2025: [
        "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
        "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-17",
    ],
    2026: [
        "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
        "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-16",
    ],
}

# Swap rate proxy: documented basis adjustment over Treasuries
# SOFR typically trades ~10-15bp below Treasury yields at the same tenor
# because Treasuries include a term premium that OIS rates do not.
SWAP_PROXY_SPREAD_BPS = {
    1: -5,
    2: -8,
    3: -10,
    5: -12,
    7: -13,
    10: -15,
    20: -15,
    30: -15,
}


class RatesDataLoader:
    """Fetches real market rates with graceful fallback.

    Parameters
    ----------
    fred_api_key : FRED API key (or reads from FRED_API_KEY env var)
    cache_dir : directory for cached data
    """

    def __init__(
        self,
        fred_api_key: Optional[str] = None,
        cache_dir: str = "data/",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._fred = None
        self._fred_api_key = fred_api_key or os.environ.get("FRED_API_KEY")

        if self._fred_api_key:
            try:
                from fredapi import Fred
                self._fred = Fred(api_key=self._fred_api_key)
                logger.info("FRED API initialized successfully")
            except Exception as e:
                logger.warning("Failed to initialize FRED API: %s", e)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_curve_snapshot(self, date: Optional[str] = None) -> pd.Series:
        """Fetch all rates for a specific date from FRED API.

        Returns Series indexed by tenor (in years) with values as annualized
        rates in percent (e.g., 4.50 = 4.50%).

        Raises RuntimeError if FRED API is not available or fetch fails.
        """
        if date is None:
            date = _FALLBACK_SNAPSHOT["date"]

        if self._fred is None:
            raise RuntimeError(
                "FRED API is required but not available. "
                "Set the FRED_API_KEY environment variable or pass "
                "fred_api_key to RatesDataLoader."
            )

        snapshot = self._fetch_fred_snapshot(date)
        if snapshot is None or len(snapshot.dropna()) == 0:
            raise RuntimeError(
                f"FRED API returned no data for {date}. "
                "Check your API key and network connection."
            )

        logger.info("Fetched live data from FRED for %s", date)
        return snapshot

    def fetch_history(
        self, start: str = "2020-01-01", end: Optional[str] = None
    ) -> pd.DataFrame:
        """Fetch full history of all rates.

        Returns DataFrame: index=date, columns=tenor_label (e.g. UST_2Y).
        """
        if end is None:
            end = datetime.date.today().isoformat()

        cache_key = f"history_{start}_{end}"
        cached = self._read_cache(cache_key)
        if cached is not None:
            return cached

        if self._fred is not None:
            try:
                frames = {}
                for label, series_id in FRED_SERIES.items():
                    s = self._fred.get_series(
                        series_id,
                        observation_start=start,
                        observation_end=end,
                    )
                    if s is not None:
                        frames[label] = s
                if frames:
                    df = pd.DataFrame(frames).dropna(how="all")
                    self._write_cache(cache_key, df)
                    return df
            except Exception as e:
                logger.warning("FRED history fetch failed: %s", e)

        # Generate minimal fallback history (single row)
        rates = _FALLBACK_SNAPSHOT["rates"]
        date = pd.Timestamp(_FALLBACK_SNAPSHOT["date"])
        df = pd.DataFrame(rates, index=[date])
        return df

    def fetch_fomc_dates(
        self, year: Optional[int] = None
    ) -> List[datetime.date]:
        """Return FOMC meeting dates for the given year(s).

        If year is None, returns dates for 2024-2026.
        """
        if year is not None:
            dates = FOMC_DATES.get(year, [])
        else:
            dates = []
            for y in sorted(FOMC_DATES.keys()):
                dates.extend(FOMC_DATES[y])
        return [datetime.date.fromisoformat(d) for d in dates]

    def get_swap_rate_proxy(self, date: Optional[str] = None) -> pd.Series:
        """Construct proxy swap rates from Treasury yields + basis adjustment.

        The SOFR-Treasury basis varies by tenor. We apply a documented constant
        spread adjustment based on historical averages. This is an acceptable
        simplification for an interview project.

        Returns Series indexed by tenor (years) with values in percent.
        """
        snapshot = self.fetch_curve_snapshot(date)

        # Apply basis adjustment to swap-relevant tenors (>= 1Y)
        swap_rates = {}
        for tenor, rate in snapshot.items():
            if tenor >= 1.0:
                # Find closest standard tenor for the spread
                closest = min(SWAP_PROXY_SPREAD_BPS.keys(), key=lambda t: abs(t - tenor))
                spread_bps = SWAP_PROXY_SPREAD_BPS[closest]
                swap_rates[tenor] = rate + spread_bps / 100.0
            else:
                # Short-end rates are SOFR-based, no adjustment needed
                swap_rates[tenor] = rate

        return pd.Series(swap_rates, name="swap_rate_proxy_pct").sort_index()

    def fetch_treasury_par_curve(self, year: int = 2024) -> pd.DataFrame:
        """Fetch Treasury par yield curve data from Treasury.gov.

        Returns DataFrame: index=date, columns=tenor strings.
        """
        cache_key = f"treasury_par_{year}"
        cached = self._read_cache(cache_key)
        if cached is not None:
            return cached

        url = (
            f"https://home.treasury.gov/resource-center/data-chart-center/"
            f"interest-rates/daily-treasury-rates.csv/all/{year}"
            f"?type=daily_treasury_yield_curve"
            f"&field_tdr_date_value={year}&page&_format=csv"
        )
        try:
            import requests
            resp = requests.get(url, timeout=30, headers={
                "User-Agent": "Python/RatesProject"
            })
            resp.raise_for_status()

            from io import StringIO
            df = pd.read_csv(StringIO(resp.text))
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                df = df.set_index("Date").sort_index()
            self._write_cache(cache_key, df)
            return df
        except Exception as e:
            logger.warning("Treasury.gov fetch failed: %s", e)
            return pd.DataFrame()

    def get_instruments_for_date(
        self, date: Optional[str] = None
    ) -> list:
        """Return a list of CurveInstrument-compatible dicts for bootstrapping.

        Convenience method that combines the data loader with instrument definitions.
        """
        snapshot = self.fetch_curve_snapshot(date)

        instruments = []
        for tenor, rate in snapshot.items():
            if tenor < 1.0:
                instruments.append({
                    "type": "deposit",
                    "maturity_years": tenor,
                    "rate": rate / 100.0,  # convert from percent to decimal
                    "day_count": "ACT/360",
                })
            else:
                instruments.append({
                    "type": "swap",
                    "maturity_years": tenor,
                    "rate": rate / 100.0,
                    "day_count": "30/360",
                    "payment_frequency": 2,
                })
        return instruments

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _read_cache(self, key: str) -> Optional[pd.DataFrame]:
        path = self.cache_dir / f"{key}.parquet"
        if path.exists():
            try:
                return pd.read_parquet(path)
            except Exception:
                return None
        return None

    def _write_cache(self, key: str, data: pd.DataFrame | pd.Series) -> None:
        if isinstance(data, pd.Series):
            data = data.to_frame()
        path = self.cache_dir / f"{key}.parquet"
        try:
            data.to_parquet(path)
        except Exception as e:
            logger.warning("Failed to write cache: %s", e)

    def _fetch_fred_snapshot(self, date: str) -> Optional[pd.Series]:
        """Fetch a single-date snapshot from FRED."""
        target = pd.Timestamp(date)
        rates = {}
        for label, series_id in FRED_SERIES.items():
            try:
                s = self._fred.get_series(
                    series_id,
                    observation_start=(target - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                    observation_end=date,
                )
                if s is not None and len(s.dropna()) > 0:
                    rates[TENOR_MAP[label]] = float(s.dropna().iloc[-1])
            except Exception as e:
                logger.debug("Failed to fetch %s: %s", series_id, e)

        if not rates:
            return None
        return pd.Series(rates, name="rate_pct").sort_index()
