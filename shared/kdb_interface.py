"""
KDB+ Personal Edition interface for tick data storage.
Uses qpython IPC to connect to KDB+ Personal Edition (32-bit).
"""
import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Any
from datetime import datetime, date
import logging

logger = logging.getLogger(__name__)


def _parse_tenor(tenor_str: str) -> float:
    if tenor_str.endswith('Y'):
        return float(tenor_str[:-1])
    elif tenor_str.endswith('M'):
        return float(tenor_str[:-1]) / 12.0
    return float(tenor_str)


def _q_literal(val: Any) -> str:
    if isinstance(val, str):
        return '"' + val + '"'
    if isinstance(val, (date, datetime)):
        return val.strftime("%Y.%m.%d")
    if isinstance(val, float):
        return f'{val}f'
    if isinstance(val, int):
        return f'{val}i'
    return str(val)


class KDBInterface:
    """KDB+ Personal Edition interface via qpython IPC.

    Requires KDB+ Personal Edition running on localhost.
    Install: download from https://kx.com/developers/download/
    Start:   q -p 5000

    Parameters
    ----------
    host : str
        KDB+ server host (default localhost).
    port : int
        KDB+ server port (default 5000).
    """

    def __init__(self, host: str = "localhost", port: int = 5000):
        self.host = host
        self.port = port
        self._conn = None
        self._connect()

    def _connect(self):
        from qpython import qconnection
        self._conn = qconnection.QConnection(host=self.host, port=self.port)
        self._conn.open()
        logger.info(f"Connected to KDB+ at {self.host}:{self.port}")

    @property
    def is_connected(self) -> bool:
        return self._conn is not None

    def close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def create_tables(self):
        q_rates = "rates:([] date:`date$(); tenor:`symbol$(); rate:`float$(); source:`symbol$())"
        q_rfqs = (
            "rfqs:([] timestamp:`timestamp$(); client_id:`symbol$(); "
            "client_segment:`symbol$(); tenor:`float$(); direction:`symbol$(); "
            "notional:`float$(); market_mid:`float$(); quoted_spread_bps:`float$(); "
            "was_hit:`boolean$(); fill_price:`float$(); curve_slope:`float$(); "
            "hour_of_day:`int$())"
        )
        q_fills = (
            "fills:([] timestamp:`timestamp$(); ticker:`symbol$(); strategy:`symbol$(); "
            "slice_index:`int$(); quantity:`int$(); fill_price:`float$(); "
            "arrival_price:`float$(); slippage_bps:`float$())"
        )
        for q in [q_rates, q_rfqs, q_fills]:
            self._conn(q)
        logger.info("Created KDB+ tables: rates, rfqs, fills")

    def write_rates(self, df: pd.DataFrame):
        for _, row in df.iterrows():
            dt_lit = _q_literal(row.get('date', datetime.now()))
            tenor_sym = row['tenor']
            rate_val = row['rate']
            source_sym = row.get('source', 'FRED')
            q = f"`rates insert ({dt_lit};`${tenor_sym};{rate_val}f;`${source_sym})"
            self._conn(q)

    def write_rfqs(self, df: pd.DataFrame):
        self._conn.sendSync("`rfqs upsert", df)

    def write_fills(self, df: pd.DataFrame):
        self._conn.sendSync("`fills upsert", df)

    def query(self, q_expr: str) -> Any:
        return self._conn(q_expr)

    def read_table(self, table_name: str) -> pd.DataFrame:
        result = self._conn(f"select from {table_name}")
        if hasattr(result, 'to_pandas'):
            return result.to_pandas()
        return pd.DataFrame(result)

    def read_rates_history(self, tenor: Optional[str] = None,
                           start_date: Optional[str] = None) -> pd.DataFrame:
        q = "select from rates"
        wheres = []
        if tenor:
            wheres.append(f"tenor=`${tenor}")
        if start_date:
            wheres.append(f"date>={start_date.replace('-', '.')}")
        if wheres:
            q += " where " + ",".join(wheres)
        result = self._conn(q)
        if hasattr(result, 'to_pandas'):
            return result.to_pandas()
        return pd.DataFrame(result)

    def load_fred_history(self, rates_df: pd.DataFrame):
        tenor_cols = [c for c in rates_df.columns if c.startswith("UST_") or c.startswith("SOFR_")]
        records = []
        for dt_idx in rates_df.index:
            dt = dt_idx if isinstance(dt_idx, (date, datetime)) else pd.Timestamp(dt_idx)
            for col in tenor_cols:
                val = rates_df.loc[dt_idx, col]
                if pd.notna(val):
                    records.append({"date": dt, "tenor": col, "rate": float(val), "source": "FRED"})
        if records:
            long_df = pd.DataFrame(records)
            self.write_rates(long_df)
            logger.info(f"Loaded {len(records)} rate observations")

    def table_counts(self) -> Dict[str, int]:
        counts = {}
        for tbl in ["rates", "rfqs", "fills"]:
            counts[tbl] = int(self._conn(f"count {tbl}"))
        return counts
