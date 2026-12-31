"""Data-source loaders -> canonical trades schema for the abnormal-RFOI runner.

Canonical contract (required by engine stages 1/3/4):
    ts        tz-aware datetime64, UTC
    price     float
    vol       float/int (trade quantity/size)
    symbol    str
    trade_id  (optional but kept when present)

Sources:
  nse_kdb  - handled in run_abnormal_rfoi.py (kdb+ single/chunked); this module
             provides the shared normalize/session helpers it can reuse.
  iex      - VPIN-style store: DuckDB file with table `trades`
             (timestamp BIGINT ns, symbol, price, size, trade_id, flags,
             packet_no, date 'ddmmyyyy') OR a directory of *_trades_*.parquet
             files with the same columns. No pysqlite/duckdb needed for the
             parquet path (pandas/pyarrow); DuckDB path used when a .duckdb
             file is given and the duckdb package is available.
  file     - generic CSV/Parquet file(s); column aliases are mapped
             (qty/size/volume -> vol, sym/ticker -> symbol). Timestamps may be
             epoch ns/us/ms, ISO strings, or split date+time columns;
             tz-naive values are interpreted in the configured session tz.

Session filtering is generic: convert ts to the exchange tz and keep the
[session_start, session_end] wall-clock window (inclusive start, exclusive
end in local time via >= start and < end of day-local times, matching the
NSE 03:45-10:00 UTC = 09:15-15:30 IST behaviour to the minute used today).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CANONICAL_REQUIRED = ["ts", "price", "vol"]

_ALIASES = {
    "vol": ["vol", "qty", "quantity", "size", "volume"],
    "price": ["price", "trade_price", "px"],
    "symbol": ["symbol", "sym", "ticker"],
    "trade_id": ["trade_id", "tradeID", "trade_id_str", "id"],
}
_TS_COLS = ["ts", "timestamp", "datetime", "time_stamp"]


def _pick(df: pd.DataFrame, canonical: str) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in _ALIASES[canonical]:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def to_utc_ts(df: pd.DataFrame, tz_if_naive: str = "UTC") -> pd.Series:
    """Best-effort timestamp column -> tz-aware UTC Series."""
    col = None
    for cand in _TS_COLS:
        if cand in df.columns:
            col = cand
            break
    if col is not None:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            v = pd.to_numeric(s, errors="coerce")
            # epoch heuristics by magnitude (ns > 1e17, us > 1e14, ms > 1e11)
            med = float(np.nanmedian(v)) if len(v) else 0.0
            unit = "ns" if abs(med) > 1e17 else ("us" if abs(med) > 1e14 else ("ms" if abs(med) > 1e11 else "s"))
            ts = pd.to_datetime(v, unit=unit, utc=True, errors="coerce")
        else:
            ts = pd.to_datetime(s, utc=True, errors="coerce")
        return ts
    if "date" in df.columns and "time" in df.columns:
        local = pd.to_datetime(df["date"]) + pd.to_timedelta(df["time"])
        return local.dt.tz_localize(tz_if_naive, nonexistent="shift_forward").dt.tz_convert("UTC")
    raise ValueError(f"no timestamp column found (looked for {_TS_COLS} or date+time); columns={list(df.columns)}")


def normalize_trades(df: pd.DataFrame, tz_if_naive: str = "UTC") -> pd.DataFrame:
    """Map any supported raw schema onto the canonical trades schema."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["ts", "price", "vol", "symbol", "trade_id"])
    out = pd.DataFrame(index=df.index)
    out["ts"] = to_utc_ts(df, tz_if_naive=tz_if_naive)
    price_c, vol_c = _pick(df, "price"), _pick(df, "vol")
    sym_c, tid_c = _pick(df, "symbol"), _pick(df, "trade_id")
    if price_c is None or vol_c is None:
        raise ValueError(
            f"missing canonical columns after alias mapping: price={price_c} vol={vol_c}; "
            f"available columns={list(df.columns)}")
    out["price"] = pd.to_numeric(df[price_c], errors="coerce")
    out["vol"] = pd.to_numeric(df[vol_c], errors="coerce")
    out["symbol"] = df[sym_c].astype(str) if sym_c else ""
    out["trade_id"] = df[tid_c] if tid_c else np.arange(len(df))
    out = out.dropna(subset=["ts", "price", "vol"])
    out = out.loc[(out["price"] > 0) & (out["vol"] > 0)]
    return out.sort_values("ts", kind="stable").reset_index(drop=True)


def apply_session_filter(trades: pd.DataFrame, tz: str, start_hhmm: str, end_hhmm: str) -> pd.DataFrame:
    """Keep trades whose exchange-local wall-clock time is in [start, end)."""
    if trades.empty:
        return trades
    local = trades["ts"].dt.tz_convert(tz)
    tod = local.dt.time
    start_t = pd.Timestamp(start_hhmm).time()
    end_t = pd.Timestamp(end_hhmm).time()
    mask = (tod >= start_t) & (tod < end_t) if start_t <= end_t else (tod >= start_t) | (tod < end_t)
    return trades.loc[mask].copy().reset_index(drop=True)


def _filter_symbol_dates(df: pd.DataFrame, ticker: str, start: str, end: str) -> pd.DataFrame:
    if df.empty:
        return df
    if "symbol" in df.columns and df["symbol"].astype(str).str.strip().any():
        df = df[df["symbol"].astype(str).str.upper() == str(ticker).upper()]
    ts = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    lo = pd.Timestamp(datetime.strptime(start, "%d%m%Y").date()).tz_localize("UTC")
    hi = pd.Timestamp(datetime.strptime(end, "%d%m%Y").date()).tz_localize("UTC") + pd.Timedelta(days=1)
    return df.loc[(ts >= lo) & (ts < hi)].reset_index(drop=True)


def load_iex_trades(path: str | Path, ticker: str, start: str, end: str,
                    tz: str = "America/New_York", session_start: str = "09:30",
                    session_end: str = "16:00", progress=None) -> pd.DataFrame:
    """IEX trades from a .duckdb file or a parquet directory (VPIN schema)."""
    p = Path(path)
    frames: list[pd.DataFrame] = []
    if p.suffix == ".duckdb" and p.exists():
        import duckdb  # local import: only needed for this source

        con = duckdb.connect(str(p), read_only=True)
        try:
            df = con.execute(
                "SELECT timestamp, symbol, price, size, trade_id FROM trades "
                "WHERE symbol = ? ORDER BY timestamp", [str(ticker).upper()]).df()
        finally:
            con.close()
        frames.append(df)
    else:
        files = sorted(p.glob("*_trades_*.parquet")) if p.is_dir() else [p]
        files = [f for f in files if f.exists()]
        for i, f in enumerate(files, start=1):
            frames.append(pd.read_parquet(f))
            if progress is not None:
                progress(i, len(files), f"[iex {ticker}]", sum(len(x) for x in frames))
    if not frames:
        return pd.DataFrame(columns=["ts", "price", "vol", "symbol", "trade_id"])
    raw = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    out = normalize_trades(raw, tz_if_naive="UTC")  # IEX timestamps are epoch ns UTC
    out = _filter_symbol_dates(out, ticker, start, end)
    return apply_session_filter(out, tz, session_start, session_end)


def load_file_trades(path: str | Path, ticker: str, start: str, end: str,
                     tz: str = "UTC", session_start: str | None = None,
                     session_end: str | None = None, progress=None) -> pd.DataFrame:
    """Generic CSV/Parquet file(s): alias-mapped, symbol/date filtered, session applied if given."""
    p = Path(path)
    files = sorted([f for f in p.rglob("*") if f.suffix.lower() in (".csv", ".parquet")]) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"no csv/parquet files found at {p}")
    frames: list[pd.DataFrame] = []
    for i, f in enumerate(files, start=1):
        if f.suffix.lower() == ".parquet":
            frames.append(pd.read_parquet(f))
        else:
            frames.append(pd.read_csv(f, low_memory=False))
        if progress is not None:
            progress(i, len(files), f"[file {ticker}]", sum(len(x) for x in frames))
    raw = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    out = normalize_trades(raw, tz_if_naive=tz)
    out = _filter_symbol_dates(out, ticker, start, end)
    if session_start and session_end:
        out = apply_session_filter(out, tz, session_start, session_end)
    return out
