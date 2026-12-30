"""Stage 1 sampling clocks for trade-level TAQ data.

Build calendar-time, transaction-count and volume-time buckets from the
same cleaned trade stream. This module deliberately does not perform BVC
classification or calculate VPIN; it creates a common bucket schema for
those later stages.

Expected input columns:
    ts    : pandas datetime-like timestamp
    price : trade price
    vol   : trade size / quantity

All clocks reset at each calendar date. Trades are never split across
buckets. Empty calendar intervals are omitted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


COMMON_COLUMNS = [
    "bucket_id", "clock", "day", "bucket_in_day",
    "start_ts", "end_ts", "duration",
    "n_trades", "vol", "Open", "High", "Low", "Close",
    "target",
]


def _clean_trades(trades: pd.DataFrame) -> pd.DataFrame:
    required = {"ts", "price", "vol"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"trades is missing required columns: {sorted(missing)}")

    df = trades.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["vol"] = pd.to_numeric(df["vol"], errors="coerce")
    df = df.dropna(subset=["ts", "price", "vol"])
    df = df[df["vol"] > 0]
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid trades remain after cleaning.")
    df["day"] = df["ts"].dt.date
    return df


def _aggregate_groups(
    df: pd.DataFrame,
    group_cols: list[str],
    clock: str,
    target,
) -> pd.DataFrame:
    """Aggregate assigned trades to the shared Stage 1 schema."""
    rows = []
    grouped = df.groupby(group_cols, sort=True, observed=True)

    for key, g in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        day = g["day"].iloc[0]
        bucket_in_day = int(key[-1])
        start_ts = g["ts"].iloc[0]
        end_ts = g["ts"].iloc[-1]
        rows.append({
            "clock": clock,
            "day": day,
            "bucket_in_day": bucket_in_day,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "duration": end_ts - start_ts,
            "n_trades": int(len(g)),
            "vol": float(g["vol"].sum()),
            "Open": float(g["price"].iloc[0]),
            "High": float(g["price"].max()),
            "Low": float(g["price"].min()),
            "Close": float(g["price"].iloc[-1]),
            "target": target,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=COMMON_COLUMNS)
    out = out.sort_values(["day", "bucket_in_day"], kind="stable").reset_index(drop=True)
    out.insert(0, "bucket_id", np.arange(len(out), dtype=np.int64))
    return out[COMMON_COLUMNS]


def calendar_time_buckets(
    trades: pd.DataFrame,
    interval: str = "1min",
) -> pd.DataFrame:
    """Create fixed elapsed-time buckets, resetting at each date.

    `interval` is any pandas fixed-frequency offset such as '30s', '1min',
    or '5min'. Empty intervals are omitted. bucket_in_day is the interval
    number from midnight, so the output preserves gaps in the session.
    """
    df = _clean_trades(trades)
    try:
        delta = pd.Timedelta(interval)
    except ValueError as exc:
        raise ValueError("interval must be a fixed pandas duration, e.g. '1min'") from exc
    if delta <= pd.Timedelta(0):
        raise ValueError("interval must be positive")

    df["_bucket"] = df["ts"].dt.floor(interval)
    midnight = df["ts"].dt.normalize()
    df["_bucket_in_day"] = ((df["_bucket"] - midnight) / delta).astype("int64")
    return _aggregate_groups(
        df, ["day", "_bucket_in_day"], "calendar", interval
    )


def transaction_time_buckets(
    trades: pd.DataFrame,
    trades_per_bucket: int = 100,
    keep_incomplete: bool = True,
) -> pd.DataFrame:
    """Create fixed-execution-count buckets, resetting at each date.

    Individual executions are never split. If keep_incomplete=False, the
    final partial bucket of each day is dropped.
    """
    if trades_per_bucket <= 0:
        raise ValueError("trades_per_bucket must be positive")
    df = _clean_trades(trades)
    df["_trade_number"] = df.groupby("day", sort=False).cumcount()
    df["_bucket_in_day"] = df["_trade_number"] // int(trades_per_bucket)

    if not keep_incomplete:
        counts = df.groupby("day").size()
        full_counts = (counts // trades_per_bucket) * trades_per_bucket
        df = df[df["_trade_number"] < df["day"].map(full_counts)]

    return _aggregate_groups(
        df, ["day", "_bucket_in_day"], "transaction",
        int(trades_per_bucket)
    )


def volume_time_buckets(
    trades: pd.DataFrame,
    bucket_volume: float,
) -> pd.DataFrame:
    """Create fixed-cumulative-volume buckets, resetting at each date.

    As in the existing implementation, a trade is assigned wholly to the
    bucket indicated by cumulative volume BEFORE that trade. Therefore a
    trade may make realised bucket volume exceed the target; no trade split.
    """
    if bucket_volume <= 0:
        raise ValueError("bucket_volume must be positive")
    df = _clean_trades(trades)
    cum_before = df.groupby("day", sort=False)["vol"].cumsum() - df["vol"]
    df["_bucket_in_day"] = np.floor(cum_before / float(bucket_volume)).astype("int64")
    return _aggregate_groups(
        df, ["day", "_bucket_in_day"], "volume", float(bucket_volume)
    )


def build_stage1_buckets(
    trades: pd.DataFrame,
    calendar_interval: str = "1min",
    trades_per_bucket: int = 100,
    bucket_volume: float = 10_000,
) -> dict[str, pd.DataFrame]:
    """Convenience wrapper returning all three clock bucket tables."""
    return {
        "calendar": calendar_time_buckets(trades, calendar_interval),
        "transaction": transaction_time_buckets(trades, trades_per_bucket),
        "volume": volume_time_buckets(trades, bucket_volume),
    }
