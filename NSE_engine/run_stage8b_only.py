r"""
Stage 8B only (+ optional Stage 7), self-contained runner for vpin_only.

Builds clocks fresh from kdb trades (Stage 1 + Stage 3 + Stage 4 MF variants),
optionally calibrates Stage 7 locally per interval (1min/5min/15min) and writes
the classified latent clock, then runs Stage 8B abnormal-RFOI detection.

Stage 8B code (_prepare_clock / stage8b_detect_abnormal_rfoi) is inlined here
verbatim from engine/stage8_rfoi.py; kdb helpers are copied verbatim from
NSE_engine/run_nse_analysis.py. No Stage 2/5/6 compute and no Stage 8A/C/D/E.

Writes (under --output-root, default outputs.results_root from config,
i.e. Z:\NSE\data_cache\Results\VPIN):
  stage7_results/{TICKER}/ (+5min/, 15min/)   parameters/filtered/diagnostics/…
  stage8_results/{TICKER}/stage8b_{clock}.csv + event_summary.csv
  analytics/stage8b_only_manifest.json

The 8B clock set is STAGE8B_CLOCKS (7 clocks, no latent). Set
INCLUDE_LATENT_IN_8B = True to also run 8B on the Stage 7 latent clock
(requires Stage 7 enabled). latent_clock.csv is still written under
stage7_results either way, for NSE_stage8b_results.ipynb.

Stage 7 wall-times are printed per interval and recorded in the manifest
(stage7_seconds_by_interval / stage7_total_seconds). Chunked kdb loading
shows an in-place progress bar driven by O(1) counters only (no extra
frames retained); single-query mode prints phase/elapsed lines instead.

Usage:
  python NSE_engine/run_stage8b_only.py
  python NSE_engine/run_stage8b_only.py --symbols RELIANCE,TCS
  python NSE_engine/run_stage8b_only.py --skip-stage7
  python NSE_engine/run_stage8b_only.py --workers 4 --chunked-kdb --chunk-days 7
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace as dc_replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
for _p in (str(BASE_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import yaml  # noqa: E402

from engine.stage1_sampling import build_stage1_buckets  # noqa: E402
from engine.stage3_bvc_vpin import (  # noqa: E402
    add_flow_diagnostics,
    add_rolling_flow_measure,
    classify_bvc,
    run_stage3,
)
from engine.stage4_multifractal import build_stage4  # noqa: E402
from engine.stage7_gamma_volume import (  # noqa: E402
    Stage7GammaConfig,
    compare_interval_forecasts,
    run_stage7_gamma,
)

# 8B runs on these clocks only (latent excluded unless INCLUDE_LATENT_IN_8B).
STAGE8B_CLOCKS = ["calendar", "transaction", "volume", "MF-1", "MF-2", "MF-3", "MF"]
INCLUDE_LATENT_IN_8B = False


# ---------------------------------------------------------------------------
# Config / io helpers (copied from run_nse_analysis.py)
# ---------------------------------------------------------------------------

def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _progress(done: int, total: int, label: str = "", rows: int = 0) -> None:
    """Dependency-free in-place progress bar (O(1) state: counters only, no frames retained)."""
    total = max(int(total), 1)
    done = min(int(done), total)
    width = 24
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r{label} [{bar}] {100.0 * done / total:5.1f}% ({done}/{total} chunks, {int(rows):,} rows)",
          end="", flush=True)
    if done >= total:
        print(flush=True)


# ---------------------------------------------------------------------------
# kdb helpers (copied from run_nse_analysis.py)
# ---------------------------------------------------------------------------

def connect_kdb(common: dict[str, Any]):
    import pykx as kx

    kdb = common.get("kdb", {})
    host = kdb.get("host", "localhost")
    port = int(kdb.get("port", 5002))
    q = kx.SyncQConnection(host=host, port=port, timeout=0.0, large_messages=True)
    print("kdb:", q(".Q.pf"))
    return q


def _safe_q_symbol(ticker: str) -> str:
    t = str(ticker).strip().strip('"').strip("'")
    if ":" in t:
        t = t.split(":")[-1].strip()
    if t.upper().endswith(".NS"):
        t = t[:-3]
    t = t.upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._&-]*", t):
        raise ValueError(f"Unsafe ticker for q query: {ticker!r}")
    return t


def _q_symbol_literal(ticker: str) -> str:
    """q symbol literal safe for tickers containing '-' or '&'."""
    return f'`$"{_safe_q_symbol(ticker)}"'


def _to_pandas(res):
    return res.pd() if hasattr(res, "pd") else res.to_pandas()


def get_kdb_trades(qconn, ticker: str, start: str, end: str):
    q_sym = _q_symbol_literal(ticker)
    start_date = datetime.strptime(start, "%d%m%Y").strftime("%Y.%m.%d")
    end_date = datetime.strptime(end, "%d%m%Y").strftime("%Y.%m.%d")
    query = (
        f"select from trades "
        f"where sym = {q_sym}, "
        f"date >= {start_date}, "
        f"date <= {end_date}"
    )
    return _to_pandas(qconn(query))


def format_nse_trades(df_raw: pd.DataFrame, session_start_utc: str, session_end_utc: str):
    DF = pd.DataFrame(df_raw).copy()
    if DF.empty:
        return DF, DF
    DF["ts"] = pd.to_datetime(DF["date"]) + DF["time"]
    DF["ts"] = DF["ts"].dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC")
    DF["timestamp"] = DF["ts"].astype("int64")
    nse_formatted = pd.DataFrame({
        "timestamp": DF["timestamp"],
        "symbol": DF["sym"],
        "price": DF["price"],
        "vol": DF["qty"],
        "trade_id": DF["tradeID"],
        "flags": 0,
        "packet_no": -1,
        "exchange": "NSE",
        "conditions": "",
        "trade_id_str": DF["tradeID"].astype(str),
        "ts": DF["ts"],
        "ts_et": DF["ts"].dt.tz_convert("America/New_York"),
    })
    nse_formatted = nse_formatted.sort_values(["symbol", "ts", "trade_id"]).reset_index(drop=True)

    start_t = pd.Timestamp(session_start_utc).time()
    end_t = pd.Timestamp(session_end_utc).time()
    trades = nse_formatted[nse_formatted["ts"].dt.time.between(start_t, end_t)].copy()
    trades = trades.sort_values("ts").reset_index(drop=True)
    return nse_formatted, trades


def _iso_date_runner(value):
    """Accept 'ddmmyyyy' (runner config) or ISO 'yyyy-mm-dd' -> ISO date string."""
    _s = str(value).strip()
    if len(_s) == 8 and _s.isdigit():
        return pd.Timestamp(datetime.strptime(_s, "%d%m%Y").date()).strftime("%Y-%m-%d")
    return pd.Timestamp(_s).strftime("%Y-%m-%d")


def _canonical_from_raw_runner(raw, session_start_utc="03:45", session_end_utc="10:00"):
    """Raw kdb chunk (date,time,sym,tradeID,price,qty) -> canonical session-filtered trades."""
    cols = ["timestamp", "symbol", "price", "vol", "trade_id", "flags", "packet_no",
            "exchange", "conditions", "trade_id_str", "ts", "ts_et", "day"]
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=cols)
    local = pd.to_datetime(raw["date"]) + pd.to_timedelta(raw["time"])
    local = local.dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC")
    out = pd.DataFrame({
        "timestamp": local.astype("int64"),
        "symbol": raw["sym"].astype(str),
        "price": pd.to_numeric(raw["price"], errors="coerce"),
        "vol": pd.to_numeric(raw["qty"], errors="coerce"),
        "trade_id": raw["tradeID"],
        "flags": 0,
        "packet_no": -1,
        "exchange": "NSE",
        "conditions": "",
        "trade_id_str": raw["tradeID"].astype(str),
        "ts": local,
        "ts_et": local.dt.tz_convert("America/New_York"),
        "day": local.dt.tz_convert("Asia/Kolkata").dt.date,
    })
    start_t = pd.Timestamp(session_start_utc).time()
    end_t = pd.Timestamp(session_end_utc).time()
    out = out.dropna(subset=["ts", "price", "vol"])
    return out[out["ts"].dt.time.between(start_t, end_t)].sort_values("ts").reset_index(drop=True)


def load_trades_kdb_chunked_runner(symbol, start, end, common, chunk_days=7, chunk_dir=None):
    """Sequential chunked kdb load (bounded memory, resumable via chunk parquet staging)."""
    import pykx as kx  # lazy: only needed for live kdb
    kdb = common.get("kdb", {})
    host, port = kdb.get("host", "127.0.0.1"), int(kdb.get("port", 15002))
    session = common.get("session", {})
    start_iso, end_iso = _iso_date_runner(start), _iso_date_runner(end)
    canonical_cols = ["timestamp", "symbol", "price", "vol", "trade_id", "flags", "packet_no",
                      "exchange", "conditions", "trade_id_str", "ts", "ts_et", "day"]
    q = kx.SyncQConnection(host=host, port=port, timeout=0.0, large_messages=True)
    frames = []
    _chunks = list(pd.date_range(start_iso, end_iso, freq=f"{chunk_days}D"))
    try:
        for _ci, cs in enumerate(_chunks, start=1):
            ce = min(cs + pd.Timedelta(days=chunk_days - 1), pd.Timestamp(end_iso))
            cache = None
            if chunk_dir is not None:
                cache = Path(chunk_dir) / f"chunk_{cs.date()}_{ce.date()}.parquet"
                if cache.exists():
                    frames.append(pd.read_parquet(cache))
                    _progress(_ci, len(_chunks), f"[kdb {symbol}]", sum(len(f) for f in frames))
                    continue
            query = (f'select date,time,sym,tradeID,price,qty from trades '
                     f'where sym = `$"{symbol}", date >= {cs.strftime("%Y.%m.%d")}, date <= {ce.strftime("%Y.%m.%d")}')
            raw = q(query).pd()
            canon = _canonical_from_raw_runner(
                raw, session.get("start_utc", "03:45"), session.get("end_utc", "10:00"))
            frames.append(canon)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                canon.to_parquet(cache, index=False)
            _progress(_ci, len(_chunks), f"[kdb {symbol}]", sum(len(f) for f in frames))
    finally:
        q.close()
    if not frames:
        return pd.DataFrame(columns=canonical_cols)
    return pd.concat(frames, ignore_index=True).sort_values("ts").reset_index(drop=True)


def _build_latent_clock(stage7: dict[str, Any], trades: pd.DataFrame,
                        session_start: str, session_end: str) -> pd.DataFrame:
    """Build a Stage-7 latent clock as 1-min calendar buckets with latent fields."""
    cal = build_stage1_buckets(
        trades, calendar_interval="1min", trades_per_bucket=1, bucket_volume=1.0
    ).get("calendar", pd.DataFrame()).copy()
    if cal.empty:
        raise ValueError("Cannot build latent clock: empty 1-min calendar buckets")
    filt = stage7.get("filtered", pd.DataFrame()).copy()
    if filt.empty:
        raise ValueError("Cannot build latent clock: stage7 filtered output missing")
    filt["interval_start"] = pd.to_datetime(filt["interval_start"], utc=True, errors="coerce")
    filt["day"] = pd.to_datetime(filt["day"], errors="coerce").dt.date
    filt["has_trade"] = (filt["n_trades"] > 0).astype(int)
    filt["exposure"] = (
        filt["duration_seconds"].to_numpy(dtype=float)
        / float(np.median(filt["duration_seconds"]))
    )
    cal["start_ts"] = pd.to_datetime(cal["start_ts"], utc=True, errors="coerce")
    cal["end_ts"] = pd.to_datetime(cal["end_ts"], utc=True, errors="coerce")
    out = cal.merge(filt, left_on="start_ts", right_on="interval_start", how="left", suffixes=("", "_latent"))
    out["clock"] = "latent"
    if "day_latent" in out.columns and "day" in out.columns:
        out = out.drop(columns=["day_latent"])
    elif "day_latent" in out.columns:
        out = out.rename(columns={"day_latent": "day"})
    out = out.sort_values(["day", "bucket_in_day"], kind="stable").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Stage 8B (inlined verbatim from engine/stage8_rfoi.py)
# ---------------------------------------------------------------------------

_STAGE8B_REQUIRED = {"day", "end_ts", "vol", "Close", "buy_vol", "sell_vol"}


def _prepare_clock(
    buckets: pd.DataFrame,
    clock: str,
    window: int = 50,
    rolling_reset: str = "continuous",
    prefer_existing_rfoi: bool = True,
) -> pd.DataFrame:
    missing = _STAGE8B_REQUIRED.difference(buckets.columns)
    if missing:
        raise ValueError(f"{clock}: missing required columns {sorted(missing)}")
    if window < 1:
        raise ValueError("window must be >= 1")
    if rolling_reset not in {"continuous", "daily"}:
        raise ValueError("rolling_reset must be 'continuous' or 'daily'")

    df = buckets.copy()
    df["end_ts"] = pd.to_datetime(df["end_ts"], utc=True, errors="coerce")
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.date
    for col in ["vol", "Close", "buy_vol", "sell_vol"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = (df.dropna(subset=["day", "end_ts", "vol", "Close", "buy_vol", "sell_vol"])
            .loc[lambda x: (x["vol"] > 0) & (x["Close"] > 0)]
            .sort_values(["day", "end_ts"], kind="stable")
            .reset_index(drop=True))
    df["clock"] = clock
    df["net_order_imbalance"] = df["buy_vol"] - df["sell_vol"]
    df["abs_order_imbalance"] = df["net_order_imbalance"].abs()

    # Prefer Stage 3/6 RFOI (rolling_flow_measure; or volume-clock vpin alias)
    # so Stage 8 uses the same signal definition as Stage 3/6.
    existing = None
    if prefer_existing_rfoi:
        if "rolling_flow_measure" in df.columns and df["rolling_flow_measure"].notna().any():
            existing = pd.to_numeric(df["rolling_flow_measure"], errors="coerce")
            df["rfoi_source"] = "stage3_rolling_flow_measure"
        elif "vpin" in df.columns and df["vpin"].notna().any():
            existing = pd.to_numeric(df["vpin"], errors="coerce")
            df["rfoi_source"] = "stage3_vpin_alias"

    if existing is not None:
        df["rfoi"] = existing
        df["rolling_flow_measure"] = df["rfoi"]
    else:
        # Fallback: compute from primitive BVC quantities (explicit definition).
        if rolling_reset == "daily":
            g = df.groupby("day", sort=False)
            num = g["abs_order_imbalance"].transform(
                lambda x: x.rolling(window, min_periods=window).sum()
            )
            den = g["vol"].transform(
                lambda x: x.rolling(window, min_periods=window).sum()
            )
        else:
            num = df["abs_order_imbalance"].rolling(window, min_periods=window).sum()
            den = df["vol"].rolling(window, min_periods=window).sum()
        df["rfoi"] = num / den.replace(0, np.nan)
        # Compatibility alias used by the earlier Stage 3/6 pipeline.
        df["rolling_flow_measure"] = df["rfoi"]
        df["rfoi_source"] = "computed_fallback"
    return df


def _prepare_all(
    clock_buckets: Mapping[str, pd.DataFrame],
    window: int,
    rolling_reset: str,
    prefer_existing_rfoi: bool = True,
) -> dict[str, pd.DataFrame]:
    if not isinstance(clock_buckets, Mapping) or not clock_buckets:
        raise ValueError("clock_buckets must be a non-empty mapping")
    return {
        str(clock): _prepare_clock(frame, str(clock), window, rolling_reset, prefer_existing_rfoi=prefer_existing_rfoi)
        for clock, frame in clock_buckets.items()
    }


def stage8b_detect_abnormal_rfoi(
    clock_buckets: Mapping[str, pd.DataFrame],
    window: int = 50,
    history_window: int = 500,
    min_periods: int = 100,
    upper_quantile: float = 0.95,
    rolling_reset: str = "continuous",
    threshold_mode: str = "rolling",
    prefer_existing_rfoi: bool = True,
) -> dict:
    """
    B: Detect RFOI_t above a threshold estimated only from earlier RFOI.
    threshold_mode='rolling' uses the preceding history_window valid RFOIs;
    'expanding' uses all preceding valid RFOIs. Current observation is
    excluded from its own threshold. Thresholds are computed per clock.
    """
    if not 0 < upper_quantile < 1:
        raise ValueError("upper_quantile must lie in (0, 1)")
    if threshold_mode not in {"rolling", "expanding"}:
        raise ValueError("threshold_mode must be 'rolling' or 'expanding'")
    if min_periods < 1 or history_window < 1:
        raise ValueError("min_periods and history_window must be positive")

    prepared = _prepare_all(clock_buckets, window, rolling_reset, prefer_existing_rfoi=prefer_existing_rfoi)
    events, summaries = {}, []
    for clock, df in prepared.items():
        out = df.copy()
        past = out["rfoi"].shift(1)
        if threshold_mode == "rolling":
            threshold = past.rolling(history_window, min_periods=min_periods).quantile(upper_quantile)
        else:
            threshold = past.expanding(min_periods=min_periods).quantile(upper_quantile)
        out["rfoi_threshold"] = threshold
        out["abnormal_rfoi"] = (
            out["rfoi"].notna() & out["rfoi_threshold"].notna()
            & (out["rfoi"] > out["rfoi_threshold"])
        )
        out["event_id"] = (
            out["abnormal_rfoi"].ne(out["abnormal_rfoi"].shift(fill_value=False))
            .cumsum().where(out["abnormal_rfoi"])
        )
        events[clock] = out
        valid = out["abnormal_rfoi"].notna() & out["rfoi_threshold"].notna()
        summaries.append({
            "clock": clock,
            "valid_threshold_rows": int(valid.sum()),
            "event_buckets": int(out["abnormal_rfoi"].sum()),
            "event_rate": float(out.loc[valid, "abnormal_rfoi"].mean()) if valid.any() else np.nan,
            "threshold_mode": threshold_mode,
            "upper_quantile": upper_quantile,
            "history_window": history_window if threshold_mode == "rolling" else np.nan,
        })
    return {"events": events, "event_summary": pd.DataFrame(summaries)}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _save_stage7_result(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in result.items():
        if isinstance(obj, pd.DataFrame):
            obj.to_csv(out_dir / f"{name}.csv", index=False)
        elif isinstance(obj, dict):
            pd.Series(obj).to_frame("value").to_csv(out_dir / f"{name}.csv")
        elif isinstance(obj, list):
            with open(out_dir / f"{name}.json", "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2, default=str)


def _mf_clock_defs(stage4_cfg: dict) -> list[dict[str, Any]]:
    defs = stage4_cfg.get("MF_CLOCKS")
    if isinstance(defs, list) and defs:
        return [{"name": str(d.get("name", "MF")), "gamma": float(d.get("gamma", 1.0))} for d in defs]
    gammas = stage4_cfg.get("MF_GAMMAS", [0.5, 1.0, 1.5])
    return [{"name": "MF-1", "gamma": float(gammas[0])}, {"name": "MF-2", "gamma": float(gammas[1])},
            {"name": "MF-3", "gamma": float(gammas[2])}, {"name": "MF", "gamma": 1.0}]


def run_ticker(sym_cfg: dict, common: dict, output_root: Path, opts: dict) -> dict:
    ticker = sym_cfg["ticker"]
    t0 = time.perf_counter()
    session = common.get("session", {})
    session_start = str(session.get("start_utc", "03:45"))
    session_end = str(session.get("end_utc", "10:00"))
    stage3 = common.get("stage3", {})
    stage4_cfg = common.get("stage4", {})
    stage8_cfg = common.get("stage8", {})
    outputs_cfg = common.get("outputs", {}) or {}
    intervals = tuple(opts["intervals"])
    canonical = str(opts.get("canonical_interval") or "1min")
    stage7_enabled = not opts.get("skip_stage7", False)

    # --- trades (kdb single-query or chunked; own connection per ticker/worker) ---
    if opts.get("chunked"):
        trades = load_trades_kdb_chunked_runner(
            ticker, sym_cfg["start"], sym_cfg["end"], common,
            chunk_days=int(opts.get("chunk_days", 7)), chunk_dir=None)
    else:
        qconn = connect_kdb(common)
        _t_q = time.perf_counter()
        print(f"[{ticker}] kdb query {sym_cfg['start']}..{sym_cfg['end']} running (single-query; use --chunked-kdb for chunk progress)...", flush=True)
        try:
            raw = get_kdb_trades(qconn, ticker, sym_cfg["start"], sym_cfg["end"])
        finally:
            try:
                qconn.close()
            except Exception:
                pass
        print(f"[{ticker}] kdb query done in {time.perf_counter() - _t_q:.1f}s ({len(raw):,} raw rows)", flush=True)
        _, trades = format_nse_trades(raw, session_start, session_end)
    if trades.empty:
        return {"ticker": ticker, "status": "skipped_no_trades",
                "seconds": round(time.perf_counter() - t0, 3)}
    print(f"[{ticker}] trades={len(trades):,} phase8b start", flush=True)

    # --- Stage 1 + Stage 3 clocks ---
    buckets = build_stage1_buckets(
        trades,
        calendar_interval=str(sym_cfg.get("CALENDAR_INTERVAL", "1min")),
        trades_per_bucket=int(sym_cfg.get("TRADES_PER_BUCKET", 100)),
        bucket_volume=float(sym_cfg.get("BUCKET_VOLUME", 5000)),
    )
    st3 = run_stage3(
        buckets,
        window=int(stage3.get("VPIN_WINDOW", 50)), dof=stage3.get("DOF", "normal"),
        rolling_reset=stage3.get("ROLLING_RESET", "continuous"),
        sigma_mode=stage3.get("SIGMA_MODE", "rolling"),
        sigma_window=int(stage3.get("SIGMA_WINDOW", 50)),
        sigma_min_periods=int(stage3.get("SIGMA_MIN_PERIODS", 20)),
        sigma_reset=stage3.get("SIGMA_RESET", "continuous"),
        cdf_window=int(stage3.get("RFOI_CDF_WINDOW", 50)),
    )

    # --- Stage 4 MF clocks (all config variants, gamma-deduped) ---
    mf_defs = _mf_clock_defs(stage4_cfg)
    mf_bpd = int(sym_cfg.get("MF_BUCKETS_PER_DAY", stage4_cfg.get("MF_BUCKETS_PER_DAY", 375)))
    mf_base = str(sym_cfg.get("MF_BASE_FREQ", stage4_cfg.get("MF_BASE_FREQ", "1min")))
    mf_scales = tuple(stage4_cfg.get("MF_SCALES", [1, 5, 15]))
    mf_proxy = str(stage4_cfg.get("MF_PROXY", "trade_count"))
    mf_results: dict[str, Any] = {}
    mf_cache: dict[float, Any] = {}
    for cdef in mf_defs:
        name, gamma = cdef["name"], float(cdef["gamma"])
        key = round(gamma, 10)
        if key in mf_cache:
            bvc = mf_cache[key].copy()
        else:
            mb, _, _ = build_stage4(trades, buckets_per_day=mf_bpd, base_freq=mf_base,
                                    proxy=mf_proxy, scales=mf_scales, gamma=gamma)
            bvc = classify_bvc(mb, dof=stage3.get("DOF", "normal"),
                               sigma_mode=stage3.get("SIGMA_MODE", "rolling"),
                               sigma_window=int(stage3.get("SIGMA_WINDOW", 50)),
                               sigma_min_periods=int(stage3.get("SIGMA_MIN_PERIODS", 20)),
                               sigma_reset=stage3.get("SIGMA_RESET", "continuous"))
            bvc = add_rolling_flow_measure(bvc, window=int(stage3.get("VPIN_WINDOW", 50)),
                                           reset=stage3.get("ROLLING_RESET", "continuous"))
            bvc = add_flow_diagnostics(bvc, window=int(stage3.get("VPIN_WINDOW", 50)),
                                       cdf_window=int(stage3.get("RFOI_CDF_WINDOW", 50)),
                                       reset=stage3.get("ROLLING_RESET", "continuous"))
            mf_cache[key] = bvc
            bvc = bvc.copy()
        mf_results[name] = bvc
    all_clocks = dict(st3)
    all_clocks.update(mf_results)
    print(f"[{ticker}] clocks built: {list(all_clocks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # --- Stage 7 per interval (local calibration only; optional) ---
    stage7_dir = Path(output_root) / outputs_cfg.get("stage7_results", "stage7_results") / ticker
    by_interval: dict[str, Any] = {}
    stage7_seconds: dict[str, float] = {}
    if stage7_enabled:
        cfg7_base = Stage7GammaConfig.from_mapping(common.get("stage7", {}), session=session)
        for iv in intervals:
            cfg_i = dc_replace(cfg7_base, interval=str(iv))
            out_i = stage7_dir if str(iv) == canonical else stage7_dir / str(iv)
            _t_iv = time.perf_counter()
            try:
                result_i = run_stage7_gamma(trades, config=cfg_i)
            except Exception as e:
                print(f"[{ticker}] Stage 7 {iv} failed after {time.perf_counter() - _t_iv:.1f}s: {e}", flush=True)
                traceback.print_exc()
                if str(iv) == canonical:
                    raise
                continue
            stage7_seconds[str(iv)] = round(time.perf_counter() - _t_iv, 3)
            by_interval[str(iv)] = result_i
            _save_stage7_result(result_i, out_i)
            print(f"[{ticker}] Stage 7 {iv} done in {stage7_seconds[str(iv)]:.1f}s saved -> {out_i}", flush=True)
        if canonical not in by_interval:
            raise RuntimeError(f"Canonical Stage 7 interval {canonical} failed for {ticker}")

        # forecast comparison (1-min propagated vs native coarser calibrations)
        if len(by_interval) > 1:
            def _mins(iv):
                return int(str(iv)[:-3]) if str(iv).endswith("min") and str(iv)[:-3].isdigit() else None
            horizons = tuple(m for iv in intervals
                             if (m := _mins(iv)) is not None and _mins(canonical) is not None and m > _mins(canonical))
            try:
                aligned, metrics = compare_interval_forecasts(by_interval, base_interval=canonical, horizons_min=horizons)
                aligned.to_csv(stage7_dir / "forecast_by_horizon.csv", index=False)
                metrics.to_csv(stage7_dir / "forecast_metrics.csv", index=False)
                print(f"[{ticker}] forecast comparison saved ({len(metrics)} horizons)", flush=True)
            except Exception as e:
                print(f"[{ticker}] forecast comparison failed: {e}", flush=True)
                traceback.print_exc()

        # --- latent clock (canonical interval only; saved, 8B-excluded by default) ---
        latent_clock = _build_latent_clock(by_interval[canonical], trades,
                                           session_start=session_start, session_end=session_end)
        latent_clock = classify_bvc(
            latent_clock, dof=stage3.get("DOF", "normal"),
            sigma_mode=stage3.get("SIGMA_MODE", "rolling"),
            sigma_window=int(stage3.get("SIGMA_WINDOW", 50)),
            sigma_min_periods=int(stage3.get("SIGMA_MIN_PERIODS", 20)),
            sigma_reset=stage3.get("SIGMA_RESET", "continuous"))
        latent_clock = add_rolling_flow_measure(
            latent_clock, window=int(stage3.get("VPIN_WINDOW", 50)),
            reset=stage3.get("ROLLING_RESET", "continuous"))
        latent_clock = add_flow_diagnostics(
            latent_clock, window=int(stage3.get("VPIN_WINDOW", 50)),
            cdf_window=int(stage3.get("RFOI_CDF_WINDOW", 50)),
            reset=stage3.get("ROLLING_RESET", "continuous"))
        latent_clock.to_csv(stage7_dir / "latent_clock.csv", index=False)
        if INCLUDE_LATENT_IN_8B:
            all_clocks["latent"] = latent_clock

    # --- Stage 8B only ---
    clock_names = list(STAGE8B_CLOCKS) + (["latent"] if INCLUDE_LATENT_IN_8B else [])
    clocks_8b = {c: all_clocks[c] for c in clock_names if c in all_clocks}
    b8 = stage8b_detect_abnormal_rfoi(
        clocks_8b,
        window=int(stage3.get("VPIN_WINDOW", 50)),
        history_window=int(stage8_cfg.get("history_window", 500)),
        min_periods=int(stage8_cfg.get("min_periods", 100)),
        upper_quantile=float(stage8_cfg.get("upper_quantile", 0.95)),
        rolling_reset=str(stage3.get("ROLLING_RESET", "continuous")),
        threshold_mode=str(stage8_cfg.get("threshold_mode", "rolling")),
        prefer_existing_rfoi=bool(stage8_cfg.get("use_stage3_rfoi", True)),
    )
    s8dir = Path(output_root) / outputs_cfg.get("stage8_results", "stage8_results") / ticker
    s8dir.mkdir(parents=True, exist_ok=True)
    for clock, frame in b8["events"].items():
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(clock))
        frame.to_csv(s8dir / f"stage8b_{safe}.csv", index=False)
    b8["event_summary"].to_csv(s8dir / "event_summary.csv", index=False)
    secs = round(time.perf_counter() - t0, 3)
    print(f"[{ticker}] done in {secs}s: stage7_enabled={stage7_enabled} "
          f"stage7_intervals={sorted(by_interval)} clocks8b={list(clocks_8b)}", flush=True)
    return {"ticker": ticker, "status": "ok", "n_trades": int(len(trades)),
            "clocks8b": sorted(clocks_8b), "stage7_enabled": stage7_enabled,
            "stage7_intervals": sorted(by_interval),
            "stage7_seconds_by_interval": stage7_seconds,
            "stage7_total_seconds": round(sum(stage7_seconds.values()), 3),
            "seconds": secs}


def _worker(job):
    sym_cfg, common, output_root_s, opts = job
    try:
        return run_ticker(sym_cfg, common, Path(output_root_s), opts)
    except Exception as e:
        return {"ticker": sym_cfg.get("ticker", "?"), "status": "error", "error": str(e)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage 8B only (+ optional Stage 7), all config symbols")
    parser.add_argument("--config", default=str(BASE_DIR / "nse_config.yaml"), help="Resolved nse_config.yaml")
    parser.add_argument("--output-root", default=None,
                        help="Output root (default: outputs.results_root from config, else repo root)")
    parser.add_argument("--symbols", default=None, help="Comma-separated subset of tickers (default: all in config)")
    parser.add_argument("--skip-stage7", action="store_true",
                        help="Skip Stage 7 (no stage7_results, no latent clock); 8B runs on the 7 clocks")
    parser.add_argument("--intervals", default=None, help="Comma-separated Stage 7 intervals (default: config stage7.intervals)")
    parser.add_argument("--workers", type=int, default=1, help="Process-pool workers over symbols (default 1)")
    parser.add_argument("--chunked-kdb", action="store_true", help="Load trades in sequential date chunks")
    parser.add_argument("--chunk-days", type=int, default=7, help="Days per kdb chunk with --chunked-kdb")
    parser.add_argument("--overwrite", action="store_true", help="Accepted for parity with the old runner (outputs are always rewritten)")
    args = parser.parse_args(argv)

    cfg = load_yaml(Path(args.config))
    common = dict(cfg.get("common", {}))
    s7common = dict(common.get("stage7", {}))

    symbols = cfg.get("symbols", [])
    if not symbols:
        raise SystemExit("No symbols found in config. Run NSE_engine/config.py first.")
    if args.symbols:
        wanted = {s.strip() for s in args.symbols.split(",") if s.strip()}
        symbols = [s for s in symbols if s.get("ticker") in wanted]
        if not symbols:
            raise SystemExit(f"No matching symbols after --symbols filter: {args.symbols}")

    outputs_cfg = common.get("outputs", {}) or {}
    if args.output_root:
        output_root = Path(args.output_root)
    elif outputs_cfg.get("results_root"):
        output_root = Path(str(outputs_cfg["results_root"]))
    else:
        output_root = REPO_ROOT
    canonical = str(s7common.get("interval", "1min"))
    if args.intervals:
        intervals = tuple(iv.strip() for iv in args.intervals.split(",") if iv.strip())
    else:
        intervals = tuple(str(iv) for iv in (s7common.get("intervals") or [canonical]))
    if canonical not in intervals:
        intervals = (canonical,) + intervals
    opts = {
        "skip_stage7": bool(args.skip_stage7),
        "intervals": intervals,
        "canonical_interval": canonical,
        "chunked": bool(args.chunked_kdb),
        "chunk_days": int(args.chunk_days),
    }
    manifest = {"run_at": datetime.now().isoformat(), "config": str(args.config),
                "output_root": str(output_root), "stage7_enabled": not args.skip_stage7,
                "workers": int(args.workers), "symbols": []}
    analytics_base = ensure_dir(output_root / outputs_cfg.get("analytics", "analytics"))

    if int(args.workers or 1) > 1 and len(symbols) > 1:
        jobs = [(s, common, str(output_root), opts) for s in symbols]
        with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            for entry in pool.map(_worker, jobs):
                entry.setdefault("stage7_enabled", not args.skip_stage7)
                manifest["symbols"].append(entry)
                print(f"[{entry['ticker']}] pool status={entry['status']} seconds={entry.get('seconds')}", flush=True)
    else:
        for sym_cfg in symbols:
            try:
                entry = run_ticker(sym_cfg, common, output_root, opts)
            except Exception as e:
                entry = {"ticker": sym_cfg.get("ticker", "?"), "status": "error", "error": str(e)}
                traceback.print_exc()
            entry.setdefault("stage7_enabled", not args.skip_stage7)
            manifest["symbols"].append(entry)

    manifest_path = analytics_base / "stage8b_only_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nManifest: {manifest_path}")
    print(f"Completed ok: {[s['ticker'] for s in manifest['symbols'] if s.get('status') == 'ok']}")


if __name__ == "__main__":
    main()
