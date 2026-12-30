"""
Interactive config generator for NSE analysis.

Reads:
  - NSE_engine/tickers.txt
Generates (in NSE_engine/):
  - common_config.yaml  (if missing)
  - stock.yaml          (one file keyed by ticker)
  - nse_config.yaml     (resolved config consumed by run script)

Usage:
  python NSE_engine/config.py
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TICKERS_FILE = BASE_DIR / "tickers.txt"
COMMON_CONFIG_FILE = BASE_DIR / "common_config.yaml"
STOCK_CONFIG_FILE = BASE_DIR / "stock.yaml"
RESOLVED_CONFIG_FILE = BASE_DIR / "nse_config.yaml"
CONFIG_DIR = BASE_DIR / "config"
STAGE7_CONFIG_FILE = CONFIG_DIR / "stage7_config.json"


def default_common_config() -> dict[str, Any]:
    return {
        "kdb": {"host": "localhost", "port": 5002},
        "session": {
            "start_utc": "03:45",  # 09:15 IST
            "end_utc": "10:00",    # 15:30 IST
            "minutes_per_day": 375,  # 6h15m
        },
        "defaults": {"start": "03012022", "end": "25012022"},
        "stage1": {
            "CALENDAR_INTERVAL": "1min",
            "TRADES_PER_BUCKET": 100,
            "BUCKET_VOLUME": 5000,
        },
        "stage3": {
            "VPIN_WINDOW": 50,
            "DOF": "normal",
            "ROLLING_RESET": "continuous",
            "SIGMA_MODE": "rolling",       # filtration default (no look-ahead)
            "SIGMA_WINDOW": 50,
            "SIGMA_MIN_PERIODS": 20,
            "SIGMA_RESET": "continuous",   # market-closed treated as continuous
            "RFOI_CDF_WINDOW": 50,         # past-only normal-CDF reference window (shift(1))
        },
        "stage4": {
            "MF_BASE_FREQ": "1min",
            "MF_BUCKETS_PER_DAY": 375,
            "MF_SCALES": [1, 5, 15],
            "MF_PROXY": "trade_count",
            "MF_GAMMAS": [0.5, 1.0, 1.5],
            "MF_CLOCKS": [
                {"name": "MF-1", "gamma": 0.5},
                {"name": "MF-2", "gamma": 1.0},
                {"name": "MF-3", "gamma": 1.5},
                {"name": "MF", "gamma": 1.0},  # equal-weighted multiscale clock
            ],
        },
        "stage7": {
            "enabled": True,
            "intervals": ["1min", "5min", "15min"],
            "interval": "1min",
            "volume_col": "vol",
            "calibration_fraction": 0.40,
            "min_calibration_days": 5,
            "max_calibration_days": 5,
            "seasonality_floor": 0.05,
            "quadrature_nodes": 30,
            "optimiser_maxiter": 500,
            "optimiser_starts": 6,
            "random_seed": 12345,
            "phi_bounds": [0.001, 0.999],
            "log_q_bounds": [-12.0, 4.0],
            "log_shape_bounds": [-2.0, 12.0],
            "mu_bounds_width": 5.0,
        },
        "stage8": {
            "use_stage3_rfoi": True,
            "prefer_existing_rfoi": True,
            "history_window": 500,
            "min_periods": 100,
            "upper_quantile": 0.95,
            "threshold_mode": "rolling",
            "event_clocks": ["calendar", "transaction", "volume", "MF-1", "MF-2", "MF-3", "MF"],
        },
        "outputs": {
            "results_root": r"Z:\NSE\data_cache\Results\VPIN",
            "stage7_results": "stage7_results",
            "stage8_results": "stage8_results",
            "analytics": "analytics",
        },
    }


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def save_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=False)


def stage7_config_from_common(common: dict[str, Any]) -> dict[str, Any]:
    """Build the single Stage 7 config snapshot shared by local, notebook, and HPC runs.

    common_config.yaml `stage7:` is the only editable source; this delegates to
    Stage7GammaConfig.from_mapping so no consumer re-implements the mapping.
    """
    from dataclasses import asdict

    from engine.stage7_gamma_volume import Stage7GammaConfig

    session = common.get("session", {})
    s7 = common.get("stage7", {})
    cfg = Stage7GammaConfig.from_mapping(s7, session=session)
    base = asdict(cfg)
    # JSON serialises tuples as lists; Stage7GammaConfig accepts both.
    base["phi_bounds"] = list(base["phi_bounds"])
    base["log_q_bounds"] = list(base["log_q_bounds"])
    base["log_shape_bounds"] = list(base["log_shape_bounds"])
    base["intervals"] = list(s7.get("intervals") or [s7.get("interval", cfg.interval)])
    base["session_minutes_per_day"] = int(session.get("minutes_per_day", 375))
    return base


def write_stage7_config(common: dict[str, Any], path: Path = STAGE7_CONFIG_FILE) -> Path:
    """Write NSE_engine/config/stage7_config.json (consumed by HPC calibration)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = stage7_config_from_common(common)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return path


def prompt(text: str) -> str:
    return input(text).strip()


def prompt_yn(text: str) -> bool:
    while True:
        ans = prompt(text).lower()
        if ans in {"y", "yes", "true", "1"}:
            return True
        if ans in {"n", "no", "false", "0"}:
            return False
        print("Please enter y or n.")


def prompt_int(text: str, min_value: int | None = None) -> int:
    while True:
        raw = prompt(text)
        try:
            val = int(raw)
        except ValueError:
            print("Please enter an integer.")
            continue
        if min_value is not None and val < min_value:
            print(f"Value must be >= {min_value}.")
            continue
        return val


def prompt_float(text: str, min_value: float | None = None) -> float:
    while True:
        raw = prompt(text)
        try:
            val = float(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if min_value is not None and val < min_value:
            print(f"Value must be >= {min_value}.")
            continue
        return val


def _normalize_ticker_token(token: str) -> str:
    t = token.strip().strip('"').strip("'")
    # common accidental formats: "NSE:RELIANCE", "RELIANCE.NS"
    if ":" in t:
        t = t.split(":")[-1].strip()
    if t.upper().endswith(".NS"):
        t = t[:-3]
    return t.upper()


def _validate_ticker(ticker: str, path: Path, line_no: int) -> str:
    t = _normalize_ticker_token(ticker)
    if not t:
        raise ValueError(f"Invalid ticker at line {line_no} in {path}")
    # allow NSE-style symbols like BAJAJ-AUTO, M&M, L&TFH
    import re
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._&-]*", t):
        raise ValueError(f"Invalid ticker '{ticker}' at line {line_no} in {path}")
    return t


def _split_ticker_line(line: str) -> list[str]:
    # Support comma, tab, or whitespace-delimited lines.
    if "," in line:
        return [p.strip() for p in line.split(",")]
    if "\t" in line:
        return [p.strip() for p in line.split("\t") if p.strip()]
    return [p.strip() for p in line.split() if p.strip()]


def read_tickers(path: Path, defaults: dict[str, Any]) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"tickers.txt not found: {path}\n"
            "Create it with one ticker per line, e.g.:\n"
            "RELIANCE,03012022,25012022"
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    symbols: list[dict[str, str]] = []
    for i, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = _split_ticker_line(line)
        if not parts:
            continue
        first = parts[0].strip().lower()
        # skip header rows (e.g. "Tickers\tName", "symbol,name")
        if i == 1 and first in {"ticker", "tickers", "symbol", "sym", "name"}:
            continue
        ticker = _validate_ticker(parts[0], path, i)
        start = parts[1] if len(parts) > 1 and parts[1] else str(defaults.get("start", "03012022"))
        end = parts[2] if len(parts) > 2 and parts[2] else str(defaults.get("end", "25012022"))
        # If a name column exists (tab-delimited Tickers/Name format), ignore it.
        # Only treat 2nd/3rd tokens as dates when they look like ddmmyyyy.
        def _looks_like_date(v: str) -> bool:
            return len(v) == 8 and v.isdigit()
        if len(parts) > 1 and not _looks_like_date(parts[1]):
            # e.g. ["ADANIENT", "Adani", "Enterprises"] or ["ADANIENT", "Adani Enterprises"]
            start = str(defaults.get("start", "03012022"))
            end = str(defaults.get("end", "25012022"))
        # basic date validation
        for label, val in [("start", start), ("end", end)]:
            try:
                datetime.strptime(val, "%d%m%Y")
            except ValueError as e:
                raise ValueError(f"Invalid {label} date '{val}' for {ticker} (expected ddmmyyyy): {e}") from e
        symbols.append({"ticker": ticker, "start": start, "end": end})
    if not symbols:
        raise ValueError(f"No tickers found in {path}")
    return symbols


def ensure_common_config() -> dict[str, Any]:
    if COMMON_CONFIG_FILE.exists():
        print(f"Using existing common config: {COMMON_CONFIG_FILE}")
        return load_yaml(COMMON_CONFIG_FILE)
    cfg = default_common_config()
    save_yaml(COMMON_CONFIG_FILE, cfg)
    print(f"Created common config: {COMMON_CONFIG_FILE}")
    return cfg


def kdb_connect(common: dict[str, Any]):
    import pykx as kx  # lazy import

    kdb = common.get("kdb", {})
    host = kdb.get("host", "localhost")
    port = int(kdb.get("port", 5002))
    q = kx.SyncQConnection(host=host, port=port, timeout=0.0, large_messages=True)
    # simple sanity check
    q(".Q.pf")
    return q


def _safe_q_symbol(ticker: str) -> str:
    import re
    t = _normalize_ticker_token(ticker)
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._&-]*", t):
        raise ValueError(f"Unsafe ticker for q query: {ticker!r}")
    return t


def _q_symbol_literal(ticker: str) -> str:
    """Return a q symbol literal safe for '-' and '&' tickers.

    Uses q string-to-symbol cast: `$"BAJAJ-AUTO"`, `$"M&M"`.
    """
    return f'`$"{_safe_q_symbol(ticker)}"'


def load_first_trading_day(qconn, ticker: str, start: str, end: str):
    """Load first trading day in requested start range (on/after start).

    Returns (None, None) when there is no trading day / no trades in range.
    """
    import pandas as pd

    q_sym = _q_symbol_literal(ticker)
    start_date = datetime.strptime(start, "%d%m%Y").strftime("%Y.%m.%d")
    end_date = datetime.strptime(end, "%d%m%Y").strftime("%Y.%m.%d")
    # first available date in range
    q_first = (
        f"first select date from trades "
        f"where sym = {q_sym}, date >= {start_date}, date <= {end_date}"
    )
    first = qconn(q_first).py()
    # pykx may return dict-like or scalar depending on form
    if isinstance(first, dict):
        vals = list(first.values())
        first_date = vals[0] if vals else None
    else:
        first_date = first
    if first_date is None:
        return None, None

    # Handle pd.NaT / pykx null dates gracefully instead of strftime errors.
    try:
        if pd.isna(first_date):
            return None, None
    except (TypeError, ValueError):
        pass
    try:
        normalized = pd.to_datetime(first_date)
        if pd.isna(normalized):
            return None, None
        first_date = normalized.date()
    except Exception:
        pass

    if first_date is None:
        return None, None

    if isinstance(first_date, str):
        q_date = first_date
    else:
        q_date = pd.Timestamp(first_date).strftime("%Y.%m.%d")
    query = (
        f"select from trades "
        f"where sym = {q_sym}, date = {q_date}"
    )
    res = qconn(query)
    df = res.pd() if hasattr(res, 'pd') else res.to_pandas()
    return first_date, df


def _session_minutes_from_config(session: dict[str, Any]) -> float:
    start = str(session.get("start_utc", "03:45"))
    end = str(session.get("end_utc", "10:00"))
    try:
        s = datetime.strptime(start, "%H:%M")
        e = datetime.strptime(end, "%H:%M")
    except ValueError:
        return float(session.get("minutes_per_day", 375))
    mins = (e - s).total_seconds() / 60.0
    if mins <= 0:
        mins += 24 * 60
    return float(mins)


def _validate_session_config(common: dict[str, Any]) -> float:
    session = common.get("session", {})
    minutes_per_day = float(session.get("minutes_per_day", 375))
    derived = _session_minutes_from_config(session)
    if minutes_per_day <= 0:
        raise ValueError("common_config.session.minutes_per_day must be > 0")
    if not math.isclose(minutes_per_day, derived, abs_tol=1e-6):
        raise ValueError(
            f"Session minutes mismatch: minutes_per_day={minutes_per_day:g} but "
            f"{session.get('start_utc')}..{session.get('end_utc')} UTC is {derived:g} minutes. "
            "Update session.start_utc/end_utc/minutes_per_day consistently."
        )
    return minutes_per_day


def derive_bucket_params_for_symbols(common: dict[str, Any], symbols: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    print("\nData-derived mode selected.")
    if not prompt_yn("Is q/kdb database loaded and reachable? [y/n]: "):
        raise SystemExit("Aborted: kdb not loaded/reachable.")

    session = common.get("session", {})
    minutes_per_day = _validate_session_config(common)

    default_interval = int(str(common.get("stage1", {}).get("CALENDAR_INTERVAL", "1min")).replace("min", "") or 1)
    interval_minutes = prompt_int(f"Interval in minutes (default {default_interval} for 1-min): ", min_value=1)
    intervals_per_day = minutes_per_day / float(interval_minutes)
    if not math.isclose(intervals_per_day, round(intervals_per_day)):
        print(
            f"Warning: {minutes_per_day} minutes/day is not evenly divisible by {interval_minutes} minutes "
            f"(intervals_per_day={intervals_per_day:.4f}). Rounding bucket counts."
        )
    intervals_per_day_rounded = int(round(intervals_per_day))
    if intervals_per_day_rounded < 1:
        raise ValueError("Computed intervals_per_day < 1")

    print(f"Using CALENDAR_INTERVAL={interval_minutes}min, intervals_per_day={intervals_per_day_rounded} (session={minutes_per_day:g} min/day)")

    # MF config (default follows selected interval; editable)
    # Logical default: buckets/day = session_minutes_per_day / interval_minutes (e.g. 1min->375 for 03:45-10:00 UTC).
    default_mf_interval = interval_minutes
    raw_mf_interval = prompt(f"MF interval minutes (base_freq) [{default_mf_interval}]: ")
    mf_interval_minutes = int(raw_mf_interval) if raw_mf_interval else int(default_mf_interval)
    if mf_interval_minutes < 1:
        raise ValueError("MF interval minutes must be >= 1")
    default_mf_buckets = max(1, int(round(minutes_per_day / float(mf_interval_minutes))))
    raw_mf_buckets = prompt(f"MF buckets per day [{default_mf_buckets}] (session {minutes_per_day:g}min / {mf_interval_minutes}min): ")
    mf_buckets_per_day = int(raw_mf_buckets) if raw_mf_buckets else int(default_mf_buckets)
    if mf_buckets_per_day < 1:
        raise ValueError("MF buckets per day must be >= 1")
    print(f"Using MF_BASE_FREQ={mf_interval_minutes}min, MF_BUCKETS_PER_DAY={mf_buckets_per_day}")

    q = kdb_connect(common)
    print("Connected to kdb.")

    stock_cfg: dict[str, dict[str, Any]] = {}
    for sym in symbols:
        ticker = sym["ticker"]
        print(f"\n[{ticker}] loading first trading day in range {sym['start']}..{sym['end']} ...")
        try:
            first_day, df = load_first_trading_day(q, ticker, sym["start"], sym["end"])
        except Exception as e:
            print(f"[{ticker}] ERROR loading first day: {e}")
            stock_cfg[ticker] = {
                "ticker": ticker,
                "start": sym["start"],
                "end": sym["end"],
                "bucket_params_source": "data_derived",
                "MF_BASE_FREQ": f"{mf_interval_minutes}min",
                "MF_BUCKETS_PER_DAY": mf_buckets_per_day,
                "status": "error",
                "error": str(e),
            }
            continue

        if df is None or len(df) == 0:
            reason = (
                "no trading day found in requested range"
                if first_day is None
                else "no trades found for first trading day"
            )
            print(f"[{ticker}] NO DATA: {reason}.")
            stock_cfg[ticker] = {
                "ticker": ticker,
                "start": sym["start"],
                "end": sym["end"],
                "bucket_params_source": "data_derived",
                "MF_BASE_FREQ": f"{mf_interval_minutes}min",
                "MF_BUCKETS_PER_DAY": mf_buckets_per_day,
                "status": "no_data",
                "no_data_reason": reason,
            }
            continue

        # determine volume column
        vol_col = "qty" if "qty" in df.columns else ("vol" if "vol" in df.columns else None)
        if vol_col is None:
            # try common alternatives
            for c in df.columns:
                if str(c).lower() in {"qty", "volume", "size", "vol"}:
                    vol_col = c
                    break
        if vol_col is None:
            raise ValueError(f"[{ticker}] Could not find volume column in kdb trades columns={list(df.columns)}")

        total_trades = int(len(df))
        total_volume = float(df[vol_col].sum())
        trades_per_bucket = max(1, int(round(total_trades / intervals_per_day_rounded)))
        bucket_volume = max(1, int(round(total_volume / intervals_per_day_rounded)))

        print(f"[{ticker}] first_day={first_day} total_trades={total_trades} total_volume={total_volume:g}")
        print(f"[{ticker}] -> CALENDAR_INTERVAL={interval_minutes}min TRADES_PER_BUCKET={trades_per_bucket} BUCKET_VOLUME={bucket_volume}")

        stock_cfg[ticker] = {
            "ticker": ticker,
            "start": sym["start"],
            "end": sym["end"],
            "bucket_params_source": "data_derived",
            "status": "ok",
            "first_day_used": str(first_day),
            "interval_minutes": interval_minutes,
            "intervals_per_day": intervals_per_day_rounded,
            "CALENDAR_INTERVAL": f"{interval_minutes}min",
            "TRADES_PER_BUCKET": trades_per_bucket,
            "BUCKET_VOLUME": bucket_volume,
            "MF_BASE_FREQ": f"{mf_interval_minutes}min",
            "MF_BUCKETS_PER_DAY": mf_buckets_per_day,
            "first_day_total_trades": total_trades,
            "first_day_total_volume": total_volume,
        }

    return stock_cfg


def manual_bucket_params_for_symbols(common: dict[str, Any], symbols: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    print("\nManual mode selected.")
    _validate_session_config(common)
    stage1 = common.get("stage1", {})
    stage4 = common.get("stage4", {})
    default_interval = str(stage1.get("CALENDAR_INTERVAL", "1min"))
    default_trades = int(stage1.get("TRADES_PER_BUCKET", 100))
    default_vol = float(stage1.get("BUCKET_VOLUME", 5000))
    default_mf_interval = str(stage4.get("MF_BASE_FREQ", default_interval))
    default_mf_buckets = int(stage4.get("MF_BUCKETS_PER_DAY", 375))

    cal = prompt(f"CALENDAR_INTERVAL [{default_interval}]: ") or default_interval
    raw_t = prompt(f"TRADES_PER_BUCKET [{default_trades}]: ")
    trades_per_bucket = int(raw_t) if raw_t else default_trades
    if trades_per_bucket < 1:
        raise ValueError("TRADES_PER_BUCKET must be >= 1")
    raw_v = prompt(f"BUCKET_VOLUME [{default_vol:g}]: ")
    bucket_volume = float(raw_v) if raw_v else default_vol
    if bucket_volume <= 0:
        raise ValueError("BUCKET_VOLUME must be > 0")

    mf_base_freq = prompt(f"MF_BASE_FREQ [{default_mf_interval}]: ") or default_mf_interval
    raw_mf_b = prompt(f"MF_BUCKETS_PER_DAY [{default_mf_buckets}]: ")
    mf_buckets_per_day = int(raw_mf_b) if raw_mf_b else default_mf_buckets
    if mf_buckets_per_day < 1:
        raise ValueError("MF_BUCKETS_PER_DAY must be >= 1")

    stock_cfg: dict[str, dict[str, Any]] = {}
    for sym in symbols:
        ticker = sym["ticker"]
        stock_cfg[ticker] = {
            "ticker": ticker,
            "start": sym["start"],
            "end": sym["end"],
            "bucket_params_source": "manual",
            "status": "ok",
            "first_day_used": None,
            "interval_minutes": None,
            "intervals_per_day": None,
            "CALENDAR_INTERVAL": cal,
            "TRADES_PER_BUCKET": trades_per_bucket,
            "BUCKET_VOLUME": bucket_volume,
            "MF_BASE_FREQ": mf_base_freq,
            "MF_BUCKETS_PER_DAY": mf_buckets_per_day,
        }
    return stock_cfg


def build_resolved_config(common: dict[str, Any], stock_cfg: dict[str, dict[str, Any]]) -> dict[str, Any]:
    symbols = []
    for ticker, cfg in stock_cfg.items():
        if cfg.get("error") or cfg.get("status") == "no_data":
            continue
        symbols.append({
            "ticker": cfg["ticker"],
            "start": cfg["start"],
            "end": cfg["end"],
            "CALENDAR_INTERVAL": cfg["CALENDAR_INTERVAL"],
            "TRADES_PER_BUCKET": int(cfg["TRADES_PER_BUCKET"]),
            "BUCKET_VOLUME": float(cfg["BUCKET_VOLUME"]),
            "MF_BASE_FREQ": cfg.get("MF_BASE_FREQ", common.get("stage4", {}).get("MF_BASE_FREQ", cfg["CALENDAR_INTERVAL"])),
            "MF_BUCKETS_PER_DAY": int(cfg.get("MF_BUCKETS_PER_DAY", common.get("stage4", {}).get("MF_BUCKETS_PER_DAY", 375))),
            "bucket_params_source": cfg.get("bucket_params_source"),
            "status": cfg.get("status", "ok"),
            "first_day_used": cfg.get("first_day_used"),
            "intervals_per_day": cfg.get("intervals_per_day"),
        })
    return {
        "generated_from": {
            "common_config": str(COMMON_CONFIG_FILE.name),
            "stock_config": str(STOCK_CONFIG_FILE.name),
            "tickers_file": str(TICKERS_FILE.name),
        },
        "bucket_params_source": next(
            (v.get("bucket_params_source") for v in stock_cfg.values()
             if not v.get("error") and v.get("status") != "no_data"),
            None,
        ),
        "common": common,
        "symbols": symbols,
        "stocks": stock_cfg,
    }


def main() -> None:
    common = ensure_common_config()
    cfg_path = write_stage7_config(common)
    print(f"Wrote Stage 7 HPC config: {cfg_path}")
    symbols = read_tickers(TICKERS_FILE, common.get("defaults", {}))
    print(f"Loaded {len(symbols)} ticker(s) from {TICKERS_FILE}: {[s['ticker'] for s in symbols]}")

    data_derived = prompt_yn("Derive stage1 bucket params from data (time-trade-vol related)? [y/n]: ")
    if data_derived:
        stock_cfg = derive_bucket_params_for_symbols(common, symbols)
    else:
        stock_cfg = manual_bucket_params_for_symbols(common, symbols)

    save_yaml(STOCK_CONFIG_FILE, stock_cfg)
    print(f"\nWrote stock config: {STOCK_CONFIG_FILE}")

    resolved = build_resolved_config(common, stock_cfg)
    if not resolved["symbols"]:
        raise SystemExit("No valid symbol configs were generated (all symbols errored). See stock.yaml.")
    save_yaml(RESOLVED_CONFIG_FILE, resolved)
    print(f"Wrote resolved config: {RESOLVED_CONFIG_FILE}")
    print(f"Resolved symbols: {[s['ticker'] for s in resolved['symbols']]}")


if __name__ == "__main__":
    main()
