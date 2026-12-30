"""
Stage 3: Bulk Volume Classification (BVC) and VPIN-style order-flow measures.

Input
-----
A mapping returned by stage1_sampling.build_stage1_buckets():
    {"calendar": df, "transaction": df, "volume": df}

Each bucket DataFrame must contain:
    day, start_ts, end_ts, n_trades, vol, Open, Close

Method
------
For each clock, calculate close-to-close bucket returns within each day.
The first bucket of each day is assigned buy_fraction=0.5 because there is
no preceding within-day bucket close.

BVC:
    buy_fraction_j = F( return_j / sigma_clock,day )
    buy_vol_j = buy_fraction_j * bucket_volume_j
    sell_vol_j = bucket_volume_j - buy_vol_j

By default F is the standard normal CDF. A Student-t CDF with estimated
degrees of freedom is available as a sensitivity specification.

Rolling order-flow measure:
    RFOI_t = sum_{j=t-W+1}^t |buy_vol_j - sell_vol_j|
             / sum_{j=t-W+1}^t bucket_vol_j

For fixed-volume buckets this is the conventional volume-normalised VPIN
construction (up to bucket-volume overshoots and incomplete buckets).
For calendar-time and transaction-time buckets, call it RFOI / rolling
absolute imbalance, not standard VPIN, because bucket volumes are variable.

Rolling windows can either continue across days ("continuous") or reset
each day ("daily"). By default (filtration mode) BVC return scaling also
uses a past-only rolling window treated as continuous across market close
(no look-ahead). Legacy full-day scaling is available via sigma_mode="day".
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


REQUIRED_BUCKET_COLUMNS = {
    "day", "vol", "Open", "Close"
}


def _validate_clock_buckets(buckets: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_BUCKET_COLUMNS.difference(buckets.columns)
    if missing:
        raise ValueError(f"Bucket table missing required columns: {sorted(missing)}")

    out = buckets.copy()
    out["vol"] = pd.to_numeric(out["vol"], errors="coerce")
    out["Open"] = pd.to_numeric(out["Open"], errors="coerce")
    out["Close"] = pd.to_numeric(out["Close"], errors="coerce")
    out = out.loc[
        out["vol"].gt(0)
        & out["Open"].gt(0)
        & out["Close"].gt(0)
    ].copy()

    # Preserve Stage 1's bucket order. Sort by timestamps when available.
    if "start_ts" in out.columns:
        out = out.sort_values(["day", "start_ts"], kind="stable")
    else:
        out = out.sort_values(["day"], kind="stable")
    return out.reset_index(drop=True)


def _cdf(z: np.ndarray, dof: str | float) -> np.ndarray:
    if dof == "normal":
        return stats.norm.cdf(z)
    if dof == "estimate":
        finite = z[np.isfinite(z)]
        if finite.size < 4 or np.nanstd(finite, ddof=1) == 0:
            return stats.norm.cdf(z)
        # z is already standardized; estimate tail thickness while fixing
        # location and scale to avoid an unnecessary location/scale shift.
        nu = stats.t.fit(finite, floc=0, fscale=1)[0]
        return stats.t.cdf(z, df=nu)
    nu = float(dof)
    if nu <= 0:
        raise ValueError("Student-t degrees of freedom must be positive")
    return stats.t.cdf(z, df=nu)


def classify_bvc(
    buckets: pd.DataFrame,
    dof: str | float = "normal",
    sigma_floor: float = 1e-12,
    sigma_mode: str = "rolling",
    sigma_window: int = 50,
    sigma_min_periods: int = 20,
    sigma_reset: str = "continuous",
) -> pd.DataFrame:
    """
    Add BVC buy/sell volume and imbalance to one clock's Stage 1 buckets.

    `dof="normal"` is the conventional Gaussian BVC specification.
    `dof="estimate"` estimates Student-t degrees of freedom from past-only data
    (filtration modes) or full-day data (legacy day mode). A positive numeric
    value fixes Student-t df.

    sigma_mode:
        - "rolling" (default, filtration): past-only trailing rolling std.
        - "expanding" (filtration): past-only expanding std.
        - "day" (legacy, look-ahead): full-day std (uses future returns in day).
    sigma_reset:
        - "continuous" (default): treat series as continuous across market close.
        - "daily": reset sigma history at day boundaries (only relevant for
          rolling/expanding; "day" is always per-day).
    """
    if sigma_mode not in {"rolling", "expanding", "day"}:
        raise ValueError("sigma_mode must be 'rolling', 'expanding', or 'day'")
    if sigma_reset not in {"continuous", "daily"}:
        raise ValueError("sigma_reset must be 'continuous' or 'daily'")
    if sigma_window < 2:
        raise ValueError("sigma_window must be >= 2")
    if sigma_min_periods < 2:
        raise ValueError("sigma_min_periods must be >= 2")

    out = _validate_clock_buckets(buckets)
    out["bucket_return"] = np.nan
    out["buy_fraction"] = 0.5
    out["buy_vol"] = np.nan
    out["sell_vol"] = np.nan
    out["signed_imbalance"] = np.nan
    out["abs_imbalance"] = np.nan
    out["bvc_sigma"] = np.nan
    out["bvc_dof"] = np.nan

    # 1) Compute within-day close-to-close returns (first bucket of day = NaN).
    for day, idx in out.groupby("day", sort=False).groups.items():
        positions = np.asarray(list(idx), dtype=int)
        closes = out.loc[positions, "Close"].to_numpy(dtype=float)
        returns = np.full(len(positions), np.nan)
        if len(positions) > 1:
            returns[1:] = np.diff(np.log(closes))
        out.loc[positions, "bucket_return"] = returns

    # 2) Compute causal (past-only) or legacy sigma per bucket.
    def _sigma_series(ret: pd.Series) -> pd.Series:
        past = ret.shift(1)  # filtration: exclude current bucket
        if sigma_mode == "expanding":
            return past.expanding(min_periods=sigma_min_periods).std(ddof=1)
        # rolling (default)
        return past.rolling(window=sigma_window, min_periods=sigma_min_periods).std(ddof=1)

    sigma = pd.Series(np.nan, index=out.index, dtype=float)
    if sigma_mode == "day":
        # Legacy look-ahead: full-day std per day
        for day, idx in out.groupby("day", sort=False).groups.items():
            positions = np.asarray(list(idx), dtype=int)
            sample = out.loc[positions, "bucket_return"]
            finite = sample[np.isfinite(sample)]
            day_sigma = float(finite.std(ddof=1)) if len(finite) > 1 else np.nan
            sigma.loc[positions] = day_sigma
    else:
        if sigma_reset == "continuous":
            sigma = _sigma_series(out["bucket_return"])
        else:
            for day, idx in out.groupby("day", sort=False).groups.items():
                positions = np.asarray(list(idx), dtype=int)
                sigma.loc[positions] = _sigma_series(out.loc[positions, "bucket_return"]).to_numpy()

    out["bvc_sigma"] = sigma

    # 3) Classify each bucket using past-only (or legacy) sigma.
    returns = out["bucket_return"].to_numpy(dtype=float)
    sigmas = out["bvc_sigma"].to_numpy(dtype=float)
    fractions = np.full(len(out), 0.5, dtype=float)
    dof_vals = np.full(len(out), np.nan, dtype=float)

    # Precompute for fixed numeric dof / normal
    fixed_nu = None
    if dof == "normal":
        fixed_nu = np.inf
    elif dof != "estimate":
        try:
            fixed_nu = float(dof)
            if fixed_nu <= 0:
                raise ValueError("Student-t degrees of freedom must be positive")
        except (TypeError, ValueError):
            fixed_nu = None

    for i in range(len(out)):
        r = returns[i]
        s = sigmas[i]
        if not (np.isfinite(r) and np.isfinite(s) and s >= sigma_floor):
            fractions[i] = 0.5
            dof_vals[i] = fixed_nu if fixed_nu is not None else np.nan
            continue
        z = r / s
        if dof == "normal":
            fractions[i] = float(stats.norm.cdf(z))
            dof_vals[i] = np.inf
        elif dof == "estimate":
            # Use past-only returns (excluding current) for causal dof estimation.
            if sigma_mode == "day":
                # legacy: fit on full-day standardized sample (same as before)
                day_positions = out.index[out["day"] == out.iloc[i]["day"]].to_numpy()
                sample = out.loc[day_positions, "bucket_return"].to_numpy(dtype=float)
                sample = sample[np.isfinite(sample)]
                if sample.size >= 4 and np.nanstd(sample, ddof=1) > 0:
                    z_sample = sample / float(np.std(sample, ddof=1))
                    try:
                        nu = float(stats.t.fit(z_sample, floc=0, fscale=1)[0])
                    except Exception:
                        nu = np.nan
                else:
                    nu = np.nan
            else:
                # filtration: fit on past-only window
                if sigma_reset == "continuous":
                    hist = returns[:i]
                else:
                    same_day = out["day"].to_numpy() == out.iloc[i]["day"]
                    idxs = np.where(same_day)[0]
                    hist = returns[idxs[idxs < i]]
                hist = hist[np.isfinite(hist)]
                if hist.size >= max(4, sigma_min_periods):
                    # standardize hist using its own past-only std for stable fit
                    hs = float(np.std(hist, ddof=1))
                    if hs > sigma_floor:
                        z_hist = hist / hs
                        try:
                            nu = float(stats.t.fit(z_hist, floc=0, fscale=1)[0])
                        except Exception:
                            nu = np.nan
                    else:
                        nu = np.nan
                else:
                    nu = np.nan
            if np.isfinite(nu) and nu > 0:
                fractions[i] = float(stats.t.cdf(z, df=nu))
                dof_vals[i] = nu
            else:
                fractions[i] = float(stats.norm.cdf(z))
                dof_vals[i] = np.nan
        else:
            nu = float(fixed_nu)
            fractions[i] = float(stats.t.cdf(z, df=nu))
            dof_vals[i] = nu

    out["buy_fraction"] = fractions
    out["bvc_dof"] = dof_vals

    out["buy_vol"] = out["buy_fraction"] * out["vol"]
    out["sell_vol"] = out["vol"] - out["buy_vol"]
    signed = (out["buy_vol"] - out["sell_vol"]) / out["vol"]
    out["signed_imbalance"] = signed.clip(-1.0, 1.0)
    out["abs_imbalance"] = out["signed_imbalance"].abs()
    return out


def add_rolling_flow_measure(
    buckets: pd.DataFrame,
    window: int = 50,
    reset: str = "continuous",
) -> pd.DataFrame:
    """
    Add rolling volume-normalised absolute order-flow imbalance.

    RFOI = rolling_sum(abs(buy_vol - sell_vol)) / rolling_sum(vol).

    For fixed-volume buckets, this is the VPIN formula. With unequal bucket
    volumes it is preferable to a simple rolling mean of per-bucket OI,
    because each bucket is weighted by its actual traded volume.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    if reset not in {"continuous", "daily"}:
        raise ValueError("reset must be 'continuous' or 'daily'")

    out = buckets.copy()
    out["abs_order_imbalance_volume"] = (
        out["buy_vol"] - out["sell_vol"]
    ).abs()

    out["rolling_flow_measure"] = np.nan
    groups = [out.index] if reset == "continuous" else [
        g.index for _, g in out.groupby("day", sort=False)
    ]

    for idx in groups:
        g = out.loc[idx]
        numerator = g["abs_order_imbalance_volume"].rolling(
            window=window, min_periods=window
        ).sum()
        denominator = g["vol"].rolling(
            window=window, min_periods=window
        ).sum()
        out.loc[idx, "rolling_flow_measure"] = numerator / denominator

    return out


def add_vpin_mean_oi(
    buckets: pd.DataFrame,
    window: int = 50,
    reset: str = "continuous",
) -> pd.DataFrame:
    """Legacy VPIN formula (unweighted rolling mean of per-bucket OI) on the same buckets.

    oi_j = |buy_vol_j - sell_vol_j| / vol_j (= abs_imbalance when present);
    vpin_mean_oi_t = mean(oi) over the trailing `window` buckets.
    On exactly fixed-volume buckets this equals rolling_flow_measure; any
    deviation isolates the volume-weighting effect of RFOI vs mean-OI VPIN.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    if reset not in {"continuous", "daily"}:
        raise ValueError("reset must be 'continuous' or 'daily'")
    out = buckets.copy()
    if "abs_imbalance" in out.columns:
        oi = pd.to_numeric(out["abs_imbalance"], errors="coerce")
    else:
        oi = (out["buy_vol"] - out["sell_vol"]).abs() / out["vol"]
    out["vpin_mean_oi"] = np.nan
    groups = [out.index] if reset == "continuous" else [
        g.index for _, g in out.groupby("day", sort=False)
    ]
    for idx in groups:
        out.loc[idx, "vpin_mean_oi"] = oi.loc[idx].rolling(
            window=window, min_periods=window
        ).mean()
    return out


def add_rfoi_cdf_normal(
    buckets: pd.DataFrame,
    cdf_window: int = 50,
    reset: str = "continuous",
    flow_col: str = "rolling_flow_measure",
) -> pd.DataFrame:
    """Past-only normal CDF of the rolling flow measure (filtration, no look-ahead).

    rfoi_cdf_normal_t = Phi((rfoi_t - mu_{t-1}) / sigma_{t-1}), where mu/sigma
    are the mean/std of the *previous* `cdf_window` flow values
    (shift(1) before rolling, so bucket t never enters its own reference fit).
    NaN until `cdf_window` past values exist or sigma is non-positive.
    """
    if cdf_window < 2:
        raise ValueError("cdf_window must be >= 2")
    if reset not in {"continuous", "daily"}:
        raise ValueError("reset must be 'continuous' or 'daily'")
    if flow_col not in buckets.columns:
        raise ValueError(f"Missing flow column: {flow_col}")
    out = buckets.copy()
    x = pd.to_numeric(out[flow_col], errors="coerce")
    out["rfoi_cdf_normal"] = np.nan
    groups = [out.index] if reset == "continuous" else [
        g.index for _, g in out.groupby("day", sort=False)
    ]
    for idx in groups:
        g = x.loc[idx]
        past = g.shift(1)
        mu = past.rolling(window=cdf_window, min_periods=cdf_window).mean()
        sd = past.rolling(window=cdf_window, min_periods=cdf_window).std(ddof=1)
        z = (g - mu) / sd.where(sd > 0)
        out.loc[idx, "rfoi_cdf_normal"] = stats.norm.cdf(z)
    return out


def add_flow_diagnostics(
    buckets: pd.DataFrame,
    window: int = 50,
    cdf_window: int = 50,
    reset: str = "continuous",
) -> pd.DataFrame:
    """Add vpin_mean_oi (legacy mean-OI VPIN) and rfoi_cdf_normal (past-only)."""
    out = add_vpin_mean_oi(buckets, window=window, reset=reset)
    out = add_rfoi_cdf_normal(out, cdf_window=cdf_window, reset=reset)
    return out


def run_stage3(
    buckets_by_clock: Mapping[str, pd.DataFrame],
    window: int = 50,
    dof: str | float = "normal",
    rolling_reset: str = "continuous",
    sigma_mode: str = "rolling",
    sigma_window: int = 50,
    sigma_min_periods: int = 20,
    sigma_reset: str = "continuous",
    cdf_window: int = 50,
) -> dict[str, pd.DataFrame]:
    """
    Run BVC for all clocks and add a rolling flow measure.

    Filtration defaults (no look-ahead): BVC sigma uses past-only rolling std
    (window=50, min_periods=20) and market-closed periods are treated as
    continuous (sigma_reset/rolling_reset='continuous').

    The `volume` clock receives an additional `vpin` alias for the rolling
    flow measure. For other clocks, the measure remains named
    `rolling_flow_measure` (RFOI), not VPIN.
    """
    results: dict[str, pd.DataFrame] = {}
    for clock, buckets in buckets_by_clock.items():
        classified = classify_bvc(
            buckets,
            dof=dof,
            sigma_mode=sigma_mode,
            sigma_window=sigma_window,
            sigma_min_periods=sigma_min_periods,
            sigma_reset=sigma_reset,
        )
        measured = add_rolling_flow_measure(
            classified, window=window, reset=rolling_reset
        )
        measured = add_flow_diagnostics(
            measured, window=window, cdf_window=cdf_window, reset=rolling_reset
        )
        if clock == "volume":
            measured["vpin"] = measured["rolling_flow_measure"]
        results[clock] = measured
    return results


def summarize_stage3(
    results: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Summary statistics for BVC fractions, imbalances and rolling measure."""
    rows = []
    for clock, df in results.items():
        for metric in (
            "buy_fraction", "signed_imbalance", "abs_imbalance",
            "rolling_flow_measure"
        ):
            x = pd.to_numeric(df[metric], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            rows.append({
                "clock": clock,
                "metric": metric,
                "count": int(x.size),
                "mean": float(x.mean()) if len(x) else np.nan,
                "std": float(x.std(ddof=1)) if len(x) > 1 else np.nan,
                "median": float(x.median()) if len(x) else np.nan,
                "q10": float(x.quantile(0.10)) if len(x) else np.nan,
                "q90": float(x.quantile(0.90)) if len(x) else np.nan,
            })
    return pd.DataFrame(rows)


def save_stage3_outputs(
    results: Mapping[str, pd.DataFrame],
    summary: pd.DataFrame,
    output_dir: str | Path = "stage3_results",
) -> None:
    """Write one classified bucket CSV per clock and a summary CSV."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path / "stage3_summary.csv", index=False)
    for clock, df in results.items():
        df.to_csv(path / f"stage3_{clock}_bvc_flow.csv", index=False)
