"""
Stage 4: Multiscale / multifractal-inspired activity-time clock.

This is a data-driven extension, not a full calibrated Mandelbrot-MMAR model.
It constructs a nonlinear activity clock from multiscale trading intensity,
and separately estimates a partition-function scaling spectrum to test
whether the underlying activity measure exhibits multifractal scaling.

Input trade columns:
    ts, price, vol
Optional:
    day (otherwise derived from UTC timestamp date)

Main functions:
    estimate_activity_spectrum(...)
    build_multifractal_activity_clock(...)
    multifractal_activity_buckets(...)

Important:
- Use the same session-filtered trade sample used for Stages 1-3.
- Build the clock independently within each day.
- The output bucket table follows the Stage 1 schema where possible.
- The clock is an empirical multiscale activity-time construction; it should
  not be described as a fitted MMAR or proven multifractal process.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import numpy as np
import pandas as pd


def _prepare_trades(trades: pd.DataFrame) -> pd.DataFrame:
    required = {"ts", "price", "vol"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"Trades missing required columns: {sorted(missing)}")

    df = trades.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["vol"] = pd.to_numeric(df["vol"], errors="coerce")
    df = df.dropna(subset=["ts", "price", "vol"])
    df = df[(df["price"] > 0) & (df["vol"] > 0)]
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)

    if "day" not in df.columns:
        df["day"] = df["ts"].dt.date
    else:
        # Keep user-supplied day labels, but remove missing labels.
        df = df.dropna(subset=["day"])
    return df


def _make_activity_grid(
    day_trades: pd.DataFrame,
    base_freq: str,
    proxy: str,
) -> pd.DataFrame:
    """Create a regular intraday grid with zero-activity intervals retained."""
    x = day_trades.set_index("ts")
    rule = base_freq

    if proxy == "trade_count":
        activity = x["vol"].resample(rule).size()
    elif proxy == "volume":
        activity = x["vol"].resample(rule).sum()
    elif proxy == "dollar_volume":
        activity = (x["price"] * x["vol"]).resample(rule).sum()
    elif proxy == "absolute_return":
        # Sum absolute tick-to-tick log returns in each interval.
        logret = np.log(x["price"]).diff().abs()
        activity = logret.resample(rule).sum()
    else:
        raise ValueError(
            "proxy must be 'trade_count', 'volume', 'dollar_volume', "
            "or 'absolute_return'"
        )

    if activity.empty:
        return pd.DataFrame(columns=["interval_start", "activity"])

    # Include all intervals between first and last observed timestamp.
    full_index = pd.date_range(
        activity.index.min().floor(rule),
        activity.index.max().floor(rule),
        freq=rule,
        tz="UTC",
    )
    activity = activity.reindex(full_index, fill_value=0.0)
    return pd.DataFrame({
        "interval_start": activity.index,
        "activity": activity.to_numpy(dtype=float),
    })


def estimate_activity_spectrum(
    trades: pd.DataFrame,
    base_freq: str = "1min",
    proxy: str = "trade_count",
    q_values: Sequence[float] = (-2, -1, 0, 1, 2, 3, 4),
    min_blocks: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Estimate partition-function scaling τ(q) and a coarse singularity spectrum.

    For each day, normalize base-interval activity into a probability measure.
    At coarser scales ε, partition the day into non-overlapping blocks and
    compute Z(q, ε) = sum_b μ_b(ε)^q.

    τ(q) is estimated as the slope of log Z(q, ε) against log ε.
    For q=1, use the information-scaling limit:
        Z(1, ε) is identically 1, so estimate τ(1)=0.
    For q=0, Z(0, ε) is the number of nonempty blocks.

    Returns:
        scales: day, block_size, epsilon, q, partition_function
        spectrum: q, tau, alpha, f_alpha (averaged across eligible days)
    """
    df = _prepare_trades(trades)
    scale_rows = []
    day_tau_rows = []

    qs = np.asarray(list(q_values), dtype=float)
    if np.any(np.isclose(qs, 1.0)):
        pass

    for day, day_df in df.groupby("day", sort=False):
        grid = _make_activity_grid(day_df, base_freq, proxy)
        a = grid["activity"].to_numpy(dtype=float)
        total = a.sum()
        if total <= 0 or len(a) < min_blocks:
            continue

        mu = a / total
        n = len(mu)
        block_sizes = []
        size = 1
        while n // size >= min_blocks:
            block_sizes.append(size)
            size *= 2

        if len(block_sizes) < 2:
            continue

        for q in qs:
            xs, ys = [], []
            for block in block_sizes:
                n_full = n // block
                mass = mu[:n_full * block].reshape(n_full, block).sum(axis=1)
                mass = mass[mass > 0]
                if mass.size < min_blocks:
                    continue
                if np.isclose(q, 0.0):
                    z = float(mass.size)
                elif np.isclose(q, 1.0):
                    z = 1.0
                else:
                    # Avoid numerical overflow for large |q|.
                    logs = q * np.log(mass)
                    z = float(np.exp(np.logaddexp.reduce(logs)))
                epsilon = block / n
                xs.append(np.log(epsilon))
                ys.append(np.log(max(z, np.finfo(float).tiny)))
                scale_rows.append({
                    "day": day,
                    "block_size": block,
                    "epsilon": epsilon,
                    "q": q,
                    "partition_function": z,
                })

            if len(xs) >= 2:
                tau = 0.0 if np.isclose(q, 1.0) else float(
                    np.polyfit(xs, ys, 1)[0]
                )
                day_tau_rows.append({"day": day, "q": q, "tau": tau})

    scales = pd.DataFrame(scale_rows)
    day_tau = pd.DataFrame(day_tau_rows)
    if day_tau.empty:
        return scales, pd.DataFrame(columns=["q", "tau", "alpha", "f_alpha"])

    mean_tau = day_tau.groupby("q", as_index=False)["tau"].mean()
    mean_tau = mean_tau.sort_values("q").reset_index(drop=True)

    q = mean_tau["q"].to_numpy()
    tau = mean_tau["tau"].to_numpy()
    alpha = np.gradient(tau, q) if len(q) > 1 else np.full_like(q, np.nan)
    f_alpha = q * alpha - tau

    spectrum = mean_tau.copy()
    spectrum["alpha"] = alpha
    spectrum["f_alpha"] = f_alpha
    return scales, spectrum


def build_multifractal_activity_clock(
    trades: pd.DataFrame,
    base_freq: str = "1min",
    proxy: str = "trade_count",
    scales: Sequence[int] = (1, 5, 15),
    weights: Sequence[float] | None = None,
    gamma: float = 1.0,
    epsilon: float = 1e-6,
) -> pd.DataFrame:
    """
    Build daily multiscale activity intensity.

    For each base interval t and scale s:
        A_s(t) = trailing mean activity over s base intervals

    Combined intensity:
        lambda_t = exp(sum_s w_s log(A_s(t) + epsilon))
        clock_mass_t = lambda_t * base_interval_seconds

    gamma applies a power deformation to lambda_t. gamma=1 is the
    multiscale geometric-mean clock; gamma>1 concentrates clock time more
    strongly in active periods; 0<gamma<1 flattens activity.

    The resulting clock mass is normalized to have daily mean intensity 1,
    so its total daily mass equals elapsed grid time.
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if len(scales) == 0 or any(int(s) < 1 for s in scales):
        raise ValueError("scales must contain positive integers")
    if weights is None:
        w = np.full(len(scales), 1.0 / len(scales))
    else:
        w = np.asarray(weights, dtype=float)
        if len(w) != len(scales) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be nonnegative and match scales")
        w = w / w.sum()

    df = _prepare_trades(trades)
    frames = []

    for day, day_df in df.groupby("day", sort=False):
        grid = _make_activity_grid(day_df, base_freq, proxy)
        if grid.empty:
            continue

        a = grid["activity"].to_numpy(dtype=float)
        log_intensity = np.zeros(len(a), dtype=float)

        for weight, scale in zip(w, scales):
            smooth = (
                pd.Series(a)
                .rolling(window=int(scale), min_periods=1)
                .mean()
                .to_numpy()
            )
            positive = smooth[smooth > 0]
            floor = max(epsilon, float(np.median(positive)) * epsilon) if len(positive) else epsilon
            log_intensity += weight * np.log(smooth + floor)

        intensity = np.exp(log_intensity - np.mean(log_intensity))
        intensity = np.power(intensity, gamma)
        intensity /= intensity.mean()

        # Derive interval length from the requested base frequency.
        seconds = pd.Timedelta(base_freq).total_seconds()
        grid["day"] = day
        grid["intensity"] = intensity
        grid["clock_mass"] = intensity * seconds
        grid["cum_mass_before"] = grid["clock_mass"].cumsum() - grid["clock_mass"]
        grid["cum_mass_after"] = grid["clock_mass"].cumsum()
        grid["base_seconds"] = seconds
        frames.append(grid)

    if not frames:
        return pd.DataFrame(columns=[
            "day", "interval_start", "activity", "intensity",
            "clock_mass", "cum_mass_before", "cum_mass_after",
            "base_seconds"
        ])
    return pd.concat(frames, ignore_index=True)


def multifractal_activity_buckets(
    trades: pd.DataFrame,
    buckets_per_day: int = 50,
    base_freq: str = "1min",
    proxy: str = "trade_count",
    scales: Sequence[int] = (1, 5, 15),
    weights: Sequence[float] | None = None,
    gamma: float = 1.0,
    epsilon: float = 1e-6,
) -> pd.DataFrame:
    """
    Assign trades to daily buckets using the multiscale activity clock.

    The Stage 1-compatible output columns include:
        bucket_id, clock, day, bucket_in_day, start_ts, end_ts, duration,
        n_trades, vol, Open, High, Low, Close, target

    Trade records remain intact; a large execution can overshoot a bucket.
    """
    if buckets_per_day < 1:
        raise ValueError("buckets_per_day must be >= 1")

    df = _prepare_trades(trades)
    clock = build_multifractal_activity_clock(
        df, base_freq=base_freq, proxy=proxy, scales=scales,
        weights=weights, gamma=gamma, epsilon=epsilon
    )
    if clock.empty:
        return pd.DataFrame()

    out_frames = []
    freq_seconds = pd.Timedelta(base_freq).total_seconds()

    for day, day_df in df.groupby("day", sort=False):
        cg = clock.loc[clock["day"] == day].copy()
        if cg.empty:
            continue

        total_mass = cg["clock_mass"].sum()
        target = total_mass / buckets_per_day
        if target <= 0:
            continue

        # Map each trade to its base interval and linearly interpolate its
        # position within that interval's multifractal clock mass.
        # Normalize both sides to nanoseconds before converting to int64.
        # pykx often returns datetime64[ms, UTC], while the resampled grid is
        # datetime64[ns, UTC]; mixing them breaks searchsorted (all trades map
        # to bucket 0).
        starts_ns = (
            cg["interval_start"]
            .astype("datetime64[ns, UTC]")
            .astype("int64")
            .to_numpy()
        )
        t_ns = (
            day_df["ts"]
            .astype("datetime64[ns, UTC]")
            .astype("int64")
            .to_numpy()
        )
        pos = np.searchsorted(starts_ns, t_ns, side="right") - 1
        pos = np.clip(pos, 0, len(cg) - 1)

        interval_start_ns = starts_ns[pos]
        elapsed = (t_ns - interval_start_ns) / 1e9
        frac = np.clip(elapsed / freq_seconds, 0.0, 1.0)

        before = cg["cum_mass_before"].to_numpy()[pos]
        mass = cg["clock_mass"].to_numpy()[pos]
        coord = before + frac * mass
        bucket_no = np.floor(coord / target).astype(int)
        bucket_no = np.minimum(bucket_no, buckets_per_day - 1)

        temp = day_df.copy()
        temp["_bucket_in_day"] = bucket_no
        grouped = temp.groupby("_bucket_in_day", sort=True)

        agg = grouped.agg(
            start_ts=("ts", "first"),
            end_ts=("ts", "last"),
            n_trades=("vol", "size"),
            vol=("vol", "sum"),
            Open=("price", "first"),
            High=("price", "max"),
            Low=("price", "min"),
            Close=("price", "last"),
        ).reset_index()

        agg["day"] = day
        agg["clock"] = "multifractal"
        agg["bucket_id"] = (
            agg["day"].astype(str) + "_" + agg["_bucket_in_day"].astype(str)
        )
        agg["duration"] = (
            agg["end_ts"] - agg["start_ts"]
        ).dt.total_seconds()
        agg["target"] = target
        agg = agg.rename(columns={"_bucket_in_day": "bucket_in_day"})
        out_frames.append(agg)

    if not out_frames:
        return pd.DataFrame()
    cols = [
        "bucket_id", "clock", "day", "bucket_in_day", "start_ts",
        "end_ts", "duration", "n_trades", "vol", "Open", "High",
        "Low", "Close", "target"
    ]
    return pd.concat(out_frames, ignore_index=True)[cols]


def build_stage4(
    trades: pd.DataFrame,
    buckets_per_day: int = 50,
    base_freq: str = "1min",
    proxy: str = "trade_count",
    scales: Sequence[int] = (1, 5, 15),
    weights: Sequence[float] | None = None,
    gamma: float = 1.0,
    q_values: Sequence[float] = (-2, -1, 0, 1, 2, 3, 4),
):
    """Convenience wrapper returning clock buckets and multifractal spectrum."""
    bucket_table = multifractal_activity_buckets(
        trades,
        buckets_per_day=buckets_per_day,
        base_freq=base_freq,
        proxy=proxy,
        scales=scales,
        weights=weights,
        gamma=gamma,
    )
    scale_table, spectrum = estimate_activity_spectrum(
        trades, base_freq=base_freq, proxy=proxy, q_values=q_values
    )
    return bucket_table, scale_table, spectrum


def save_stage4_outputs(
    bucket_table: pd.DataFrame,
    scale_table: pd.DataFrame,
    spectrum: pd.DataFrame,
    output_dir: str | Path = "stage4_results",
) -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    bucket_table.to_csv(path / "stage4_multifractal_buckets.csv", index=False)
    scale_table.to_csv(path / "stage4_partition_scales.csv", index=False)
    spectrum.to_csv(path / "stage4_multifractal_spectrum.csv", index=False)
