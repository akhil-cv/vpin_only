"""
Stage 7: Gamma state-space model for aggregate traded volume activity.

Objective
---------
Estimate a latent, seasonally-adjusted volume-activity state and identify:
1. unexpected interval volume relative to the pre-observation distribution;
2. elevated/depressed latent activity after incorporating the observation.

This is not a forecasting-optimisation module. The one-step-ahead distribution is
nevertheless required to define a causal abnormality/innovation score.

Observation model (Option A)
----------------------------
    V_k | z_k ~ Gamma(shape=a, scale=mean_k/a)
    mean_k = exposure_k * seasonality_k * exp(z_k)

State model
-----------
    z_k = mu + phi * (z_{k-1} - mu) + eta_k
    eta_k ~ N(0, q)

The seasonal profile and parameters are estimated on calibration days only.
They are frozen during evaluation. The latent state is filtered causally.
Each trading day starts from the stationary distribution of the AR(1) state;
there is no overnight state carry.

Filtering
---------
The Gamma likelihood is integrated against a Gaussian prior using
Gauss-Hermite quadrature. Posterior moments are matched to a Gaussian
(assumed-density filtering). This is an approximate filter, not an EKF,
UKF, exact Kalman filter, or exact marginal likelihood.

Zero volumes
------------
This is a plain Gamma observation model. Gamma observations must be strictly
positive. If the constructed interval grid contains zero-volume intervals,
the run stops with an informative error. A hurdle/zero-inflated model is
intentionally not included in this simpler Stage 7 specification.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields as dataclass_fields
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammainc, gammaln, roots_hermitenorm


@dataclass
class Stage7GammaConfig:
    interval: str = "1min"
    session_start: str = "03:45"  # UTC; NSE 09:15 IST
    session_end: str = "10:00"    # UTC; NSE 15:30 IST
    volume_col: str = "vol"
    calibration_fraction: float = 0.40
    min_calibration_days: int = 5
    max_calibration_days: int = 5
    seasonality_floor: float = 0.05
    quadrature_nodes: int = 40
    optimiser_maxiter: int = 500
    optimiser_starts: int = 8
    random_seed: int = 12345
    phi_bounds: tuple = (0.001, 0.999)
    log_q_bounds: tuple = (-12.0, 4.0)
    log_shape_bounds: tuple = (-2.0, 12.0)
    mu_bounds_width: float = 5.0

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping,
        session: Optional[Mapping] = None,
    ) -> "Stage7GammaConfig":
        """Single pipeline mapping from a config dict (common.yaml stage7 / stage7_config.json).

        Only dataclass fields are taken; pipeline-only keys (mode, params_dir,
        enabled, intervals, session_minutes_per_day, ...) are ignored so every
        consumer builds the config the same way. Session start/end, when given,
        override the mapping's session fields.
        """
        allowed = {f.name for f in dataclass_fields(cls)}
        kwargs = {k: v for k, v in dict(mapping).items() if k in allowed}
        if session:
            if session.get("start_utc") is not None:
                kwargs["session_start"] = str(session["start_utc"])
            if session.get("end_utc") is not None:
                kwargs["session_end"] = str(session["end_utc"])
            if session.get("start") is not None:
                kwargs["session_start"] = str(session["start"])
            if session.get("end") is not None:
                kwargs["session_end"] = str(session["end"])
        for key in ("phi_bounds", "log_q_bounds", "log_shape_bounds"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        cfg = cls(**kwargs)
        if int(cfg.max_calibration_days) < int(cfg.min_calibration_days):
            raise ValueError(
                "max_calibration_days must be >= min_calibration_days "
                f"(got max={cfg.max_calibration_days}, min={cfg.min_calibration_days})."
            )
        return cfg


def load_stage7_config(path) -> Stage7GammaConfig:
    """Load a Stage7GammaConfig from stage7_config.json (single-config snapshot)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return Stage7GammaConfig.from_mapping(payload)


def calibration_day_count(n_days: int, cfg: Stage7GammaConfig) -> int:
    """Chronological calibration-day count: floor (fraction/min) capped by max.

    n_cal = min(max_calibration_days, max(min_calibration_days,
                                          floor(n_days * calibration_fraction)))
    """
    return int(min(
        int(cfg.max_calibration_days),
        max(int(cfg.min_calibration_days),
            int(np.floor(int(n_days) * float(cfg.calibration_fraction)))),
    ))


def _parse_hhmm(value: str) -> tuple[int, int]:
    try:
        h, m = map(int, value.split(":"))
    except Exception as exc:
        raise ValueError(f"Time must be HH:MM, got {value!r}") from exc
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Invalid HH:MM time: {value!r}")
    return h, m


def _session_ts(day, hhmm: str) -> pd.Timestamp:
    d = pd.Timestamp(day).date()
    h, m = _parse_hhmm(hhmm)
    return pd.Timestamp(d.year, d.month, d.day, h, m, tz="UTC")


def build_volume_grid(
    trades: pd.DataFrame,
    volume_col: str = "vol",
    interval: str = "1min",
    session_start: str = "03:45",
    session_end: str = "10:00",
    ts_col: str = "ts",
) -> pd.DataFrame:
    """Aggregate execution quantities into a complete, per-day interval grid."""
    missing = [c for c in (ts_col, volume_col) if c not in trades.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    start_hm, end_hm = _parse_hhmm(session_start), _parse_hhmm(session_end)
    if end_hm <= start_hm:
        raise ValueError("session_end must be later than session_start on the same day.")

    rule = pd.tseries.frequencies.to_offset(interval)
    if rule.nanos <= 0:
        raise ValueError("interval must be a fixed positive-duration frequency.")

    x = trades[[ts_col, volume_col]].copy()
    x["ts"] = pd.to_datetime(x[ts_col], utc=True, errors="coerce")
    x["trade_volume"] = pd.to_numeric(x[volume_col], errors="coerce")
    x = x.dropna(subset=["ts", "trade_volume"])
    x = x[np.isfinite(x["trade_volume"]) & (x["trade_volume"] >= 0)]
    x = x.sort_values("ts", kind="mergesort")

    if x.empty:
        raise ValueError("No valid timestamp/volume observations.")

    st_time, et_time = pd.Timestamp(session_start).time(), pd.Timestamp(session_end).time()
    x = x[(x["ts"].dt.time >= st_time) & (x["ts"].dt.time < et_time)].copy()
    if x.empty:
        raise ValueError("No trades remain inside the configured session.")

    x["day"] = x["ts"].dt.date
    parts = []
    for day, g in x.groupby("day", sort=True):
        start = _session_ts(day, session_start)
        end = _session_ts(day, session_end)
        idx = pd.date_range(start, end, freq=rule, inclusive="left")
        ends = pd.DatetimeIndex([min(t + rule, end) for t in idx])
        grouped = g.set_index("ts")["trade_volume"]

        vol = grouped.resample(
            rule, origin=start, label="left", closed="left"
        ).sum().reindex(idx, fill_value=0.0)
        ntr = grouped.resample(
            rule, origin=start, label="left", closed="left"
        ).size().reindex(idx, fill_value=0)

        parts.append(pd.DataFrame({
            "day": day,
            "interval_start": idx,
            "interval_end": ends,
            "volume": vol.to_numpy(dtype=float),
            "n_trades": ntr.to_numpy(dtype=int),
        }))

    out = pd.concat(parts, ignore_index=True)
    out["slot"] = out.groupby("day", sort=False).cumcount()
    out["duration_seconds"] = (
        out["interval_end"] - out["interval_start"]
    ).dt.total_seconds()
    return out


def fit_volume_seasonality(
    grid: pd.DataFrame,
    calibration_days,
    floor: float = 0.05,
) -> pd.DataFrame:
    """Estimate a calibration-only intraday mean-volume seasonal profile."""
    cal = grid[grid["day"].isin(set(calibration_days))].copy()
    if cal.empty:
        raise ValueError("No calibration rows available for seasonality estimation.")
    if (cal["volume"] <= 0).any():
        raise ValueError(
            "Plain Gamma model requires positive interval volume. "
            "Zero-volume intervals were found in calibration data."
        )

    slot_mean = cal.groupby("slot", sort=True)["volume"].mean()
    pooled_mean = float(cal["volume"].mean())
    if not np.isfinite(pooled_mean) or pooled_mean <= 0:
        raise ValueError("Calibration mean volume must be positive.")

    seasonal = (slot_mean / pooled_mean).clip(lower=float(floor))
    seasonal = seasonal / seasonal.mean()
    return pd.DataFrame({
        "slot": slot_mean.index.to_numpy(dtype=int),
        "seasonality": seasonal.to_numpy(dtype=float),
        "calibration_mean_volume": slot_mean.to_numpy(dtype=float),
    })


def _gamma_logpdf(v: float, mean, shape: float) -> np.ndarray:
    """Gamma log density parameterised by shape and arithmetic mean."""
    mean = np.maximum(np.asarray(mean, dtype=float), 1e-300)
    scale = mean / shape
    return (
        (shape - 1.0) * np.log(v)
        - v / scale
        - gammaln(shape)
        - shape * np.log(scale)
    )


def _gh_rule(nodes: int):
    if nodes < 5:
        raise ValueError("quadrature_nodes must be at least 5.")
    x, w = roots_hermitenorm(int(nodes))
    return x, w / np.sqrt(2.0 * np.pi)


def _prior_nodes(m: float, p: float, nodes: int):
    x, w = _gh_rule(nodes)
    z = m + np.sqrt(max(float(p), 1e-14)) * x
    return z, w


def _predictive_stats(
    v: float,
    offset: float,
    m: float,
    p: float,
    shape: float,
    nodes: int,
) -> dict:
    """
    Predictive distribution conditional on the pre-observation Gaussian state.

    Integrates the Gamma density/CDF over z ~ N(m,p). Predictive moments
    are available analytically from lognormal moments.
    """
    z, w = _prior_nodes(m, p, nodes)
    means = np.exp(np.clip(offset + z, -50.0, 50.0))
    log_density = _gamma_logpdf(v, means, shape)
    max_log = float(np.max(log_density))
    loglik = max_log + np.log(np.sum(w * np.exp(log_density - max_log)))

    scale = means / shape
    cdf_nodes = gammainc(shape, v / scale)
    cdf = float(np.clip(np.sum(w * cdf_nodes), 0.0, 1.0))

    # If M(z)=exp(offset+z), Gamma variance conditional on z is M(z)^2/a.
    pred_mean = float(np.exp(np.clip(offset + m + 0.5 * p, -50.0, 50.0)))
    second_moment = float(
        (1.0 + 1.0 / shape)
        * np.exp(np.clip(2.0 * (offset + m) + 2.0 * p, -100.0, 100.0))
    )
    pred_var = max(second_moment - pred_mean**2, 1e-12)

    return {
        "predictive_loglik": float(loglik),
        "predictive_mean": pred_mean,
        "predictive_var": pred_var,
        "predictive_cdf": cdf,
        "upper_tail_probability": float(np.clip(1.0 - cdf, 0.0, 1.0)),
        "surprise": float(-loglik),
    }


def _gamma_update(
    v: float,
    offset: float,
    m: float,
    p: float,
    shape: float,
    nodes: int,
) -> tuple[float, float]:
    """ADF posterior Gaussian moments after observing one positive volume."""
    z, w = _prior_nodes(m, p, nodes)
    means = np.exp(np.clip(offset + z, -50.0, 50.0))
    log_weights = np.log(w) + _gamma_logpdf(v, means, shape)
    log_weights -= np.max(log_weights)
    weights = np.exp(log_weights)
    weight_sum = float(weights.sum())
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        raise FloatingPointError("Invalid quadrature weights in Gamma state update.")
    weights /= weight_sum

    post_mean = float(np.sum(weights * z))
    post_var = float(np.sum(weights * (z - post_mean) ** 2))
    return post_mean, max(post_var, 1e-12)


def _filter_sample(
    grid: pd.DataFrame,
    seasonal: pd.DataFrame,
    pars: dict,
    cfg: Stage7GammaConfig,
    sample: str,
) -> pd.DataFrame:
    """Causal filtering for a sample; each day starts from stationary prior."""
    mu, phi, q, shape = (
        float(pars[k]) for k in ("mu", "phi", "q", "shape")
    )
    stationary_var = q / max(1.0 - phi**2, 1e-12)
    season_map = seasonal.set_index("slot")["seasonality"].to_dict()

    outputs = []
    ordered = grid.sort_values(["day", "interval_start"], kind="mergesort")
    for day, g in ordered.groupby("day", sort=True):
        g = g.copy().reset_index(drop=True)
        if (g["volume"] <= 0).any():
            raise ValueError(
                f"Plain Gamma model encountered zero/nonpositive volume on {day}. "
                "Use a zero-volume model or revise the interval construction."
            )

        season = g["slot"].map(season_map).to_numpy(dtype=float)
        if np.any(~np.isfinite(season)):
            raise ValueError("Seasonality profile does not cover every interval slot.")

        durations = g["duration_seconds"].to_numpy(dtype=float)
        base_duration = float(np.median(durations))
        exposure = durations / base_duration
        offset = np.log(season) + np.log(exposure)

        # Stationary initial distribution at the beginning of each trading day.
        filtered_mean = mu
        filtered_var = stationary_var
        rows = []

        for i, row in g.iterrows():
            if i == 0:
                prior_mean, prior_var = filtered_mean, filtered_var
            else:
                prior_mean = mu + phi * (filtered_mean - mu)
                prior_var = phi**2 * filtered_var + q

            volume = float(row["volume"])
            stats = _predictive_stats(
                volume, offset[i], prior_mean, prior_var,
                shape, cfg.quadrature_nodes
            )
            post_mean, post_var = _gamma_update(
                volume, offset[i], prior_mean, prior_var,
                shape, cfg.quadrature_nodes
            )

            innovation = volume - stats["predictive_mean"]
            std_innovation = innovation / np.sqrt(stats["predictive_var"])
            baseline_state_sd = np.sqrt(stationary_var)

            rows.append({
                "state_prior_mean": prior_mean,
                "state_prior_var": prior_var,
                "state_filtered_mean": post_mean,
                "state_filtered_var": post_var,
                "state_deviation": post_mean - mu,
                "state_deviation_stationary_z": (
                    (post_mean - mu) / baseline_state_sd
                ),
                "prior_predictive_volume_mean": stats["predictive_mean"],
                "prior_predictive_volume_var": stats["predictive_var"],
                "volume_innovation": innovation,
                "standardised_volume_innovation": std_innovation,
                "predictive_loglik": stats["predictive_loglik"],
                "predictive_surprise": stats["surprise"],
                "predictive_cdf": stats["predictive_cdf"],
                "upper_tail_probability": stats["upper_tail_probability"],
                "seasonality": season[i],
                "exposure_ratio": exposure[i],
            })

            filtered_mean, filtered_var = post_mean, post_var

        part = pd.concat([g, pd.DataFrame(rows)], axis=1)
        part["sample"] = sample
        outputs.append(part)

    if not outputs:
        return pd.DataFrame()
    return pd.concat(outputs, ignore_index=True)


def calibration_initial_guesses(
    cal_grid: pd.DataFrame,
    seasonal: pd.DataFrame,
) -> tuple[float, float]:
    """Method-of-moments starting values for mu and Gamma shape."""
    season_map = seasonal.set_index("slot")["seasonality"].to_dict()
    season = cal_grid["slot"].map(season_map).to_numpy(dtype=float)
    if np.any(~np.isfinite(season)):
        raise ValueError("Calibration seasonality does not cover all slots.")

    exposure = (
        cal_grid["duration_seconds"].to_numpy(dtype=float)
        / float(np.median(cal_grid["duration_seconds"]))
    )
    adjusted_volume = (
        cal_grid["volume"].to_numpy(dtype=float) / (season * exposure)
    )
    mu0 = float(np.log(np.mean(adjusted_volume)))
    raw_pos = cal_grid["volume"].to_numpy(dtype=float)
    shape0 = float(np.clip(
        np.mean(raw_pos)**2 / max(np.var(raw_pos), 1e-12), 0.05, 1e5
    ))
    return mu0, shape0


def calibration_bounds(cfg: Stage7GammaConfig, mu0: float) -> list[tuple[float, float]]:
    """Parameter bounds shared by local and HPC calibration."""
    return [
        (mu0 - cfg.mu_bounds_width, mu0 + cfg.mu_bounds_width),
        tuple(cfg.phi_bounds),
        tuple(cfg.log_q_bounds),
        tuple(cfg.log_shape_bounds),
    ]


def calibration_objective(
    cal_grid: pd.DataFrame,
    seasonal: pd.DataFrame,
    cfg: Stage7GammaConfig,
):
    """Negative one-step-ahead predictive log-likelihood on calibration days."""
    def objective(x):
        mu, phi = float(x[0]), float(x[1])
        q, shape = float(np.exp(x[2])), float(np.exp(x[3]))
        pars = {"mu": mu, "phi": phi, "q": q, "shape": shape}
        try:
            filtered = _filter_sample(
                cal_grid, seasonal, pars, cfg, "calibration"
            )
            value = float(filtered["predictive_loglik"].sum())
            return -value if np.isfinite(value) else 1e100
        except (FloatingPointError, OverflowError, ValueError):
            return 1e100
    return objective


def calibration_optimiser_starts(
    cfg: Stage7GammaConfig,
    mu0: float,
    shape0: float,
    bounds: list[tuple[float, float]],
) -> list[np.ndarray]:
    """Deterministic multi-start initial parameter vectors."""
    _, (phi_lo, phi_hi), (log_q_lo, log_q_hi), (log_a_lo, log_a_hi) = bounds
    rng = np.random.default_rng(cfg.random_seed)
    starts = [
        [mu0, 0.50, np.log(0.05), np.log(shape0)],
        [mu0, 0.80, np.log(0.10), np.log(shape0)],
        [mu0, 0.95, np.log(0.10), np.log(shape0)],
        [mu0, 0.98, np.log(0.50), np.log(shape0)],
    ]
    while len(starts) < cfg.optimiser_starts:
        starts.append([
            mu0 + rng.normal(0.0, 0.25),
            rng.uniform(max(phi_lo, 0.05), min(phi_hi, 0.995)),
            rng.uniform(log_q_lo, min(log_q_hi, 0.0)),
            np.clip(np.log(shape0) + rng.normal(0.0, 0.5),
                    log_a_lo, log_a_hi),
        ])
    return [np.asarray(s, dtype=float) for s in starts[:max(1, cfg.optimiser_starts)]]


def calibration_summary(
    best_x: np.ndarray,
    best_fun: float,
    n_cal_intervals: int,
    bounds: list[tuple[float, float]],
    best_result=None,
) -> dict:
    """Convert the best optimiser vector into the canonical parameter table."""
    mu, phi = float(best_x[0]), float(best_x[1])
    q, shape = float(np.exp(best_x[2])), float(np.exp(best_x[3]))
    mu_bounds, (phi_lo, phi_hi), (log_q_lo, log_q_hi), (log_a_lo, log_a_hi) = bounds
    return {
        "mu": mu,
        "phi": phi,
        "q": q,
        "shape": shape,
        "stationary_state_variance": q / max(1.0 - phi**2, 1e-12),
        "calibration_loglik": -float(best_fun),
        "calibration_loglik_per_interval": -float(best_fun) / n_cal_intervals,
        "optimiser_success": bool(getattr(best_result, "success", True)),
        "optimiser_message": str(getattr(best_result, "message", "")),
        "optimiser_iterations": int(getattr(best_result, "nit", 0)),
        "objective_evaluations": int(getattr(best_result, "nfev", 0)),
        "mu_at_bound": bool(np.isclose(mu, mu_bounds[0]) or np.isclose(mu, mu_bounds[1])),
        "phi_at_bound": bool(np.isclose(phi, phi_lo) or np.isclose(phi, phi_hi)),
        "q_at_bound": bool(np.isclose(np.log(q), log_q_lo) or np.isclose(np.log(q), log_q_hi)),
        "shape_at_bound": bool(np.isclose(np.log(shape), log_a_lo) or np.isclose(np.log(shape), log_a_hi)),
    }


def calibrate_gamma_state(
    cal_grid: pd.DataFrame,
    seasonal: pd.DataFrame,
    cfg: Stage7GammaConfig,
):
    """Estimate mu, phi, q and Gamma shape by calibration predictive likelihood."""
    if (cal_grid["volume"] <= 0).any():
        raise ValueError(
            "Plain Gamma calibration requires strictly positive interval volumes."
        )
    if len(cal_grid) < 20:
        raise ValueError("Too few calibration intervals for Gamma calibration.")

    objective = calibration_objective(cal_grid, seasonal, cfg)
    mu0, shape0 = calibration_initial_guesses(cal_grid, seasonal)
    bounds = calibration_bounds(cfg, mu0)
    starts = calibration_optimiser_starts(cfg, mu0, shape0, bounds)

    runs = []
    for x0 in starts:
        x0 = np.asarray(x0, dtype=float).copy()
        for j, (lo, hi) in enumerate(bounds):
            x0[j] = np.clip(x0[j], lo, hi)
        runs.append(minimize(
            objective, x0, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": cfg.optimiser_maxiter, "ftol": 1e-9}
        ))

    best = min(runs, key=lambda result: result.fun)
    params = calibration_summary(best.x, best.fun, len(cal_grid), bounds, best)
    return params, runs


def _diagnostics(df: pd.DataFrame, sample: str) -> dict:
    if df.empty:
        return {"sample": sample, "n_intervals": 0}

    innovation = df["standardised_volume_innovation"].to_numpy(dtype=float)
    surprise = df["predictive_surprise"].to_numpy(dtype=float)
    state_dev = df["state_deviation"].to_numpy(dtype=float)
    return {
        "sample": sample,
        "n_intervals": int(len(df)),
        "mean_predictive_loglik": float(df["predictive_loglik"].mean()),
        "mean_predictive_surprise": float(np.mean(surprise)),
        "standardised_innovation_mean": float(np.mean(innovation)),
        "standardised_innovation_std": float(np.std(innovation, ddof=1)),
        "standardised_innovation_abs_q95": float(np.quantile(np.abs(innovation), 0.95)),
        "upper_tail_1pct_count": int(np.sum(df["upper_tail_probability"].to_numpy() < 0.01)),
        "upper_tail_5pct_count": int(np.sum(df["upper_tail_probability"].to_numpy() < 0.05)),
        "state_deviation_mean": float(np.mean(state_dev)),
        "state_deviation_std": float(np.std(state_dev, ddof=1)),
        "mean_filtered_state_sd": float(np.sqrt(df["state_filtered_var"].mean()))
        if "state_filtered_var" in df else np.nan,
    }


def _interval_minutes(interval: str) -> int:
    """Minutes for a '<n>min' interval label (only fixed-minute grids are supported here)."""
    text = str(interval).strip().lower()
    if not text.endswith("min") or not text[:-3].isdigit():
        raise ValueError(f"Expected interval like '5min', got {interval!r}.")
    return int(text[:-3])


def forecast_latent_horizons(
    filtered: pd.DataFrame,
    params: Mapping,
    cfg: Stage7GammaConfig,
    horizons_min: tuple[int, ...] = (1, 5, 15),
) -> pd.DataFrame:
    """Within-day multi-step latent-state / cumulative-volume forecasts from filtered states.

    For origin t and horizon h minutes (steps s = h / base interval minutes):
        m_j = mu + phi^j (m_t - mu)
        P_j = phi^(2j) P_t + q * sum_{r=0}^{j-1} phi^(2r)
        forecast cumulative volume = sum_{j=1..s} exposure_j * seasonality_j * exp(m_j + P_j/2)
    Forecasts never cross a trading-day boundary. Rows carry the origin's
    ``sample`` (calibration/evaluation) so callers can score evaluation only.
    """
    mu, phi, q = float(params["mu"]), float(params["phi"]), float(params["q"])
    base_min = _interval_minutes(cfg.interval)
    needed = {"day", "interval_start", "volume", "state_filtered_mean",
              "state_filtered_var", "exposure_ratio", "seasonality", "sample"}
    missing = needed - set(filtered.columns)
    if missing:
        raise ValueError(f"filtered missing required columns: {sorted(missing)}")
    records = []
    ordered = filtered.sort_values(["day", "interval_start"], kind="mergesort")
    for day, g in ordered.groupby("day", sort=True):
        g = g.reset_index(drop=True)
        m = g["state_filtered_mean"].to_numpy(dtype=float)
        p_var = g["state_filtered_var"].to_numpy(dtype=float)
        expo_season = (g["exposure_ratio"] * g["seasonality"]).to_numpy(dtype=float)
        vol = g["volume"].to_numpy(dtype=float)
        cum_vol = np.concatenate([[0.0], np.cumsum(vol)])
        n = len(g)
        for horizon in horizons_min:
            if int(horizon) % base_min:
                raise ValueError(f"Horizon {horizon}min is not a multiple of base interval {cfg.interval}.")
            steps = int(horizon) // base_min
            if steps < 1 or n <= steps:
                continue
            origins = np.arange(n - steps)
            jj = np.arange(1, steps + 1, dtype=float)
            phi_j = phi ** jj
            var_innov = q * np.cumsum(phi ** (2 * np.arange(steps, dtype=float)))
            m_j = mu + phi_j[None, :] * (m[origins][:, None] - mu)
            p_j = (phi_j ** 2)[None, :] * p_var[origins][:, None] + var_innov[None, :]
            fut_idx = origins[:, None] + np.arange(1, steps + 1)[None, :]
            forecast_vol = np.sum(expo_season[fut_idx] * np.exp(m_j + 0.5 * p_j), axis=1)
            for k, i in enumerate(origins):
                records.append({
                    "day": day,
                    "sample": g.loc[i, "sample"],
                    "forecast_origin": g.loc[i, "interval_start"],
                    "horizon_min": int(horizon),
                    "steps": int(steps),
                    "forecast_state_mean": float(m_j[k, -1]),
                    "forecast_state_var": float(p_j[k, -1]),
                    "forecast_volume": float(forecast_vol[k]),
                    "actual_volume": float(cum_vol[i + steps] - cum_vol[i]),
                    "actual_state_mean": float(m[i + steps]),
                    "actual_state_var": float(p_var[i + steps]),
                })
    return pd.DataFrame(records)


def _corr(a, b) -> float:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _rmse(a, b) -> float:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2))) if ok.any() else float("nan")


def _mae(a, b) -> float:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[ok] - b[ok]))) if ok.any() else float("nan")


def compare_interval_forecasts(
    results_by_interval: Mapping[str, dict],
    base_interval: str = "1min",
    horizons_min: tuple[int, ...] = (5, 15),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare base-interval multi-step forecasts against native coarser calibrations.

    At aligned origins (base buckets where a native bucket starts), the base
    model's h-minute state forecast is compared with the native interval's
    filtered state for the bucket starting at that origin, and cumulative
    volume forecasts with actual aggregated volume. Evaluation sample only.
    Returns (aligned_long_df, metrics_df).
    """
    if base_interval not in results_by_interval:
        raise ValueError(f"Missing base interval result: {base_interval}")
    base = results_by_interval[base_interval]
    base_params = base["parameters"].iloc[0].to_dict()
    base_cfg = Stage7GammaConfig.from_mapping(base["metadata"]["config"])
    forecasts = forecast_latent_horizons(
        base["filtered"], base_params, base_cfg,
        horizons_min=tuple(int(h) for h in horizons_min) or (1,),
    )
    aligned_frames, metric_rows = [], []
    for horizon in horizons_min:
        native_key = f"{int(horizon)}min"
        if native_key not in results_by_interval:
            continue
        native_filt = results_by_interval[native_key]["filtered"]
        native_eval = native_filt[native_filt["sample"] == "evaluation"].copy()
        native_eval["interval_start"] = pd.to_datetime(native_eval["interval_start"], utc=True)
        fc = forecasts[(forecasts["horizon_min"] == int(horizon)) & (forecasts["sample"] == "evaluation")].copy()
        if fc.empty or native_eval.empty:
            continue
        fc["forecast_origin"] = pd.to_datetime(fc["forecast_origin"], utc=True)
        # aligned origins: native bucket starts exactly at the forecast origin
        slot_mod = int(horizon) // _interval_minutes(base_interval)
        fc = fc.assign(slot_in_day=fc.groupby("day").cumcount())
        fc = fc[fc["slot_in_day"] % slot_mod == 0]
        merged = fc.merge(
            native_eval[["day", "interval_start", "state_filtered_mean",
                         "prior_predictive_volume_mean", "volume"]],
            left_on=["day", "forecast_origin"], right_on=["day", "interval_start"],
            how="inner", suffixes=("", "_native"),
        )
        if merged.empty:
            continue
        merged["horizon_min"] = int(horizon)
        merged["native_interval"] = native_key
        aligned_frames.append(merged)
        metric_rows.append({
            "horizon_min": int(horizon), "native_interval": native_key,
            "n_aligned": int(len(merged)),
            "state_corr_base_vs_native": _corr(merged["forecast_state_mean"], merged["state_filtered_mean"]),
            "state_rmse_base_vs_native": _rmse(merged["forecast_state_mean"], merged["state_filtered_mean"]),
            "state_mae_base_vs_native": _mae(merged["forecast_state_mean"], merged["state_filtered_mean"]),
            "cumvol_corr_forecast_vs_actual": _corr(merged["forecast_volume"], merged["actual_volume"]),
            "cumvol_rmse_forecast_vs_actual": _rmse(merged["forecast_volume"], merged["actual_volume"]),
            "cumvol_mae_forecast_vs_actual": _mae(merged["forecast_volume"], merged["actual_volume"]),
            "native_vol_corr_predictive_vs_actual": _corr(merged["prior_predictive_volume_mean"], merged["volume"]),
            "native_vol_rmse_predictive_vs_actual": _rmse(merged["prior_predictive_volume_mean"], merged["volume"]),
        })
    aligned = pd.concat(aligned_frames, ignore_index=True) if aligned_frames else pd.DataFrame()
    return aligned, pd.DataFrame(metric_rows)


def run_stage7_multi_interval(
    trades: pd.DataFrame,
    intervals: tuple[str, ...] = ("1min", "5min", "15min"),
    config: Optional[Stage7GammaConfig] = None,
    ts_col: str = "ts",
) -> dict[str, dict]:
    """Run Stage 7 independently per interval (each with its own seasonality/params)."""
    from dataclasses import replace as _replace
    base_cfg = config or Stage7GammaConfig()
    return {
        str(iv): run_stage7_gamma(trades, config=_replace(base_cfg, interval=str(iv)), ts_col=ts_col)
        for iv in intervals
    }


def run_stage7_gamma(
    trades: pd.DataFrame,
    config: Optional[Stage7GammaConfig] = None,
    ts_col: str = "ts",
) -> dict:
    """
    Run Stage 7 with chronological day-level calibration/evaluation split.

    Returns:
        volume_grid, seasonality, filtered, diagnostics, parameters,
        optimiser_runs, metadata.
    """
    cfg = config or Stage7GammaConfig()
    grid = build_volume_grid(
        trades=trades,
        volume_col=cfg.volume_col,
        interval=cfg.interval,
        session_start=cfg.session_start,
        session_end=cfg.session_end,
        ts_col=ts_col,
    )

    if (grid["volume"] <= 0).any():
        zero_count = int((grid["volume"] <= 0).sum())
        raise ValueError(
            f"Stage 7 plain Gamma model requires strictly positive interval "
            f"volume, but found {zero_count} zero-volume intervals. "
            "Do not silently drop these intervals: decide whether to use a "
            "hurdle/zero-inflated observation model or revise the interval grid."
        )

    days = sorted(grid["day"].unique())
    n_cal = calibration_day_count(len(days), cfg)
    if n_cal >= len(days):
        raise ValueError(
            f"Found {len(days)} trading days; need more than {n_cal} "
            "to leave at least one evaluation day."
        )

    cal_days, eval_days = days[:n_cal], days[n_cal:]
    cal_grid = grid[grid["day"].isin(cal_days)].copy()
    eval_grid = grid[grid["day"].isin(eval_days)].copy()

    seasonal = fit_volume_seasonality(
        grid, cal_days, floor=cfg.seasonality_floor
    )
    params, optimiser_runs = calibrate_gamma_state(
        cal_grid, seasonal, cfg
    )

    filtered_cal = _filter_sample(
        cal_grid, seasonal, params, cfg, "calibration"
    )
    filtered_eval = _filter_sample(
        eval_grid, seasonal, params, cfg, "evaluation"
    )
    filtered = pd.concat(
        [filtered_cal, filtered_eval], ignore_index=True
    ).sort_values(["day", "interval_start"]).reset_index(drop=True)
    filtered["interval_no"] = np.arange(len(filtered), dtype=int)

    diagnostics = pd.DataFrame([
        _diagnostics(filtered_cal, "calibration"),
        _diagnostics(filtered_eval, "evaluation"),
    ])

    return {
        "volume_grid": grid,
        "seasonality": seasonal,
        "filtered": filtered,
        "diagnostics": diagnostics,
        "parameters": pd.DataFrame([params]),
        "optimiser_runs": optimiser_runs,
        "metadata": {
            "calibration_days": cal_days,
            "evaluation_days": eval_days,
            "config": asdict(cfg),
            "estimated_parameters": params,
            "observation_model": "Gamma with log-Gaussian AR(1) latent state",
            "filter": "Gauss-Hermite assumed-density filtering",
            "state_initialisation": "stationary Gaussian distribution reset each day",
            "abnormality_outputs": [
                "standardised_volume_innovation",
                "predictive_surprise",
                "upper_tail_probability",
                "state_deviation",
                "state_deviation_stationary_z",
            ],
        },
    }
