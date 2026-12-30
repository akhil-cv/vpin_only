# NSE VPIN/BVC/RFOI + Stage 7V/8 — Technical Specification

Specification of the computations in `NSE_stage8b_detailed.ipynb` (identical formulas in
`engine/stage*.py`, `engine/bvc.py`, `engine/vpin.py`, and the CLI runner `NSE_engine/run_stage8b_only.py`).
Companion reading guides: `readme_detailed.md` (notebook operation/plots/debug), `readme.md` (repo overview),
`NSE_engine/skill.md` (agent rules). Function names below refer to the definitions in the detailed notebook
(identical to the engine modules unless noted).

## 0. Conventions and scope

- **Time**: all timestamps UTC (`ts` tz-aware). NSE regular session is **IST 09:15–15:30 = UTC
  03:45–10:00 = 375 minutes/day**. Session filtering is always the explicit UTC window — never the
  US/Eastern IEX filter.
- **Bucket index `t`** refers to position within a clock's bucket sequence. Stage 3/5 sigma and Stage 6
  thresholds are **past-only (filtration)**: bucket *t*'s signal uses only buckets `< t` for its reference
  statistics. Forward returns are *labels* computed after flagging, never features.
- **Clocks** (8 canonical): `calendar` (1-min), `transaction` (fixed trade count), `volume` (fixed volume),
  `MF-1/MF-2/MF-3` (γ = 0.5/1.0/1.5), `MF` (equal-weighted multiscale, γ=1.0; identical construction to
  `MF-2`), `latent` (Stage 7V 1-min, BVC/RFOI-classified).
- **Horizons are in buckets of the respective clock**, not minutes — cross-clock comparisons must convert
  via elapsed time/volume per bucket.

## 1. Data ingestion

Canonical trade schema: `ts` (tz-aware UTC), `price`, `vol` (from kdb `qty`), plus
`timestamp` (int64 ns), `symbol`, `trade_id`, `trade_id_str`, `flags`, `packet_no`, `exchange`, `conditions`, `ts_et`.

- **Single-query loader** (`get_kdb_trades` + `format_nse_trades`): `select date,time,sym,tradeID,price,qty
  from trades where sym = `$"TICKER", date >= …, date <= …` (dates `ddmmyyyy` → `yyyy.mm.dd`); `ts =
  to_datetime(date) + time`, localized `Asia/Kolkata` → converted UTC; session filter keeps trades whose
  UTC clock time lies between 03:45 and 10:00 inclusive (`Series.dt.time.between(03:45, 10:00)`).
- **Chunked loader** (`load_trades_kdb_chunked`, host/port from config, currently `127.0.0.1:15002`):
  sequential `chunk_days`-day windows (default 7), same projection and per-chunk canonical conversion
  (`_canonical_from_raw`: safe `pd.to_timedelta(raw["time"])`, minutes filter 225 ≤ UTC-min < 600),
  optional per-chunk parquet staging/resume (`chunk_dir/chunk_<start>_<end>.parquet`), empty-safe concat.
  Sequential chunking bounds memory and enables resume; it does **not** reduce total transfer time.
- **Parquet cache** (`DATA_PATH/{ticker}/`): `trades.parquet`, `clock_{name}.parquet` per clock, interval
  volume grids. Parquet is the only interchange format between phases/machines (pickle of tz-aware frames
  is pandas-version fragile and is not read by active code).

## 2. Stage 1 — Sampling clocks; Stage 2 — Homogeneity

**Stage 1** (`build_stage1_buckets`): each builder aggregates trades **without splitting a trade** —
calendar: fixed-duration bars (`CALENDAR_INTERVAL`, dedefault `1min` → 375/day); transaction: every
`TRADES_PER_BUCKET` trades (default 100, per-symbol from resolved config); volume: cumulative volume
crossing `BUCKET_VOLUME` (default 5000, per-symbol). Output columns include `day` (UTC date of `ts` —
identical to IST date within the NSE session), `start_ts/end_ts`, `n_trades`, `vol`, OHLC, `duration`.

**Stage 2** (`analyze_homogeneity`): per clock, pooled and within-day summaries of `n_trades`, `vol`,
`duration_seconds`, `volume_per_trade`, `trades_per_second`, `abs_log_return`,
`squared_open_close_return` (mean/std/CV/median/q10/q90/IQR). Diagnostic only — no downstream gating.

## 3. Stage 3 — BVC, RFOI/VPIN, CDF

**Returns**: within each day, `r_t = log(Close_t / Close_{t-1})`; first bucket of a day: undefined.

**Sigma (σ_t)** — denominator for standardization:
- `rolling` (default): σ_t = std of the **previous** 50 returns (`shift(1).rolling(50, min_periods=20)`),
  continuous across days unless `sigma_reset="daily"`.
- `expanding`: same with expanding window.
- `day` (legacy, **look-ahead**): full-day std — do not use for causal claims.
- Guard: non-finite return, non-finite σ, or σ < 1e-12 ⇒ buy fraction 0.5 (neutral).

**Classification**: `z_t = r_t / σ_t`; `buy_fraction_t = F(z_t)` where F is:
- `normal` (default): Φ(z) — Gaussian BVC (Easley–de Prado–O'Hara).
- `estimate`: Student-t with ν fitted by `scipy.stats.t.fit` at fixed loc=0, scale=1 on past-only
  standardized returns (filtration modes) or the full day (legacy `day` mode); falls back to normal.
- numeric ν: fixed-df Student-t CDF.

Then `buy_vol = f·vol`, `sell_vol = vol − buy_vol`,
`signed_imbalance = clip((buy_vol−sell_vol)/vol, −1, 1)`, `abs_imbalance = |signed_imbalance|`.

**Rolling flow measure (RFOI)** over trailing W=50 buckets (`min_periods=W`, continuous default):
`RFOI_t = Σ|buy_vol−sell_vol| / Σvol`. On the volume clock this is aliased `vpin`. Add-ons:
- `vpin_mean_oi`: legacy VPIN form — trailing mean of per-bucket `|buy−sell|/vol` (= `abs_imbalance`).
  **Identity**: if all bucket volumes equal V, RFOI ≡ mean-OI VPIN exactly (denominator = W·V).
  Deviation identifies volume-weighting vs bucket-size jitter.
- `rfoi_cdf_normal`: Φ((RFOI_t − μ_{t−1})/σ_{t−1}) with μ/σ from the **previous** 50 RFOI values
  (`shift(1).rolling(50, min_periods=50)`, ddof=1; NaN if σ ≤ 0/non-finite). Purely filtration-based.

**Diagnostics**: imbalance autocorrelation (lags to 20), daily imbalance summary, rolling-window sensitivity.

## 4. Stage 4 — Multifractal activity clocks & spectrum

**Activity grid**: per day, resample a proxy to `base_freq` (default 1min) over the observed range
(zero-filled): `trade_count` (default), `volume`, `dollar_volume`, or `absolute_return`.

**Clock construction** (`build_multifractal_activity_clock`): for scales s∈{1,5,15} with equal weights,
`A_s(t)` = trailing mean activity over s base intervals (floor: max(ε, median positive × ε), ε=1e-6);
`λ_t = exp(Σ_s w_s·log(A_s(t)+floor) − mean)` (geometric-mean intensity, mean-normalised), then
`intensity = λ_t^γ`, renormalised to daily mean 1. γ<1 flattens activity concentration, γ>1 sharpens it;
γ=1 is the plain geometric-mean clock. `clock_mass_t = intensity_t × base_seconds`; cumulative mass per day.

**Bucket assignment** (`multifractal_activity_buckets`): daily mass split into `buckets_per_day`
(default 375) equal-mass targets; each trade's coordinate = cumulative mass before its base interval +
fraction × interval mass (linear interpolation within the interval, ns-normalised timestamps);
bucket = ⌊coord/target⌋ clipped. Trades are never split (large trades overshoot).

**Spectrum** (`estimate_activity_spectrum`): per day, activity normalised to a probability measure;
for block sizes ε (≥8 blocks) and q∈{−2,…,4}: `Z(q,ε)=Σ_b μ_b(ε)^q` (q=1 ⇒ τ≡0 by construction;
q=0 ⇒ nonempty-block count); τ(q) = slope of log Z vs log ε per day, averaged across days;
`α(q)=dτ/dq` (numerical gradient), `f(α)=q·α−τ(q)` (Legendre transform). A wide α range with concave
f(α) indicates multifractal scaling of the activity measure. This is an empirical activity-time
construction, **not** a fitted MMAR.

## 5. Stage 5 — Predictive & economic validation

**Features** at t: `signed_imbalance`, `abs_imbalance`, `rolling_flow_measure`.
**Targets** per horizon h∈{1,5,10} buckets, within-day only:
`fwd_return_h = log(Close[t+h]/Close[t])`, `fwd_abs_return_h = |·|`,
`fwd_realized_vol_h = sqrt(Σ_{k=1..h} r_{t+k}²)`.

**Walk-forward** (`walk_forward_predict`): expanding window by day (test day i uses days < i only,
min_train_days=5 in notebook config; rows with < max(100, 5·n_features) train rows skipped);
feature standardization on train only; ridge with unpenalised intercept
(`β = (XᵀX + αI')⁻¹Xᵀ(y−ȳ) + ȳ`, α=10, penalty zeroed on intercept). Baseline = train-mean constant per fold.
Metrics pooled over all OOS predictions: RMSE/MAE (model, baseline), `r2_oos_vs_train_mean = 1 − MSE_m/MSE_b`,
actual–prediction correlation.

**Backtest** (`directional_signal_backtest`): position_t = sign(`signed_imbalance[t−1]`) (flat within
`signal_threshold`), earns `fwd_return_1` from t; cost = |Δposition| × 1bp one-way; daily aggregation →
mean daily gross/net return, unannualized Sharpe, turnover, active fraction, positive-day share.
Diagnostic only — no spread/impact/latency modelling; not an execution simulator.

## 6. Stage 6 — Directional toxicity

**Directional features**: `net_order_imbalance = buy_vol − sell_vol`; per-side robust z-scores from the
**preceding** 50 values (continuous across days): `z = (x − median_hist)/(1.4826·MAD_hist)`;
`directional_volume_robust_z` = buy-z if signed imbalance > 0, sell-z if < 0, else NaN.

**Forward outcomes** (within-day): `forward_return_h = log(Close[t+h]/Close[t])`;
`directional_price_impact_h = signed_imbalance_t × forward_return_h` (note: signed-imbalance-scaled, not
sign-scaled — distinct from Stage 8E's directional return); `directional_hit_h` = sign match.

**Candidate toxic flow** (`candidate_toxic_flow`, all conditions on past-only statistics, defaults):
rolling_flow_measure > past rolling q0.90 **and** abs_imbalance > past rolling q0.90 **and**
directional_volume_robust_z > 2.5 (history window 50, min_periods 20, continuous).

**Conditional impact**: buckets assigned to 1..10 flow quantiles by comparing current RFOI to
past-only rolling (or expanding) quantile boundaries (`bucket = 1 + #{boundaries < value}`; legacy
`full_sample` rank binning available, look-ahead — not default). Tables by clock × horizon × quantile ×
side (`all`, buy, sell): mean/median forward return, P(return>0), mean |return|, mean directional impact,
directional hit rate.

## 7. Stage 7V — Gamma-volume latent state (per interval)

**Grid** (`build_volume_grid`): trades aggregated to a complete per-day interval grid
(`interval` ∈ {1min: 375/day, 5min: 75, 15min: 25} slots on the 03:45–10:00 session), columns
`day, interval_start/end, volume, n_trades, slot, duration_seconds`. Plain Gamma requires
**strictly positive** interval volumes — zero-volume intervals abort with an explicit error (no hurdle model).

**Model**: observation `V_k | z_k ~ Gamma(shape=a, mean = exposure_k · seasonality_k · exp(z_k))`;
state `z_k = μ + φ(z_{k−1}−μ) + η_k`, `η_k ~ N(0, q)`; each day starts from the stationary prior
`N(μ, q/(1−φ²))` (no overnight carry). `exposure_k = duration_k / median(duration)`.

**Seasonality & split (calibration only, then frozen)**: chronological day split
`n_cal = calibration_day_count = min(max_calibration_days, max(min_calibration_days, floor(n_days ×
calibration_fraction)))` — currently fraction 0.40, min 5, **max 5** (notebook/kdb config), so 5 days
at any sample length ≥6 days (≥6 required to leave evaluation days). Seasonality per slot s:
`slot_mean_s / pooled_mean`, clipped below at floor 0.05, renormalised to mean 1.

**Filtering (ADF)**: Gaussian prior integrated against Gamma likelihood by Gauss–Hermite quadrature
(`quadrature_nodes`, default 30 notebook / 40 engine default — config file governs in the pipeline);
posterior moments matched Gaussian (assumed-density filtering — approximate, not exact Kalman/UKF).
Per bucket: prior predictive loglik/mean/var/CDF (Gamma mixture over prior nodes), posterior state
mean/var, innovations, surprise = −loglik, upper-tail probability = 1−CDF.

**Calibration** (`calibrate_gamma_state`, shared helpers): maximise Σ predictive loglik on calibration
intervals over x = (μ, φ, log q, log a) via L-BFGS-B (`maxiter=500`, ftol 1e-9), bounds
φ∈[0.001,0.999], log q∈[−12,4], log a∈[−2,12], μ∈μ₀±5 (μ₀/shape₀ method-of-moments from
seasonally/exposure-adjusted volumes). Starts: 4 deterministic (φ∈{0.5,0.8,0.95,0.98}) + seeded
(`random_seed=12345`) random starts to `optimiser_starts` (6 in config), clipped to bounds; best
objective wins; `*_at_bound` flags recorded. Local and HPCE runs share these helpers exactly (parity).

**Diagnostics**: per sample (calibration/evaluation) — mean predictive loglik/surprise, standardized
innovation mean/std/q95|·|, upper-tail 1%/5% counts, state-deviation mean/std, mean filtered sd.

**Forecasts**: from filtered (m_t, P_t), j-step state mean `μ + φ^j (m_t−μ)`, var
`φ^{2j}P_t + q·Σ_{r<j} φ^{2r}`; cumulative predictive volume sums
`exposure·seasonality·exp(m_j + P_j/2)` over future buckets — within-day only. `compare_interval_forecasts`
aligns the 1-min model's 5/15-step forecasts (at native bucket starts) with native 5/15-min filtered
states and predictive volumes; metrics = corr/RMSE/MAE (state, cumulative volume, native predictive volume),
evaluation sample.

**Multi-interval**: each interval calibrates independently (own seasonality/parameters). Only the
canonical 1-min run becomes the Stage 6/8 `latent` clock; 5/15-min are diagnostics/forecast comparison.

## 8. Stage 8 — RFOI abnormality, impact, persistence

**Signal preparation**: drops rows with missing day/end_ts or non-positive vol/Close; sorts by day/end_ts.
RFOI source rule (`prefer_existing_rfoi`): use existing `rolling_flow_measure`
(`rfoi_source=stage3_rolling_flow_measure`), else volume-clock `vpin` alias, else recompute
(`computed_fallback` — explicit only). `today` columns retained on validated frames.

**8A Distribution**: per clock mean/std/min/max/skew/kurtosis, zero share, share-at-one; empirical
quantiles q∈{0.50,0.75,0.90,0.95,0.99}; ACF lags {1,5,10,20}.

**8B Abnormality**: threshold_t = quantile_{0.95} of **preceding** RFOI (rolling window 500,
min_periods 100; or expanding), per clock; `abnormal_rfoi = RFOI_t > threshold_t`; consecutive runs
summarised within-day only (event count, mean/max run length). Event rate reported per bucket and per hour.

**8C Impact validation**: forward returns `logp.shift(−h) − logp` on the prepared (sorted) frame —
**note**: this implementation shifts globally, so the last h buckets of a day span overnight (unlike
Stage 6's within-day returns) — interpret h=10 day-edge rows accordingly. Directional impact =
`sign(net_order_imbalance) × forward_return`. Abnormal-vs-ordinary means + hit rates; pivot adds
`abs_return_lift`. **Kyle λ (causal)**: pairs (X_s, r_{s+1}) shifted by one row before rolling
(window 250, min 50): `λ_t = Σ X_{s}r_{s+1} / Σ X_s²` over s<t, X = net imbalance in volume units;
`predicted_impact_next = λ_t · X_t` (available at t, uses no future return).

**8D Clock comparison**: per clock event count/rate, mean/max run length, mean bucket volume/duration,
merged abnormal-group impact columns.

**8E Persistence** (`stage8e_persistent_high_flow`): high_t ⇔ `rfoi_cdf_normal_t ≥ 0.90`
(threshold configurable, default 0.90); streak = consecutive high buckets **within day** (segment/cumcount
construction); persistent sample = **every** bucket with streak ≥ 6 (`min_streak`, i.e. >5), not only onsets.
Direction per bucket = sign(`signed_imbalance`); within-day forward log returns h∈{1,5,10};
directional return = sign × forward return. Percentiles p1/5/10/25/50/75/90/95/99 + mean/std/hit-rate by
clock × horizon × group — groups: persistent buy/sell, persistent directional-pooled, persistent raw,
single-exceedance buy/sell (streak=1), all-buy/all-sell baselines. `n_episodes` = distinct (day, segment)
episodes in the persistent subset. Overlapping buckets within episodes are all sampled: percentiles are
descriptive; effective independence is governed by `n_episodes`, not `n_buckets`.

## 9. Legacy VPIN (reference only)

`bucket_by_volume`: cumulative-volume bucket index `⌊(cumvol_before)/bv⌋`, bv =
`total_vol/(buckets_per_day·n_days)` if unset (trades never split). `buy_fraction`: Δlog price standardized
by full-series (or calibrated) σ; normal CDF or Student-t (estimated ν at fixed loc/scale); first element 0.5.
`bvc_buckets` aggregates with `session="daily"` (per-day σ, first bucket neutral) or `"continuous"`.
`add_vpin`: trailing-mean OI + **empirical** CDF vs previous 50 VPIN values. `add_vpin_distribution`:
fitted normal (and β if support ⊂(0,1)) CDFs — rolling past-only mode, or reference-series mode
(**full-sample fit = look-ahead; diagnostic only**). Legacy notebook plots null the first bucket of each day.

## 10. Native per-clock comparison

Reads **only** saved `stage6_outputs/{ticker}/{clock}_candidate_events.csv` — no kdb, no pipeline rerun,
no resampling/forward-fill/as-of merge/interpolation (per-clock native rows only, never merged wide).
Plots Close + transparent dashed lines at the four flags where present
(`candidate_toxic_flow`, high-flow/high-imbalance/abnormal-directional-volume columns).

## 11. Configuration reference (defaults that govern the notebook)

| Knob | Default | Editable in |
|---|---|---|
| Session | 03:45–10:00 UTC, 375 min | config cell / `common_config.yaml` session |
| Stage 1 | 1min; 100 trades; 5000 vol (per-symbol resolved overrides) | config cell / `nse_config.yaml` |
| Stage 3 | window 50; dof normal; rolling; σ 50/20 continuous; CDF window 50 | config cell |
| Stage 4 | 1min/375; scales (1,5,15); proxy trade_count; γ {0.5,1,1,1.5→MF-1/2/3/MF} | config cell |
| Stage 5 | horizons (1,5,10); min_train_days 5; ridge α 10; cost 1bp; threshold 0 | config cell |
| Stage 6 | history 50/min 20; quantiles 0.90/0.90; z 2.5; 10 quantiles; rolling | config cell |
| Stage 7 | **single source `stage7_config.json`** (from `common_config.yaml` stage7 via `config.py`): intervals [1min,5min,15min], fraction 0.40, min/max cal days 5/5, floor 0.05, quadrature 30, maxiter 500, starts 6, seed 12345, bounds above | `common_config.yaml` → regenerate |
| Stage 8 | history 500/min 100/q0.95 rolling; Kyle 250/50; persistence CDF ≥0.90, streak ≥6; prefer-existing RFOI | config cell |
| Toggles | `STAGE7_ENABLED`, `STAGE8_ENABLED`, `RUN_STAGE68`, `PLOT_LEGACY_VPIN` (phased defaults: first/third False in detailed notebook) | config cell |

## 12. Numerical implementation notes

- Rolling statistics that must be causal use explicit `shift(1)` before rolling (σ, CDF fit, Stage 6
  thresholds/quantile boundaries, Stage 8B thresholds, Kyle λ pair shift). Verify any new rolling code
  against this pattern.
- Stage 6 conditional-impact quantile assignment is an explicit Python loop over buckets × boundaries
  (O(n·q)) — the slowest Stage 6 component at transaction-clock scale.
- Stage 7 ADF is a Python loop over intervals with fixed-node quadrature; canonical cost driver at
  1-min (see `readme_detailed.md` §7 for split/parallel options).
- Timestamps: ns/ms mixed dtypes from pykx vs resampled grids are normalised to `datetime64[ns, UTC]`
  before `searchsorted` (Stage 4) — mixing breaks bucket assignment silently.
- Parquet (not pickle) for all tz-aware frame interchange.

## 13. Assumptions, biases & limitations register

1. **BVC is an estimate**, not aggressor labelling: buy fractions are inferred from price moves, so
   contemporaneous imbalance–return relations are partly mechanical. Prefer aggressor/quote-classified
   flow where available; treat BVC directional results as sensitivity evidence.
2. **Candidate toxic events are proxies** for adverse-selection risk, not proof of informed trading or
   parent-order identification.
3. **Stage 5/6/8 horizons are bucket counts** — elapsed time and volume per horizon differ by clock;
   cross-clock comparisons must be time/volume-normalised.
4. **_overlapping forward windows** (Stage 5/6/8 targets, 8E persistent buckets) inflate nominal sample
   sizes; effective independence is far lower (`n_episodes`, day-blocked evaluation).
5. **Stage 7 ADF is approximate** (assumed-density Gaussian moment matching; not exact Kalman/UKF/particle).
6. **Stage 7 calibration extrapolation**: capped 5-day calibration is applied to long evaluation spans —
   regime/seasonality drift is monitored via calibration-vs-evaluation diagnostics, not eliminated.
7. **Stage 8C forward responses cross day boundaries** for the last h buckets of each day (global shift) —
   unlike Stage 6/8E within-day returns.
8. **MF clocks are empirical activity-time constructions**, not fitted MMAR processes; spectrum estimates
   on daily samples are coarse (min 8 blocks).
9. **Multiple-comparison risk**: 8 clocks × horizons × targets — isolated “significant” cells need the
   pooled/baseline contrasts in §5–§6 of `readme_detailed.md` before hypothesis claims.
10. **Legacy look-ahead modes** (`sigma_mode="day"`, `full_sample` binning, reference-series CDF fits)
    exist for comparability only and must not be used for causal claims.

## 14. Output catalogue (per ticker, under the run/output root)

| Folder | Key files |
|---|---|
| `stage7_results/{t}/` (+`5min/`,`15min/`) | volume grid, seasonality, filtered, diagnostics, parameters, optimiser runs (JSON), metadata, `latent_clock.csv` (1-min), forecast by-horizon/metrics |
| `stage8_results/{t}/` | `stage8b_{clock}.csv` (7 clocks) + `event_summary.csv` |
| cache (`DATA_PATH/{t}/`) | `trades.parquet`, `clock_*.parquet`, interval grids |

## 15. Verification criteria

- **Parity identities**: constant-volume buckets ⇒ RFOI ≡ mean-OI VPIN; MF ≡ MF-2 by construction;
  local vs HPCE Stage 7 parameters agree (shared helpers) to floating-point tolerance.
- **Causality tests**: perturbing future values must not change σ_t, CDF_t, thresholds, or Kyle λ_t at t.
- **Calibration checks**: PIT ≈ uniform; standardized innovations ≈ (0,1); tail counts ≈ nominal rates.
- **Structural checks**: calendar buckets = days×375; 8 clocks present after Phase 2; `rfoi_source` values
  only from the documented set; percentile sequences monotone (p1 ≤ … ≤ p99) within each group.
