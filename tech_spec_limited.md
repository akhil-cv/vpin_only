# Tech Spec (Limited) — NSE Results Analytics from Saved Stage 4/7/8B Outputs

Specification for **`NSE_stage8b_results.ipynb`**: a read-only analytics notebook over the
saved-results tree. It recomputes **no** Stage 1–8 quantities; every number shown is either (a) read
verbatim from a saved file, or (b) a simple aggregation/derived statistic over saved columns,
labelled *derived* where applicable. Full stage definitions: `tech_spec.md`. Notebook operation/plot
reading: `readme_detailed.md`.

## 0. Scope & input contract

**Inputs (only these three trees under `RESULTS_ROOT`, default `Z:\NSE\data_cache\Results\VPIN`,
auto-detectable via the candidate list in the config cell):**

| Tree | Files consumed |
|---|---|
| `stage7_results/{ticker}/` (+ `5min/`, `15min/`) | `parameters.csv`, `seasonality.csv`, `filtered.csv`, `diagnostics.csv`, `optimiser_runs.json`, `metadata.csv`, `volume_grid.csv`, `latent_clock.csv`, `forecast_by_horizon.csv`, `forecast_metrics.csv` |
| `stage8_results/{ticker}/` | `event_summary.csv`, `stage8b_{clock}.csv` (7 clocks; validated frames) |

**Explicitly not read:** `stage2_results/`, `stage3_results/`, `stage5_results/`, `stage6_outputs/`,
`analytics/` PNGs, Notebook Phase-1 parquets (except the enriched-clock fallback, see §6), raw trades,
raw kdb. **Excluded analyses:** Stage 5 predictive validation, Stage 6 candidate-toxic/conditional-impact,
Kyle-λ diagnostics, original legacy-engine VPIN recomputation.

**Selectors** (config cell): `RESULTS_ROOT`, `VIEW_TICKER`, and the plot date window
`PLOT_START`/`PLOT_END` (default `"04-03-2022"`/`"05-03-2022"`, `dd-mm-yyyy`, inclusive; `None` = full
history). Per-section overrides (`VPIN_START/END`, `BAND_START/END`, §13 `PLOT_START/END`) fall back to
the globals when `None`.

## 1. Data preparation (from saved files)

- **Loaders**: `read_csv(path, usecols=…)` (column projection to bound memory on 100–330 MB frames;
  missing file → printed `missing:` note + empty frame, never an exception) and
  `read_parquet(path)` for cache clocks. `cols_of_csv` reads headers only for projection decisions.
- **Normalization** (`norm_dates`): `start_ts/end_ts/interval_start/interval_end/ts` → tz-aware UTC
  (`errors="coerce"`); `day` → `date`. Merge keys are additionally cast to `datetime64[ns, UTC]`
  before as-of joins (ms/us/ns mixing raises `MergeError` otherwise).
- **Gapless index** (`gapless_x`): rows sorted by timestamp, x = sequential position 0..n−1 (intraday
  clock time and overnight/weekend gaps removed); day-boundary ticks labelled by date. Used by all
  static time-series plots. Dynamic twins additionally offer true Datetime and Elapsed-minutes axes.
- **Date filtering** (`filter_by_date` / `_date_filter_mask`): first available of
  `end_ts → interval_start → day`; bounds parsed by `_parse_plot_date` (`%d-%m-%Y` tried first —
  `04-03-2022` is 4 March, never April 3 — then ISO, then pandas fallback); inclusive both ends.
  `plot_gapless` applies it centrally (including to `shade_mask`); other cells call it explicitly
  after each frame load. Defaults `None` = no filtering (full history) except the global
  04–05 Mar 2022 window described in §0.

## 2. Derived diagnostics (from saved columns only)

All of the following are labelled *derived* in the notebook (they aggregate saved frames; they do
not re-run the stage that originally produced the summary):

- **Homogeneity-style summaries (§2):** per-clock mean/std/CV/median/q10/q90/IQR of saved bucket
  columns (`duration_seconds`, `vol`, `n_trades`, …) — same definitions as Stage 2, computed over
  8B-prepared rows (which drop missing/non-positive rows; counts can differ slightly from
  `stage2_results`).
- **Stage 3-style summaries (§3):** per-clock mean/std/median/q10/q90 of saved `buy_fraction`,
  `signed_imbalance`, `abs_imbalance`, `rolling_flow_measure`; imbalance ACF (lags to 20); RFOI
  histograms; VPIN-mean-OI deviation MAE/corr where the saved frame carries `vpin_mean_oi`.
- **Cross-clock synthesis (§9):** one row per clock joining saved/derived summaries (event rates,
  persistent counts, median RFOI, Stage 7 forecast corr) — descriptive only (n = 8 clocks);
  correlations among clock-level summaries are reported as descriptive, never inferential.

## 3. Stage 4 — multifractal spectrum (saved)

Read from `stage4_multifractal_spectrum.csv` / `stage4_partition_scales.csv` (definitions in
`tech_spec.md` §4): τ(q) = slope of log Z(q,ε) vs log ε; α(q) = dτ/dq; f(α) = qα − τ(q);
plots are τ(q), f(α) vs α, and log–log partition functions by q. Reading: f(α) peak ≈ 1 near q=0
is the consistency check; Δα (spectrum width) measures activity heterogeneity. MF bucket
summaries come from `stage4_multifractal_buckets.csv` when present.

## 4. Latent-state model (Stage 7 — full specification of the saved model)

**Grid**: per-day regular intervals on the 03:45–10:00 UTC session — 1-min: 375 slots/day,
5-min: 75, 15-min: 25 — columns `volume` (observed sum of trade quantities in the interval),
`n_trades`, `slot`, `duration_seconds`. Plain Gamma requires strictly positive volumes.

**Model**:
$$V_k \mid z_k \sim \text{Gamma}\big(a,\ \text{mean}=\text{exposure}_k\cdot\text{seasonality}_k\cdot e^{z_k}\big),\qquad z_k=\mu+\phi(z_{k-1}-\mu)+\eta_k,\ \eta_k\sim N(0,q)$$

with `exposure_k = duration_k / median(duration)`, day-start stationary prior `N(μ, q/(1−φ²))`
(no overnight carry), and causality throughout (bucket *k*'s forecast uses only buckets < *k*).

**Seasonality**: `slot_mean_s / pooled_mean` over calibration intervals only, floored at 0.05,
renormalised to mean 1. **Multiplicative**: a slot with seasonality 0.5 halves expected volume
for *any* latent level (vs additive, which would add a constant). Saved per interval in
`seasonality.csv`; the value applied to each row is also carried in `filtered.csv`.

**Calibration** (chronological, frozen thereafter): `n_cal = min(max_calibration_days,
max(min_calibration_days, floor(n_days × calibration_fraction)))` — currently 5/5/0.40.
Method-of-moments starts (μ₀, shape₀); bounds φ∈[0.001,0.999], log q∈[−12,4], log a∈[−2,12],
μ∈μ₀±5; 4 deterministic + seeded (`random_seed=12345`) starts to `optimiser_starts`=6 by default;
L-BFGS-B (`maxiter=500`, ftol 1e-9) maximising Σ predictive log-likelihood; `*_at_bound` flags.
Saved per interval in `parameters.csv` + `optimiser_runs.json` (all starts: fun, x, success, nit, nfev).

**Filtering (ADF)**: Gauss–Hermite quadrature (`quadrature_nodes`, 30 in the saved config file)
integrates the Gaussian prior against the Gamma likelihood; posterior moments matched to Gaussian.
Per bucket outputs in `filtered.csv`: prior/posterior state mean & var, `state_deviation`,
`state_deviation_stationary_z = (filtered_mean − μ)/√(q/(1−φ²))`, predictive mean/var/loglik/
CDF/surprise, volume innovation and its standardised form, upper-tail probability, seasonality,
exposure, `sample` (calibration/evaluation), `interval_no`.

**Derived parameter analytics** (notebook-computed from saved parameters): stationary variance
`q/(1−φ²)` and sd; half-life in minutes `ln(0.5)/ln(φ) × interval_minutes`; μ-scaling residual
`μ_iv − μ_1min` vs `ln(interval ratio)` (coherence check across intervals); conditional CV
`1/√shape`. Optimiser diagnostics: Δfun spread per interval (0 ⇒ unimodal convergence),
success rate, nit/nfev ranges, at-bound audit.

## 5. Latent forecasts & evaluation

**1-step predictive distribution** (per bucket, before observing it):
$$\text{mean} = s_k\,\mathbb{E}[e^{z}],\quad \text{var} = \mathbb{E}[\text{Var}(V\mid z)] + \text{Var}(\mathbb{E}[V\mid z]) \;\approx\; \mu_{\text{pred}}^2\big[e^{P}/a + (e^{P}-1)\big]$$
with `s_k = exposure·seasonality`, prior `z ~ N(m, P)`; `predictive_loglik` = log predictive density
of the actual volume; `predictive_surprise = −loglik`; `predictive_cdf` = PIT value (uniform iff calibrated);
`standardised_volume_innovation = (actual − mean)/√var`.

**Evaluation protocol in the notebook**: evaluation sample only (`sample == "evaluation"`) for
forecast panels/metrics unless stated; calibration sample shown side-by-side in diagnostics.
Nominal targets: innovation mean 0 / sd 1 / |·|q95 ≈ 1.96; upper_tail_1pct/5pct rates ≈ 0.01/0.05;
PIT deciles ≈ 0,0.1,…,1. Deviations (e.g. evaluation innovation sd ≫ 1, PIT end-bin spikes,
state_deviation_mean ≠ 0) indicate regime drift since the 5-day calibration — the primary
model-risk to report.

**Multi-step propagation**: state mean `μ + φ^j (m_t−μ)`, var `φ^{2j}P_t + q·Σ_{r<j}φ^{2r}`;
cumulative-volume forecast = Σ_{j=1..s} exposure_j·seasonality_j·exp(m_j + P_j/2), within-day only.
`forecast_by_horizon.csv` aligns, at native-bucket-start origins, the 1-min model's h-step forecast
(state + cumulative volume) with the native 5/15-min model's filtered state and predictive volume;
`forecast_metrics.csv` summarises corr/RMSE/MAE per horizon (state RMSE is level-shift-dominated —
prefer corr or demeaned RMSE; native state levels differ by ≈ ln(interval) in μ).

**Volume-level band (derived, §14)**: bucket predictive variance = Σ per-minute
`prior_predictive_volume_var` over the bucket (independence approximation across minutes — minutes
are linked through the latent state, so treat the band as approximate), band = Σ means ± 1.645·√Σvars.

## 6. Stage 8B essentials (saved frames) & RFOI/VPIN panels

**Prepared frames** (`stage8a/b_{clock}.csv`): rows with missing day/end_ts or non-positive
vol/Close/buy/sell dropped, sorted by day/end_ts; columns include all Stage 3 fields plus `rfoi`,
`rfoi_source` (`stage3_rolling_flow_measure` preferred, `stage3_vpin_alias`, else `computed_fallback`).

**8B abnormality**: `rfoi_threshold_t` = 0.95 quantile of previous 500 RFOI values (min 100,
current excluded); `abnormal_rfoi = RFOI_t > threshold_t`; consecutive flags grouped within-day
into `event_id` runs. Nominal rate 5%; observed ≈ 6.4–6.8% indicates regime clustering.
8A summaries (distribution/quantiles/ACF) in this notebook are recomputed from the saved `rfoi`
column and labelled derived; saved summary CSVs are read when present.

**VPIN-style panels (§12)**: volume clock — saved `rolling_flow_measure` *is* VPIN (volume-weighted);
empirical CDF = fraction of previous 50 VPIN values ≤ current (derived, legacy definition);
normal CDF = saved past-only `rfoi_cdf_normal`; mean-OI VPIN = saved `vpin_mean_oi` when present.
First bucket of each day nulled (legacy convention). Latent panel: identical construction on
`stage8b_latent.csv`. These are Stage 3 bucketings — **not** the original ~32/day legacy-engine series
(recomputation from trades required; see detailed notebook §12 / runner analytics PNG).

**Forecast bands (§11)**: past-only rolling mean/sd of RFOI (previous 50, `shift(1)`);
band = mean ± 1.64485·sd clipped to [0,1]; `rfoi_band_z`; `abnormal_high` (RFOI > upper90) /
`abnormal_low` (RFOI < lower90). Upper crossing ≈ CDF ≥ 0.95 under normality; nominal rates
≈5% each tail **iff** RFOI were Gaussian with stable mean/sd — empirically they differ, which is
itself diagnostic. Overlap with 8B q95 flags is reported in the summary table (neither contains
the other: bands are two-sided and per-bucket; 8B is one-sided empirical).

**Predicted-bucket RFOI (§14)**: Stage 7 predicted volumes summed over each original bucket's
`[start_ts, end_ts)` span (searchsorted on ns timestamps over cumulative predicted volume),
split by the bucket's actual buy fraction, rolled 50 (causal) into `pred_rfoi`; band on the
predicted series itself: past-only mean ± 1.64485·sd (previous 50 predicted values).
Volume-level band (§5, independence approximation) is computed alongside as columns.

**Enriched clocks (§11)**: causal as-of join (`merge_asof`, backward) of saved volume/transaction
buckets to Stage 7 filtered state known at `start_ts` — snapshot semantics (multiple buckets per
minute share a value); join-only, no reclassification. `latent` clock itself = 1-min calendar
buckets + Stage 7 fields + full Stage 3 classification (identical flow columns to `calendar`;
its added value is the carried Stage 7 fields).

## 7. Persistence (8E, saved)

High bucket ⇔ `rfoi_cdf_normal ≥ 0.90`; streak = consecutive high buckets **within day**;
persistent sample = **every** bucket with streak ≥ 6 (`>5`), not only onsets. Direction =
sign of signed imbalance at that bucket. Returns: within-day forward log returns, horizons 1/5/10
**buckets**; directional return = sign × forward return. Groups (from saved
`persistent_percentiles.csv`): persistent buy/sell, persistent directional-pooled, persistent raw,
single-exceedance buy/sell (streak = 1), all-buy/all-sell baselines. Percentiles p1/5/10/25/50/75/90/95/99
plus mean/sd/hit-rate; `n_episodes` = distinct (day, segment) episodes — the correct independence
denominator (buckets within an episode overlap and are correlated). Saved `persistent_events.csv`
carries per-bucket `cdf_streak` for episode analytics.

## 8. Diagnostics & model-check catalogue

| Display | Inputs | Healthy | Failure pattern → action |
|---|---|---|---|
| Innovation calibration bars | saved `diagnostics.csv` | cal ≈ eval ≈ targets (0/1/1.96) | eval std ≫1, mean ≠0 → regime drift; recalibrate / shorten horizon |
| Tail-rate panels | saved diagnostics | rates ≈ 0.01/0.05 both samples | eval multiples of nominal → predictive too narrow in tails |
| PIT deciles/histogram | saved `filtered.csv` | flat | end-bin spikes → under-forecast bursts; slope → bias |
| Optimiser Δfun/params | saved `optimiser_runs.json` | all Δfun=0, interior params | spread/multimodal, at-bound → refit with more starts/wider bounds |
| μ-scaling check | saved parameters (derived) | Δμ ≈ ln(interval) | violation → grid/seasonality mismatch between intervals |
| Forecast alignment scatter | saved `forecast_by_horizon.csv` | strong corr, slope ≈ shrinkage | corr collapse at h=15 → coarse calibration unreliable |
| RFOI distributions/QQ (derived) | saved 8B frames | smooth, clock-ordered quantiles | spikes at 0/1 → degenerate buckets (tick-size zeros) |
| Event-rate bars | saved `event_summary.csv` | ≈0.05–0.07 all clocks | one clock ≫ others → threshold/window issue on that clock |
| Band deviation plots | saved 8B frames | markers scattered, rates ≈5%/5% | clustered markers → regime episodes (expected) or sd collapse (check rolling sd) |
| VPIN panels | saved 8B volume/latent | VPIN & mean-OI track; CDF saturates in trends | persistent level gap red-vs-blue → bucket-size weighting issue (check vol CV) |
| Persistent percentiles | saved tables | directional medians ≠ baseline, hit-rates > baseline | bands crossing 0 / tiny n_episodes → do not claim effect |

## 9. Configuration reference (this notebook)

| Variable | Default | Scope |
|---|---|---|
| `RESULTS_ROOT` | `Z:\NSE\data_cache\Results\VPIN` (same as `outputs.results_root` in `common_config.yaml`) | all sections |
| `VIEW_TICKER` | `"RELIANCE"` | ticker-scoped sections |
| `PLOT_START / PLOT_END` | `"04-03-2022"` / `"05-03-2022"` (dd-mm-yyyy) | all time-series plots (global default window) |
| `VPIN_START/END`, `BAND_START/END`, §13 `PLOT_*` | `None` → inherit globals | their sections |
| `BAND_WINDOW` | 50 | §11 bands |
| `PRED_SAMPLE`, `PRED_CLOCKS` | `"evaluation"`, all 8 clocks | §14 |
| `PLOT_CLOCK`, `PLOT_LAST_DAYS` | `"volume"`, 20 | §13 static window |
| `SAVE_DERIVED` | `False` | optionally writes `derived/abnormal_band_{clock}.csv` |

Inherited (saved, not editable here): Stage 7 parameters/seasonality/bounds/starts from
`stage7_config.json` via the compute pipeline; Stage 8 thresholds (500/100/q0.95) and persistence
(0.90/≥6) as recorded in the saved frames.

## 10. Limitations & assumptions (limited-notebook specific)

1. **Derived ≠ saved**: §2/§3 diagnostics recomputed from 8B prepared frames (row-filtered) can
   differ slightly from `stage2/3_results` outputs. Bucket-level values are identical; counts may differ.
2. **8B is the superset frame** (carries Stage 3 columns), but Stage 6 flags, Stage 5 metrics, and
   8C Kyle/forward columns are *not* in 8B frames — hence their exclusion here (§9 cross-refs).
3. **Normal-band approximation**: ±1.645σ bands assume Gaussian RFOI increments; RFOI is bounded,
   skewed, and rolling-smoothed — nominal 5%/5% tail rates are a reference, not an expectation.
4. **Volume-variance aggregation** assumes independent minutes (approximation; latent state couples them).
5. **Predicted-bucket RFOI** reuses each bucket's *actual* buy fraction — it forecasts volume
   composition, not direction; agreement with actual RFOI is therefore partly mechanical.
6. **5-day calibration extrapolation**: Stage 7 parameters/seasonality fitted on 5 days are applied
   to months of evaluation data; OOS degradation (innovation std/Tail/PIT) is the expected signature.
7. **Bucket-horizon incomparability** across clocks (§5/§6/§8E): convert via elapsed time/volume.
8. **As-of enrichment is a snapshot**, not a bucket average; repeated values within a minute are expected.
9. **Multiple comparisons**: 8 clocks × horizons × groups — isolated cells need pooled/baseline contrasts.

## 11. Cross-references

- Formulas/defaults for the compute stages: `tech_spec.md` §§1–10 (this file §§2–7 summarise the
  subset actually consumed here).
- Notebook operation, plot reading, hypothesis workflow, debug playbook: `readme_detailed.md`.
- Compute notebook: `NSE_stage8b_detailed.ipynb`; results notebook: `NSE_stage8b_results.ipynb` (this file); CLI producer: `NSE_engine/run_stage8b_only.py`.
- Output catalogue for the three input trees: `RESULTS_ROOT` inventory cell (§1) + `tech_spec.md` §14.
