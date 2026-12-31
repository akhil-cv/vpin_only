# Tech Spec (Limited) — NSE Results Analytics from Saved Stage 4/7/8B Outputs

Specification for **`NSE_abnormal_rfoi_results.ipynb`**: a read-only analytics notebook over the
saved-results tree. It recomputes **no** Stage 1–8 quantities; every number shown is either (a) read
verbatim from a saved file, or (b) a simple aggregation/derived statistic over saved columns,
labelled *derived* where applicable. Full stage definitions: `tech_spec.md`. Notebook operation/plot
reading: `readme_detailed.md`.

## 0. Scope & input contract

**Inputs (only these three trees under `RESULTS_ROOT`, default `Z:\NSE\data_cache\Results\VPIN`,
auto-detectable via the candidate list in the config cell):**

| Tree | Files consumed |
|---|---|
| `abnormal_rfoi/{ticker}/` | `event_summary.csv`, `abnormal_rfoi_{clock}.csv` (7 clocks; validated frames) |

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
  persistent counts, median RFOI, derived medians) — descriptive only (n = 8 clocks);
  correlations among clock-level summaries are reported as descriptive, never inferential.

## 3. Stage 4 — multifractal spectrum (saved)

Read from `stage4_multifractal_spectrum.csv` / `stage4_partition_scales.csv` (definitions in
`tech_spec.md` §4): τ(q) = slope of log Z(q,ε) vs log ε; α(q) = dτ/dq; f(α) = qα − τ(q);
plots are τ(q), f(α) vs α, and log–log partition functions by q. Reading: f(α) peak ≈ 1 near q=0
is the consistency check; Δα (spectrum width) measures activity heterogeneity. MF bucket
summaries come from `stage4_multifractal_buckets.csv` when present.

## 6. Abnormal-RFOI essentials (saved frames)

**Prepared frames** (`abnormal_rfoi_{clock}.csv`): rows with missing day/end_ts or non-positive
vol/Close/buy/sell dropped, sorted by day/end_ts; columns include all Stage 3 fields plus `rfoi`,
`rfoi_source` (`stage3_rolling_flow_measure` preferred, `stage3_vpin_alias`, else `computed_fallback`).

**Abnormality**: `rfoi_threshold_t` = 0.95 quantile of previous 500 RFOI values (min 100,
current excluded); `abnormal_rfoi = RFOI_t > threshold_t`; consecutive flags grouped into
`event_id` runs. Nominal rate 5%; observed ≈ 6.4–6.8% indicates regime clustering.
Distribution/quantile/ACF summaries in this notebook are recomputed (derived) from the saved
`rfoi` column.

**VPIN-style panels**: volume clock — saved `rolling_flow_measure` *is* VPIN (volume-weighted);
empirical CDF = fraction of previous 50 VPIN values ≤ current (derived, legacy definition);
normal CDF = saved past-only `rfoi_cdf_normal`; mean-OI VPIN = saved `vpin_mean_oi` when present.
First bucket of each day nulled (legacy convention). These are Stage 3 bucketings — **not** the
original ~32/day legacy-engine series.

**Forecast bands**: past-only rolling mean/sd of RFOI (previous 50, `shift(1)`);
band = mean ± 1.64485·sd clipped to [0,1]; `rfoi_band_z`; `abnormal_high` (RFOI > upper90) /
`abnormal_low` (RFOI < lower90). Upper crossing ≈ CDF ≥ 0.95 under normality; nominal rates
≈5% each tail **iff** RFOI were Gaussian with stable mean/sd — empirically they differ, which is
itself diagnostic. Overlap with abnormal flags is reported (neither contains the other: bands are
two-sided and per-bucket; abnormality is one-sided empirical).

## 8. Diagnostics & model-check catalogue

| Display | Inputs | Healthy | Failure pattern → action |
|---|---|---|---|
| RFOI distributions/QQ (derived) | saved abnormal-RFOI frames | smooth, clock-ordered quantiles | spikes at 0/1 → degenerate buckets (tick-size zeros) |
| Event-rate bars | saved `event_summary.csv` | ≈0.05–0.07 all clocks | one clock ≫ others → threshold/window issue on that clock |
| Band deviation plots | saved abnormal-RFOI frames | markers scattered, rates ≈5%/5% | clustered markers → regime episodes (expected) or sd collapse (check rolling sd) |
| VPIN panels | saved abnormal-RFOI volume clock | VPIN & mean-OI track; CDF saturates in trends | persistent level gap red-vs-blue → bucket-size weighting issue (check vol CV) |

## 9. Configuration reference (this notebook)

| Variable | Default | Scope |
|---|---|---|
| `RESULTS_ROOT` | `Z:\NSE\data_cache\Results\VPIN` (same as `outputs.results_root` in `common_config.yaml`) | all sections |
| `VIEW_TICKER` | `"RELIANCE"` | ticker-scoped sections |
| `PLOT_START / PLOT_END` | `"04-03-2022"` / `"05-03-2022"` (dd-mm-yyyy) | all time-series plots (global default window) |
| `VPIN_START/END`, `BAND_START/END`, §13 `PLOT_*` | `None` → inherit globals | their sections |
| `BAND_WINDOW` | 50 | §11 bands |
| `PLOT_CLOCK`, `PLOT_LAST_DAYS` | `"volume"`, 20 | §13 static window |
| `SAVE_DERIVED` | `False` | optionally writes `derived/abnormal_band_{clock}.csv` |

Inherited (saved, not editable here): abnormal-RFOI thresholds (500/100/q0.95) as recorded in the saved frames.

## 10. Limitations & assumptions (limited-notebook specific)

1. **Derived ≠ saved**: §2/§3 diagnostics recomputed from 8B prepared frames (row-filtered) can
   differ slightly from `stage2/3_results` outputs. Bucket-level values are identical; counts may differ.
2. **Abnormal-RFOI frames are the superset** (carry Stage 3 columns); no other stage outputs are produced.
3. **Normal-band approximation**: ±1.645σ bands assume Gaussian RFOI increments; RFOI is bounded,
   skewed, and rolling-smoothed — nominal 5%/5% tail rates are a reference, not an expectation.
4. **Bucket-horizon incomparability** across clocks: convert via elapsed time/volume.
5. **Multiple comparisons**: 7 clocks × panels — isolated cells need pooled/baseline contrasts.

## 11. Cross-references

- Formulas/defaults for the compute stages: `tech_spec.md` §§1–10 (this file §§2–7 summarise the
  subset actually consumed here).
- Notebook operation, plot reading, hypothesis workflow, debug playbook: `readme_detailed.md`.
- Compute notebook: `NSE_abnormal_rfoi.ipynb`; results notebook: `NSE_abnormal_rfoi_results.ipynb` (this file); CLI producer: `NSE_engine/run_abnormal_rfoi.py`.
- Output catalogue for the three input trees: `RESULTS_ROOT` inventory cell (§1) + `tech_spec.md` §14.
