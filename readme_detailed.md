# NSE Stage 8B detailed notebook — companion guide

Companion to **`NSE_stage8b_detailed.ipynb`** (compute) and
**`NSE_stage8b_results.ipynb`** (read-only results analysis). vpin_only computes
only Stage 8B (+ optional Stage 7); formulas are in `tech_spec.md` /
`tech_spec_limited.md`.

## How to run

Canonical path is the CLI (single pass, fresh from kdb):

```powershell
cd C:\GIT\vpin_only
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_stage8b_only.py
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_stage8b_only.py --symbols RELIANCE,TCS
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_stage8b_only.py --skip-stage7
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_stage8b_only.py --workers 4 --chunked-kdb --chunk-days 7
```

Outputs land under `outputs.results_root` in `NSE_engine/common_config.yaml`
=default `Z:\NSE\data_cache\Results\VPIN` (`--output-root` overrides):
`stage7_results/{TICKER}/…`, `stage8_results/{TICKER}/stage8b_*.csv` +
`event_summary.csv`, `analytics/stage8b_only_manifest.json`.

The detailed notebook mirrors this in a fresh kernel, top-to-bottom:
config → imports (`%matplotlib inline` first) → Stage 1/3/4/7/8B definitions →
kdb helpers → single-pass pipeline (no Phase 1/Phase 2) → bind variables →
Stage 7 diagnostics → Stage 8B diagnostics/event plots. Toggles:
`STAGE7_ENABLED` (False = CLI `--skip-stage7`), `CHUNKED_KDB`.
Its `RESULTS_ROOT` default is the same Z: path as the CLI.

The results notebook is read-only over that Z: tree: set `RESULTS_ROOT` /
`VIEW_TICKER` / plot window in its config cell and run top-to-bottom.
Missing inputs print `missing:` and render empty — expected for panels whose
inputs vpin_only does not write (saved Stage 4 spectrum, 8A/C/D/E summaries,
`stage8b_latent.csv` while `INCLUDE_LATENT_IN_8B=False`).

## What is computed

- **Stage 1:** `calendar` (1-min), `transaction` (100 trades), `volume`
  (5000) buckets from session-filtered trades (03:45–10:00 UTC, 375 min/day).
- **Stage 3:** BVC buy fraction from past-only rolling σ (50/20), RFOI =
  Σ|buy−sell|/Σvol over trailing 50 (= VPIN on the volume clock),
  `rfoi_cdf_normal` and `vpin_mean_oi` diagnostics.
- **Stage 4:** MF-1/MF-2/MF-3/MF activity clocks (γ = 0.5/1.0/1.5/1.0,
  1-min/375 base), each BVC/RFOI-classified like Stage 3.
- **Stage 7 (optional, local):** Gamma/log-Gaussian-AR(1) latent volume state
  per interval (1/5/15-min), calibration-only seasonality, ADF filtering;
  saves parameters/filtered/diagnostics/optimiser runs per interval plus
  forecast comparison, and a classified `latent_clock.csv`. The latent clock
  is **not** one of the 8B clocks by default.
- **Stage 8B:** per clock, `abnormal_rfoi = RFOI >` past-only rolling q95
  threshold (500 window / 100 min periods, current bucket excluded), with
  within-day `event_id` runs and an `event_summary` per ticker.

## Reading the diagnostics

- Stage 7: PIT (`predictive_cdf`) ≈ uniform, standardised innovations ≈ (0,1),
  tail rates ≈ 0.01/0.05 in both calibration and evaluation; evaluation drift
  vs the 5-day calibration is the main model-risk signature.
- Stage 8B: event rate ≈ 0.05–0.07 per clock is healthy; one clock ≫ others
  points at its threshold/window. `rfoi_source` should be
  `stage3_rolling_flow_measure` (or `stage3_vpin_alias` on volume), never
  `computed_fallback`, when Stage 3 ran.
- Cross-clock: horizons are in **buckets**, not minutes — convert via elapsed
  time/volume before comparing clocks.

## Config knobs that matter

`common_config.yaml` is the single source: `kdb`, `session`, `stage1`,
`stage3` (window 50, σ 50/20 continuous, CDF window 50), `stage4` (MF clocks),
`stage7` (intervals, calibration 5/0.40, quadrature 30, starts 6, seed 12345),
`stage8` (500/100/0.95, rolling), `outputs.results_root` (Z: default).
Regenerate `nse_config.yaml` / `config/stage7_config.json` with
`NSE_engine/config.py` after editing.
