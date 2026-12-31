# NSE Abnormal-RFOI notebooks — companion guide

Companion to **`NSE_abnormal_rfoi.ipynb`** (execution) and
**`NSE_abnormal_rfoi_results.ipynb`** (read-only results diagnostics).
vpin_only computes only abnormal-RFOI detection; formulas are in
`tech_spec.md` / `tech_spec_limited.md`.

## How to run

Canonical path is the CLI (single pass, from trades):

```powershell
cd C:\GIT\vpin_only
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py --symbols RELIANCE,TCS
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py --workers 4 --chunked-kdb --chunk-days 7
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py --data-source iex --data-path C:\GIT\VPIN\vpin.duckdb
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py --data-source file --data-path <csv-or-parquet-path>
```

Outputs land under `outputs.results_root` in `NSE_engine/common_config.yaml`
(default `Z:\NSE\data_cache\Results\VPIN`, `--output-root` overrides):
`abnormal_rfoi/{TICKER}/abnormal_rfoi_*.csv` + `event_summary.csv`,
`analytics/abnormal_rfoi_manifest.json`.

The execution notebook mirrors this in a fresh kernel, top-to-bottom:
config → imports (`%matplotlib inline` first) → Stage 1/3/4 + abnormal-RFOI
definitions → data helpers (NSE kdb / IEX parquet / generic file) →
single-pass pipeline → bind variables → abnormal-RFOI diagnostics plots.
`DATA_SOURCE` (`nse_kdb` | `iex` | `file`) + `DATA_PATH` select the loader;
`CHUNKED_KDB=True` mirrors `--chunked-kdb`. Its `RESULTS_ROOT` default is
the same Z: path as the CLI.

The results notebook is read-only over that Z: tree: set `RESULTS_ROOT` /
`VIEW_TICKER` / plot window in its config cell and run top-to-bottom.
Missing inputs print `missing:` and render empty.

## What is computed

- **Stage 1:** `calendar` (1-min), `transaction` (100 trades), `volume`
  (5000) buckets from session-filtered trades.
- **Stage 3:** BVC buy fraction from past-only rolling σ (50/20), RFOI =
  Σ|buy−sell|/Σvol over trailing 50 (= VPIN on the volume clock),
  `rfoi_cdf_normal` and `vpin_mean_oi` diagnostics.
- **Stage 4:** MF-1/MF-2/MF-3/MF activity clocks (γ = 0.5/1.0/1.5/1.0,
  1-min/375 base), each BVC/RFOI-classified like Stage 3.
- **Abnormal-RFOI:** per clock, `abnormal_rfoi = RFOI >` past-only rolling
  q95 threshold (500 window / 100 min periods, current bucket excluded),
  with `event_id` runs and an `event_summary` per ticker.

## Data sources and sessions

Canonical trades contract: `ts` (tz-aware UTC), `price`, `vol`, `symbol`,
`trade_id` (see `NSE_engine/data_loaders.py`).
- `nse_kdb`: kdb+ trades, session 09:15–15:30 IST (03:45–10:00 UTC).
- `iex`: VPIN DuckDB/parquet store (`timestamp` ns → `ts`, `size` → `vol`),
  session 09:30–16:00 America/New_York.
- `file`: generic CSV/Parquet with column aliases (`qty/size/volume→vol`,
  `sym/ticker→symbol`); session window from `data.session` config.

## Reading the diagnostics

- Event rate ≈ 0.05–0.07 per clock is healthy; one clock ≫ others points
  at its threshold/window. `rfoi_source` should be
  `stage3_rolling_flow_measure` (or `stage3_vpin_alias` on volume), never
  `computed_fallback`, when Stage 3 ran.
- RFOI forecast bands (results notebook): past-only rolling mean ±1.645σ
  (previous 50, clipped [0,1]); nominal 5%/5% tails iff RFOI were Gaussian
  with stable mean/sd — RFOI is bounded and smoothed, so deviation is
  itself diagnostic. Band flags need not contain/contained-by 8B-style flags.
- Cross-clock: horizons are in **buckets**, not minutes — convert via
  elapsed time/volume before comparing clocks.

## Config knobs that matter

`common_config.yaml` is the single source: `kdb`, `session`, `data`
(source/path/session for iex/file), `stage1`, `stage3` (window 50, σ 50/20
continuous, CDF window 50), `stage4` (MF clocks), `abnormal_rfoi`
(500/100/0.95, rolling, 7 event clocks),
`outputs.results_root` (Z: default). Regenerate `nse_config.yaml` with
`NSE_engine/config.py` after editing (needs kdb only for data-derived
bucket params).
