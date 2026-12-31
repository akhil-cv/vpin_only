# vpin_only — Abnormal-RFOI detection

Minimal adaptation of `C:\GIT\VPIN`: computes only abnormal-RFOI detection
(RFOI above a past-only rolling q95 threshold, 500/100) on 7 clocks, from
NSE kdb by default. Also supports IEX (DuckDB/parquet store) and generic
CSV/Parquet files via `--data-source {nse_kdb,iex,file}`.

- Clocks: `calendar`, `transaction`, `volume`, `MF-1`, `MF-2`, `MF-3`, `MF`.
- Engine kept: `engine/stage1_sampling.py`, `stage3_bvc_vpin.py`,
  `stage4_multifractal.py`. Loaders: `NSE_engine/data_loaders.py`.
- Specs: `tech_spec.md`, `tech_spec_limited.md`, `readme_detailed.md`.
- Notebooks: `NSE_abnormal_rfoi.ipynb` (execution, mirrors the CLI),
  `NSE_abnormal_rfoi_results.ipynb` (diagnostics from saved results).

## Run

```powershell
cd C:\GIT\vpin_only
# ensure local kdb+ is running, then regenerate resolved config if needed:
C:\GIT\.venv\Scripts\python.exe NSE_engine\config.py
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py --symbols RELIANCE --chunked-kdb
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py --data-source iex --data-path C:\GIT\VPIN\vpin.duckdb
```

Outputs go to `outputs.results_root` in `NSE_engine/common_config.yaml`
(default `Z:\NSE\data_cache\Results\VPIN`, `--output-root` overrides):
`abnormal_rfoi/{TICKER}/abnormal_rfoi_*.csv` + `event_summary.csv`,
`analytics/abnormal_rfoi_manifest.json`.
