# vpin_only — Stage 8B (+ optional Stage 7)

Minimal adaptation of `C:\GIT\VPIN`: computes only Stage 8B abnormal-RFOI
detection (past-only rolling q95 threshold, 500/100) on 7 clocks, with
optional local Stage 7 gamma-volume calibration (1min/5min/15min).

- Clocks: `calendar`, `transaction`, `volume`, `MF-1`, `MF-2`, `MF-3`, `MF`
  (no `latent` in 8B; Stage 7 still writes `latent_clock.csv`).
- Engine kept: `engine/stage1_sampling.py`, `stage3_bvc_vpin.py`,
  `stage4_multifractal.py`, `stage7_gamma_volume.py`.
- Specs: `tech_spec.md`, `tech_spec_limited.md`, `readme_detailed.md`.
- Analysis: `NSE_stage8b_results.ipynb`
  (`RESULTS_ROOT = Z:\NSE\data_cache\Results\VPIN`).

## Run

```powershell
cd C:\GIT\vpin_only
# ensure local kdb+ is running, then regenerate resolved config if needed:
C:\GIT\.venv\Scripts\python.exe NSE_engine\config.py
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_stage8b_only.py
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_stage8b_only.py --symbols RELIANCE --skip-stage7
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_stage8b_only.py --workers 4 --chunked-kdb --chunk-days 7
```

Outputs go to `outputs.results_root` in `NSE_engine/common_config.yaml`
(default `Z:\NSE\data_cache\Results\VPIN`, `--output-root` overrides):
`stage7_results/{TICKER}/`, `stage8_results/{TICKER}/stage8b_*.csv` +
`event_summary.csv`, `analytics/stage8b_only_manifest.json`.
