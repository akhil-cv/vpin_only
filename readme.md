# vpin_only — Abnormal-RFOI Detection

> Flags abnormal order-flow regimes: RFOI above a **past-only rolling q95** threshold,
> computed on 7 sampling clocks from NSE, IEX, or file data — one CLI, two notebooks.

[Quick start](#quick-start) · [How it works](#how-it-works) · [Data sources](#data-sources) · [Notebooks](#notebooks) · [Outputs](#outputs)

| | |
|---|---|
| **Clocks** | `calendar` · `transaction` · `volume` · `MF-1` · `MF-2` · `MF-3` · `MF` |
| **Inputs** | NSE kdb+ · IEX DuckDB/Parquet · CSV/Parquet files |
| **Outputs** | `Z:\NSE\data_cache\Results\VPIN\abnormal_rfoi\` |

---

## Quick start

```powershell
cd C:\GIT\vpin_only
C:\GIT\.venv\Scripts\python.exe NSE_engine\config.py   # kdb on, answer y (see note below)
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py
# variants:
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py --symbols RELIANCE,TCS
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py --workers 4 --chunked-kdb
C:\GIT\.venv\Scripts\python.exe NSE_engine\run_abnormal_rfoi.py --data-source iex --data-path C:\GIT\VPIN\vpin.duckdb
```

> [!NOTE]
> `tickers.txt` already lists the 50 NIFTY stocks (Jan-2022 constituents, 03-Jan–03-Sep 2022).
> Run `config.py` with kdb on to regenerate `nse_config.yaml` before the runner picks up all 50.

---

## How it works

1. **Bucket** trades on 7 clocks — 1-min calendar, fixed trade-count, fixed volume,
   and multifractal activity time (γ = 0.5 / 1.0 / 1.5).
2. **Classify** each bucket with BVC: buy fraction from the price move standardized by a
   past-only rolling σ, then `RFOI = Σ|buy−sell| / Σvol` over the trailing 50 buckets
   (this is VPIN on the volume clock).
3. **Flag** buckets where RFOI beats the q95 of its own previous 500 values
   (current bucket excluded) and group consecutive flags into events.

No look-ahead anywhere: every reference statistic uses only earlier buckets.

---

## Data sources

| `--data-source` | Input | Session |
|---|---|---|
| `nse_kdb` *(default)* | kdb+ trades (single-query or `--chunked-kdb`) | 09:15–15:30 IST |
| `iex` | VPIN DuckDB file or `*_trades_*.parquet` directory | 09:30–16:00 ET |
| `file` | generic CSV/Parquet (`--data-path`) | from `data.session` config |

All sources normalize to one schema: `ts` (UTC) · `price` · `vol` · `symbol` · `trade_id`.

---

## Repository map

| Path | What |
|---|---|
| `NSE_engine/run_abnormal_rfoi.py` | CLI runner (self-contained) |
| `NSE_engine/data_loaders.py` | IEX/file loaders + session filter |
| `engine/stage1_sampling.py` · `stage3_bvc_vpin.py` · `stage4_multifractal.py` | bucketing, BVC/RFOI, MF clocks |
| `NSE_engine/{config.py, common_config.yaml, tickers.txt}` | configuration |
| `tech_spec.md` · `tech_spec_limited.md` | formulas & contracts |
| `readme_detailed.md` | deep-dive guide |

---

## Notebooks

- **`NSE_abnormal_rfoi.ipynb`** — execution notebook mirroring the CLI cell-for-cell
  (same pipeline, same data sources, same Z: outputs).
- **`NSE_abnormal_rfoi_results.ipynb`** — read-only diagnostics over saved results:
  derived distributions/quantiles, event-rate calibration, forecast bands,
  VPIN panels, cross-clock synthesis. Set `RESULTS_ROOT` + `VIEW_TICKER`, run top-to-bottom.

---

## Outputs

```
Z:\NSE\data_cache\Results\VPIN\
  abnormal_rfoi\{TICKER}\abnormal_rfoi_{clock}.csv   (7 clocks)
  abnormal_rfoi\{TICKER}\event_summary.csv
  analytics\abnormal_rfoi_manifest.json
```

---

## Configuration

`NSE_engine/common_config.yaml` is the single source of truth — `data:` (source/path/session),
`stage1/3/4`, `abnormal_rfoi:` (500/100/q0.95 rolling), and `outputs.results_root`
(`--output-root` overrides). Edit it, then regenerate with `config.py`.

## Caveats

- BVC buy/sell splits are **estimates** from price moves, not aggressor labels.
- Horizons are **clock buckets**, not minutes — convert via elapsed time/volume before comparing clocks.
- Chunked loading shows a progress bar; single-query kdb loads are one blocking call (phase + elapsed time printed).
