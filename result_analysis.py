"""VPIN multi-clock event, performance, OLS and quantile-regression analysis.

Expected input: <results_root>/abnormal_rfoi/<TICKER>/abnormal_rfoi_<CLOCK>.csv
Outputs:       <results_root>/performance_results/<TICKER>/<CLOCK>/...

Notebook:
    import result_analysis
    results = result_analysis.run_all_clocks(
        ticker=_t, clocks=PRED_CLOCKS, results_root=RESULTS_ROOT,
        show_plots=True,
    )

If your CSV requires custom read_csv/norm_dates helpers, pass
csv_loader=lambda path: norm_dates(read_csv(path)).
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Callable, Optional
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

@dataclass
class AnalysisConfig:
    window: int = 5
    entry_cdf: float = 0.90
    exit_arm_cdf: float = 0.20
    exit_confirm_cdf: float = 0.30
    pressure_frac: float = 0.80
    buy_threshold: float = 0.80
    sell_threshold: float = 0.20
    stop_loss: float = 0.001
    price_col: str = "Close"
    return_col: str = "bucket_return"
    before_buckets: int = 10
    after_buckets: int = 10
    top_n: int = 2
    bottom_n: int = 2
    train_fraction: float = 0.70
    annualisation_factor: int = 252


def _truth(v):
    return False if pd.isna(v) else bool(v)


def _event_row(event_id, day, direction, entry_local, exit_local, idx, g,
               trade_entry_local, entry_price, extreme_price, stop_price,
               exit_price, exit_reason, armed):
    last = len(g) - 1 if exit_local is None else exit_local
    return {
        "event_id": int(event_id), "day": day, "direction": direction,
        "first_trigger_pos": entry_local, "last_trigger_pos": last,
        "event_start_idx": int(idx[entry_local]), "event_end_idx": int(idx[last]),
        "entry_local": entry_local,
        "exit_local": np.nan if exit_local is None else exit_local,
        "entry_idx": int(idx[entry_local]),
        "exit_idx": np.nan if exit_local is None else int(idx[exit_local]),
        "entry_bucket": g.iloc[entry_local]["bucket_in_day"],
        "exit_bucket": np.nan if exit_local is None else g.iloc[exit_local]["bucket_in_day"],
        "holding_buckets": (last - trade_entry_local + 1) if trade_entry_local is not None else 0,
        "entry_price": entry_price, "extreme_price": extreme_price,
        "stop_price": stop_price, "exit_price": exit_price,
        "exit_reason": exit_reason, "stop_loss_triggered": exit_reason == "stop_loss",
        "exit_armed": armed, "exit_confirmed": exit_reason != "day_end",
    }


def detect_events(data: pd.DataFrame, cfg: AnalysisConfig):
    required = ["day", "bucket_in_day", "rfoi_cdf_normal", "signed_imbalance",
                "buy_fraction", cfg.price_col, cfg.return_col]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    x = data.copy()
    x["day"] = pd.to_datetime(x["day"])
    x = x.sort_values(["day", "bucket_in_day"]).reset_index(drop=True)
    for c in ["rfoi_cdf_normal", "signed_imbalance", "buy_fraction", cfg.price_col, cfg.return_col]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x[cfg.return_col] = x[cfg.return_col].fillna(0.0)
    x["event_id_new"] = pd.Series(pd.NA, index=x.index, dtype="Int64")
    x["event_direction"] = "normal"
    x["event_entry"] = False
    x["event_exit"] = False
    x["exit_armed"] = False
    x["position_state"] = 0
    x["trailing_extreme_price"] = np.nan
    x["trailing_stop_price"] = np.nan
    x["stop_loss_triggered"] = False
    events, event_id = [], 0
    W = cfg.window
    if W < 1:
        raise ValueError("window must be >= 1")

    for day, g in x.groupby("day", sort=True):
        idx = g.index.to_numpy()
        cdf = g.rfoi_cdf_normal.reset_index(drop=True)
        signed = g.signed_imbalance.reset_index(drop=True)
        buy = g.buy_fraction.reset_index(drop=True)
        price = g[cfg.price_col].reset_index(drop=True)
        cdf_extreme = cdf.rolling(W, min_periods=W).min() > cfg.entry_cdf
        sell_pressure = ((signed < 0).rolling(W, min_periods=W).mean() >= cfg.pressure_frac) & ((buy < cfg.sell_threshold).rolling(W, min_periods=W).mean() >= cfg.pressure_frac)
        buy_pressure = ((signed > 0).rolling(W, min_periods=W).mean() >= cfg.pressure_frac) & ((buy > cfg.buy_threshold).rolling(W, min_periods=W).mean() >= cfg.pressure_frac)
        active = armed = False
        direction = current_id = entry_local = trade_entry_local = None
        entry_price = extreme_price = stop_price = np.nan

        for t in range(len(g)):
            if not active:
                if not bool(cdf_extreme.iloc[t]):
                    continue
                if bool(sell_pressure.iloc[t]): direction = "sell"
                elif bool(buy_pressure.iloc[t]): direction = "buy"
                else: continue
                event_id += 1; current_id = event_id; entry_local = t
                active, armed = True, False
                trade_entry_local = None
                entry_price = extreme_price = stop_price = np.nan
                x.loc[idx[t], ["event_entry", "event_id_new", "event_direction"]] = [True, current_id, direction]
                continue

            x.loc[idx[t], "event_id_new"] = current_id
            x.loc[idx[t], "event_direction"] = direction
            if t > entry_local:
                x.loc[idx[t], "position_state"] = -1 if direction == "sell" else 1
                if trade_entry_local is None:
                    trade_entry_local = t
                    entry_price = price.iloc[t]
                    extreme_price = entry_price

            stop_hit = False
            current_price = price.iloc[t]
            if trade_entry_local is not None and pd.notna(current_price) and pd.notna(extreme_price):
                if direction == "sell":
                    extreme_price = min(extreme_price, current_price)
                    stop_price = extreme_price * (1 + cfg.stop_loss)
                    stop_hit = current_price >= stop_price
                else:
                    extreme_price = max(extreme_price, current_price)
                    stop_price = extreme_price * (1 - cfg.stop_loss)
                    stop_hit = current_price <= stop_price
                x.loc[idx[t], "trailing_extreme_price"] = extreme_price
                x.loc[idx[t], "trailing_stop_price"] = stop_price

            if stop_hit:
                x.loc[idx[t], "event_exit"] = True
                x.loc[idx[t], "stop_loss_triggered"] = True
                # Match the notebook strategy: the exit bucket is flat.
                x.loc[idx[t], "position_state"] = 0
                events.append(_event_row(current_id, day, direction, entry_local, t, idx, g,
                    trade_entry_local, entry_price, extreme_price, stop_price, current_price, "stop_loss", armed))
                active, armed, direction, current_id = False, False, None, None
                continue

            if pd.notna(cdf.iloc[t]) and cdf.iloc[t] < cfg.exit_arm_cdf:
                armed = True
            if armed: x.loc[idx[t], "exit_armed"] = True

            if armed and t >= W - 1:
                rs, rb = signed.iloc[t-W+1:t+1], buy.iloc[t-W+1:t+1]
                if direction == "sell":
                    opposite = (rs > 0).mean() >= cfg.pressure_frac and (rb > cfg.buy_threshold).mean() >= cfg.pressure_frac
                else:
                    opposite = (rs < 0).mean() >= cfg.pressure_frac and (rb < cfg.sell_threshold).mean() >= cfg.pressure_frac
                recovered = pd.notna(cdf.iloc[t]) and cdf.iloc[t] >= cfg.exit_confirm_cdf
                if recovered and opposite:
                    x.loc[idx[t], "event_exit"] = True
                    # Match the notebook strategy: the exit bucket is flat.
                    x.loc[idx[t], "position_state"] = 0
                    events.append(_event_row(current_id, day, direction, entry_local, t, idx, g,
                        trade_entry_local, entry_price, extreme_price, stop_price, current_price, "cdf_reversal", armed))
                    active, armed, direction, current_id = False, False, None, None

        if active:
            last = len(g) - 1
            events.append(_event_row(current_id, day, direction, entry_local, None, idx, g,
                trade_entry_local, entry_price, extreme_price, stop_price, price.iloc[last], "day_end", armed))
    return x, pd.DataFrame(events)


def calculate_returns(x, events, cfg):
    x = x.sort_values(["day", "bucket_in_day"]).reset_index(drop=True).copy()
    x[cfg.return_col] = pd.to_numeric(x[cfg.return_col], errors="coerce").fillna(0.0)
    # Match the notebook state machine: exposure starts at confirmation+1.
    # Confirmed exit bucket is flat; day-end positions remain exposed
    # through the final bucket.
    x["position_state"] = 0
    for _, e in events.iterrows():
        day_idx = x.index[x.day == e.day].to_numpy()
        if not len(day_idx): continue
        start = int(e.entry_local) + 1
        if pd.notna(e.exit_local):
            end_exclusive = int(e.exit_local)
            if start < end_exclusive:
                x.loc[day_idx[start:end_exclusive], "position_state"] = (
                    -1 if e.direction == "sell" else 1
                )
        else:
            end = len(day_idx) - 1
            if start <= end:
                x.loc[day_idx[start:end+1], "position_state"] = (
                    -1 if e.direction == "sell" else 1
                )
    x["strategy_return"] = x.position_state * x[cfg.return_col]

    records = []
    for _, e in events.iterrows():
        day_idx = x.index[x.day == e.day].to_numpy()
        entry_i = int(e.entry_local)
        closed = _truth(e.exit_confirmed)
        exit_i = int(e.exit_local) if closed and pd.notna(e.exit_local) else len(day_idx)-1
        held = x.loc[day_idx[entry_i:exit_i+1]]
        records.append({
            "event_id": int(e.event_id), "day": e.day, "direction": e.direction,
            "entry_idx": int(day_idx[entry_i]), "exit_idx": int(day_idx[exit_i]),
            "entry_bucket": e.entry_bucket,
            "exit_bucket": e.exit_bucket if pd.notna(e.exit_bucket) else x.loc[day_idx[exit_i], "bucket_in_day"],
            "holding_buckets": int((held.position_state != 0).sum()),
            "reversal_found": closed, "exit_reason": e.exit_reason,
            "stop_loss_triggered": _truth(e.stop_loss_triggered),
            "entry_price": e.entry_price, "exit_price": e.exit_price,
            # Direction-adjusted strategy P&L (profitable shorts are positive).
            "trade_return": (1 + held.strategy_return).prod() - 1 if len(held) else 0.0,
            # Raw market return over the same holding interval. This retains
            # the market direction and is the response in the signal regressions.
            "market_holding_return": (1 + held[cfg.return_col]).prod() - 1 if len(held) else 0.0,
        })
    trades = pd.DataFrame(records)
    daily = x.groupby("day").agg(
        strategy_return=("strategy_return", lambda r: (1+r).prod()-1),
        market_return=(cfg.return_col, lambda r: (1+r).prod()-1),
        exposure_fraction=("position_state", lambda s: (s != 0).mean()),
        long_fraction=("position_state", lambda s: (s == 1).mean()),
        short_fraction=("position_state", lambda s: (s == -1).mean()),
    ).reset_index()
    r = daily.strategy_return.dropna()
    mu, sd = r.mean(), r.std(ddof=1)
    sharpe = mu/sd if sd > 0 else np.nan
    equity = (1+r).cumprod()
    perf = pd.Series({
        "Events": len(events),
        "Closed events": int(events.exit_confirmed.sum()) if len(events) else 0,
        "Open at day end": int((~events.exit_confirmed).sum()) if len(events) else 0,
        "Stop-loss exits": int(events.stop_loss_triggered.sum()) if len(events) else 0,
        "Total compounded return": equity.iloc[-1]-1 if len(equity) else np.nan,
        "Daily Sharpe": sharpe,
        "Annualised Sharpe": sharpe*np.sqrt(cfg.annualisation_factor) if pd.notna(sharpe) else np.nan,
        "Maximum drawdown": (equity/equity.cummax()-1).min() if len(equity) else np.nan,
        "Average daily exposure": daily.exposure_fraction.mean(),
        "Average long exposure": daily.long_fraction.mean(),
        "Average short exposure": daily.short_fraction.mean(),
        "Average trade return": trades.trade_return.mean() if len(trades) else np.nan,
        "Median trade return": trades.trade_return.median() if len(trades) else np.nan,
        "Win rate": (trades.trade_return > 0).mean() if len(trades) else np.nan,
    })
    return x, trades, daily, perf


def regression_analysis(trades: pd.DataFrame, quantiles=None):
    """Trade-level OLS and quantile regressions of raw market return on signal.

    signal = +1 for buy and -1 for sell.
    Response = compounded raw market return over the event holding interval.
    OLS uses trading-day clustered covariance. QuantReg p-values are the
    conventional statsmodels estimates (not day-clustered) and are exploratory.
    """
    required = ["day", "direction", "market_holding_return"]
    missing = [c for c in required if c not in trades.columns]
    if missing:
        return {"available": False, "reason": f"Missing trade columns: {missing}"}

    m = trades.copy()
    m["signal"] = m["direction"].map({"buy": 1.0, "sell": -1.0})
    m["directional_return"] = pd.to_numeric(m["market_holding_return"], errors="coerce")
    m["day"] = pd.to_datetime(m["day"], errors="coerce")
    m = m.dropna(subset=["day", "signal", "directional_return"]).copy()
    if len(m) < 3 or m["signal"].nunique() < 2:
        return {"available": False, "reason": "Need at least three trades and both signal directions."}

    X = sm.add_constant(m["signal"].astype(float))
    y = m["directional_return"].astype(float)
    ols = sm.OLS(y, X).fit()
    n_clusters = m["day"].nunique()
    if n_clusters >= 2:
        ols_clustered = ols.get_robustcov_results(
            cov_type="cluster", groups=m["day"].to_numpy(), use_correction=True
        )
    else:
        ols_clustered = ols

    quantiles = quantiles or [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    q_rows, q_models = [], {}
    for q in quantiles:
        qm = sm.QuantReg(y, X).fit(q=float(q), max_iter=10000)
        q_models[float(q)] = qm
        a, b = float(qm.params["const"]), float(qm.params["signal"])
        q_rows.append({
            "quantile": float(q), "intercept": a, "signal_coef": b,
            "p_value": float(qm.pvalues["signal"]),
            "pseudo_r2": float(qm.prsquared),
            "buy_conditional_quantile": a + b,
            "sell_conditional_quantile": a - b,
            "buy_minus_sell": 2.0 * b,
        })
    quantile_table = pd.DataFrame(q_rows)

    ols_table = pd.DataFrame({
        "estimate": np.asarray(ols.params, dtype=float),
        "clustered_std_error": np.asarray(ols_clustered.bse, dtype=float),
        "clustered_statistic": np.asarray(ols_clustered.tvalues, dtype=float),
        "clustered_p_value": np.asarray(ols_clustered.pvalues, dtype=float),
    }, index=["const", "signal"])
    summary = pd.Series({
        "Observations": len(m), "Trading-day clusters": n_clusters,
        "R-squared": float(ols.rsquared),
        "Adjusted R-squared": float(ols.rsquared_adj),
        "OLS intercept": float(ols.params["const"]),
        "OLS signal coefficient": float(ols.params["signal"]),
        "Clustered signal standard error": float(ols_clustered.bse[1]),
        "Clustered signal p-value": float(ols_clustered.pvalues[1]),
        "Implied buy mean market return": float(ols.params["const"] + ols.params["signal"]),
        "Implied sell mean market return": float(ols.params["const"] - ols.params["signal"]),
    })
    return {"available": True, "sample": m, "ols": ols,
            "ols_clustered": ols_clustered, "ols_table": ols_table,
            "summary": summary, "quantile_results": quantile_table,
            "quantile_models": q_models}


def plot_event(x, event, cfg, path=None, show=True):
    day = x[x.day == event.day].sort_values("bucket_in_day").copy()
    if day.empty: return
    entry_idx = int(event.entry_idx)
    ep = np.flatnonzero(day.index.to_numpy() == entry_idx)
    if not len(ep): return
    entry_pos = int(ep[0])
    if pd.notna(event.exit_idx):
        xp = np.flatnonzero(day.index.to_numpy() == int(event.exit_idx))
        exit_pos = int(xp[0]) if len(xp) else len(day)-1
    else: exit_pos = len(day)-1
    p = day.iloc[max(0,entry_pos-cfg.before_buckets):min(len(day),exit_pos+cfg.after_buckets+1)].copy()
    p["sell_fraction"] = 1-p.buy_fraction
    fig, ax1 = plt.subplots(figsize=(15,6))
    ax1.plot(p.bucket_in_day, p[cfg.price_col], label="Close", lw=1.8)
    xb = event.exit_bucket if pd.notna(event.exit_bucket) else p.bucket_in_day.iloc[-1]
    ax1.axvspan(event.entry_bucket, xb, alpha=.14, label="Event / holding interval")
    if pd.notna(event.entry_price): ax1.scatter([p.bucket_in_day.iloc[entry_pos-max(0,entry_pos-cfg.before_buckets)] if False else event.entry_bucket], [event.entry_price], marker="^", s=90, label="Trade entry")
    if pd.notna(event.exit_bucket): ax1.scatter([event.exit_bucket], [event.exit_price], marker="X", s=90, label=f"Exit ({event.exit_reason})")
    ax2 = ax1.twinx()
    ax2.plot(p.bucket_in_day,p.buy_fraction,"--",label="Buy fraction")
    ax2.plot(p.bucket_in_day,p.sell_fraction,":",label="Sell fraction")
    ax2.plot(p.bucket_in_day,p.rfoi_cdf_normal,color="red",alpha=.75,label="RFOI CDF")
    ax2.axhline(cfg.entry_cdf,color="grey",ls="--",alpha=.4); ax2.axhline(cfg.exit_arm_cdf,color="grey",ls=":",alpha=.4); ax2.axhline(cfg.exit_confirm_cdf,color="black",ls="-.",alpha=.4); ax2.set_ylim(0,1)
    if "trailing_stop_price" in p:
        s = p.dropna(subset=["trailing_stop_price"])
        if len(s): ax1.plot(s.bucket_in_day,s.trailing_stop_price,"-.",lw=1,label="Trailing stop")
    ax1.set_xlabel("Bucket in trading day"); ax1.set_ylabel("Price"); ax2.set_ylabel("Buy/sell fraction and RFOI CDF")
    h1,l1=ax1.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax1.legend(h1+h2,l1+l2,loc="best",ncol=3)
    ax1.set_title(f"Event {int(event.event_id)} | {event.direction.upper()} | {event.day} | {event.exit_reason}")
    ax1.grid(alpha=.2); fig.tight_layout()
    if path: Path(path).parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=150,bbox_inches="tight")
    if show: plt.show()
    else: plt.close(fig)


def analyse_clock(ticker: str, clock: str, results_root: str|Path,
                  config: Optional[AnalysisConfig]=None,
                  csv_loader: Optional[Callable[[Path],pd.DataFrame]]=None,
                  show_plots: bool=True):
    cfg=config or AnalysisConfig(); root=Path(results_root)
    loader=csv_loader or pd.read_csv
    src=root/"abnormal_rfoi"/ticker/f"abnormal_rfoi_{clock}.csv"
    if not src.exists(): raise FileNotFoundError(src)
    out=root/"performance_results"/ticker/str(clock); out.mkdir(parents=True,exist_ok=True)
    event_dir=out/"selected_event_plots"

    x,events=detect_events(loader(src),cfg)
    x,trades,daily,perf=calculate_returns(x,events,cfg)
    reg=regression_analysis(trades)

    events.to_csv(out/"events.csv",index=False)
    trades.to_csv(out/"trades.csv",index=False)
    daily.to_csv(out/"daily_returns.csv",index=False)
    x.to_csv(out/"bucket_states.csv",index=False)
    perf.to_frame("value").to_csv(out/"performance.csv")

    print(f"\n{'='*76}\n{ticker} | CLOCK: {clock}\n{'='*76}")
    print("\nPERFORMANCE SUMMARY\n",perf.to_string())
    if reg.get("available"):
        print("\nTRADE-LEVEL OLS: MARKET HOLDING RETURN ~ CONST + SIGNAL")
        print(reg["ols_clustered"].summary())
        print("\nQUANTILE REGRESSION RESULTS\n",reg["quantile_results"].to_string(index=False))
        reg["summary"].to_frame("value").to_csv(out/"regression_summary.csv")
        reg["ols_table"].to_csv(out/"ols_coefficients_clustered.csv")
        reg["quantile_results"].to_csv(out/"quantile_regression_results.csv",index=False)
        (out/"ols_clustered_summary.txt").write_text(
            reg["ols_clustered"].summary().as_text(), encoding="utf-8")
    else:
        print("\nTRADE-LEVEL REGRESSION UNAVAILABLE:",reg["reason"])
        (out/"regression_unavailable.txt").write_text(reg["reason"],encoding="utf-8")

    selected=pd.DataFrame()
    if len(trades):
        ranked=trades.sort_values("trade_return",ascending=False)
        selected=pd.concat([ranked.head(cfg.top_n),ranked.tail(cfg.bottom_n)]).drop_duplicates("event_id").sort_values("trade_return",ascending=False)
        selected.to_csv(out/"selected_extreme_trades.csv",index=False)
        print("\nSELECTED MAX/MIN TRADES\n",selected.to_string(index=False))
        for _,trade in selected.iterrows():
            e=events.loc[events.event_id==trade.event_id].iloc[0]
            plot_event(x,e,cfg,event_dir/f"event_{int(e.event_id)}.png",show_plots)
    else:
        print("\nNo events detected for this clock.")

    return {"clock":clock,"x":x,"events":events,"trades":trades,
            "daily":daily,"performance":perf,"regression":reg,
            "selected_trades":selected,"output_dir":out}


def run_all_clocks(ticker: str, clocks: Iterable[str], results_root: str|Path,
                   config: Optional[AnalysisConfig]=None,
                   csv_loader: Optional[Callable[[Path],pd.DataFrame]]=None,
                   show_plots: bool=True):
    results={}
    for clock in clocks:
        try:
            results[str(clock)]=analyse_clock(ticker,str(clock),results_root,config,csv_loader,show_plots)
        except Exception as exc:
            warnings.warn(f"{ticker}/{clock}: {exc}")
            print(f"\n{ticker} | CLOCK: {clock} | FAILED: {exc}")
    if results:
        root=Path(results_root)/"performance_results"/ticker; root.mkdir(parents=True,exist_ok=True)
        comparison=pd.DataFrame({k:v["performance"] for k,v in results.items()}).T
        comparison.index.name="clock"; comparison.to_csv(root/"cross_clock_performance.csv")
        print(f"\n{'='*76}\n{ticker} | CROSS-CLOCK PERFORMANCE\n{'='*76}\n",comparison.to_string())
    return results
