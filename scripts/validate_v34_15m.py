"""Fixed-cohort V3.4 execution study. Run python -m scripts.validate_v34_15m."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd

from dtbacktest import store
from dtbacktest.strategy_v3 import validation_config

ROOT = store.ROOT / "runs" / "v3.4-validation"
STEP = pd.Timedelta(minutes=15)
HOUR4 = pd.Timedelta(hours=4)
VARIANTS = {"entry": (True, False), "stop": (False, True), "both": (True, True)}
SLIP = .001


def load(group, fetch):
    symbol = group.name
    path = store.cache_path(symbol, "15m")
    bars = pd.read_parquet(path).set_index("ts") if path.exists() else pd.DataFrame()
    windows = [pd.date_range(t.ts_entry-STEP, t.exit_ts+HOUR4, freq=STEP)
               for t in group.itertuples()]
    if fetch:
        missing = set()
        for window in windows:
            missing.update(window[~window.isin(bars.index)].strftime("%Y-%m"))
        added = []
        for month in sorted(missing):
            try:
                added.append(store.fetch_month(symbol, month, "15m").set_index("ts"))
            except (OSError, ValueError) as exc:
                print(symbol, month, type(exc).__name__, flush=True)
        if added:
            bars = pd.concat([bars, *added])
            bars = bars[~bars.index.duplicated(keep="last")].sort_index()
            path.parent.mkdir(parents=True, exist_ok=True)
            bars.reset_index().to_parquet(path, index=False)
    path = path.with_name("funding.parquet")
    funding = pd.read_parquet(path)["rate"] if path.exists() else pd.Series(dtype=float)
    return [(t, bars.loc[w], funding) for t, w in zip(group.itertuples(), windows)
            if w.isin(bars.index).all()]


def replay(t, bars, funding, delayed, fast_stop, cfg, *, details=False):
    start = t.ts_entry
    at = start
    if delayed:
        for i in range(1, 5):
            at = start + i*STEP
            previous, signal = bars.loc[at-2*STEP], bars.loc[at-STEP]
            if signal.low <= t.target:
                return None, "target_before_entry"
            if signal.close < min(signal.open, previous.low):
                break
        else:
            return None, "no_confirmation"
    entry = bars.loc[at, "open"]
    if not t.target < entry < t.stop:
        return None, "outside_levels"
    end = t.exit_ts + HOUR4
    exit_price = t.exit_price
    reason = t.exit_reason
    exit_at = end
    segment = bars.loc[at:end-STEP]
    # Preserve the baseline 4H stop-first convention when that stop is retained.
    for stamp, bar in segment.iterrows():
        if not fast_stop and t.exit_reason == "stop" and stamp >= t.exit_ts:
            break
        if bar.low <= t.target:
            exit_price, exit_at, reason = min(bar.open, t.target), stamp, "target"
            break
        if fast_stop and bar.close > t.stop:
            exit_at = stamp + STEP
            exit_price, reason = bars.loc[exit_at, "open"], "stop"
            break
    D = t.stop-entry
    fund = funding[(funding.index > at) & (funding.index <= exit_at)].sum() if len(funding) else 0.
    net = (entry-exit_price-(cfg.taker_fee+SLIP)*(entry+exit_price)+fund*entry)/D
    if details:
        return (at, exit_at + STEP if reason == "target" else exit_at, net, D/entry), reason
    return net, reason


def stats(rows, sampled_months, cfg):
    r = rows.dropna().to_numpy()
    returns = []
    drawdowns = []
    for months in sampled_months:
        equity = peak = cfg.initial_capital
        worst = 0.
        for month in months:
            for outcome in month:
                if equity <= cfg.ruin_equity:
                    break
                equity += cfg.risk_amount(equity)*outcome
                peak = max(peak, equity)
                worst = min(worst, equity/peak-1)
        returns.append(equity/cfg.initial_capital)
        drawdowns.append(worst)
    return dict(trades=len(r), win=float((r>0).mean()) if len(r) else None,
                payoff=float(r[r>0].mean()/abs(r[r<=0].mean())) if (r>0).any() and (r<=0).any() else None,
                avg_win=float(r[r>0].mean()) if (r>0).any() else None,
                avg_loss=float(r[r<=0].mean()) if (r<=0).any() else None,
                net_r=float(r.mean()) if len(r) else None, per_signal=float(rows.fillna(0).mean()),
                mc_avg=float(np.mean(returns)), mc_median=float(np.median(returns)),
                mc_dd=float(np.mean(drawdowns)), mc_ruin=float(np.mean(np.array(returns)<=cfg.ruin_pct_of_initial)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    cfg = validation_config()
    source = pd.read_csv(ROOT/"slippage_10bp_each_side.csv", parse_dates=["ts_entry","exit_ts"])
    groups = []
    for symbol, group in source.groupby("symbol"):
        group.name = symbol
        groups.append(group)
    with ThreadPoolExecutor(max_workers=12) as pool:
        batches = list(pool.map(lambda group: load(group, args.fetch), groups))
    rows = []
    for batch in batches:
        for t, bars, funding in batch:
            row = dict(symbol=t.symbol, ts_entry=t.ts_entry, baseline=t.net_r,
                       baseline_reason=t.exit_reason)
            for name, (delayed, stop) in VARIANTS.items():
                row[name], row[name+"_reason"] = replay(t, bars, funding, delayed, stop, cfg)
            rows.append(row)
    df = pd.DataFrame(rows).sort_values("ts_entry")
    periods = pd.period_range(cfg.start, pd.Timestamp(cfg.end)-pd.Timedelta(days=1), freq="M")
    ids = np.random.default_rng(42).integers(len(periods), size=(10000,len(periods)))
    report = {}
    for name in ["baseline", *VARIANTS]:
        series = df[name].fillna(0)
        monthly = [series[df.ts_entry.dt.strftime("%Y-%m")==str(p)].to_numpy() for p in periods]
        report[name] = stats(df[name], [[monthly[i] for i in path] for path in ids], cfg)
        diff = series-df.baseline
        sums = np.array([diff[df.ts_entry.dt.strftime("%Y-%m")==str(p)].sum() for p in periods])
        counts = np.array([sum(df.ts_entry.dt.strftime("%Y-%m")==str(p)) for p in periods])
        report[name]["delta_ci95"] = np.quantile(sums[ids].sum(axis=1)/counts[ids].sum(axis=1), [.025,.975]).tolist()
        report[name]["by_year"] = series.groupby(df.ts_entry.dt.year).mean().to_dict()
        if name != "baseline":
            report[name]["reasons"] = df[name+"_reason"].value_counts().to_dict()
            report[name]["skipped_baseline_wins"] = int((df[name].isna() & (df.baseline>0)).sum())
            report[name]["skipped_baseline_losses"] = int((df[name].isna() & (df.baseline<=0)).sum())
    report["stop"]["baseline_wins_now_losses"] = int(((df.baseline>0) & (df.stop<=0)).sum())
    result = dict(covered=len(df), total=len(source), years=df.groupby(df.ts_entry.dt.year).size().to_dict(), variants=report)
    df.to_csv(ROOT/"execution_15m.csv", index=False)
    (ROOT/"execution_15m.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
