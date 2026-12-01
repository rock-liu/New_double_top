"""Replay cached USD-M data. Run with python -m scripts.validate_v34."""
import json

import numpy as np
import pandas as pd

from dtbacktest import montecarlo, store, universe
from dtbacktest.strategy_v3 import detect_v3, validation_config
from scripts.run_v2 import run_portfolio


def summarize(trades, cfg, panel):
    equity, closed_dd, executed = run_portfolio(trades, cfg, None, panel)
    rows = []
    index = pd.date_range(cfg.start, cfg.end, freq="4h", tz="UTC")
    changes = pd.Series(0., index=index)
    for position in executed:
        t = position["trade"]
        closes = panel[t.symbol].loc[t.ts_entry:t.exit_ts, "close"]
        marks = (t.entry - closes) / (t.stop - t.entry)
        marks.iloc[-1] = t.net_r
        diff = marks.diff()
        diff.iloc[0] = marks.iloc[0]
        changes.loc[diff.index] += diff * position["risk"]
        rows.append(vars(t).copy())
    curve = cfg.initial_capital + changes.cumsum()
    assert np.isclose(curve.iloc[-1], equity)
    df = pd.DataFrame(rows).sort_values("exit_ts")
    r = df.net_r.to_numpy()
    months = pd.period_range(cfg.start, cfg.end, freq="M").astype(str)
    groups = df.groupby(df.ts_entry.dt.strftime("%Y-%m")).net_r.agg(["sum", "count"]).reindex(months, fill_value=0)
    ids = np.random.default_rng(42).integers(0, len(months), (10000, len(months)))
    means = groups["sum"].values[ids].sum(axis=1) / groups["count"].values[ids].sum(axis=1)
    gaps = df.exit_ts.diff().dt.total_seconds().fillna(0).to_numpy() / 86400
    mc = montecarlo.simulate(cfg, r, gaps, n_paths=10000, seed=42)
    return dict(trades=len(r), win_rate=float((r > 0).mean()), net_r=float(r.mean()),
                ci95=np.quantile(means, [.025, .975]).tolist(), total_return=equity/cfg.initial_capital-1,
                closed_dd=closed_dd, close_mtm_dd=float((curve/curve.cummax()-1).min()),
                ruined_paths=int(mc.ruined.sum()), paths=10000), df


def main():
    cfg = validation_config()
    panel, trades = {}, []
    missing_funding = []
    for symbol in universe.select_universe(store.list_symbols()):
        path = store.cache_path(symbol)
        if not path.exists():
            continue
        bars = pd.read_parquet(path).set_index("ts").sort_index()
        bars = bars[(bars.index >= pd.Timestamp(cfg.start, tz="UTC")) &
                    (bars.index < pd.Timestamp(cfg.end, tz="UTC"))]
        if len(bars) < 200:
            continue
        panel[symbol] = bars
        funding_path = path.with_name("funding.parquet")
        funding = pd.read_parquet(funding_path)["rate"] if funding_path.exists() else None
        found, _ = detect_v3(bars, symbol, cfg, funding)
        if found and funding is None:
            missing_funding.append(symbol)
        trades.extend(found)
    out = store.ROOT / "runs" / "v3.4-validation"
    out.mkdir(parents=True, exist_ok=True)
    results = dict(version="3.4.0", config=cfg.to_dict(), symbols=len(panel),
                   missing_funding=missing_funding)
    for label in ("base", "slippage_10bp_each_side"):
        if label != "base":
            for t in trades:
                t.net_r -= .001 * (t.entry + t.exit_price) / (t.stop - t.entry)
        results[label], df = summarize(trades, cfg, panel)
        df.to_csv(out / (label + ".csv"), index=False)
    (out / "report.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print(results["base"], results["slippage_10bp_each_side"])


if __name__ == "__main__":
    main()
