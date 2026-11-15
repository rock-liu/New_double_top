"""敏感性表：把"调一下就会改结论"的几个旋钮摆在一起跑，而不是只报一个点。

用法：python scripts/sensitivity.py [--symbols N]
输出：out/sensitivity.csv + 终端表格
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace

import pandas as pd

from dtbacktest import store, universe
from dtbacktest.config import Config
from dtbacktest.engine import run_backtest
from dtbacktest.signals import detect_trades


def load_panel(symbols: list[str], cfg: Config) -> dict[str, pd.DataFrame]:
    panel = {}
    for sym in symbols:
        try:
            df = store.ensure(sym, cfg.start, cfg.end)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= 200:
            panel[sym] = df.set_index("ts")
    return panel


def candidates(panel, cfg):
    out = {}
    for sym, df in panel.items():
        trades, _ = detect_trades(df, sym, cfg)
        out[sym] = trades
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=0)
    args = ap.parse_args(argv)

    base = Config()
    symbols = universe.select_universe(store.list_symbols())
    if args.symbols:
        symbols = universe.probe_sample(symbols, args.symbols)
    t0 = time.time()
    panel = load_panel(symbols, base)
    table = universe.top_mcap_by_quarter(universe.load_mcap_table())
    print(f"panel {len(panel)} symbols, {time.time() - t0:.0f}s", flush=True)

    rows = []

    def record(name: str, cfg: Config, cands, engine_flags: dict) -> None:
        bt = run_backtest(cfg, panel, cands, mcap_table=table, **engine_flags)
        s = bt.summary()
        rows.append({
            "variant": name,
            "trades": s["trades"],
            "win_rate": round(s["win_rate"], 3),
            "expectancy_r": round(s["expectancy_r"], 3),
            "total_return": round(s["total_return"], 3),
            "max_dd_pct": round(s["max_dd_pct"], 3),
            "rejected_halted": s["rejections"]["halted"],
            "rejected_gainers": s["rejections"]["gainers"],
            "rejected_mcap": s["rejections"]["mcap"],
            "exit_stop": s["exit_mix"].get("stop", 0),
            "exit_tp": s["exit_mix"].get("tp", 0),
            "exit_cond": s["exit_mix"].get("cond", 0),
            "exit_time": s["exit_mix"].get("time", 0),
        })
        print(f"  {name:<24} trades={s['trades']:<5} exp={s['expectancy_r']:+.3f}R "
              f"ret={s['total_return']:+.1%} dd={s['max_dd_pct']:.1%}", flush=True)

    print("=== 基准（stop_buffer=1%, 停机开, 涨幅榜 top50, 市值前20 排除）", flush=True)
    cands_base = candidates(panel, base)
    record("base", base, cands_base, {})

    # 1) 停机规则对照（只改引擎，不动信号）
    print("=== 停机规则对照", flush=True)
    relaxed = replace(base, daily_loss_limit=9.99, max_consecutive_losses=10**6)
    record("no_daily_halt", relaxed, cands_base, {})

    # 2) 涨幅榜 / 市值过滤对照（只改引擎）
    print("=== 名单过滤对照", flush=True)
    record("gainers_hard_top50", base, cands_base, {"use_gainers_filter": True})
    record("no_mcap_filter", base, cands_base, {"use_mcap_filter": False})

    # 3) 止损缓冲敏感性（改信号，需要重跑状态机）
    print("=== 止损缓冲敏感性", flush=True)
    for buf in (0.0, 0.005, 0.01, 0.02, 0.05):
        cfg = replace(base, stop_buffer=buf)
        record(f"stop_buffer={buf:.3f}", cfg, candidates(panel, cfg), {"filters": filters})

    df = pd.DataFrame(rows)
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "sensitivity.csv", index=False)
    print()
    print(df.to_string(index=False))
    print(f"\n总用时 {time.time() - t0:.0f}s → out/sensitivity.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
