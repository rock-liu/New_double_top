"""跑策略 V3 并与 v1 对比。用法：python scripts/run_v3.py [--symbols N]"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from dtbacktest import store, universe
from dtbacktest.config import Config
from dtbacktest.strategy_v3 import detect_v3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v2 import run_portfolio  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=0)
    args = ap.parse_args(argv)
    cfg = Config()
    symbols = universe.select_universe(store.list_symbols())
    if args.symbols:
        symbols = universe.probe_sample(symbols, args.symbols)

    panel = {}
    for s in symbols:
        try:
            df = store.ensure(s, cfg.start, cfg.end)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= 200:
            panel[s] = df.set_index("ts")
    print(f"panel {len(panel)}", flush=True)

    trades, stats = [], []
    for s, df in panel.items():
        tr, st = detect_v3(df, s, cfg)
        if tr:
            trades.extend(tr)
            stats.append(st)
    print(f"cond1 {sum(x.cond1 for x in stats)} | 箱体成立 {sum(x.boxes for x in stats)} "
          f"| 失效 {sum(x.invalid for x in stats)} | 成交 {len(trades)}", flush=True)
    if not trades:
        print("无成交")
        return 0

    # 资金费
    for t in trades:
        pass
    funding_cache: dict[str, pd.Series] = {}
    for t in trades:
        if t.symbol in funding_cache:
            continue
        try:
            funding_cache[t.symbol] = store.funding(t.symbol, cfg.start, cfg.end)
        except Exception:  # noqa: BLE001
            funding_cache[t.symbol] = pd.Series(dtype="float64")

    # 先把 funding 并入 net_r（detect 时没有传入，这里补算）
    for t in trades:
        fs = funding_cache[t.symbol]
        D = t.stop - t.entry
        if len(fs) and D > 0:
            mask = (fs.index > t.ts_entry) & (fs.index <= t.exit_ts)
            fund = float(fs[mask].sum()) * t.entry / D
            t.funding_r = fund
            t.net_r = t.gross_r - t.fee_r + fund

    equity, dd, executed = run_portfolio(trades, cfg, None, panel)
    rs = np.array([p["trade"].net_r for p in executed])
    exits = pd.Series([p["trade"].exit_reason for p in executed]).value_counts().to_dict()
    targets = [p["trade"] for p in executed if p["trade"].exit_reason == "target"]
    box_pct = np.array([p["trade"].box_height_pct for p in executed])

    print("\n=== 策略 V3 ===")
    print(f"成交 {len(rs)} 笔 | 胜率 {(rs > 0).mean():.1%} | 期望 {rs.mean():+.3f}R")
    print(f"期末权益 {equity:,.0f} | 收益 {equity / cfg.initial_capital - 1:+.1%} | 最大回撤 {dd:.1%}")
    print(f"离场 {exits} | 到达目标 {len(targets)} 笔 ({len(targets)/max(len(rs),1):.1%})")
    print(f"箱体高度中位 {np.median(box_pct):.1%} | R 距离中位 "
          f"{np.median([ (t.stop-t.entry)/t.entry for p in executed for t in [p['trade']] ]):.1%}")
    print(f"成本 手续费 {np.mean([p['trade'].fee_r for p in executed]):.3f}R "
          f"资金费 {np.mean([p['trade'].funding_r for p in executed]):+.3f}R")

    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    pd.DataFrame([t.__dict__ for t in trades]).to_csv(out / "v3_trades.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
