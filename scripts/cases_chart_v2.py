"""V2 信号 + V1 单档入场 + V1 离场：5 盈 5 亏的 K 线演示。

数据来源：先跑 `python scripts/run_v2.py --exit v1 --entry single` 生成 out/v2_trades.csv。
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from dtbacktest import store
from dtbacktest.config import Config
from dtbacktest.strategy_v2 import detect_v2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases_chart import OUT, draw_case  # noqa: E402


def pick(df: pd.DataFrame, n: int, win: bool) -> pd.DataFrame:
    pool = df[df.exit_reason == "tp"] if win else df[df.exit_reason == "stop"]
    pool = pool.sort_values("net_r", ascending=not win)
    if pool.empty:
        return pool
    idx = [int(round(k * (len(pool) - 1) / (n - 1))) for k in range(n)]
    return pool.iloc[sorted(set(idx))]


def main() -> int:
    cfg = replace(Config(), v2_exit_mode="v1", v2_entry_style="single")
    df = pd.read_csv(store.ROOT / "out" / "v2_trades.csv", parse_dates=["ts_entry", "exit_ts"])
    cases = pd.concat([pick(df, 5, True), pick(df, 5, False)])
    print(f"选中 {len(cases)} 个案例")

    traces: dict[str, list] = {}
    for _, r in cases.iterrows():
        if r.symbol not in traces:
            bars = store.ensure(r.symbol, cfg.start, cfg.end).set_index("ts")
            tr: list = []
            detect_v2(bars, r.symbol, cfg, trace=tr)
            traces[r.symbol] = tr

    for i, (_, r) in enumerate(cases.iterrows(), start=1):
        row = pd.Series({
            "symbol": r.symbol,
            "ts_entry": r.ts_entry,
            "ts_exit": r.exit_ts,
            "exit_reason": r.exit_reason,
            "entry_ref": r.entry,
            "p_high": r.p_high,
            "stop": r.stop,
            "tp": r.entry - 5 * (r.stop - r.entry),
            "lots": 1,
            "q": 200.0 / max(r.stop - r.entry, 1e-12),
            "net_r": r.net_r,
            "exit_price": r.exit_price,
            "bars_held": int(r.holding_hours / 4),
        })
        p = draw_case(row, cfg, i, trace=traces[r.symbol])
        print(f"  {p.name}  {r.exit_reason:<5} {r.net_r:+.2f}R")
    print(f"输出目录 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
