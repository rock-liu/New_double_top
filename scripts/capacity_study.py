"""容量与流动性：放开并发能否补齐 1000 笔；0.41x 名义在真实盘口里吃不吃得到。

用法：python scripts/capacity_study.py
"""
from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from dtbacktest import montecarlo, store, universe
from dtbacktest.config import Config
from dtbacktest.engine import run_backtest
from dtbacktest.signals import detect_trades


def main() -> int:
    base = Config()
    symbols = universe.select_universe(store.list_symbols())
    panel = {}
    for sym in symbols:
        try:
            df = store.ensure(sym, base.start, base.end)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= 200:
            panel[sym] = df.set_index("ts")
    table = universe.top_mcap_by_quarter(universe.load_mcap_table())
    filters = store.load_filters()
    print(f"panel {len(panel)} symbols", flush=True)

    cands = {s: detect_trades(df, s, base)[0] for s, df in panel.items()}
    total = sum(len(v) for v in cands.values())
    print(f"候选交易 {total} 笔", flush=True)

    print(f"\n{'max_pos':>8}{'trades':>8}{'win':>7}{'expR':>8}{'ret':>9}{'dd':>8}{'rej_cap':>9}{'rej_halt':>9}")
    rows = []
    for mp in (5, 8, 10, 20, 10**6):
        cfg = replace(base, max_positions=mp)
        bt = run_backtest(cfg, panel, cands, mcap_table=table, filters=filters)
        s = bt.summary()
        rows.append({
            "max_positions": mp if mp < 10**6 else "inf",
            "trades": s["trades"], "win": round(s["win_rate"], 3),
            "exp_r": round(s["expectancy_r"], 3), "ret": round(s["total_return"], 3),
            "dd": round(s["max_dd_pct"], 3),
            "rej_capacity": s["rejections"]["capacity"],
            "rej_halted": s["rejections"]["halted"],
        })
        print(f"{rows[-1]['max_positions']!s:>8}{s['trades']:>8}{s['win_rate']:>7.1%}"
              f"{s['expectancy_r']:>+8.3f}{s['total_return']:>+9.1%}{s['max_dd_pct']:>8.1%}"
              f"{s['rejections']['capacity']:>9}{s['rejections']['halted']:>9}", flush=True)

    df = pd.DataFrame(rows)
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "capacity.csv", index=False)

    # ---- 用默认并发做蒙特卡洛，并做盘口容量审计 ----
    bt = run_backtest(base, panel, cands, mcap_table=table, filters=filters)
    r = pd.DataFrame([{"ts": t.ts_exit, "r": t.net_r} for t in bt.trades]).sort_values("ts")
    gaps = r["ts"].diff().dt.total_seconds().fillna(0).to_numpy() / 86400.0
    mc = montecarlo.simulate(base, r["r"].to_numpy(), gaps, n_paths=base.mc_paths, seed=base.seed)
    m = montecarlo.metrics(mc)

    # 参与率 = 下单名义 / 入场那根 4H K 线的成交额
    parts, notionals = [], []
    for t in bt.trades:
        df_sym = panel.get(t.symbol)
        if df_sym is None:
            continue
        qv = float(df_sym["quote_volume"].get(t.ts_entry, np.nan))
        q = t.q * t.entry_ref
        notionals.append(q)
        if np.isfinite(qv) and qv > 0:
            parts.append(q / qv)
    parts_arr = np.array(parts)

    print("\n=== 默认并发（5 仓）的蒙特卡洛与盘口审计 ===")
    print(f"成交 {m['trades_per_path']} 笔 | 期望 {m['avg_ret']:+.1%} | PoP {m['pop']:.1%} | "
          f"破产 {m['ruin']:.1%} | 平均回撤 {m['avg_dd_pct']:.1%}")
    print(f"单笔名义：中位 {np.median(notionals):,.0f} U，最大 {np.max(notionals):,.0f} U")
    print(f"参与率（名义/当根成交额）：中位 {np.median(parts_arr):.4%}，"
          f"P95 {np.percentile(parts_arr, 95):.2%}，最大 {parts_arr.max():.2%}")
    for th in (0.01, 0.05, 0.10):
        print(f"  参与率 > {th:.0%} 的成交：{int((parts_arr > th).sum())} 笔 "
              f"({(parts_arr > th).mean():.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
