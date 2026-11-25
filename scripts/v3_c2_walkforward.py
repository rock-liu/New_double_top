"""C2 的样本内外切分：IS 2022-11~2024-12，OOS 2025-01~2026-10。"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from dtbacktest import montecarlo, store, universe
from dtbacktest.config import Config
from dtbacktest.strategy_v3 import detect_v3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v2 import run_portfolio  # noqa: E402

IS = ("2022-11-01", "2024-12-31")
OOS = ("2025-01-01", "2026-10-31")


def main() -> int:
    cfg = replace(Config(), double_mult=1.5)
    panel = {}
    for s in universe.select_universe(store.list_symbols()):
        try:
            df = store.ensure(s, cfg.start, cfg.end)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= 200:
            panel[s] = df.set_index("ts")

    trades, cache = [], {}
    for s, df in panel.items():
        tr, _ = detect_v3(df, s, cfg)
        tr = [t for t in tr if t.qv24 >= 5e7]
        if not tr:
            continue
        try:
            fs = cache[s] = store.funding(s, cfg.start, cfg.end)
        except Exception:  # noqa: BLE001
            fs = pd.Series(dtype="float64")
        for t in tr:
            D = t.stop - t.entry
            if len(fs) and D > 0:
                m = (fs.index > t.ts_entry) & (fs.index <= t.exit_ts)
                f = float(fs[m].sum()) * t.entry / D
                t.funding_r = f
                t.net_r = t.gross_r - t.fee_r + f
        trades.extend(tr)
    print(f"C2 全样本 {len(trades)} 笔", flush=True)

    for name, (lo, hi) in (("IS 2022-11~2024-12", IS), ("OOS 2025-01~2026-10", OOS)):
        sub = [t for t in trades if pd.Timestamp(lo, tz="UTC") <= t.ts_entry <= pd.Timestamp(hi, tz="UTC")]
        if not sub:
            print(f"{name}: 无成交")
            continue
        equity, dd, executed = run_portfolio(sub, cfg, None, panel)
        rs = np.array([p["trade"].net_r for p in executed])
        se = rs.std(ddof=1) / np.sqrt(len(rs))
        print(f"\n{name}: {len(rs)} 笔 | 胜率 {(rs>0).mean():.1%} | 期望 {rs.mean():+.3f}R "
              f"(±{1.96*se:.2f}) | 收益 {equity/cfg.initial_capital-1:+.1%} | 回撤 {dd:.1%}", flush=True)
        order = np.argsort([p["trade"].exit_ts for p in executed])
        ts = pd.Series([p["trade"].exit_ts for p in executed]).sort_values().reset_index(drop=True)
        r = rs[order]
        gaps = ts.diff().dt.total_seconds().fillna(0).to_numpy() / 86400.0
        res = montecarlo.simulate(cfg, r, gaps, n_paths=10000, seed=42)
        m = montecarlo.metrics(res)
        ci = montecarlo.bootstrap_median_ci(cfg, r, gaps, n_boot=200, n_paths=2000, seed=42)
        print(f"  MC 中位 {m['median_final']/1e4:.2f}x | PoP {m['pop']:.1%} | 破产 {m['ruin']:.1%} "
              f"| 平均回撤 {m['avg_dd_pct']:.1%} | 中位95%CI {ci['lo']/1e4:.2f}x~{ci['hi']/1e4:.2f}x", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
