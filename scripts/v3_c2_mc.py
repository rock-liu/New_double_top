"""对 V3-C2（翻倍阈值1.5x + 成交额≥5000万）跑蒙特卡洛。"""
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
            fs = cache.setdefault(s, store.funding(s, cfg.start, cfg.end))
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

    equity, dd, executed = run_portfolio(trades, cfg, None, panel)
    rs = np.array([p["trade"].net_r for p in executed])
    print(f"回测：{len(rs)} 笔 | 胜率 {(rs>0).mean():.1%} | 期望 {rs.mean():+.3f}R "
          f"| 收益 {equity/cfg.initial_capital-1:+.1%} | 回撤 {dd:.1%}")

    ts = pd.Series([p["trade"].exit_ts for p in executed]).sort_values()
    r = pd.Series(rs[np.argsort([p["trade"].exit_ts for p in executed])])
    gaps = ts.reset_index(drop=True).diff().dt.total_seconds().fillna(0).to_numpy() / 86400.0
    for method in ("iid", "block"):
        res = montecarlo.simulate(cfg, r.to_numpy(), gaps, n_paths=10000, method=method, seed=42)
        m = montecarlo.metrics(res)
        print(f"MC[{method}] 中位 {m['median_final']:,.0f} ({m['median_final']/1e4:.1f}x) "
              f"| PoP {m['pop']:.1%} | 破产 {m['ruin']:.1%} | 平均回撤 {m['avg_dd_pct']:.1%} "
              f"| 最差 {m['worst_final']:,.0f}")
    ci = montecarlo.bootstrap_median_ci(cfg, r.to_numpy(), gaps, n_boot=200, n_paths=2000, seed=42)
    print(f"中位数 95% CI: {ci['lo']/1e4:.1f}x ~ {ci['hi']/1e4:.1f}x")
    out = store.ROOT / "out"
    pd.DataFrame([t.__dict__ for t in trades]).to_csv(out / "v3_c2_trades.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
