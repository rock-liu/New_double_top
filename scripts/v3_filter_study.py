"""按编号依次叠加 V3 入场过滤，看每一步对期望的影响。

基准：v3.0-base（74 笔 / 36.5% / -0.116R）
1 第二峰成交量 <= 首峰 70%
5 回踩深度 >= 首峰 15%
3 两峰间隔 >= 10 根
"""
from __future__ import annotations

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

STEPS = [
    ("0 基准", {}),
    ("1 +量能70%", {"v3_vol_ratio": 0.70}),
    ("1+5 +回踩15%", {"v3_vol_ratio": 0.70, "v3_min_pullback": 0.15}),
    ("1+5+3 +峰间隔10", {"v3_vol_ratio": 0.70, "v3_min_pullback": 0.15, "v3_min_peak_gap": 10}),
]


def main() -> int:
    base = Config()
    panel = {}
    for s in universe.select_universe(store.list_symbols()):
        try:
            df = store.ensure(s, base.start, base.end)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= 200:
            panel[s] = df.set_index("ts")
    print(f"panel {len(panel)}", flush=True)
    cache: dict[str, pd.Series] = {}

    def fund(sym: str) -> pd.Series:
        if sym not in cache:
            try:
                cache[sym] = store.funding(sym, base.start, base.end)
            except Exception:  # noqa: BLE001
                cache[sym] = pd.Series(dtype="float64")
        return cache[sym]

    rows = []
    for name, kw in STEPS:
        cfg = replace(base, **kw)
        trades = []
        for s, df in panel.items():
            tr, _ = detect_v3(df, s, cfg)
            trades.extend(tr)
        for t in trades:
            fs = fund(t.symbol)
            D = t.stop - t.entry
            if len(fs) and D > 0:
                m = (fs.index > t.ts_entry) & (fs.index <= t.exit_ts)
                f = float(fs[m].sum()) * t.entry / D
                t.funding_r = f
                t.net_r = t.gross_r - t.fee_r + f
        equity, dd, executed = run_portfolio(trades, cfg, None, panel)
        rs = np.array([p["trade"].net_r for p in executed])
        if not len(rs):
            rows.append({"step": name, "trades": 0})
            continue
        w, l = rs[rs > 0], rs[rs <= 0]
        rows.append({
            "step": name, "trades": len(rs), "win": round(float((rs > 0).mean()), 3),
            "exp_r": round(float(rs.mean()), 3),
            "win_avg": round(float(w.mean()), 2) if len(w) else 0,
            "loss_avg": round(float(l.mean()), 2) if len(l) else 0,
            "payoff": round(float(w.mean() / abs(l.mean())), 2) if len(w) and len(l) else 0,
            "ret": round(equity / cfg.initial_capital - 1, 3), "dd": round(dd, 3),
        })
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    print()
    print(df.to_string(index=False))
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "v3_filter_study.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
