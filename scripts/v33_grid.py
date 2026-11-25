"""V3.3 网格：目标倍数 × 止损倍数 × 涨幅上限，目标是把盈亏比从 1.05 拉起来。"""
from __future__ import annotations

import itertools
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

GRID = list(itertools.product([1.2, 1.5, 2.0], [1.20, 1.15], [0.0, 5.0]))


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
    print(f"panel {len(panel)} | 组合 {len(GRID)}", flush=True)
    fcache: dict[str, pd.Series] = {}

    def fund(sym: str) -> pd.Series:
        if sym not in fcache:
            try:
                fcache[sym] = store.funding(sym, base.start, base.end)
            except Exception:  # noqa: BLE001
                fcache[sym] = pd.Series(dtype="float64")
        return fcache[sym]

    rows = []
    for tm, sm, cap in GRID:
        cfg = replace(base, v3_target_mult=tm, v3_stop_mult=sm, v3_max_pump_ratio=cap)
        trades = []
        for s, df in panel.items():
            tr, _ = detect_v3(df, s, cfg)
            for t in tr:
                fs = fund(s)
                D = t.stop - t.entry
                if len(fs) and D > 0:
                    m = (fs.index > t.ts_entry) & (fs.index <= t.exit_ts)
                    f = float(fs[m].sum()) * t.entry / D
                    t.funding_r = f
                    t.net_r = t.gross_r - t.fee_r + f
            trades.extend(tr)
        if not trades:
            continue
        equity, dd, executed = run_portfolio(trades, cfg, None, panel)
        rs = np.array([p["trade"].net_r for p in executed])
        if len(rs) < 20:
            continue
        w, l = rs[rs > 0], rs[rs <= 0]
        rows.append({
            "target_mult": tm, "stop_mult": sm, "pump_cap": cap or "-",
            "trades": len(rs), "win": round(float((rs > 0).mean()), 3),
            "exp_r": round(float(rs.mean()), 3),
            "payoff": round(float(w.mean() / abs(l.mean())), 2) if len(w) and len(l) else 0,
            "ret": round(equity / cfg.initial_capital - 1, 2),
            "dd": round(dd, 2),
        })
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows).sort_values("exp_r", ascending=False)
    print()
    print(df.to_string(index=False))
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "v33_grid.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
