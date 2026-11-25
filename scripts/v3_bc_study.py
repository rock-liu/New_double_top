"""B/C 两组验证：

B 只做流动性好的标的（入场时 24h 成交额下限）
C 放大样本（条件1 的翻倍阈值 2.0 → 1.5）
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

VARIANTS = [
    ("0 基准", {}, 0.0),
    ("B1 成交额>=5000万", {}, 5e7),
    ("B2 成交额>=2亿", {}, 2e8),
    ("C1 翻倍阈值1.5x", {"double_mult": 1.5}, 0.0),
    ("C2 1.5x + 成交额5000万", {"double_mult": 1.5}, 5e7),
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
    for name, kw, min_qv in VARIANTS:
        cfg = replace(base, **kw)
        trades = []
        for s, df in panel.items():
            tr, _ = detect_v3(df, s, cfg)
            if min_qv:
                tr = [t for t in tr if t.qv24 >= min_qv]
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
            rows.append({"variant": name, "trades": 0})
            print(rows[-1], flush=True)
            continue
        w, l = rs[rs > 0], rs[rs <= 0]
        se = rs.std(ddof=1) / np.sqrt(len(rs))
        rows.append({
            "variant": name, "trades": len(rs),
            "win": round(float((rs > 0).mean()), 3),
            "exp_r": round(float(rs.mean()), 3),
            "ci95": f"±{1.96*se:.2f}",
            "payoff": round(float(w.mean() / abs(l.mean())), 2) if len(w) and len(l) else 0,
            "ret": round(equity / cfg.initial_capital - 1, 3),
            "dd": round(dd, 3),
            "cond1": sum(1 for _ in trades),
        })
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    print()
    print(df.to_string(index=False))
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "v3_bc_study.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
