"""对比三种"第二峰"定义（全池 818 标的）。

A 现状：收盘 >= 98% 首峰（无上限）
B 不高于首峰：收盘 in [98%, 100%] 首峰
C 首峰 ±5% 带内：收盘 in [95%, 105%] 首峰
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


def main() -> int:
    base = Config()
    symbols = universe.select_universe(store.list_symbols())
    panel = {}
    for s in symbols:
        try:
            df = store.ensure(s, base.start, base.end)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= 200:
            panel[s] = df.set_index("ts")
    print(f"panel {len(panel)}", flush=True)

    fund_cache: dict[str, pd.Series] = {}

    def funding_for(sym: str) -> pd.Series:
        if sym not in fund_cache:
            try:
                fund_cache[sym] = store.funding(sym, base.start, base.end)
            except Exception:  # noqa: BLE001
                fund_cache[sym] = pd.Series(dtype="float64")
        return fund_cache[sym]

    variants = {
        "A 现状 98%+无上限": dict(v3_touch_frac=0.98, v3_peak_high=99.0),
        "B 不高于首峰": dict(v3_touch_frac=0.98, v3_peak_high=1.00),
        "C 首峰±5%": dict(v3_touch_frac=0.95, v3_peak_high=1.05),
    }
    rows = []
    for name, kw in variants.items():
        cfg = replace(base, **kw)
        trades = []
        for s, df in panel.items():
            tr, _ = detect_v3(df, s, cfg)
            trades.extend(tr)
        for t in trades:
            fs = funding_for(t.symbol)
            D = t.stop - t.entry
            if len(fs) and D > 0:
                mask = (fs.index > t.ts_entry) & (fs.index <= t.exit_ts)
                f = float(fs[mask].sum()) * t.entry / D
                t.funding_r = f
                t.net_r = t.gross_r - t.fee_r + f
        equity, dd, executed = run_portfolio(trades, cfg, None, panel)
        rs = np.array([p["trade"].net_r for p in executed])
        exits = pd.Series([p["trade"].exit_reason for p in executed]).value_counts().to_dict()
        rows.append({
            "variant": name,
            "trades": len(rs),
            "win": round(float((rs > 0).mean()), 3),
            "exp_r": round(float(rs.mean()), 3),
            "ret": round(equity / cfg.initial_capital - 1, 3),
            "dd": round(dd, 3),
            "target_rate": round(len([x for x in executed if x["trade"].exit_reason == "target"]) / max(len(rs), 1), 3),
            "stops": exits.get("stop", 0),
        })
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    print()
    print(df.to_string(index=False))
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "v3_peak_study.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
