"""Walk-forward：把样本切成"样本内（2022-11～2024-12）"与"样本外（2025-01～2026-10）"。

我们从来没在参数上做过拟合，所以这里检验的不是"调参有没有过拟合"，而是两件更实在的事：

1. **时间稳定性**：同一个默认参数，在两段行情里期望是否同号、量级是否接近。
2. **参数选择会不会自欺**：在 9 组参数里挑"样本内最好"的那组，看它在样本外还剩多少；
   同时算 IS/OOS 期望的秩相关——如果调参真有信息，秩相关应显著为正。

用法：python scripts/walkforward.py
输出：out/walkforward.csv + 终端表
"""
from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from dtbacktest import store, universe
from dtbacktest.config import Config
from dtbacktest.engine import run_backtest
from dtbacktest.signals import detect_trades

IS = ("2022-11-01", "2024-12-31")
OOS = ("2025-01-01", "2026-10-31")


def stats_for(bt) -> dict:
    s = bt.summary()
    return {
        "trades": s["trades"],
        "win": round(s["win_rate"], 3),
        "exp_r": round(s["expectancy_r"], 3),
        "ret": round(s["total_return"], 3),
        "dd": round(s["max_dd_pct"], 3),
    }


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

    def run(cfg: Config, cands) -> dict:
        out = {}
        for name, (lo, hi) in (("IS", IS), ("OOS", OOS)):
            sub = {
                s: [t for t in v if pd.Timestamp(lo, tz="UTC") <= t.ts_entry <= pd.Timestamp(hi, tz="UTC")]
                for s, v in cands.items()
            }
            sub = {s: v for s, v in sub.items() if v}
            if not sub:
                out[name] = {"trades": 0, "win": 0.0, "exp_r": 0.0, "ret": 0.0, "dd": 0.0}
                continue
            bt = run_backtest(replace(cfg, start=lo, end=hi), panel, sub,
                              mcap_table=table, filters=filters)
            out[name] = stats_for(bt)
        return out

    rows = []
    grid = [(m, b) for m in (0.15, 0.20, 0.30) for b in (0.0, 0.01, 0.02)]
    for momentum, buffer in grid:
        cfg = replace(base, momentum_ratio=momentum, stop_buffer=buffer)
        cands = {s: detect_trades(df, s, cfg)[0] for s, df in panel.items()}
        res = run(cfg, cands)
        rows.append({
            "momentum": momentum,
            "stop_buffer": buffer,
            "IS_trades": res["IS"]["trades"], "IS_exp": res["IS"]["exp_r"],
            "IS_win": res["IS"]["win"], "IS_ret": res["IS"]["ret"],
            "OOS_trades": res["OOS"]["trades"], "OOS_exp": res["OOS"]["exp_r"],
            "OOS_win": res["OOS"]["win"], "OOS_ret": res["OOS"]["ret"],
        })
        print(f"  momentum={momentum:.2f} buffer={buffer:.2f}  "
              f"IS {res['IS']['trades']:>4}笔 {res['IS']['exp_r']:+.3f}R   "
              f"OOS {res['OOS']['trades']:>4}笔 {res['OOS']['exp_r']:+.3f}R", flush=True)

    df = pd.DataFrame(rows)
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "walkforward.csv", index=False)

    print()
    print(df.to_string(index=False))
    rho = float(np.corrcoef(df["IS_exp"].rank(), df["OOS_exp"].rank())[0, 1])
    best = df.loc[df["IS_exp"].idxmax()]
    print(f"\nIS/OOS 期望的 Spearman 秩相关：{rho:+.2f}")
    print(f"样本内最优：momentum={best['momentum']:.2f} buffer={best['stop_buffer']:.2f} "
          f"→ IS {best['IS_exp']:+.3f}R，OOS {best['OOS_exp']:+.3f}R")
    print(f"默认参数：IS {df.iloc[4]['IS_exp']:+.3f}R，OOS {df.iloc[4]['OOS_exp']:+.3f}R")

    # 逐季度稳定性（默认参数）
    cfg = base
    cands = {s: detect_trades(d, s, cfg)[0] for s, d in panel.items()}
    allts = [t for v in cands.values() for t in v]
    q = pd.Series([t.ts_entry.tz_convert("Asia/Shanghai").to_period("Q").astype(str) for t in allts])
    rr = pd.Series([t.gross_r for t in allts])
    tbl = pd.DataFrame({"q": q, "r": rr}).groupby("q")["r"].agg(["count", "mean", "sum"]).round(3)
    print("\n逐季期望 R（默认参数，未含成本）：")
    print(tbl.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
