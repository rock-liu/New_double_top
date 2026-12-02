"""V3.5 第一步：179 笔交易的 MAE/MFE 与风险阈值深度审计。

信号仍来自 V3.4（4H 收盘确认），盘中路径用 **15m** K 线重建（1M 数据量约 2.7GB，
按 `docs/strategy-v3.5-plan.md` 的记录作为替代口径，并在报告里标注）。

输出：runs/v3.5/audit_trades.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dtbacktest import store

ROOT = store.ROOT
OUT = ROOT / "runs" / "v3.5"


def months_between(t0: pd.Timestamp, t1: pd.Timestamp) -> list[str]:
    return [str(p) for p in pd.period_range(t0 - pd.Timedelta(days=3), t1 + pd.Timedelta(days=3), freq="M")]


def audit_one(row) -> dict:
    sym = row.symbol
    t0 = pd.Timestamp(row.ts_entry)
    t1 = pd.Timestamp(row.exit_ts)
    if t1 <= t0:
        t1 = t0 + pd.Timedelta(hours=4)
    try:
        bars = store.ensure(sym, (t0 - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                            (t1 + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
                            months=months_between(t0, t1), interval="15m")
    except Exception:  # noqa: BLE001
        return {"symbol": sym, "ts_entry": t0, "status": "no_15m"}
    if bars is None or not len(bars):
        return {"symbol": sym, "ts_entry": t0, "status": "no_15m"}

    # exit_ts 是 4H 开盘时间；止损按该根收盘价成交，所以窗口要延到该根结束
    seg = bars[(bars.ts >= t0) & (bars.ts < t1 + pd.Timedelta(hours=4, minutes=1))]
    if not len(seg):
        return {"symbol": sym, "ts_entry": t0, "status": "empty_window"}

    entry = float(row.entry)
    stop = float(row.stop)
    D = stop - entry
    if D <= 0:
        return {"symbol": sym, "ts_entry": t0, "status": "bad_R"}

    adverse = (seg.high.max() - entry) / D          # 空头：价格上涨为不利
    favorable = (entry - seg.low.min()) / D         # 价格下跌为有利
    mae_pct = (seg.high.max() - entry) / entry
    mfe_pct = (entry - seg.low.min()) / entry

    out = {
        "symbol": sym, "ts_entry": t0, "ts_exit": t1, "status": "ok",
        "net_r": float(row.net_r), "exit_reason": row.exit_reason,
        "mae_r": float(adverse), "mfe_r": float(favorable),
        "mae_pct": float(mae_pct), "mfe_pct": float(mfe_pct),
        "hold_hours": (t1 - t0).total_seconds() / 3600.0,
    }
    for th in (1.0, 1.25, 1.5, 2.0):
        hit = seg[((seg.high - entry) / D) >= th]
        out[f"hit_{th}R"] = bool(len(hit))
        out[f"t_hit_{th}R"] = float((hit.ts.iloc[0] - t0).total_seconds() / 3600.0) if len(hit) else np.nan
    return out


def main() -> int:
    src = OUT / "A0_baseline_trades.csv"
    df = pd.read_csv(src)
    print(f"审计 {len(df)} 笔", flush=True)
    rows = []
    for i, r in enumerate(df.itertuples(index=False), 1):
        rows.append(audit_one(r))
        if i % 30 == 0:
            print(f"  ...{i}/{len(df)}", flush=True)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "audit_trades.csv", index=False)

    ok = out[out.status == "ok"]
    print(f"\n完成 {len(ok)}/{len(df)} 笔（缺 15m 数据 {int((out.status != 'ok').sum())} 笔）")
    if len(ok):
        win = ok[ok.net_r > 0]
        lose = ok[ok.net_r <= 0]
        print(f"MAE 中位：盈利 {win.mae_r.median():.2f}R / 亏损 {lose.mae_r.median():.2f}R")
        print(f"MFE 中位：盈利 {win.mfe_r.median():.2f}R / 亏损 {lose.mfe_r.median():.2f}R")
        for th in (1.0, 1.25, 1.5, 2.0):
            col = f"hit_{th}R"
            print(f"曾触及 {th}R：{ok[col].mean():.1%}（{int(ok[col].sum())} 笔）")
        for th in (1.25, 1.5, 2.0):
            col = f"hit_{th}R"
            salvaged = ok[(ok[col]) & (ok.net_r > 0)]
            if len(salvaged):
                print(f"触及 {th}R 但最终盈利：{len(salvaged)} 笔，合计 {salvaged.net_r.sum():+.1f}R")
    return 0


if __name__ == "__main__":
    sys.exit(main())
