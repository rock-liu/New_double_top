"""跑策略 V2（docs/strategy-v2.md）并与 v1 对比。

15m 数据与资金费率都按"用到才拉"：先用 4H 跑一遍拿到成交时点，再只为这些窗口补 15m / funding，
最后带 15m 重算离场。避免为 818 个币下载 12GB 的 15m 月档。

用法：python scripts/run_v2.py [--symbols N]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from dtbacktest import store, universe
from dtbacktest.config import Config
from dtbacktest.strategy_v2 import detect_v2

BJ = "Asia/Shanghai"


def run_portfolio(trades, cfg, table, panel):
    trades = sorted(trades, key=lambda t: t.ts_entry)
    equity = cfg.initial_capital
    peak = equity
    worst_dd = 0.0
    worst_dd_pct = 0.0
    open_pos = {}
    executed = []
    day = None
    day_start = equity
    day_pnl = 0.0
    consec = 0
    halted = False
    base = universe.top_mcap_by_quarter(universe.load_mcap_table())

    for t in trades:
        d = t.ts_entry.tz_convert(BJ).date()
        if d != day:
            day, day_start, day_pnl, consec, halted = d, equity, 0.0, 0, False

        for sym in [s for s, p in open_pos.items() if p["exit_ts"] <= t.ts_entry]:
            p = open_pos.pop(sym)
            equity += p["pnl"]
            day_pnl += p["pnl"]
            consec = consec + 1 if p["pnl"] < 0 else 0
            peak = max(peak, equity)
            worst_dd = min(worst_dd, equity - peak)
            if peak > 0:
                worst_dd_pct = min(worst_dd_pct, (equity - peak) / peak)
            executed.append(p)

        if halted or equity <= cfg.ruin_equity:
            continue
        if day_start > 0 and day_pnl <= -cfg.daily_loss_limit * day_start:
            halted = True
            continue
        if consec >= cfg.max_consecutive_losses:
            halted = True
            continue
        if len(open_pos) >= cfg.max_positions:
            continue
        if universe.base_asset(t.symbol) in universe.excluded_bases(t.ts_entry, base):
            continue

        risk = cfg.risk_amount(equity)
        pnl = t.net_r * risk
        open_pos[t.symbol] = {"trade": t, "risk": risk, "pnl": pnl, "exit_ts": t.exit_ts}

    for sym in list(open_pos):
        p = open_pos.pop(sym)
        equity += p["pnl"]
        executed.append(p)

    return equity, worst_dd_pct, executed


def months_of(t0: pd.Timestamp, t1: pd.Timestamp) -> list[str]:
    """覆盖 [t0, t1] 的月份列表，形如 '2024-03'。只取真正用得到的月，别按整段跨度下。"""
    return [str(p) for p in pd.period_range(t0, t1, freq="M")]


def fetch_window(s: str, trades, cfg):
    """只为这些成交的持仓窗口补 15m 与资金费。"""
    months: set[str] = set()
    for t in trades:
        months |= set(months_of(t.ts_entry, min(t.ts_entry + pd.Timedelta(days=30),
                                              pd.Timestamp("2026-11-01", tz="UTC"))))
    try:
        bars15 = store.ensure(s, cfg.start, cfg.end, months=sorted(months), interval="15m")
    except Exception:  # noqa: BLE001
        bars15 = None
    t0 = min(t.ts_entry for t in trades) - pd.Timedelta(days=3)
    t1 = max(t.exit_ts for t in trades) + pd.Timedelta(days=1)
    try:
        fund = store.funding(s, t0.strftime("%Y-%m-%d"), t1.strftime("%Y-%m-%d"))
    except Exception:  # noqa: BLE001
        fund = None
    return bars15, fund


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=0)
    ap.add_argument("--exit", dest="exit_mode", default="dea", choices=["dea", "v1"])
    ap.add_argument("--entry", dest="entry_style", default="single", choices=["single", "two_lot"])
    args = ap.parse_args(argv)
    cfg = replace(Config(), v2_exit_mode=args.exit_mode, v2_entry_style=args.entry_style)
    symbols = universe.select_universe(store.list_symbols())
    if args.symbols:
        symbols = universe.probe_sample(symbols, args.symbols)
    panel = {}
    for s in symbols:
        try:
            df = store.ensure(s, cfg.start, cfg.end)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= 200:
            panel[s] = df.set_index("ts")
    print(f"panel {len(panel)} symbols", flush=True)

    # pass 1：只用 4H 拿成交时点
    pass1 = {}
    for s, df in panel.items():
        tr, _ = detect_v2(df, s, cfg)
        if tr:
            pass1[s] = tr
    print(f"pass1 有成交的标的 {len(pass1)} 个，成交 {sum(len(v) for v in pass1.values())} 笔", flush=True)

    # 只为需要的窗口补 15m 与资金费（并发，否则 300 个币串行要半小时）
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        s, trs = item
        if cfg.v2_exit_mode == "v1":
            bars15 = None
        else:
            bars15, _f = fetch_window(s, trs, cfg)
        try:
            fund = store.funding(s, (min(t.ts_entry for t in trs) - pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
                                 (max(t.exit_ts for t in trs) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
        except Exception:  # noqa: BLE001
            fund = None
        tr2, _st = detect_v2(panel[s], s, cfg,
                             intraday=bars15.set_index("ts") if bars15 is not None and len(bars15) else None,
                             funding=fund if fund is not None and len(fund) else None)
        return tr2

    all_trades = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for tr2 in pool.map(one, list(pass1.items())):
            all_trades.extend(tr2)
    print(f"pass2 成交 {len(all_trades)} 笔", flush=True)

    equity, dd, executed = run_portfolio(all_trades, cfg, None, panel)
    rs = np.array([p["trade"].net_r for p in executed])
    exits = pd.Series([p["trade"].exit_reason for p in executed]).value_counts().to_dict()
    fund_r = np.array([p["trade"].funding_r for p in executed])
    fee_r = np.array([p["trade"].fee_r for p in executed])
    hours = np.array([p["trade"].holding_hours for p in executed])

    print("\n=== 策略 V2 结果 ===")
    print(f"成交 {len(rs)} 笔 | 胜率 {(rs > 0).mean():.1%} | 期望 {rs.mean():+.3f}R")
    print(f"期末权益 {equity:,.0f} | 收益 {equity / cfg.initial_capital - 1:+.1%} | 最大回撤 {dd:.1%}")
    print(f"离场构成 {exits}")
    print(f"成本：手续费 {fee_r.mean():.3f}R/笔，资金费 {fund_r.mean():+.3f}R/笔")
    print(f"平均持仓 {hours.mean():.1f} 小时（中位 {np.median(hours):.1f}）")
    print(f"止损分布：超 1R 的比例 {(rs < -1).mean():.1%}，最差 {rs.min():+.2f}R")

    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    pd.DataFrame([t.__dict__ for t in all_trades]).to_csv(out / "v2_trades.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
