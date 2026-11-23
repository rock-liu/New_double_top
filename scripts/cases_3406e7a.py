"""在 3406e7a（wip(v2) 骨架）的状态下，画 10 个盈利 + 10 个亏损的 K 线示意。

用 git 里那个版本的 strategy_v2.py（dtbacktest/_v2_old.py），不改变当前 HEAD 的代码。
注意：该提交自身带着两个已知 bug（15m 时间单位、成交当根偷看），图上会直接显形。
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from dtbacktest import _v2_old as old
from dtbacktest import store, universe
from dtbacktest.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases_chart import OUT, draw_case  # noqa: E402


def main() -> int:
    cfg = replace(Config())          # 3406e7a 时代的默认值（单档、DEA 止盈）
    symbols = universe.select_universe(store.list_symbols())
    panel = {}
    for s in symbols:
        try:
            df = store.ensure(s, cfg.start, cfg.end)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= 200:
            panel[s] = df.set_index("ts")
    print(f"panel {len(panel)}", flush=True)

    pass1 = {s: old.detect_v2(df, s, cfg)[0] for s, df in panel.items()}
    pass1 = {s: v for s, v in pass1.items() if v}
    print(f"pass1 {sum(len(v) for v in pass1.values())} 笔", flush=True)

    trades = []
    traces: dict[str, list] = {}
    for s, trs in pass1.items():
        t0 = min(t.ts_entry for t in trs) - pd.Timedelta(days=3)
        t1 = max(t.exit_ts for t in trs) + pd.Timedelta(days=2)
        try:
            b15 = store.ensure(s, cfg.start, cfg.end,
                               months=sorted({str(p) for p in pd.period_range(
                                   min(t.ts_entry for t in trs),
                                   min(t.ts_entry for t in trs) + pd.Timedelta(days=30), freq="M")}),
                               interval="15m")
        except Exception:  # noqa: BLE001
            b15 = None
        try:
            fund = store.funding(s, t0.strftime("%Y-%m-%d"), t1.strftime("%Y-%m-%d"))
        except Exception:  # noqa: BLE001
            fund = None
        tr, _st = old.detect_v2(panel[s], s, cfg,
                                intraday=b15.set_index("ts") if b15 is not None and len(b15) else None,
                                funding=fund if fund is not None and len(fund) else None)
        trades.extend(tr)
    print(f"总成交 {len(trades)} 笔", flush=True)
    if not trades:
        return 1

    df = pd.DataFrame([t.__dict__ for t in trades])
    wins = df[df.net_r > 0].sort_values("net_r", ascending=False)
    loses = df[df.net_r <= 0].sort_values("net_r")
    pick = lambda p, n: p.iloc[[int(round(k * (len(p) - 1) / (n - 1))) for k in range(n)]] if len(p) >= n else p  # noqa: E731
    cases = pd.concat([pick(wins, 10), pick(loses, 10)])
    print(f"选中 {len(cases)} 个案例（盈 {len(pick(wins,10))} / 亏 {len(pick(loses,10))}）", flush=True)

    for s in cases.symbol.unique():
        tr: list = []
        old.detect_v2(panel[s], s, cfg, trace=tr)
        traces[s] = tr

    OUT.mkdir(parents=True, exist_ok=True)
    for i, (_, r) in enumerate(cases.iterrows(), start=1):
        row = pd.Series({
            "symbol": r.symbol, "ts_entry": r.ts_entry, "ts_exit": r.exit_ts,
            "exit_reason": r.exit_reason, "entry_ref": r.entry, "p_high": r.p_high,
            "stop": r.stop, "tp": r.entry - 5 * (r.stop - r.entry), "lots": 1,
            "q": 200.0 / max(r.stop - r.entry, 1e-12), "net_r": r.net_r,
            "exit_price": r.exit_price, "bars_held": int(r.holding_hours / 4),
        })
        p = draw_case(row, cfg, i, trace=traces[r.symbol])
        print(f"  {p.name}  {r.exit_reason:<6} {r.net_r:+.3f}R  {r.holding_hours:.1f}h")
    print(f"输出 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
