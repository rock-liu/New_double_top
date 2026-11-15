"""D13 的敏感点：观察池"无时限"是不是把成交密度压死了？

对同一批标的，比较 state_timeout_bars ∈ {0（无时限）, 500, 1000, 2000} 时的
候选数、成交数与每币每年密度。
"""
from __future__ import annotations

import sys
from dataclasses import replace

from dtbacktest import store, universe
from dtbacktest.config import Config
from dtbacktest.engine import run_backtest
from dtbacktest.signals import detect_trades


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    n = int(argv[0]) if argv else 115
    base = Config()
    symbols = universe.select_universe(store.list_symbols())
    symbols = universe.probe_sample(symbols, n)
    table = universe.top_mcap_by_quarter(universe.load_mcap_table())

    panel = {}
    for sym in symbols:
        try:
            df = store.ensure(sym, base.start, base.end)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= 200:
            panel[sym] = df.set_index("ts")
    coin_years = sum(len(df) * 4 / 24 / 365 for df in panel.values())
    print(f"panel {len(panel)} symbols, {coin_years:.0f} coin-years", flush=True)

    print(f"{'timeout':>8}{'cands':>8}{'exec':>7}{'cand/cy':>9}{'exec/cy':>9}{'win':>7}{'expR':>8}{'ret':>8}{'dd':>8}")
    for timeout in (0, 500, 1000, 2000):
        cfg = replace(base, state_timeout_bars=timeout)
        cands = {}
        for sym, df in panel.items():
            trades, _ = detect_trades(df, sym, cfg)
            cands[sym] = trades
        total = sum(len(v) for v in cands.values())
        bt = run_backtest(cfg, panel, cands, mcap_table=table)
        s = bt.summary()
        print(f"{timeout:>8}{total:>8}{s['trades']:>7}{total / coin_years:>9.3f}"
              f"{s['trades'] / coin_years:>9.3f}{s['win_rate']:>7.1%}"
              f"{s['expectancy_r']:>+8.3f}{s['total_return']:>+8.1%}{s['max_dd_pct']:>8.1%}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
