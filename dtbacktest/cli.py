"""命令行入口。子命令：probe（容量探针）、replay（单币逐 bar 回放）、backtest、report。"""
from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from . import store, universe
from .config import Config
from .signals import detect_trades


def _p(msg: str = "") -> None:
    print(msg, flush=True)


REGIMES = [
    ("bear_2022H2_2023", "2022-11-01", "2023-12-31"),
    ("bull_2024_2025", "2024-01-01", "2025-12-31"),
    ("correction_2026", "2026-01-01", "2026-10-31"),
]


def _panel(symbols: list[str], cfg: Config, workers: int = 12) -> dict[str, pd.DataFrame]:
    """并行补齐并读入面板。一次 ensure 同时负责"下载缺月 + 读缓存"，不重复列目录。"""
    from concurrent.futures import ThreadPoolExecutor

    def one(sym: str):
        try:
            df = store.ensure(sym, cfg.start, cfg.end)
        except Exception:  # noqa: BLE001
            return sym, None
        return sym, (df.set_index("ts") if len(df) >= 200 else None)

    out: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sym, df in pool.map(one, symbols):
            if df is not None:
                out[sym] = df
    return out


def _candidates(panel: dict[str, pd.DataFrame], cfg: Config):
    import warnings

    from .signals import detect_trades

    out, stats = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sym, df in panel.items():
            trades, st = detect_trades(df, sym, cfg)
            out[sym] = trades
            stats[sym] = st
    return out, stats


def cmd_fetch(args: argparse.Namespace) -> int:
    cfg = Config()
    start = args.start or cfg.start
    end = args.end or cfg.end
    symbols = universe.select_universe(store.list_symbols())
    if args.symbols:
        symbols = symbols[: args.symbols]
    _p(f"标的池 {len(symbols)} 个 USDT 永续，窗口 {start} → {end}")
    t0 = time.time()
    result = store.ensure_many(symbols, start, end, workers=args.workers)
    ok = sum(1 for v in result.values() if v.startswith("ok:"))
    bars = sum(int(v.split(":")[1]) for v in result.values() if v.startswith("ok:"))
    _p(f"完成 {ok}/{len(symbols)}，累计 {bars:,} 根 4h K 线，用时 {time.time() - t0:.1f}s")
    for sym, status in list(result.items())[:10]:
        _p(f"  {sym:<16} {status}")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    cfg = Config()
    start = args.start or cfg.start
    end = args.end or cfg.end
    symbols = universe.select_universe(store.list_symbols(), include_stocks=args.include_stocks)
    sample = universe.probe_sample(symbols, args.symbols)
    _p(f"标的池 {len(symbols)} 个，等距抽样 {len(sample)} 个，窗口 {start} → {end}")
    t0 = time.time()
    result = store.ensure_many(sample, start, end, workers=args.workers)
    ok = [s for s, v in result.items() if v.startswith("ok:")]
    _p(f"数据就绪 {len(ok)}/{len(sample)}，用时 {time.time() - t0:.1f}s")

    rows = []
    for sym in ok:
        bars = store.ensure(sym, start, end).set_index("ts")
        if len(bars) < 200:
            continue
        trades, stats = detect_trades(bars, sym, cfg)
        row = {"symbol": sym, "bars": len(bars), **stats.as_row()}
        executed = [t for t in trades if t.exit_reason != "open"]
        row["closed"] = len(executed)
        row["avg_r"] = sum(t.gross_r for t in executed) / len(executed) if executed else float("nan")
        row["years"] = len(bars) * 4 / 24 / 365
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("symbol")
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "probe.csv", index=False)

    _p("")
    _p(f"{'symbol':<16}{'bars':>6}{'cond1':>7}{'cond2':>7}{'c3cand':>8}{'c3pass':>8}{'trade':>7}{'avgR':>8}")
    for _, r in df.iterrows():
        _p(
            f"{r['symbol']:<16}{int(r['bars']):>6}{int(r['cond1']):>7}{int(r['cond2']):>7}"
            f"{int(r['cond3_candidates']):>8}{int(r['cond3_passed']):>8}{int(r['trades']):>7}"
            f"{r['avg_r']:>8.2f}"
        )

    n_sym = len(df)
    coin_years = df["years"].sum()
    years = coin_years / max(n_sym, 1)
    total_trades = int(df["trades"].sum())
    per_sym_year = total_trades / max(coin_years, 1e-9)
    se = (total_trades ** 0.5) / max(coin_years, 1e-9)
    c3cand = int(df["cond3_candidates"].sum())
    c3pass = int(df["cond3_passed"].sum())

    _p("")
    _p(f"符号数 {n_sym}，币·年合计 {coin_years:.1f}（平均 {years:.2f} 年/币），成交 {total_trades} 笔")
    _p(f"密度 {per_sym_year:.3f} 笔/币/年，95% CI [{max(per_sym_year - 1.96 * se, 0):.3f}, "
       f"{per_sym_year + 1.96 * se:.3f}]")
    _p(f"条件3 候选 {c3cand} 次，动能判据通过 {c3pass} 次 "
       f"→ 过滤力 {100 * (1 - c3pass / max(c3cand, 1)):.1f}%")
    lo = max(per_sym_year - 1.96 * se, 0) * 923 * 4
    hi = (per_sym_year + 1.96 * se) * 923 * 4
    _p(f"外推 923 币 × 4 年 ≈ {per_sym_year * 923 * 4:,.0f} 笔 "
       f"[{lo:,.0f}, {hi:,.0f}]（未含市值/涨幅榜过滤，是上界）")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    """逐 bar 把状态机的判定数值打出来，用于人工核对（Q22）。"""
    cfg = Config()
    bars = store.ensure(args.symbol, args.start, args.end).set_index("ts")
    if len(bars) < 200:
        _p(f"{args.symbol} 数据不足：{len(bars)} 根")
        return 1
    trace: list[dict] = []
    trades, stats = detect_trades(bars, args.symbol, cfg, trace=trace)

    _p(f"{args.symbol} | {args.start} → {args.end} | {len(bars)} bars | R=2% 风险, 止损前高×{1 + cfg.stop_buffer:.2f}")
    _p(f"{'timestamp (UTC)':<22}{'state':<7}{'event':<14}detail")
    _p("-" * 104)
    for e in trace:
        kind = e["kind"]
        detail = {
            "cond1": lambda: f"high/low50={e['ratio']:.2f}× (阈值 {e['threshold']:.1f}×), "
                             f"P_high={e['p_high']:.6g}, H_high={e['h_high']:.6g}",
            "cond2": lambda: f"low={e['low']:.6g} ≤ EMA20×{e['band']:.2f} ({e['ema'] * e['band']:.6g})",
            "cond3_pass": lambda: f"close={e['close']:.6g} ≥ {e['target']:.6g}; "
                                  f"DIF {e['dif']:.4g} ≤ 0.2×{e['dif_high']:.4g}={0.2 * e['dif_high']:.4g}; "
                                  f"DEA {e['dea']:.4g} ≤ {0.2 * e['dea_high']:.4g}; 峰值比 {e['dif_ratio']:.2f}",
            "cond3_fail": lambda: f"close={e['close']:.6g} 达标但动能未衰减："
                                  f"DIF {e['dif']:.4g} vs ≤{0.2 * e['dif_high']:.4g}, "
                                  f"DEA {e['dea']:.4g} vs ≤{0.2 * e['dea_high']:.4g}",
            "entry1": lambda: f"限价成交 @{e['price']:.6g} | stop={e['stop']:.6g} tp={e['tp']:.6g}",
            "entry2": lambda: f"第二档成交 @{e['price']:.6g}",
            "exit": lambda: f"{e['reason']} @{e['price']:.6g} | {e['gross_r']:+.3f}R",
            "refresh": lambda: f"创新高，前高刷新 P_high={e['p_high']:.6g} H_high={e['h_high']:.6g}",
            "support_fail": lambda: f"close={e['close']:.6g} < EMA20×0.90 ({e['ema'] * 0.9:.6g})",
        }.get(kind, lambda: "")
        _p(f"{str(e['ts'])[:19]:<22}{e['state']:<7}{kind:<14}{detail()}")

    _p("-" * 104)
    _p(f"cond1 {stats.cond1} | cond2 {stats.cond2} | cond3 候选 {stats.cond3_candidates} "
       f"通过 {stats.cond3_passed} | 成交 {len(trades)} 笔")
    for t in trades:
        _p(f"  {t.ts_entry:%Y-%m-%d %H:%M} → {t.ts_exit:%Y-%m-%d %H:%M} "
           f"{t.exit_reason:<5} {t.gross_r:+.2f}R  P_high={t.p_high:.6g}")
    return 0


def _run(cfg: Config, symbols: list[str], workers: int = 10):
    from .engine import run_backtest

    panel = _panel(symbols, cfg, workers)
    _p(f"数据就绪 {len(panel)}/{len(symbols)} 个标的")
    cands, _ = _candidates(panel, cfg)
    table = universe.top_mcap_by_quarter(universe.load_mcap_table())
    filters = store.load_filters()
    _p(f"交易所约束 {len(filters)} 个 symbol")
    bt = run_backtest(cfg, panel, cands, mcap_table=table, filters=filters)
    return bt, panel


def cmd_backtest(args: argparse.Namespace) -> int:
    cfg = Config()
    symbols = universe.select_universe(store.list_symbols())
    if args.symbols:
        symbols = universe.probe_sample(symbols, args.symbols)
    t0 = time.time()
    bt, _ = _run(cfg, symbols, args.workers)
    s = bt.summary()
    _p("")
    _p(f"成交 {s['trades']} 笔，期末权益 {s['final_equity']:,.2f}，"
       f"总收益 {s['total_return']:+.1%}，最大回撤 {s['max_dd_pct']:.1%}")
    _p(f"胜率 {s['win_rate']:.1%}，期望 {s['expectancy_r']:+.3f}R，离场构成 {s['exit_mix']}")
    _p(f"拒绝：{s['rejections']}")
    _p(f"用时 {time.time() - t0:.1f}s")
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    pd.DataFrame([t.__dict__ for t in bt.trades]).to_csv(out / "trades.csv", index=False)
    bt.equity_curve.rename("equity").to_csv(out / "equity.csv")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    import json

    from . import montecarlo, report

    cfg = Config()
    symbols = universe.select_universe(store.list_symbols())
    if args.symbols:
        symbols = universe.probe_sample(symbols, args.symbols)
    t0 = time.time()
    bt, panel = _run(cfg, symbols, args.workers)
    s = bt.summary()
    coin_years = sum(len(df) * 4 / 24 / 365 for df in panel.values())
    _p(f"币·年 {coin_years:.0f}，候选密度 {(s['trades'] + sum(s['rejections'].values())) / coin_years:.3f} "
       f"笔/币/年，成交密度 {s['trades'] / coin_years:.3f} 笔/币/年")
    _p(f"拒绝明细 {s['rejections']}")

    if not bt.trades:
        _p("没有成交，无法出报告。")
        return 1

    # 蒙特卡洛输入：净 R 与相邻两笔的间隔天数
    df = pd.DataFrame([{"ts": t.ts_exit, "r": t.net_r} for t in bt.trades]).sort_values("ts")
    gaps = df["ts"].diff().dt.total_seconds().fillna(0).to_numpy() / 86400.0
    mc_res = montecarlo.simulate(
        cfg, df["r"].to_numpy(), gaps,
        n_paths=args.mc_paths, method=args.mc_method, seed=args.seed,
    )
    m = montecarlo.metrics(mc_res)
    m["seed"] = args.seed

    short = {"bear_2022H2_2023": "bear", "bull_2024_2025": "bull", "correction_2026": "corr"}
    span_days = (bt.trades[-1].ts_exit - bt.trades[0].ts_entry).days
    coverage = {name: 0 for name, _, _ in REGIMES}
    for t in bt.trades:
        ts = t.ts_entry
        for name, lo, hi in REGIMES:
            if pd.Timestamp(lo, tz="UTC") <= ts <= pd.Timestamp(hi, tz="UTC"):
                coverage[name] += 1
    cov_ok = all(v >= 100 for v in coverage.values())

    lev_used = [
        t.q * t.entry_ref / max(t.equity_after - t.pnl, 1e-9) for t in bt.trades
    ]
    meta = {
        "initial_capital": cfg.initial_capital,
        "ruin_equity": cfg.ruin_equity,
        "ruin_pct": cfg.ruin_pct_of_initial,
        "risk_fixed": cfg.risk_fixed,
        "risk_switch": cfg.risk_switch_equity,
        "risk_pct": cfg.risk_pct,
        "leverage": cfg.leverage,
        "lev_used_med": float(pd.Series(lev_used).median()),
        "universe": bt.universe_size,
        "window": f"{cfg.start} → {cfg.end} (UTC)",
        "day_boundary": "00:00 Asia/Shanghai",
        "trades": s["trades"],
        "trades_ok": s["trades"] >= 1000,
        "span_years": span_days / 365.25,
        "span_ok": span_days >= 4 * 365,
        "coverage": " ".join(f"{short[k]}:{v}" for k, v in coverage.items()),
        "coverage_verdict": "PASS" if cov_ok else "CHECK",
    }
    shadow = {
        "win_rate": s["win_rate"],
        "expectancy_r": s["expectancy_r"],
        "payoff": s["payoff"],
        "avg_bars": s["avg_bars"],
        "fees_r": s["fees_r"],
        "cond": s["exit_mix"].get("cond", 0),
        "trades": s["trades"],
        "exit_mix": " ".join(f"{k}:{v}" for k, v in s["exit_mix"].items()),
    }
    text = report.build(m, shadow, meta)
    out = store.ROOT / "out"
    out.mkdir(exist_ok=True)
    pd.DataFrame([t.__dict__ for t in bt.trades]).to_csv(out / "trades.csv", index=False)
    bt.equity_curve.rename("equity").to_csv(out / "equity.csv")
    (out / "report.txt").write_text(text, encoding="utf-8")
    (out / "report.json").write_text(
        json.dumps({"mc": m, "backtest": s, "meta": meta}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    _p("")
    _p(text)
    _p("")
    _p(f"用时 {time.time() - t0:.1f}s | 已写入 out/report.txt 与 out/report.json")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dtbacktest", description="4H 双顶做空回测")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="拉取并缓存 4h 月档")
    p_fetch.add_argument("--symbols", type=int, default=0, help="只处理前 N 个（0=全部）")
    p_fetch.add_argument("--start", default=None)
    p_fetch.add_argument("--end", default=None)
    p_fetch.add_argument("--workers", type=int, default=8)
    p_fetch.set_defaults(func=cmd_fetch)

    p_probe = sub.add_parser("probe", help="容量探针：抽样估信号/成交密度")
    p_probe.add_argument("--symbols", type=int, default=60)
    p_probe.add_argument("--start", default=None)
    p_probe.add_argument("--end", default=None)
    p_probe.add_argument("--workers", type=int, default=8)
    p_probe.add_argument("--include-stocks", action="store_true",
                         help="把代币化股票/杠杆代币也算进标的池（默认排除）")
    p_probe.set_defaults(func=cmd_probe)

    p_replay = sub.add_parser("replay", help="单币逐 bar 回放")
    p_replay.add_argument("symbol")
    p_replay.add_argument("--from", dest="start", required=True)
    p_replay.add_argument("--to", dest="end", required=True)
    p_replay.set_defaults(func=cmd_replay)

    p_bt = sub.add_parser("backtest", help="全池回测，出交易日志")
    p_bt.add_argument("--symbols", type=int, default=0, help="抽样 N 个标的（0=全部）")
    p_bt.add_argument("--workers", type=int, default=10)
    p_bt.set_defaults(func=cmd_backtest)

    p_rep = sub.add_parser("report", help="回测 + 蒙特卡洛 + 报告")
    p_rep.add_argument("--symbols", type=int, default=0)
    p_rep.add_argument("--workers", type=int, default=10)
    p_rep.add_argument("--mc-paths", dest="mc_paths", type=int, default=0)
    p_rep.add_argument("--mc-method", dest="mc_method", default=None, choices=["iid", "block"])
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
