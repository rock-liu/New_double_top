"""一次完整跑批：面板 → 候选 → 回测 → 蒙特卡洛 → 报告。

`dtbacktest report` 与 `scripts/experiment.py` 共用这一条路径，避免"命令行出的数"
和"实验记录里的数"来自两段不同代码——这类不一致在没有版本控制的阶段已经坑过一次。
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from . import montecarlo, report, store, universe
from .config import Config
from .engine import run_backtest
from .signals import detect_trades

REGIMES = [
    ("bear_2022H2_2023", "2022-11-01", "2023-12-31"),
    ("bull_2024_2025", "2024-01-01", "2025-12-31"),
    ("correction_2026", "2026-01-01", "2026-10-31"),
]
_SHORT = {"bear_2022H2_2023": "bear", "bull_2024_2025": "bull", "correction_2026": "corr"}


def load_panel(symbols: list[str], cfg: Config, workers: int = 12) -> dict[str, pd.DataFrame]:
    """并行补齐并读入面板：一次 ensure 同时负责"下载缺月 + 读缓存"。"""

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


def detect_all(panel: dict[str, pd.DataFrame], cfg: Config) -> dict[str, list]:
    return {sym: detect_trades(df, sym, cfg)[0] for sym, df in panel.items()}


def _funding_map(symbols: list[str], cfg: Config, workers: int = 8) -> dict[str, pd.Series]:
    """只给有候选成交的标的拉资金费率（v1 之前从未真正扣过这一项）。"""
    def one(sym: str):
        try:
            s = store.funding(sym, cfg.start, cfg.end)
        except Exception:  # noqa: BLE001
            return sym, None
        return sym, (s if len(s) else None)

    out: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sym, s in pool.map(one, symbols):
            if s is not None:
                out[sym] = s
    return out


def run_pipeline(
    cfg: Config,
    symbols: list[str] | None = None,
    out_dir: Path | str = "out",
    mc_paths: int = 0,
    mc_method: str | None = None,
    seed: int = 42,
    workers: int = 12,
    log=None,
) -> dict:
    say = log or (lambda *_: None)
    symbols = symbols if symbols is not None else universe.select_universe(store.list_symbols())
    panel = load_panel(symbols, cfg, workers)
    say(f"数据就绪 {len(panel)}/{len(symbols)} 个标的")
    if not panel:
        raise RuntimeError("没有可用标的")

    cands = detect_all(panel, cfg)
    table = universe.top_mcap_by_quarter(universe.load_mcap_table())
    filters = store.load_filters()
    funding_map = _funding_map([s for s, v in cands.items() if v], cfg)
    say(f"资金费率已载入 {len(funding_map)} 个标的")
    bt = run_backtest(cfg, panel, cands, mcap_table=table, filters=filters,
                      funding_map=funding_map)
    s = bt.summary()
    coin_years = sum(len(df) * 4 / 24 / 365 for df in panel.values())
    say(f"币·年 {coin_years:.0f}，成交密度 {s['trades'] / coin_years:.3f} 笔/币/年")

    if not bt.trades:
        raise RuntimeError("没有成交，无法出报告")

    r = pd.DataFrame([{"ts": t.ts_exit, "r": t.net_r} for t in bt.trades]).sort_values("ts")
    gaps = r["ts"].diff().dt.total_seconds().fillna(0).to_numpy() / 86400.0
    mc_res = montecarlo.simulate(cfg, r["r"].to_numpy(), gaps, n_paths=mc_paths,
                                 method=mc_method, seed=seed)
    m = montecarlo.metrics(mc_res)
    m["seed"] = seed
    say("计算中位数 95% 置信区间（两层 bootstrap）…")
    ci = montecarlo.bootstrap_median_ci(cfg, r["r"].to_numpy(), gaps, n_boot=200,
                                        n_paths=2000, seed=seed)
    m["median_ci_lo"] = ci["lo"]
    m["median_ci_hi"] = ci["hi"]
    m["median_ci_note"] = f"bootstrap {ci['n_boot']}×{ci['n_paths']}"

    span_days = (bt.trades[-1].ts_exit - bt.trades[0].ts_entry).days
    coverage = {name: 0 for name, _, _ in REGIMES}
    for t in bt.trades:
        for name, lo, hi in REGIMES:
            if pd.Timestamp(lo, tz="UTC") <= t.ts_entry <= pd.Timestamp(hi, tz="UTC"):
                coverage[name] += 1
    cov_ok = all(v >= 100 for v in coverage.values())

    lev_used = [t.q * t.entry_ref / max(t.equity_after - t.pnl, 1e-9) for t in bt.trades]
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
        "coverage": " ".join(f"{_SHORT[k]}:{v}" for k, v in coverage.items()),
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

    out = Path(out_dir) if Path(out_dir).is_absolute() else store.ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([t.__dict__ for t in bt.trades]).to_csv(out / "trades.csv", index=False)
    bt.equity_curve.rename("equity").to_csv(out / "equity.csv")
    (out / "report.txt").write_text(text, encoding="utf-8")
    (out / "report.json").write_text(
        json.dumps({"mc": m, "backtest": s, "meta": meta}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return {"bt": bt, "mc": m, "meta": meta, "shadow": shadow, "text": text,
            "summary": s, "coin_years": coin_years, "panel": panel}
