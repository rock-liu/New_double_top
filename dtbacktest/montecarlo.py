"""蒙特卡洛：对**整笔交易的 R 倍数**重采样，在路径内重放资金规则（D34–D41）。

抽样单位是 (净R, 与上一笔的间隔天数) 的成对样本：只有带上间隔，路径里才能真的
判定"当日亏损 10%"与"连亏 5 笔跨日重置"（D5）。这不是常见的 iid 交易抽样，
但少了它，停机规则在模拟里就必须被悄悄删掉。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config


@dataclass
class MCResult:
    cfg: Config
    n_paths: int
    method: str
    cut: float
    finals: np.ndarray
    max_dds: np.ndarray
    max_dd_pcts: np.ndarray
    streaks: np.ndarray
    min_equities: np.ndarray
    ruined: np.ndarray
    n_trades_real: int


def _draw_indices(rng: np.random.Generator, n: int, method: str, block: int) -> np.ndarray:
    if method == "block":
        n_blocks = int(np.ceil(n / block))
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts])
        return idx[:n]
    return rng.integers(0, n, size=n)


def simulate(
    cfg: Config,
    net_r: np.ndarray,
    gap_days: np.ndarray,
    n_paths: int | None = None,
    method: str | None = None,
    block: int | None = None,
    cut: float | None = None,
    seed: int | None = None,
) -> MCResult:
    n_paths = n_paths or cfg.mc_paths
    method = method or cfg.mc_method
    block = block or cfg.mc_block
    cut = cfg.mc_cut if cut is None else cut
    seed = cfg.seed if seed is None else seed

    net_r = np.asarray(net_r, dtype="float64")
    gap_days = np.asarray(gap_days, dtype="float64")
    n = len(net_r)
    if n == 0:
        raise ValueError("没有可用于蒙特卡洛的成交")

    rng = np.random.default_rng(seed)
    ruin_eq = cfg.ruin_equity

    finals = np.empty(n_paths)
    max_dds = np.empty(n_paths)
    max_dd_pcts = np.empty(n_paths)
    streaks = np.empty(n_paths, dtype=np.int32)
    mins = np.empty(n_paths)
    ruined = np.zeros(n_paths, dtype=bool)

    for p in range(n_paths):
        idx = _draw_indices(rng, n, method, block)
        rs = net_r[idx]
        gaps = gap_days[idx]

        equity = cfg.initial_capital
        peak = equity
        worst_dd = 0.0
        worst_dd_pct = 0.0
        min_eq = equity
        consec = 0
        worst_streak = 0
        day = 0
        clock = 0.0
        day_start = equity
        day_pnl = 0.0
        halted = False

        for r, g in zip(rs, gaps):
            clock += g
            d = int(clock)
            if d != day:
                day = d
                day_start = equity
                day_pnl = 0.0
                consec = 0
                halted = False

            if halted:
                continue

            risk = cfg.risk_amount(equity)
            pnl = r * risk
            equity += pnl
            day_pnl += pnl
            if pnl < 0:
                consec += 1
                worst_streak = max(worst_streak, consec)
            else:
                consec = 0

            peak = max(peak, equity)
            worst_dd = min(worst_dd, equity - peak)
            if peak > 0:
                worst_dd_pct = min(worst_dd_pct, (equity - peak) / peak)
            min_eq = min(min_eq, equity)

            if equity <= ruin_eq:
                # 权益归零为下限：破产路径的期末值不应出现负数（否则回撤 % 会超过 100%）
                ruined[p] = True
                equity = max(equity, 0.0)
                min_eq = max(min_eq, 0.0)
                break
            if day_start > 0 and day_pnl <= -cfg.daily_loss_limit * day_start:
                halted = True
            elif consec >= cfg.max_consecutive_losses:
                halted = True

        finals[p] = equity
        max_dds[p] = worst_dd
        max_dd_pcts[p] = worst_dd_pct
        streaks[p] = worst_streak
        mins[p] = min_eq

    return MCResult(
        cfg=cfg,
        n_paths=n_paths,
        method=method,
        cut=cut,
        finals=finals,
        max_dds=max_dds,
        max_dd_pcts=max_dd_pcts,
        streaks=streaks,
        min_equities=mins,
        ruined=ruined,
        n_trades_real=n,
    )


def _trim(sel: np.ndarray, cut: float) -> np.ndarray:
    if cut <= 0:
        return sel
    lo, hi = np.quantile(sel, [cut / 2, 1 - cut / 2])
    return sel[(sel >= lo) & (sel <= hi)]


def metrics(res: MCResult) -> dict:
    cfg = res.cfg
    finals = _trim(res.finals, res.cut)
    dds = _trim(res.max_dds, res.cut)
    dd_pcts = _trim(res.max_dd_pcts, res.cut)
    streaks = _trim(res.streaks.astype("float64"), res.cut)
    init = cfg.initial_capital
    return {
        "paths": res.n_paths,
        "trades_per_path": res.n_trades_real,
        "method": res.method,
        "cut": res.cut,
        "seed": cfg.seed,
        "avg_final": float(np.mean(finals)),
        "median_final": float(np.median(finals)),
        "best_final": float(np.max(finals)),
        "worst_final": float(np.min(finals)),
        "avg_ret": float(np.mean(finals) / init - 1),
        "median_ret": float(np.median(finals) / init - 1),
        "best_ret": float(np.max(finals) / init - 1),
        "worst_ret": float(np.min(finals) / init - 1),
        "pop": float(np.mean(finals > init)),
        "ruin": float(np.mean(res.ruined)),
        "avg_dd": float(np.mean(dds)),
        "worst_dd": float(np.min(dds)),
        "best_dd": float(np.max(dds)),
        "avg_dd_pct": float(np.mean(dd_pcts)),
        "worst_dd_pct": float(np.min(dd_pcts)),
        "best_dd_pct": float(np.max(dd_pcts)),
        "avg_streak": float(np.mean(streaks)),
        "worst_streak": int(np.max(streaks)),
        "best_streak": int(np.min(streaks)),
    }
