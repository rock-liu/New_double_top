"""V3 案例图：1920x1080，绿色箭头=入场（含价格），红色箭头=离场（含价格）。"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from dtbacktest import indicators as ind
from dtbacktest import store
from dtbacktest.config import Config

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 配色：绿涨红跌（西方惯例）
UP_COLOR = "#26a65b"
DOWN_COLOR = "#d64545"

OUT = store.ROOT / "out" / "cases_v3"
PRE, POST = 70, 15


def draw(r: pd.Series, cfg: Config, idx: int) -> Path:
    sym = r.symbol
    bars = store.ensure(sym, cfg.start, cfg.end).set_index("ts")
    ts_entry, ts_exit = pd.Timestamp(r.ts_entry), pd.Timestamp(r.exit_ts)
    i_in = int(bars.index.get_indexer([ts_entry])[0])
    i_out = int(bars.index.get_indexer([ts_exit])[0])
    lo, hi = max(0, i_in - PRE), min(len(bars) - 1, i_out + POST)
    w = bars.iloc[lo: hi + 1]

    close = bars["close"].to_numpy("float64")
    ema = ind.ema(close, cfg.ema_len)[lo: hi + 1]
    dif, dea, hist = ind.macd(close, 12, 26, 9)
    dif, dea, hist = dif[lo: hi + 1], dea[lo: hi + 1], hist[lo: hi + 1]

    x = np.arange(len(w))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(19.2, 10.8), dpi=100,
                                  sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.04})

    for i, (_, b) in enumerate(w.iterrows()):
        up = b["close"] >= b["open"]
        color = UP_COLOR if up else DOWN_COLOR
        ax.vlines(i, b["low"], b["high"], color=color, linewidth=1.1, zorder=2)
        body_lo, body_hi = min(b["open"], b["close"]), max(b["open"], b["close"])
        if body_hi - body_lo <= 0:
            body_hi = body_lo + (b["high"] - b["low"]) * 0.02
        ax.add_patch(Rectangle((i - 0.32, body_lo), 0.64, body_hi - body_lo,
                               facecolor=color, edgecolor=color, linewidth=0.6, zorder=3))
    ax.plot(x, ema, color="#3b6fb6", linewidth=1.4, label=f"EMA{cfg.ema_len}", zorder=4)

    ax.axhline(r.first_peak, color="#666", linestyle="--", linewidth=1.0, label=f"首峰 {r.first_peak:.6g}")
    ax.axhline(r.stop, color="#c0392b", linestyle=":", linewidth=1.3, label=f"止损 {r.stop:.6g}")
    ax.axhline(r.target, color="#1e8449", linestyle=":", linewidth=1.3, label=f"止盈 {r.target:.6g}")
    ax.axhline(r.pump_start, color="#8e44ad", linestyle=":", linewidth=1.0, alpha=0.7,
               label=f"起涨点 {r.pump_start:.6g}")

    xi = int(bars.index.get_indexer([ts_entry])[0]) - lo
    xo = int(bars.index.get_indexer([ts_exit])[0]) - lo
    # 绿色↑入场、红色↓离场
    ax.annotate("", xy=(xi, r.entry * 0.985), xytext=(xi, r.entry * 1.06),
                arrowprops=dict(arrowstyle="-|>", color="#00a651", lw=3.2,
                                mutation_scale=28, shrinkA=0, shrinkB=0), zorder=8)
    ax.text(xi, r.entry * 1.065, f"入场 {r.entry:.6g}", color="#00a651", fontsize=13,
            fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#00a651", alpha=0.95))
    ax.annotate("", xy=(xo, r.exit_price * 1.015), xytext=(xo, r.exit_price * 0.945),
                arrowprops=dict(arrowstyle="-|>", color="#d0021b", lw=3.2,
                                mutation_scale=28, shrinkA=0, shrinkB=0), zorder=8)
    ax.text(xo, r.exit_price * 0.935, f"离场 {r.exit_price:.6g}", color="#d0021b", fontsize=13,
            fontweight="bold", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d0021b", alpha=0.95))

    ax.set_title(
        f"{sym}   {ts_entry:%Y-%m-%d %H:%M} → {ts_exit:%Y-%m-%d %H:%M}   "
        f"{'止盈' if r.exit_reason == 'target' else ('止损' if r.exit_reason == 'stop' else '时间')}   "
        f"{r.net_r:+.2f}R   入场 {r.entry:.6g} → 离场 {r.exit_price:.6g}",
        fontsize=16, loc="left", pad=12,
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=10, ncol=3, framealpha=0.92)
    ax.tick_params(labelsize=11)

    colors = [UP_COLOR if v >= 0 else DOWN_COLOR for v in hist]
    ax2.bar(x, hist, color=colors, width=0.6, alpha=0.85)
    ax2.plot(x, dif, color="#111", linewidth=1.2, label="DIF")
    ax2.plot(x, dea, color="#e67e22", linewidth=1.2, label="DEA")
    ax2.axhline(0, color="#888", linewidth=0.8)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=10, ncol=2)
    ax2.tick_params(labelsize=10)

    step = max(1, len(w) // 14)
    ax2.set_xticks(x[::step])
    ax2.set_xticklabels([t.strftime("%m-%d %H:%M") for t in w.index[::step]], fontsize=9)
    ax2.set_xlim(-1, len(w))

    tag = "tp" if r.exit_reason == "target" else "sl"
    p = OUT / f"{idx:02d}_{tag}_{sym}_{ts_entry:%Y%m%d}.png"
    fig.savefig(p, dpi=100)   # 1920x1080
    plt.close(fig)
    return p


def main() -> int:
    cfg = Config()
    src = sys.argv[1] if len(sys.argv) > 1 else "v3_trades.csv"
    df = pd.read_csv(store.ROOT / "out" / src, parse_dates=["ts_entry", "exit_ts"])
    wins = df[df.exit_reason == "target"].sort_values("net_r", ascending=False)
    loses = df[df.exit_reason == "stop"].sort_values("net_r")
    pick = lambda p, n: p.iloc[[int(round(k * (len(p) - 1) / (n - 1))) for k in range(min(n, len(p)))]]  # noqa: E731
    cases = pd.concat([pick(wins, 10), pick(loses, 10)])
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (_, r) in enumerate(cases.iterrows(), start=1):
        p = draw(r, cfg, i)
        print(f"  {p.name}  {r.exit_reason:<7} {r.net_r:+.3f}R")
    print(f"输出 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
