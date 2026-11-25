"""把历史成交还原成"真实 K 线 + MACD"的持仓演示图。

每张图：上方 4H K 线（红涨绿跌）+ EMA20 + 前高/止损/止盈价位 + 信号标记 + 进出场标记，
下方 MACD（DIF/DEA/柱）。窗口覆盖开仓前 60 根到平仓后 12 根。

用法：python scripts/cases_chart.py [--winners 5] [--losers 5]
输出：out/cases/*.png + out/cases/contact_sheet.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from dtbacktest import indicators as ind
from dtbacktest import store
from dtbacktest.config import Config
from dtbacktest.signals import detect_trades

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 配色：绿涨红跌（西方惯例）
UP_COLOR = "#26a65b"
DOWN_COLOR = "#d64545"

OUT = store.ROOT / "out" / "cases"
PRE_BARS = 60
POST_BARS = 12


def pick_cases(df: pd.DataFrame, n_win: int, n_lose: int) -> pd.DataFrame:
    """5 个成功（止盈）+ 5 个失败（止损），各自按 R 分位取，保证既有极值也有中位。

    刻意排除"时间止损/接近打平"的样本：它们既不算成功也不算失败，放进来会稀释对照。
    """
    wins = df[df.exit_reason == "tp"].sort_values("net_r", ascending=False)
    loses = df[df.exit_reason == "stop"].sort_values("net_r")
    picks = []
    for pool, n in ((wins, n_win), (loses, n_lose)):
        if pool.empty:
            continue
        idx = [int(round(k * (len(pool) - 1) / (n - 1))) for k in range(n)] if n > 1 else [0]
        picks.append(pool.iloc[sorted(set(idx))])
    out = pd.concat(picks).drop_duplicates(subset=["symbol", "ts_entry"])
    return out.sort_values("ts_entry")


def draw_case(trade: pd.Series, cfg: Config, idx: int, trace: list | None = None) -> Path:
    sym = trade["symbol"]
    bars = store.ensure(sym, cfg.start, cfg.end).set_index("ts")
    ts_entry = pd.Timestamp(trade["ts_entry"])
    ts_exit = pd.Timestamp(trade["ts_exit"])

    pos_in = bars.index.get_indexer([ts_entry])[0]
    pos_out = bars.index.get_indexer([ts_exit])[0]
    lo = max(0, pos_in - PRE_BARS)
    hi = min(len(bars) - 1, pos_out + POST_BARS)
    w = bars.iloc[lo: hi + 1]

    ema = ind.ema(bars["close"].to_numpy("float64"), cfg.ema_len)[lo: hi + 1]
    dif, dea, hist = ind.macd(bars["close"].to_numpy("float64"), cfg.macd_fast,
                              cfg.macd_slow, cfg.macd_signal)
    dif, dea, hist = dif[lo: hi + 1], dea[lo: hi + 1], hist[lo: hi + 1]

    trace_auto: list[dict] = []
    if trace is None:
        detect_trades(bars, sym, cfg, trace=trace_auto)
    all_ev = trace if trace is not None else trace_auto
    t0, t1 = w.index[0], w.index[-1]
    ev = [e for e in all_ev if t0 <= e["ts"] <= t1]

    x = np.arange(len(w))
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.15], "hspace": 0.05}
    )

    # ---- K 线 ----
    for i, (_, b) in enumerate(w.iterrows()):
        up = b["close"] >= b["open"]
        color = UP_COLOR if up else DOWN_COLOR
        ax.vlines(i, b["low"], b["high"], color=color, linewidth=1.0, zorder=2)
        body_lo, body_hi = min(b["open"], b["close"]), max(b["open"], b["close"])
        if body_hi - body_lo <= 0:
            body_hi = body_lo + (b["high"] - b["low"]) * 0.02
        ax.add_patch(Rectangle((i - 0.32, body_lo), 0.64, body_hi - body_lo,
                               facecolor=color, edgecolor=color, linewidth=0.6, zorder=3))

    ax.plot(x, ema, color="#3b6fb6", linewidth=1.2, label=f"EMA{cfg.ema_len}", zorder=4)

    p_high = trade["p_high"]
    ax.axhline(p_high, color="#666", linestyle="--", linewidth=0.9,
               label=f"前高 {p_high:.6g}")
    ax.axhline(trade["stop"], color="#c0392b", linestyle=":", linewidth=1.1,
               label=f"硬止损 {trade['stop']:.6g}")
    tp_val = trade["tp"]
    if tp_val == tp_val and tp_val > 0:
        ax.axhline(tp_val, color="#1e8449", linestyle=":", linewidth=1.1,
                   label=f"止盈 5R {tp_val:.6g}")
    ax.axhline(0.95 * p_high, color="#8e44ad", linestyle=":", linewidth=0.8, alpha=0.7,
               label=f"95% 首仓 {0.95 * p_high:.6g}")

    # ---- 信号标记 ----
    style = {
        "cond1": ("^", "#f39c12", "条件1 翻倍"),
        "cond2": ("o", "#2980b9", "条件2 回踩"),
        "cond3_pass": ("*", "#8e44ad", "条件3 通过"),
        "entry1": ("v", "#111111", "开仓"),
        "entry2": ("v", "#555555", "第二档"),
        "exit": ("X", "#000000", "平仓"),
    }
    seen = set()
    for e in ev:
        kind = e["kind"]
        if kind not in style:
            continue
        i = w.index.get_indexer([e["ts"]])[0]
        if i < 0:
            continue
        marker, color, label = style[kind]
        if kind in ("entry1", "entry2"):
            price = e["price"]
            y = price
        elif kind == "exit":
            y = e["price"]
        elif kind == "cond1":
            y = w["high"].iloc[i]
        elif kind == "cond2":
            y = w["low"].iloc[i]
        else:
            y = w["close"].iloc[i]
        ax.scatter(i, y, marker=marker, s=110, color=color, zorder=6,
                   label=label if kind not in seen else None,
                   edgecolors="white", linewidths=0.6)
        seen.add(kind)
        if kind == "exit":
            ax.annotate(f"{e['reason']} {e['gross_r']:+.2f}R", (i, y),
                        textcoords="offset points", xytext=(10, -14), fontsize=9,
                        color="#111", bbox=dict(boxstyle="round,pad=0.25", fc="#fff3cd", ec="#d4ac0d"))

    # 观察阶段底色
    phases = {e["kind"]: e["ts"] for e in ev if e["kind"] in ("cond1", "cond2", "cond3_pass")}
    if "cond1" in phases:
        ax.axvspan(w.index.get_indexer([phases["cond1"]])[0],
                   w.index.get_indexer([ts_entry])[0], color="#f4f4f4", zorder=0)
    ax.set_title(
        f"{sym}   {ts_entry:%Y-%m-%d %H:%M} → {ts_exit:%Y-%m-%d %H:%M}   "
        f"{trade['exit_reason']}   {trade['net_r']:+.2f}R   "
        f"仓位 {trade['lots']}/2 档   名义 {trade['q'] * trade['entry_ref']:,.0f} U",
        fontsize=12, loc="left",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, ncol=3, framealpha=0.9)

    # ---- MACD ----
    colors = [UP_COLOR if v >= 0 else DOWN_COLOR for v in hist]
    ax2.bar(x, hist, color=colors, width=0.6, alpha=0.85)
    ax2.plot(x, dif, color="#111", linewidth=1.1, label="DIF")
    ax2.plot(x, dea, color="#e67e22", linewidth=1.1, label="DEA")
    ax2.axhline(0, color="#888", linewidth=0.8)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8, ncol=2)
    ax2.set_ylabel("MACD", fontsize=9)

    step = max(1, len(w) // 12)
    ax2.set_xticks(x[::step])
    ax2.set_xticklabels([t.strftime("%m-%d\n%H:%M") for t in w.index[::step]], fontsize=8)
    ax2.set_xlim(-1, len(w))

    path = OUT / f"{idx:02d}_{sym}_{ts_entry:%Y%m%d}_{trade['exit_reason']}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", default="out/trades.csv")
    args = ap.parse_args()

    cfg = Config()
    df = pd.read_csv(store.ROOT / args.trades, parse_dates=["ts_entry", "ts_exit"])
    cases = pick_cases(df, 5, 5)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"选中 {len(cases)} 个案例")
    paths = []
    for i, (_, t) in enumerate(cases.iterrows(), start=1):
        p = draw_case(t, cfg, i)
        paths.append(p)
        print(f"  {p.name}  {t['exit_reason']:<5} {t['net_r']:+.2f}R")
    print(f"\n输出目录 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
