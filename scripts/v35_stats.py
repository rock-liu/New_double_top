"""V3.5 统计验证 + 图表：月度/币种 bootstrap、剔除头部、LOCO、MAE/MFE 分布。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dtbacktest import store

ROOT = store.ROOT
OUT = ROOT / "runs" / "v3.5"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def boot_ci(values: np.ndarray, groups: np.ndarray, n_boot=5000, seed=42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([values[groups == g] for g in pick])
        if len(sel):
            means.append(sel.mean())
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> int:
    p = pd.read_csv(OUT / "paths_15m.csv", parse_dates=["ts_entry"])
    d = p[p.ok].copy()
    d["m"] = d.ts_entry.dt.to_period("M").astype(str)
    r = d.net_r.to_numpy()
    print(f"A0 样本 {len(r)} 笔，期望 {r.mean():+.3f}R")

    lo, hi = boot_ci(r, d.m.to_numpy())
    print(f"月度 bootstrap 95% CI: [{lo:+.3f}, {hi:+.3f}]")
    lo2, hi2 = boot_ci(r, d.symbol.to_numpy())
    print(f"币种聚类 bootstrap 95% CI: [{lo2:+.3f}, {hi2:+.3f}]")

    coin = d.groupby("symbol").net_r.agg(["sum", "size"]).sort_values("sum", ascending=False)
    for k in (1, 3, 5, 10):
        keep = d[~d.symbol.isin(coin.head(k).index)]
        print(f"剔除最强 {k:>2} 币: {len(keep)} 笔，期望 {keep.net_r.mean():+.3f}R")
    for k in (1, 3, 5):
        drop = d[~d.symbol.isin(coin.tail(k).index)]
        print(f"剔除最弱 {k:>2} 币: {len(drop)} 笔，期望 {drop.net_r.mean():+.3f}R")

    loco = []
    for sym in coin.index:
        sub = d[d.symbol != sym]
        loco.append(sub.net_r.mean())
    loco = np.array(loco)
    print(f"LOCO: 均值 {loco.mean():+.3f}R，最差 {loco.min():+.3f}R（剔除 {coin.index[loco.argmin()]}）")

    # 图表
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=100)
    ax = axes[0][0]
    d_sorted = d.sort_values("ts_entry")
    ax.plot(range(len(d_sorted)), d_sorted.net_r.cumsum(), color="#26a65b", lw=1.6)
    ax.set_title("A0 累计 R（按成交顺序）")
    ax.grid(alpha=0.3)

    ax = axes[0][1]
    ax.hist(d[d.net_r > 0].mae_r, bins=30, alpha=0.7, color="#26a65b", label="盈利单 MAE")
    ax.hist(d[d.net_r <= 0].mae_r, bins=30, alpha=0.7, color="#d64545", label="亏损单 MAE")
    ax.axvline(1.5, ls="--", color="#333", lw=1.2, label="灾难止损 1.5R")
    ax.set_title("MAE 分布（R）")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    ax.scatter(d.mfe_r, d.net_r, s=14, alpha=0.6, color="#3b6fb6")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xlabel("MFE (R)")
    ax.set_ylabel("最终 net R")
    ax.set_title("MFE vs 最终收益")
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    monthly = d.groupby("m").net_r.sum()
    ax.bar(range(len(monthly)), monthly.values,
           color=["#26a65b" if v >= 0 else "#d64545" for v in monthly.values])
    ax.set_title(f"月度 R（正 {int((monthly > 0).sum())}/{len(monthly)} 月）")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "v35_charts.png")
    print(f"图表 -> {OUT / 'v35_charts.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
