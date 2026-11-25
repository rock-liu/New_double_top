"""诊断：当前全市场有多少币处在形态的哪一档（最近 30 天）。

档位：A 出现 1.5x 拉升 → B 回踩 8% → C 收盘回到首峰 98% 但动能未衰减 → D 完整信号
"""
from __future__ import annotations

import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor import active_symbols, klines  # noqa: E402

from dtbacktest import indicators as ind  # noqa: E402
from dtbacktest.config import Config  # noqa: E402


def stages(bars: pd.DataFrame, cfg: Config) -> dict:
    h = bars["high"].to_numpy("float64")
    lo = bars["low"].to_numpy("float64")
    c = bars["close"].to_numpy("float64")
    ema = ind.ema(c, cfg.ema_len)
    dif, dea, _ = ind.macd(c, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    low_min = ind.rolling_min_exclusive(lo, cfg.lookback)
    n = len(c)
    warm = cfg.lookback + cfg.macd_slow + cfg.macd_signal
    cutoff = bars.index[-1] - pd.Timedelta(days=30)

    out = {"A": 0, "B": 0, "C": 0, "D": 0}
    state, fp, pidx, trough, pull = "IDLE", np.nan, -1, np.inf, False
    for t in range(warm, n):
        if not np.isfinite(low_min[t]):
            continue
        if state == "IDLE":
            if h[t] >= cfg.double_mult * low_min[t] and ema[t] > ema[max(0, t - 20)]:
                state, fp, pidx, trough, pull = "W", h[t], t, lo[t], False
                if bars.index[t] >= cutoff:
                    out["A"] += 1
            continue
        if h[t] > fp * (1 + cfg.v3_breakout_reset) or c[t] < lo[pidx]:
            state, fp, pidx, trough, pull = "IDLE", np.nan, -1, np.inf, False
            continue
        trough = min(trough, lo[t])
        if lo[t] <= fp * (1 - cfg.v3_pullback_pct):
            pull = True
            if bars.index[t] >= cutoff:
                out["B"] += 1
        if not pull or t <= pidx:
            continue
        if c[t] >= cfg.v3_touch_frac * fp:
            if bars.index[t] >= cutoff:
                out["C"] += 1
            if dif[t] <= cfg.v3_momentum_ratio * dif[pidx] and dea[t] <= cfg.v3_momentum_ratio * dea[pidx]:
                if bars.index[t] >= cutoff:
                    out["D"] += 1
    return out


def main() -> int:
    cfg = replace(Config(), double_mult=1.5)
    syms = active_symbols()
    total = Counter()
    hot = []
    for i, s in enumerate(syms, 1):
        try:
            b = klines(s)
        except Exception:  # noqa: BLE001
            continue
        if len(b) < 300:
            continue
        st = stages(b, cfg)
        total.update(st)
        if st["A"] or st["B"]:
            hot.append((s, st))
        if i % 100 == 0:
            print(f"  ...{i}/{len(syms)}", flush=True)
    print(f"\n扫描 {len(syms)} 个币（最近 30 天内的触发次数，同一币可多次计）")
    print(f"A 出现1.5x拉升: {total['A']}")
    print(f"B 回踩达标:     {total['B']}")
    print(f"C 回到首峰98%:  {total['C']}")
    print(f"D 完整信号:     {total['D']}")
    hot.sort(key=lambda x: -(x[1]["B"] * 10 + x[1]["A"]))
    print("\n最接近的 15 个币：")
    for s, st in hot[:15]:
        print(f"  {s:<16} A={st['A']:<3} B={st['B']:<3} C={st['C']:<3} D={st['D']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
