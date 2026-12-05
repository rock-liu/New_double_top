"""策略 V3：箱体双顶 + 动能背离（docs/strategy-v3.md）。

与 v1/v2 的关键差别：
- 先框出箱体（第一峰后的横向区间），紧度 ≤ 25%
- 入场 = 第二次摸到箱体上沿（收盘 ≥ 98% box_top）+ DIF/DEA ≤ 前峰 80%
- 止损 = box_top × 1.10，目标 = 拉升起点那根的 low
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dtbacktest import indicators as ind
from dtbacktest.config import Config

IDLE, BOX = "IDLE", "BOX"


@dataclass
class V3Trade:
    symbol: str
    ts_entry: pd.Timestamp
    entry: float
    box_top: float
    box_bottom: float
    stop: float
    target: float
    exit_ts: pd.Timestamp
    exit_price: float
    exit_reason: str
    gross_r: float
    fee_r: float
    funding_r: float
    net_r: float
    holding_hours: float
    qv24: float
    box_height_pct: float


@dataclass
class V3Stats:
    cond1: int = 0
    boxes: int = 0
    entries: int = 0
    invalid: int = 0


def detect_v3(
    bars: pd.DataFrame,
    symbol: str,
    cfg: Config,
    funding: pd.Series | None = None,
    trace: list | None = None,
) -> tuple[list[V3Trade], V3Stats]:
    o = bars["open"].to_numpy("float64")
    h = bars["high"].to_numpy("float64")
    lo = bars["low"].to_numpy("float64")
    c = bars["close"].to_numpy("float64")
    qv = bars["quote_volume"].to_numpy("float64")
    ts = bars.index
    n = len(c)
    st = V3Stats()
    out: list[V3Trade] = []
    warm = cfg.lookback + cfg.macd_slow + cfg.macd_signal
    if n < warm + 30:
        return out, st

    ema = ind.ema(c, cfg.ema_len)
    dif, dea, _ = ind.macd(c, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    low_min = ind.rolling_min_exclusive(lo, cfg.lookback)

    state = IDLE
    pump_start = -1
    box_top = float("nan")
    box_bottom = float("nan")
    peak_idx = -1
    seen_pullback = False
    cooldown = -1

    for t in range(warm, n):
        if not np.isfinite(low_min[t]) or t < cooldown:
            continue

        if state == IDLE:
            rising = ema[t] > ema[max(0, t - 20)]
            if h[t] >= cfg.double_mult * low_min[t] and rising:
                state = BOX
                pump_start = t
                box_top, box_bottom, peak_idx = h[t], lo[t], t
                seen_pullback = False
                st.cond1 += 1
                if trace is not None:
                    trace.append({"i": t, "ts": ts[t], "kind": "cond1", "box_top": box_top})
            continue

        # ---- 箱体维护 ----
        # box_top 冻结在第一峰；只有明显突破（+3%）才算新的一浪，重开箱体。
        # 否则每次新高都把箱体撑大，25% 紧度永远不成立（实测 93% 的箱体这样失效）。
        if h[t] > box_top * (1.0 + cfg.v3_breakout_reset):
            box_top, box_bottom, peak_idx = h[t], lo[t], t
            seen_pullback = False
            continue
        box_bottom = min(box_bottom, lo[t])
        # 回踩用箱体自身定义：从箱顶回撤 ≥8% 即算有过回踩。
        # 原用"触及 EMA20"与 25% 紧度互斥——翻倍后 EMA20 离峰 20-30%，一回踩箱体就爆。
        if lo[t] <= box_top * (1 - cfg.v3_pullback_pct):
            seen_pullback = True

        if c[t] < box_bottom * 0.999:      # 收盘跌破箱底：形态失败
            state = IDLE
            st.invalid += 1
            continue

        height_pct = (box_top - box_bottom) / box_bottom
        if height_pct > cfg.v3_box_max_height:
            state = IDLE
            st.invalid += 1
            continue

        if not seen_pullback or t <= peak_idx:
            continue

        # ---- 入场：第二次摸到箱体上沿 + 动能背离 ----
        if (
            c[t] >= cfg.v3_touch_frac * box_top
            and dif[t] <= cfg.v3_momentum_ratio * dif[peak_idx]
            and dea[t] <= cfg.v3_momentum_ratio * dea[peak_idx]
        ):
            st.entries += 1
            if trace is not None:
                trace.append({"i": t, "ts": ts[t], "kind": "cond3", "box_top": box_top})
            # 下一根开盘入场（本次收盘确认，避免未来函数）
            k0 = t + 1
            if k0 >= n:
                continue
            entry = o[k0]
            stop = box_top * cfg.v3_stop_mult
            target = lo[pump_start] if pump_start >= 0 else entry * 0.5
            if target >= entry:            # 起涨点在入场价之上：无意义，跳过
                target = entry * 0.5
            D = stop - entry
            if D <= 0:
                state = IDLE
                continue
            # 盈亏比太差的形态直接放弃：起涨点离得太近，目标只有 1R 左右，扣成本必亏
            if (entry - target) < cfg.v3_min_target_r * D:
                state = IDLE
                st.invalid += 1
                continue

            exit_i, exit_px, reason = k0, entry, "time"
            for k in range(k0, min(n, k0 + cfg.max_hold_bars + 1)):
                if h[k] >= stop:
                    exit_i, exit_px, reason = k, max(o[k], stop), "stop"
                    break
                if lo[k] <= target:
                    exit_i, exit_px, reason = k, min(o[k], target), "target"
                    break
                if k - k0 >= cfg.max_hold_bars:
                    exit_i, exit_px, reason = k, c[k], "time"
                    break

            else:
                break  # Incomplete holding period at the end of this segment.
            exit_ts = ts[exit_i]
            gross = (entry - exit_px) / D
            fee = (entry * cfg.maker_fee + exit_px * cfg.taker_fee) / D
            fund_r = 0.0
            if funding is not None and len(funding):
                mask = (funding.index > ts[k0]) & (funding.index <= exit_ts)
                fund_r = float(funding[mask].sum()) * entry / D
            out.append(V3Trade(
                symbol=symbol, ts_entry=ts[k0], entry=entry, box_top=box_top,
                box_bottom=box_bottom, stop=stop, target=target, exit_ts=exit_ts,
                exit_price=exit_px, exit_reason=reason, gross_r=gross, fee_r=fee,
                funding_r=fund_r, net_r=gross - fee + fund_r,
                holding_hours=(exit_ts - ts[k0]).total_seconds() / 3600.0,
                qv24=float(np.nansum(qv[max(0, k0 - 5): k0 + 1])),
                box_height_pct=height_pct,
            ))
            st.boxes += 1
            cooldown = exit_i + cfg.cooldown_bars
            state = IDLE

    return out, st
