"""策略 V3（用户澄清版）：第二峰做空，止盈=起涨点×1.2，止损=首峰×1.2。

没有箱体概念——参考图里的方框只是"要抓这类形态"的标注。
五段结构：拉升 → 首峰 → 回踩 → 第二峰(≈首峰高, MACD 减弱) → 下跌。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import indicators as ind
from .config import Config

IDLE, WATCH = "IDLE", "WATCH"


def validation_config() -> Config:
    base = Config()
    return replace(base, double_mult=1.5, v3_max_pump_ratio=5.0,
                   v3_stop_mult=1.15, v3_target_mult=1.2, maker_fee=base.taker_fee)


@dataclass
class V3Trade:
    symbol: str
    ts_entry: pd.Timestamp
    entry: float
    first_peak: float
    pump_start: float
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
    target_r: float


@dataclass
class V3Stats:
    cond1: int = 0
    pullbacks: int = 0
    entries: int = 0
    invalid: int = 0


def detect_v3(
    bars: pd.DataFrame,
    symbol: str,
    cfg: Config,
    funding: pd.Series | None = None,
    trace: list | None = None,
    *, ema_pullback: bool = False,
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
    trough = float("inf")
    pump_start = float("nan")
    first_peak = float("nan")
    peak_idx = -1
    seen_pullback = False
    cooldown = -1

    for t in range(warm, n):
        if not np.isfinite(low_min[t]) or t < cooldown:
            continue

        if state == IDLE:
            if h[t] >= cfg.double_mult * low_min[t] and ema[t] > ema[max(0, t - 20)]:
                state = WATCH
                pump_start = lo[t]          # 起涨点 = 触发那根的最低价
                first_peak, peak_idx = h[t], t
                trough = lo[t]
                seen_pullback = False
                st.cond1 += 1
                if trace is not None:
                    trace.append({"i": t, "ts": ts[t], "kind": "cond1", "first_peak": first_peak})
            continue

        # WATCH：维护首峰；新高（+3%）视为新一浪，重置
        # 退出条件：首峰起 50 根内没等到第二峰，或价格已跌破起涨点（结构破坏）
        if ((cfg.v3_watch_bars and t - peak_idx > cfg.v3_watch_bars)
                or c[t] < pump_start):
            state = IDLE
            st.invalid += 1
            continue
        if h[t] > first_peak * (1.0 + cfg.v3_breakout_reset):
            first_peak, peak_idx = h[t], t
            trough = lo[t]
            seen_pullback = False
            continue
        trough = min(trough, lo[t])
        # V3 base（C2）：回踩 = 距首峰回撤 >= 8%
        touched = (abs(lo[t] - ema[t]) <= cfg.v3_ema_band * ema[t] if ema_pullback
                   else lo[t] <= first_peak * (1 - cfg.v3_pullback_pct))
        if touched:
            seen_pullback = True
        if not seen_pullback or t <= peak_idx:
            continue

        # 提前预警（V3.4-warn）：价格已接近首峰（默认 90%），但完整信号还没成立
        signal_ready = (
            cfg.v3_touch_frac * first_peak <= c[t] <= cfg.v3_peak_high * first_peak
            and dif[t] <= cfg.v3_momentum_ratio * dif[peak_idx]
            and dea[t] <= cfg.v3_momentum_ratio * dea[peak_idx]
        )
        if (
            trace is not None
            and t == n - 1
            and c[t] >= cfg.v3_warn_frac * first_peak
            and not signal_ready
        ):
            base_dif = dif[peak_idx] if dif[peak_idx] > 0 else float("nan")
            base_dea = dea[peak_idx] if dea[peak_idx] > 0 else float("nan")
            trace.append(dict(
                kind="armed", ts=ts[t], first_peak=first_peak, pump_start=pump_start,
                close=float(c[t]), peak_age=t - peak_idx,
                dif_ratio=float(dif[t] / base_dif) if base_dif == base_dif else None,
                dea_ratio=float(dea[t] / base_dea) if base_dea == base_dea else None,
                gap_pct=float(c[t] / first_peak - 1),
                qv24=float(np.nansum(qv[max(0, t - 5): t + 1])),
            ))

        # 第二峰：收盘回到首峰 98% 附近 + MACD 明显减弱
        if (
            cfg.v3_touch_frac * first_peak <= c[t] <= cfg.v3_peak_high * first_peak
            and dif[t] <= cfg.v3_momentum_ratio * dif[peak_idx]
            and dea[t] <= cfg.v3_momentum_ratio * dea[peak_idx]
            and (cfg.v3_min_peak_gap <= 0 or t - peak_idx >= cfg.v3_min_peak_gap)
            and (trough / first_peak) <= (1 - cfg.v3_min_pullback) + 1e-12
            and qv[t] <= cfg.v3_vol_ratio * qv[peak_idx]
        ):
            qv24 = float(np.nansum(qv[max(0, t - 5): t + 1]))
            if qv24 < cfg.v3_min_qv24:
                continue          # V3 base（C2）：24h 成交额不足，不入场
            if cfg.v3_max_pump_ratio > 0 and first_peak / pump_start > cfg.v3_max_pump_ratio:
                continue          # V3.3：涨幅过大的形态（止损相对太窄）跳过
            k0 = t + 1
            if k0 >= n:
                if trace is not None:
                    trace.append(dict(kind="pending", ts=ts[t], first_peak=first_peak,
                                      pump_start=pump_start, qv24=qv24))
                break
            entry = o[k0]
            stop = first_peak * cfg.v3_stop_mult
            # V3 base（C2）：止盈 = 起涨点 × 1.2
            target = pump_start * cfg.v3_target_mult
            if cfg.v3_min_rr > 0:
                target = min(entry - cfg.v3_min_rr * (stop - entry), target)
            D = stop - entry
            if D <= 0 or target >= entry:
                state = IDLE
                st.invalid += 1
                continue

            exit_i, exit_px, reason = k0, entry, "time"
            for k in range(k0, min(n, k0 + cfg.max_hold_bars + 1)):
                hit_stop = (h[k] >= stop) if cfg.v3_stop_intrabar else (c[k] > stop)
                if hit_stop:
                    exit_i = k
                    exit_px = max(o[k], stop) if cfg.v3_stop_intrabar else c[k]
                    reason = "stop"
                    break
                if lo[k] <= target:
                    exit_i, exit_px, reason = k, min(o[k], target), "target"
                    break
                if k - k0 >= cfg.max_hold_bars:
                    exit_i, exit_px, reason = k, c[k], "time"
                    break

            else:
                # An open position at the data boundary blocks later signals.
                break

            exit_ts = ts[exit_i]
            gross = (entry - exit_px) / D
            fee = (entry * cfg.maker_fee + exit_px * cfg.taker_fee) / D
            fund_r = 0.0
            if funding is not None and len(funding):
                mask = (funding.index > ts[k0]) & (funding.index <= exit_ts)
                fund_r = float(funding[mask].sum()) * entry / D
            out.append(V3Trade(
                symbol=symbol, ts_entry=ts[k0], entry=entry, first_peak=first_peak,
                pump_start=pump_start, stop=stop, target=target, exit_ts=exit_ts,
                exit_price=exit_px, exit_reason=reason, gross_r=gross, fee_r=fee,
                funding_r=fund_r, net_r=gross - fee + fund_r,
                holding_hours=(exit_ts - ts[k0]).total_seconds() / 3600.0,
                qv24=qv24,
                target_r=(entry - target) / D,
            ))
            st.entries += 1
            cooldown = exit_i + cfg.cooldown_bars
            state = IDLE

    return out, st
