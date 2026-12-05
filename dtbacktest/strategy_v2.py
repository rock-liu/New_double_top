"""策略 V2 的信号与离场（见 docs/strategy-v2.md）。

与 v1 的区别：单档限价开仓、15m 止损（1.5×P_high）、4H DEA 穿零止盈、每池 50 根寿命、
真实资金费。逐币结果仍然与账户权益无关，仓位只在组合层施加。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import indicators as ind
from .config import Config

IDLE, P1, P2, P3 = "IDLE", "P1", "P2", "P3"


@dataclass
class V2Trade:
    symbol: str
    i_entry: int
    ts_entry: pd.Timestamp
    entry: float
    p_high: float
    stop: float
    exit_ts: pd.Timestamp
    exit_price: float
    exit_reason: str
    gross_r: float
    fee_r: float
    funding_r: float
    net_r: float
    holding_hours: float
    qv24: float


@dataclass
class V2Stats:
    cond1: int = 0
    cond2: int = 0
    cond3: int = 0
    timeout: int = 0
    support_fail: int = 0
    entries: int = 0


def _decay(dif: float, dea: float, dif_h: float, dea_h: float, ratio: float) -> bool:
    ok = True
    if dif_h > 0:
        ok = ok and (dif < ratio * dif_h)
    if dea_h > 0:
        ok = ok and (dea < ratio * dea_h)
    return ok


def detect_v2(
    bars: pd.DataFrame,
    symbol: str,
    cfg: Config,
    intraday: pd.DataFrame | None = None,
    funding: pd.Series | None = None,
    trace: list | None = None,
    *, freeze_p2_anchor: bool = False,
) -> tuple[list[V2Trade], V2Stats]:
    """bars: 4H（index=ts, tz-aware UTC）；intraday: 15m；funding: 8h 费率。"""
    o = bars["open"].to_numpy("float64")
    h = bars["high"].to_numpy("float64")
    lo = bars["low"].to_numpy("float64")
    c = bars["close"].to_numpy("float64")
    qv = bars["quote_volume"].to_numpy("float64")
    ts = bars.index
    n = len(c)
    stats = V2Stats()
    out: list[V2Trade] = []
    warm = cfg.lookback + cfg.macd_slow + cfg.macd_signal
    if n < warm + 10:
        return out, stats

    ema = ind.ema(c, cfg.ema_len)
    dif, dea, _ = ind.macd(c, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr = ind.atr(h, lo, c, cfg.atr_len)
    low_min = ind.rolling_min_exclusive(lo, cfg.lookback)

    have15 = intraday is not None and len(intraday) > 0
    if have15:
        # 注意：pandas 3 的 datetime64 可能不是纳秒精度（parquet 读回来常见 us），
        # 而 Timestamp.value 恒为纳秒。必须先统一到 ns，否则 searchsorted 会静默返回末尾。
        i15_ns = (pd.DatetimeIndex(intraday.index) + pd.Timedelta(minutes=15)).as_unit("ns").asi8
        i15_c = intraday["close"].to_numpy("float64")

    def ev(i: int, **kw) -> None:
        if trace is not None:
            trace.append({"i": i, "ts": ts[i], **kw})

    def exit_sim(i0: int, p_high: float, t_begin):
        """从成交根 i0 起找离场。返回 (exit_ts, price, reason)。"""
        stop_px = cfg.v2_stop_mult * p_high
        horizon = min(n - 1, i0 + cfg.max_hold_bars)
        t_end = ts[horizon] + pd.Timedelta(hours=4)

        if have15:
            left = int(np.searchsorted(i15_ns, t_begin.value, side="right"))
            right = int(np.searchsorted(i15_ns, t_end.value, side="right"))
            if right > left:
                dea_at = {ts[k] + pd.Timedelta(hours=4): dea[k] for k in range(i0, horizon + 1)}
                for k in range(left, right):
                    t15 = pd.Timestamp(int(i15_ns[k]), tz="UTC")
                    px = float(i15_c[k])
                    if px > stop_px:
                        return t15, px, "stop15"
                    dv = dea_at.get(t15)
                    if dv is not None and dv < 0:
                        return t15, px, "dea"
                k = right - 1
                return pd.Timestamp(int(i15_ns[k]), tz="UTC"), float(i15_c[k]), "time"

        # 无 15m 数据：退化为 4H 收盘判定
        for k in range(i0 + 1, horizon + 1):
            if c[k] > stop_px:
                return ts[k], c[k], "stop15"
            if dea[k] < 0:
                return ts[k], c[k], "dea"
        return ts[horizon], c[horizon], "time"

    state = IDLE
    p_high = float("nan")
    anchor = -1
    expire = -1
    cond3_bar = -1
    cooldown_until = -1

    for t in range(warm, n):
        if not np.isfinite(low_min[t]):
            continue
        if t < cooldown_until:
            continue

        if state == IDLE:
            if (
                h[t] >= cfg.double_mult * low_min[t]
                and c[t] > ema[t] and c[t - 1] > ema[t - 1] and c[t - 2] > ema[t - 2]
                and dif[t] > 0 and dea[t] > 0
            ):
                state, p_high, anchor = P1, c[t], t
                expire = t + cfg.pool_lifetime_bars
                stats.cond1 += 1
                ev(t, kind="cond1", p_high=p_high)
            continue

        if state == P1:
            if t > expire:
                state = IDLE
                stats.timeout += 1
                continue
            if h[t] > p_high:
                p_high, anchor = c[t], t
                expire = t + cfg.pool_lifetime_bars
                ev(t, kind="refresh", p_high=p_high)
                continue
            if lo[t] <= ema[t] * (1 + cfg.ema_band_pct):
                state, expire = P2, t + cfg.pool_lifetime_bars
                stats.cond2 += 1
                ev(t, kind="cond2", p_high=p_high)
            continue

        if state == P2:
            if t > expire:
                state = IDLE
                stats.timeout += 1
                continue
            # B（用户确认）：创新高 → 刷新锚点并退回观察池，与 v1 一致
            if not freeze_p2_anchor and h[t] > p_high:
                p_high, anchor = c[t], t
                state = P1
                expire = t + cfg.pool_lifetime_bars
                stats.timeout += 0
                ev(t, kind="refresh", p_high=p_high)
                continue
            if c[t] < cfg.v2_support_mult * ema[t]:
                state = IDLE
                stats.support_fail += 1
                continue
            if h[t] >= cfg.v2_entry_frac * p_high and _decay(
                dif[t], dea[t], dif[anchor], dea[anchor], cfg.v2_momentum_ratio
            ):
                state, expire = P3, t + cfg.pool_lifetime_bars
                cond3_bar = t
                stats.cond3 += 1
                ev(t, kind="cond3", p_high=p_high)
            continue

        if state == P3:
            if t > expire:
                state = IDLE
                stats.timeout += 1
                continue
            if t <= cond3_bar:
                continue
            # 止盈口径（用户选 1）：入场必须 DEA ≥ 0，之后第一次 DEA < 0 才平仓。
            # 否则规则3 允许的"入场时 DEA 已为负"会让止盈条件在开仓瞬间就成立。
            # 两档入场时，触发价是 0.95×P_high（而不是 P_high），否则会变成"冲到前高后
            # 才去补挂 95% 档"，成交价被开盘价顶上去了（这是第一次跑出 4% 胜率的原因）。
            gate = (cfg.entry1_frac * p_high
                    if (cfg.v2_exit_mode == "v1" and cfg.v2_entry_style == "two_lot")
                    else p_high)
            if h[t] >= gate and (cfg.v2_exit_mode != "dea" or dea[t-1] >= 0):
                entry = max(o[t], p_high)
                if cfg.v2_exit_mode == "v1":
                    stop_px = p_high * (1.0 + cfg.stop_buffer)
                    if cfg.v2_entry_style == "two_lot":
                        levels = [(cfg.entry1_frac * p_high, 0.5), (cfg.entry2_frac * p_high, 0.5)]
                    else:
                        levels = [(cfg.entry2_frac * p_high, 1.0)]
                    avg_level = sum(p * w for p, w in levels)
                    D = stop_px - avg_level
                    if D <= 0:
                        continue
                    tp_px = avg_level - cfg.tp_r * D
                    fills = []
                    for level, w in levels:
                        if h[t] >= level:
                            px = max(o[t], level)
                            if px < stop_px:
                                fills.append((px, w))
                    if not fills:
                        continue
                    exit_i, exit_px, reason = t, entry, "time"
                    prev_ok = False
                    nxt = len(fills)
                    for k in range(t + 1, min(n, t + cfg.max_hold_bars + 1)):
                        while nxt < len(levels) and h[k] >= levels[nxt][0]:
                            px = max(o[k], levels[nxt][0])
                            if px < stop_px:
                                fills.append((px, levels[nxt][1]))
                            nxt += 1
                        if h[k] >= stop_px:
                            exit_i, exit_px, reason = k, max(o[k], stop_px), "stop"
                            break
                        if lo[k] <= tp_px:
                            exit_i, exit_px, reason = k, min(o[k], tp_px), "tp"
                            break
                        body = abs(c[k] - o[k])
                        upper = h[k] - max(o[k], c[k])
                        lower = min(o[k], c[k]) - lo[k]
                        ok_bar = (c[k] > p_high and body >= cfg.body_ratio * (upper + lower)
                                  and body >= cfg.min_body_atr * atr[k])
                        if ok_bar and prev_ok:
                            exit_i, exit_px, reason = k, c[k], "cond"
                            break
                        prev_ok = ok_bar
                        if k - t >= cfg.max_hold_bars:
                            exit_i, exit_px, reason = k, c[k], "time"
                            break
                    exit_ts = ts[exit_i]
                    gross = sum(w * (px - exit_px) for px, w in fills) / D
                    fee = (sum(w * px for px, w in fills) * cfg.maker_fee
                           + sum(w for _, w in fills) * exit_px * cfg.taker_fee) / D
                    fund_r = 0.0
                    if funding is not None and len(funding):
                        mask = (funding.index > ts[t]) & (funding.index <= exit_ts)
                        fund_r = float(funding[mask].sum()) * avg_level / D
                    out.append(
                        V2Trade(
                            symbol=symbol, i_entry=t, ts_entry=ts[t],
                            entry=sum(w * px for px, w in fills) / sum(w for _, w in fills),
                            p_high=p_high, stop=stop_px, exit_ts=exit_ts, exit_price=exit_px,
                            exit_reason=reason, gross_r=gross, fee_r=fee, funding_r=fund_r,
                            net_r=gross - fee + fund_r,
                            holding_hours=(exit_ts - ts[t]).total_seconds() / 3600.0,
                            qv24=float(np.nansum(qv[max(0, t - 5): t + 1])),
                        )
                    )
                    stats.entries += 1
                    cooldown_until = t + cfg.cooldown_bars
                    state = IDLE
                    continue
                else:
                    entered = ts[t]
                    if have15:
                        period = intraday.loc[entered:entered+pd.Timedelta(hours=4)-pd.Timedelta(minutes=15)]
                        touches = period[period.high >= p_high]
                        if len(touches):
                            entered = touches.index[0]
                            entry = max(touches.open.iloc[0], p_high)
                    exit_ts, exit_px, reason = exit_sim(t, p_high, entered)
                    D = (cfg.v2_stop_mult - 1.0) * p_high
                gross = (entry - exit_px) / D
                fee = (entry * cfg.maker_fee + exit_px * cfg.taker_fee) / D
                fund_r = 0.0
                if funding is not None and len(funding):
                    mask = (funding.index > entered) & (funding.index <= exit_ts)
                    fund_r = float(funding[mask].sum()) * entry / D
                out.append(
                    V2Trade(
                        symbol=symbol, i_entry=t, ts_entry=entered, entry=entry, p_high=p_high,
                        stop=cfg.v2_stop_mult * p_high, exit_ts=exit_ts, exit_price=exit_px,
                        exit_reason=reason, gross_r=gross, fee_r=fee, funding_r=fund_r,
                        net_r=gross - fee + fund_r,
                        holding_hours=(exit_ts - entered).total_seconds() / 3600.0,
                        qv24=float(np.nansum(qv[max(0, t - 5): t + 1])),
                    )
                )
                stats.entries += 1
                cooldown_until = t + cfg.cooldown_bars
                state = IDLE
            continue

    return out, stats
