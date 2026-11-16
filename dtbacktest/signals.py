"""信号状态机：观察池 → 观察池1 → 开仓准备 → 成交 → 离场。

每一笔候选交易完全由该币自身的 K 线决定，**与账户权益无关**：仓位只在组合层施加。
这让"回测"与"蒙特卡洛"共用同一批 R 倍数（spec D35）。

trace 参数给 `replay` 用：逐 bar 记录判定数值与状态迁移，用来人工核对（spec D45/Q22）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import indicators as ind
from .config import Config

IDLE, WATCH, WATCH1, PREP = "IDLE", "WATCH", "WATCH1", "PREP"


@dataclass
class Fill:
    i: int
    price: float
    weight: float


@dataclass
class Trade:
    symbol: str
    i_signal: int
    i_entry: int
    entries: list[Fill]
    avg_entry: float
    stop: float
    tp: float
    exit_i: int
    exit_price: float
    exit_reason: str
    gross_r: float
    qv24: float
    p_high: float
    dif_ratio: float
    bars_held: int
    ts_signal: pd.Timestamp
    ts_entry: pd.Timestamp
    ts_exit: pd.Timestamp


@dataclass
class SymbolStats:
    cond1: int = 0
    cond2: int = 0
    cond3_candidates: int = 0
    cond3_passed: int = 0
    cond3_failed_decay: int = 0
    refresh: int = 0
    support_fail: int = 0
    prep_expired: int = 0
    timeout: int = 0
    cond_bars: int = 0        # 持仓期内满足"收盘站上前高 + 实体占优"的单根 K 线数
    cond_pairs: int = 0       # 其中与上一根连成一对的次数（= 条件式止损触发条件）
    trades: int = 0
    open_trades: int = 0

    def as_row(self) -> dict:
        return self.__dict__.copy()


def _decay_ok(dif: float, dea: float, dif_h: float, dea_h: float, ratio: float) -> bool:
    """D18：两条都要满足；前高值为负时该条自动满足（D20）。"""
    ok = True
    if dif_h > 0:
        ok = ok and (dif <= ratio * dif_h)
    if dea_h > 0:
        ok = ok and (dea <= ratio * dea_h)
    return ok


def detect_trades(
    bars: pd.DataFrame, symbol: str, cfg: Config, trace: list | None = None
) -> tuple[list[Trade], SymbolStats]:
    """bars: index=ts(UTC)，列 open/high/low/close/volume/quote_volume。"""
    o = bars["open"].to_numpy("float64")
    h = bars["high"].to_numpy("float64")
    lo = bars["low"].to_numpy("float64")
    c = bars["close"].to_numpy("float64")
    qv = bars["quote_volume"].to_numpy("float64")
    ts = bars.index

    n = len(c)
    stats = SymbolStats()
    trades: list[Trade] = []
    warmup = cfg.lookback + cfg.macd_slow + cfg.macd_signal
    if n < warmup + 10:
        return trades, stats

    ema20 = ind.ema(c, cfg.ema_len)
    dif, dea, _ = ind.macd(c, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr14 = ind.atr(h, lo, c, cfg.atr_len)
    low_min = ind.rolling_min_exclusive(lo, cfg.lookback)

    band_hi_mult = 1.0 + cfg.ema_band_pct
    band_lo_mult = 1.0 - cfg.ema_bypass_pct

    state = IDLE
    anchor_high = -1
    p_high = float("nan")
    h_high = float("nan")
    cond3_bar = -1
    dif_ratio = float("nan")
    dif_peak_now = -np.inf
    deadline = -1
    cooldown_until = -1
    pos: dict | None = None

    def ev(i: int, **kw) -> None:
        if trace is not None:
            trace.append({"i": i, "ts": ts[i], "state": state, **kw})

    def close_position(i: int, price: float, reason: str) -> None:
        nonlocal pos, state, cooldown_until
        D = pos["D"]
        gross = sum(f.weight * (f.price - price) for f in pos["fills"]) / D
        wsum = sum(f.weight for f in pos["fills"])
        avg = sum(f.weight * f.price for f in pos["fills"]) / wsum if wsum else float("nan")
        trades.append(
            Trade(
                symbol=symbol,
                i_signal=pos["i_signal"],
                i_entry=pos["i_entry"],
                entries=list(pos["fills"]),
                avg_entry=avg,
                stop=pos["stop"],
                tp=pos["tp"],
                exit_i=i,
                exit_price=price,
                exit_reason=reason,
                gross_r=gross,
                qv24=pos["qv24"],
                p_high=pos["p_high"],
                dif_ratio=pos["dif_ratio"],
                bars_held=i - pos["i_entry"],
                ts_signal=ts[pos["i_signal"]],
                ts_entry=ts[pos["i_entry"]],
                ts_exit=ts[i],
            )
        )
        ev(i, kind="exit", reason=reason, price=price, gross_r=gross)
        cooldown_until = i + cfg.cooldown_bars
        pos = None
        state = IDLE

    for t in range(warmup, n):
        if not np.isfinite(low_min[t]):
            continue

        # ---------------- 已有持仓：只管离场 ----------------
        if pos is not None:
            if t == pos["i_entry"]:
                continue  # 成交当根不判离场：当根 open 早于成交，用了就是偷看
            if len(pos["fills"]) == 1 and h[t] >= pos["pending_level"]:
                price = max(o[t], pos["pending_level"])
                if price < pos["stop"]:
                    pos["fills"].append(Fill(t, price, 0.5))
                    ev(t, kind="entry2", price=price)

            stop = pos["cur_stop"]
            tp = pos["tp"]
            if h[t] >= stop:
                close_position(t, max(o[t], stop), "stop")
                continue
            if lo[t] <= tp:
                close_position(t, min(o[t], tp), "tp")
                continue

            body = abs(c[t] - o[t])
            upper = h[t] - max(o[t], c[t])
            lower = min(o[t], c[t]) - lo[t]
            ok_bar = (
                c[t] > p_high
                and body >= cfg.body_ratio * (upper + lower)
                and body >= cfg.min_body_atr * atr14[t]
            )
            if ok_bar:
                stats.cond_bars += 1
            if ok_bar and pos.get("prev_bar_ok", False):
                stats.cond_pairs += 1
                close_position(t, c[t], "cond")
                continue
            pos["prev_bar_ok"] = ok_bar
            if (cfg.breakeven_at_r > 0 and not pos.get("be", False)
                    and lo[t] <= pos["avg_full"] - cfg.breakeven_at_r * pos["D"]):
                pos["be"] = True
                pos["cur_stop"] = pos["avg_full"]

            if t - pos["i_entry"] >= cfg.max_hold_bars:
                close_position(t, c[t], "time")
            continue

        if t < cooldown_until:
            continue

        # ---------------- 状态机 ----------------
        if state == IDLE:
            ok = h[t] >= cfg.double_mult * low_min[t]
            if ok and cfg.cond1_extra:
                ok = (
                    c[t] > ema20[t] and c[t - 1] > ema20[t - 1] and c[t - 2] > ema20[t - 2]
                    and dif[t] > 0 and dea[t] > 0
                )
            if ok:
                state = WATCH
                anchor_high, p_high, h_high = t, c[t], h[t]
                stats.cond1 += 1
                ev(t, kind="cond1", p_high=p_high, h_high=h_high,
                   ratio=h[t] / low_min[t], threshold=cfg.double_mult)
            continue

        if state == WATCH:
            if cfg.state_timeout_bars and t - anchor_high > cfg.state_timeout_bars:
                state = IDLE
                stats.timeout += 1
                ev(t, kind="timeout", bars=t - anchor_high)
                continue
            if h[t] > h_high:
                anchor_high, p_high, h_high = t, c[t], h[t]
                stats.refresh += 1
                ev(t, kind="refresh", p_high=p_high, h_high=h_high)
                continue
            if lo[t] <= ema20[t] * band_hi_mult:
                state = WATCH1
                dif_peak_now = -np.inf
                stats.cond2 += 1
                ev(t, kind="cond2", low=lo[t], ema=ema20[t], band=band_hi_mult)
            continue

        if state == WATCH1:
            if cfg.state_timeout_bars and t - anchor_high > cfg.state_timeout_bars:
                state = IDLE
                stats.timeout += 1
                ev(t, kind="timeout", bars=t - anchor_high)
                continue
            if h[t] > h_high:
                anchor_high, p_high, h_high = t, c[t], h[t]
                state = WATCH
                stats.refresh += 1
                ev(t, kind="refresh", p_high=p_high, h_high=h_high)
                continue
            if c[t] < ema20[t] * band_lo_mult:
                state = WATCH
                stats.support_fail += 1
                ev(t, kind="support_fail", close=c[t], ema=ema20[t])
                continue
            dif_peak_now = max(dif_peak_now, dif[t])
            if cfg.entry_mode == "resting_limit":
                # 回踩带内 + 动能已衰减 → 立刻挂两档限价，等价格自己上来（成交价才是真的 95%）
                if _decay_ok(dif[t], dea[t], dif[anchor_high], dea[anchor_high], cfg.momentum_ratio):
                    stats.cond3_passed += 1
                    state = PREP
                    cond3_bar = t
                    deadline = t + cfg.prep_lifetime_bars
                    peak = max(dif_peak_now, dif[t])
                    dif_ratio = float(peak / dif[anchor_high]) if dif[anchor_high] != 0 else float("nan")
                    ev(t, kind="cond3_pass", close=c[t], target=cfg.entry1_frac * p_high,
                       dif=dif[t], dif_high=dif[anchor_high], dea=dea[t], dea_high=dea[anchor_high],
                       dif_ratio=dif_ratio, deadline=deadline)
                continue
            if c[t] >= cfg.entry1_frac * p_high:
                stats.cond3_candidates += 1
                dif_h, dea_h = dif[anchor_high], dea[anchor_high]
                if _decay_ok(dif[t], dea[t], dif_h, dea_h, cfg.momentum_ratio):
                    stats.cond3_passed += 1
                    state = PREP
                    cond3_bar = t
                    deadline = t + cfg.prep_lifetime_bars
                    peak = max(dif_peak_now, dif[t])
                    dif_ratio = float(peak / dif_h) if dif_h != 0 else float("nan")
                    ev(t, kind="cond3_pass", close=c[t], target=cfg.entry1_frac * p_high,
                       dif=dif[t], dif_high=dif_h, dea=dea[t], dea_high=dea_h,
                       dif_ratio=dif_ratio, deadline=deadline)
                else:
                    stats.cond3_failed_decay += 1
                    ev(t, kind="cond3_fail", close=c[t], target=cfg.entry1_frac * p_high,
                       dif=dif[t], dif_high=dif_h, dea=dea[t], dea_high=dea_h)
                continue
            continue

        if state == PREP:
            if h[t] > h_high:
                anchor_high, p_high, h_high = t, c[t], h[t]
                state = WATCH
                stats.refresh += 1
                ev(t, kind="refresh", p_high=p_high, h_high=h_high)
                continue
            if t > deadline:
                state = WATCH1
                stats.prep_expired += 1
                ev(t, kind="prep_expired")
                continue

            # resting 模式：成交前用**上一根已收盘**K 线复核动能，避免用到当根收盘价（未来函数）
            if cfg.entry_mode == "resting_limit" and not _decay_ok(
                dif[t - 1], dea[t - 1], dif[anchor_high], dea[anchor_high], cfg.momentum_ratio
            ):
                continue

            level1 = cfg.entry1_frac * p_high
            level2 = cfg.entry2_frac * p_high
            avg_full = (cfg.entry1_frac + cfg.entry2_frac) / 2.0 * p_high
            stop = p_high * (1.0 + cfg.stop_buffer)
            D = stop - avg_full
            if D <= 0:
                state = WATCH1
                continue

            fills: list[Fill] = []
            if h[t] >= level1:
                p1 = max(o[t], level1)
                # 成交价已到/穿过止损：形态已被破坏，这一档不允许开（否则"止损"会变成盈利离场）
                if p1 < stop:
                    fills.append(Fill(t, p1, 0.5))
                    if h[t] >= level2:
                        p2 = max(o[t], level2)
                        if p2 < stop:
                            fills.append(Fill(t, p2, 0.5))
            if not fills:
                continue

            pos = {
                "fills": fills,
                "i_entry": t,
                "i_signal": cond3_bar,
                "stop": stop,
                "cur_stop": stop,
                "avg_full": avg_full,
                "be": False,
                "tp": avg_full - cfg.tp_r * D,
                "D": D,
                "qv24": float(np.nansum(qv[max(0, t - 5): t + 1])),
                "p_high": p_high,
                "dif_ratio": dif_ratio,
                "prev_bar_ok": False,
                "pending_level": level2,
            }
            stats.trades += 1
            for f in fills:
                ev(t, kind="entry1" if f is fills[0] else "entry2", price=f.price,
                   stop=stop, tp=pos["tp"])
            continue

    if pos is not None:
        stats.open_trades += 1
    return trades, stats
