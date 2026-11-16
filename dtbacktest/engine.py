"""组合层：把逐币候选交易放进同一个账户里跑。

逐币交易本身与权益无关（signals.py），这里只做三件事：准入（并发/停机/名单/涨幅榜）、
定仓（D3 固定→复利）、结算（D30–D32 成本）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import universe
from .config import Config
from .signals import Trade

BJ = "Asia/Shanghai"


@dataclass
class ExecutedTrade:
    symbol: str
    ts_entry: pd.Timestamp
    ts_exit: pd.Timestamp
    exit_reason: str
    exit_price: float
    p_high: float
    stop: float
    tp: float
    gross_r: float
    cost_r: float
    net_r: float
    risk: float
    pnl: float
    q: float
    entry_ref: float
    equity_after: float
    bars_held: int
    lots: int


@dataclass
class Rejections:
    capacity: int = 0
    halted: int = 0
    mcap: int = 0
    gainers: int = 0
    too_small: int = 0
    no_capital: int = 0

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class BacktestResult:
    cfg: Config
    trades: list[ExecutedTrade]
    equity_curve: pd.Series
    rejections: Rejections
    universe_size: int

    # ---------------- 汇总 ----------------
    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def final_equity(self) -> float:
        return self.equity_curve.iloc[-1] if len(self.equity_curve) else self.cfg.initial_capital

    def max_drawdown(self) -> tuple[float, float]:
        """返回 (金额, 比例)。基于逐事件盯市权益曲线。"""
        if self.equity_curve.empty:
            return 0.0, 0.0
        peak = self.equity_curve.cummax()
        dd = (self.equity_curve - peak).to_numpy()
        i = int(dd.argmin())
        worst_abs = float(dd[i])
        peak_at = float(peak.iloc[i])
        worst_pct = max(worst_abs / peak_at, -1.0) if peak_at else 0.0
        return worst_abs, worst_pct

    def summary(self) -> dict:
        wins = [t for t in self.trades if t.pnl > 0]
        losses = [t for t in self.trades if t.pnl <= 0]
        dd_abs, dd_pct = self.max_drawdown()
        rs = [t.net_r for t in self.trades]
        return {
            "trades": self.n_trades,
            "final_equity": self.final_equity,
            "total_return": self.final_equity / self.cfg.initial_capital - 1.0,
            "win_rate": len(wins) / max(self.n_trades, 1),
            "avg_r": float(np.mean(rs)) if rs else 0.0,
            "median_r": float(np.median(rs)) if rs else 0.0,
            "expectancy_r": float(np.mean(rs)) if rs else 0.0,
            "payoff": (np.mean([t.net_r for t in wins]) / abs(np.mean([t.net_r for t in losses])))
            if wins and losses else float("nan"),
            "max_dd_abs": dd_abs,
            "max_dd_pct": dd_pct,
            "avg_bars": float(np.mean([t.bars_held for t in self.trades])) if self.trades else 0.0,
            "fees_r": float(np.mean([t.cost_r for t in self.trades])) if self.trades else 0.0,
            "exit_mix": pd.Series([t.exit_reason for t in self.trades]).value_counts().to_dict(),
            "rejections": self.rejections.as_dict(),
        }


def _close_lookup(panel: dict[str, pd.DataFrame]):
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get(symbol: str, ts: pd.Timestamp) -> float:
        if symbol not in panel:
            return float("nan")
        if symbol not in cache:
            df = panel[symbol]
            cache[symbol] = (df.index.values.astype("datetime64[ns]"), df["close"].to_numpy("float64"))
        stamps, closes = cache[symbol]
        i = int(np.searchsorted(stamps, np.datetime64(ts.to_datetime64() if hasattr(ts, "to_datetime64") else ts), side="right")) - 1
        return float(closes[i]) if i >= 0 else float("nan")

    return get


def _gainers_rank(
    panel: dict[str, pd.DataFrame], lookback: int, ts_index: pd.DatetimeIndex
) -> pd.DataFrame:
    """24h 涨幅矩阵：只对**候选入场时刻**建表（D10 的横截面排名）。

    只按候选时刻建表是为了避开 800+ 条不同长度时间序列的索引对齐——那一步是 O(币×时间)
    的并集运算，在 3.4M 根 K 线上会把整次回测拖到十几分钟。
    """
    frames = {}
    for sym, df in panel.items():
        c = df["close"]
        frames[sym] = (c / c.shift(lookback) - 1.0).reindex(ts_index)
    return pd.DataFrame(frames, index=ts_index)


def run_backtest(
    cfg: Config,
    panel: dict[str, pd.DataFrame],
    candidates: dict[str, list[Trade]],
    mcap_table: dict[pd.Timestamp, set[str]] | None = None,
    use_gainers_filter: bool = False,
    use_mcap_filter: bool = True,
    filters: dict[str, dict] | None = None,
    funding_map: dict[str, pd.Series] | None = None,
) -> BacktestResult:
    """use_gainers_filter=False 时，涨幅榜只做**优先级**（Q34）：
    候选全收，同一时刻抢仓位时按排名先后；不再把 top50 当准入门槛。"""
    all_trades = [t for ts in candidates.values() for t in ts]

    ts_index = pd.DatetimeIndex(sorted({t.ts_entry for t in all_trades}))
    pct = _gainers_rank(panel, cfg.gainers_lookback_bars, ts_index) if len(ts_index) else None
    close_at = _close_lookup(panel)

    # 每笔候选的 24h 涨幅排名：既用于准入（旧口径），也用于同一时刻的排队优先级（Q34）
    rank: dict[int, int] = {}
    if pct is not None:
        for cand in all_trades:
            row = pct.loc[cand.ts_entry]
            val = row.get(cand.symbol, float("nan"))
            rank[id(cand)] = int((row > val).sum()) + 1 if np.isfinite(val) else 10**9
    # 同一根 K 线上多个信号抢仓位时，涨幅榜靠前的先拿
    all_trades.sort(key=lambda t: (t.ts_entry, rank.get(id(t), 10**9)))

    equity = cfg.initial_capital
    open_positions: dict[str, dict] = {}
    executed: list[ExecutedTrade] = []
    rejections = Rejections()
    curve_ts: list[pd.Timestamp] = [pd.Timestamp(cfg.start, tz="UTC")]
    curve_eq: list[float] = [equity]

    day = None
    day_start_equity = equity
    realized_today = 0.0
    consec_losses = 0
    halted = False

    def roll_day(ts: pd.Timestamp) -> None:
        nonlocal day, day_start_equity, realized_today, consec_losses, halted
        d = ts.tz_convert(BJ).date()
        if d != day:
            day = d
            day_start_equity = equity
            realized_today = 0.0
            consec_losses = 0
            halted = False

    def floating(ts: pd.Timestamp) -> float:
        total = 0.0
        for sym, p in open_positions.items():
            px = close_at(sym, ts)
            if not np.isfinite(px):
                continue
            total += p["q"] * (p["entry_ref"] - px)
        return total

    def mtm(ts: pd.Timestamp) -> float:
        return equity + floating(ts)

    def settle(ts: pd.Timestamp, trade: Trade) -> None:
        nonlocal equity, realized_today, consec_losses
        risk = trade["risk"]
        pnl = trade["net_r"] * risk
        equity += pnl
        realized_today += pnl
        consec_losses = consec_losses + 1 if pnl < 0 else 0
        executed.append(
            ExecutedTrade(
                symbol=trade["symbol"],
                ts_entry=trade["ts_entry"],
                ts_exit=trade["ts_exit"],
                exit_reason=trade["exit_reason"],
                exit_price=trade["exit_price"],
                p_high=trade["p_high"],
                stop=trade["stop"],
                tp=trade["tp"],
                gross_r=trade["gross_r"],
                cost_r=trade["cost_r"],
                net_r=trade["net_r"],
                risk=risk,
                pnl=pnl,
                q=trade["q"],
                entry_ref=trade["entry_ref"],
                equity_after=equity,
                bars_held=trade["bars_held"],
                lots=trade["lots"],
            )
        )

    for cand in all_trades:
        ts = cand.ts_entry
        roll_day(ts)

        # 1) 先处理已到期离场（同 ts 时离场优先，腾出仓位）
        for sym in [s for s, p in open_positions.items() if p["trade"]["ts_exit"] <= ts]:
            settle(open_positions[sym]["trade"]["ts_exit"], open_positions.pop(sym)["trade"])

        # 2) 停机判定（含破产线：回测路径也该被破产线终止，否则会拿破产后的账户继续交易）
        if halted or equity <= cfg.ruin_equity:
            halted = True
            rejections.halted += 1
            continue
        day_pnl = realized_today + floating(ts)
        if day_start_equity > 0 and day_pnl <= -cfg.daily_loss_limit * day_start_equity:
            halted = True
            rejections.halted += 1
            continue
        if consec_losses >= cfg.max_consecutive_losses:
            halted = True
            rejections.halted += 1
            continue

        # 3) 并发上限
        if len(open_positions) >= cfg.max_positions:
            rejections.capacity += 1
            continue

        # 4) 市值前 20
        if use_mcap_filter and mcap_table:
            if universe.base_asset(cand.symbol) in universe.excluded_bases(ts, mcap_table):
                rejections.mcap += 1
                continue

        # 5) 流动性下限（B3）
        if cfg.min_qv24 > 0 and cand.qv24 < cfg.min_qv24:
            rejections.gainers += 1
            continue

        # 5) 涨幅榜：默认只做优先级（Q34），旧口径用 use_gainers_filter=True 复现
        if use_gainers_filter and rank.get(id(cand), 10**9) > cfg.top_gainers:
            rejections.gainers += 1
            continue

        # 6) 定量与结算
        avg_full = 0.975 * cand.p_high
        D = cand.stop - avg_full
        if D <= 0:
            continue
        slip = cfg.slippage_rate(cand.qv24)
        taker = cand.exit_reason in {"stop", "cond", "time"}
        exit_eff = cand.exit_price * (1.0 + slip) if taker else cand.exit_price

        gross = sum(f.weight * (f.price - exit_eff) for f in cand.entries) / D
        fee_rate_out = cfg.taker_fee if taker else cfg.maker_fee
        fees = (
            sum(f.weight * f.price * cfg.maker_fee for f in cand.entries)
            + sum(f.weight * exit_eff * fee_rate_out for f in cand.entries)
        ) / D

        risk = cfg.risk_amount(equity)
        fund_r = 0.0
        if funding_map:
            fs = funding_map.get(cand.symbol)
            if fs is not None and len(fs):
                mask = (fs.index > cand.ts_entry) & (fs.index <= cand.ts_exit)
                # 正费率 = 多头付空头 → 空头收；负费率反之
                fund_r = float(fs[mask].sum()) * cand.avg_entry / D
        # D4：杠杆只封顶名义
        q = risk / D
        max_q = equity * cfg.leverage / max(cand.avg_entry, 1e-12)
        if q > max_q:
            q = max_q
        # 交易所硬约束：数量步长 / 最小数量 / 最小名义价值（否则开得出来只是幻觉）
        filt = (filters or {}).get(cand.symbol)
        if filt:
            import math

            step = filt.get("step") or 0.0
            if step > 0:
                q = math.floor(q / step) * step
            min_qty = filt.get("min_qty", 0.0)
            min_notional = filt.get("min_notional", 0.0)
            if q <= 0 or q < min_qty or q * cand.avg_entry < min_notional:
                rejections.too_small += 1
                continue
        if q <= 0:
            rejections.no_capital += 1
            continue

        rec = {
            "symbol": cand.symbol,
            "ts_entry": cand.ts_entry,
            "ts_exit": cand.ts_exit,
            "exit_reason": cand.exit_reason,
            "exit_price": cand.exit_price,
            "p_high": cand.p_high,
            "stop": cand.stop,
            "tp": cand.tp,
            "gross_r": gross,
            "cost_r": fees,
            "net_r": gross - fees + fund_r,
            "risk": risk,
            "q": q,
            "entry_ref": cand.avg_entry,
            "bars_held": cand.bars_held,
            "lots": len(cand.entries),
        }
        open_positions[cand.symbol] = {"trade": rec, "q": q, "entry_ref": cand.avg_entry}

        # 盯市曲线点
        curve_ts.append(ts)
        curve_eq.append(mtm(ts))

        # 若该笔交易在同一时刻已到期（bars_held=0 的极端情形），立即结算
        if cand.ts_exit <= ts:
            settle(cand.ts_exit, open_positions.pop(cand.symbol)["trade"])

    # 收尾：剩余仓位按 ts_exit 结算
    for sym in list(open_positions):
        settle(open_positions[sym]["trade"]["ts_exit"], open_positions.pop(sym)["trade"])

    curve_ts.append(pd.Timestamp(cfg.end, tz="UTC"))
    curve_eq.append(equity)
    curve = pd.Series(curve_eq, index=pd.DatetimeIndex(curve_ts)).sort_index()
    curve = curve[~curve.index.duplicated(keep="last")]

    return BacktestResult(
        cfg=cfg,
        trades=sorted(executed, key=lambda t: t.ts_exit),
        equity_curve=curve,
        rejections=rejections,
        universe_size=len(panel),
    )
