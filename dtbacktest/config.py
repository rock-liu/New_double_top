"""全部可调参数，唯一来源。任何魔数都必须出现在这里，并对应 docs/spec.md 的一条决策。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Config:
    # ---- 资金与风险 (D1–D5) ----
    initial_capital: float = 10_000.0
    ruin_pct_of_initial: float = 0.25
    risk_fixed: float = 200.0
    risk_switch_equity: float = 20_000.0
    risk_pct: float = 0.02
    daily_loss_limit: float = 0.10
    max_consecutive_losses: int = 5
    leverage: float = 5.0
    leverage_multiplier: bool = False
    max_positions: int = 5
    cooldown_bars: int = 20

    # ---- 信号 (D13–D22) ----
    ema_len: int = 20
    lookback: int = 50
    double_mult: float = 2.0
    ema_band_pct: float = 0.10
    ema_bypass_pct: float = 0.10
    entry1_frac: float = 0.95
    entry2_frac: float = 1.00
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    momentum_ratio: float = 0.20
    prep_lifetime_bars: int = 20
    # D22 的两种落地方式：
    #   confirm_then_limit —— 条件3 收盘确认后才挂 95% 限价（Q25 的原决定）。实测副作用：
    #                         确认时价格已在 95% 之上，挂单=市价追空，只有 3.3% 的成交落在 95%。
    #   resting_limit      —— 回踩进带且动能达标即挂两档限价，等价格自己上来；成交时用上一根
    #                         已收盘 K 线复核动能，避免未来函数。
    entry_mode: str = "resting_limit"

    # ---- 策略 V2（docs/strategy-v2.md）----
    pool_lifetime_bars: int = 50     # 每个观察池的寿命（4H 根数）
    v2_entry_frac: float = 0.90      # 观察池2 的价格门槛（0.9 × P_high）
    v2_momentum_ratio: float = 0.80  # DIF/DEA 需低于前高的 80%
    v2_stop_mult: float = 1.50       # 15m 收盘 > 1.5 × P_high 止损
    v2_support_mult: float = 0.50    # 观察池1 的支撑失效线（close < 0.5 × EMA20）
    v2_funding: bool = True          # 按历史真实资金费率计费
    # 离场口径：dea = V2 原规则（15m 1.5×P_high 止损 / 4H DEA 穿零止盈）
    #           v1  = 回到 V1（1.01×P_high 硬止损 / 5R 止盈 / 两根实体阳线 / 180 根）
    v2_exit_mode: str = "dea"
    v2_entry_style: str = "single"   # single = 只挂 P_high；two_lot = 0.95P + P_high（V1 口径）
    # D13：0 = 观察池/观察池1 无时限（需求"不限定 K 线数量"）。非 0 时从前高起算超时退回 IDLE，
    # 否则每个币整个历史只可能走一次状态机，成交密度被结构性压到 ~0.25 笔/币/年。
    state_timeout_bars: int = 0
    # V2 的条件1 附加过滤（单独接到 v1 上验证）：最近 3 根收盘各自站上 EMA20，且 DIF/DEA 均 > 0
    cond1_extra: bool = False
    # A1：浮盈达到 N×R 后把止损移到成本价（0 = 关闭）
    breakeven_at_r: float = 0.0
    # B3：入场要求 24h 成交额下限（USDT；0 = 关闭）
    min_qv24: float = 0.0

    # ---- 策略 V3（docs/strategy-v3.md）----
    v3_box_max_height: float = 0.25   # 箱体紧度上限 (top-bottom)/bottom
    v3_touch_frac: float = 0.98       # "第二次摸到前高"的收盘阈值
    v3_peak_high: float = 99.0        # 第二峰收盘相对首峰的上限（99=不设上限）
    v3_stop_intrabar: bool = False    # False=收盘价>止损才平（用户口径）；True=盘中触及即平
    # 入场质量过滤（按编号依次添加）
    v3_vol_ratio: float = 9.9         # 第二峰成交量 <= 首峰 × 该比例（9.9=关闭）
    v3_min_pullback: float = 0.0      # 回踩深度下限（相对首峰，0=关闭）
    v3_min_peak_gap: int = 0          # 两峰之间最少 K 线数（0=关闭）
    v3_momentum_ratio: float = 0.80   # DIF/DEA 需 <= 前峰 80%
    v3_stop_mult: float = 1.15        # V3.3：止损 = first_peak × 1.15
    v3_breakout_reset: float = 0.03   # 高出首峰 3% 视为新一浪
    # ---- 策略 V3（docs/strategy-v3.2.md）：默认口径 = C2 ----
    double_mult: float = 1.5          # C2：1.5×（v3.0-base 原为 2.0）
    v3_pullback_pct: float = 0.08     # 回踩 = 距首峰回撤 >= 8%
    v3_ema_band: float = 0.20         # 仅用于诊断，不参与判定
    v3_min_qv24: float = 5e7          # 信号当根 24h 成交额下限（5000 万）
    v3_min_rr: float = 0.0            # 0 = 止盈用 pump_start×1.2（C2 口径）
    v3_max_pump_ratio: float = 0.0    # 首峰/起涨点 上限（0=不限；V3.3 候选）
    v3_warn_frac: float = 0.90        # 提前预警：收盘达到首峰的 90% 即提醒
    v3_min_target_r: float = 0.0      # 目标距离下限（0=关闭；实测 1.5 会更差，见 commit）
    v3_target_mult: float = 1.20      # 止盈 = 起涨点 × 1.2
    v3_watch_bars: int = 0            # 首峰后观察上限（0=不限制；实测 50 根过滤会更差）

    # ---- 仓位与离场 (D23–D29) ----
    stop_buffer: float = 0.01
    tp_r: float = 5.0
    body_ratio: float = 2.0
    min_body_atr: float = 0.5
    atr_len: int = 14
    max_hold_bars: int = 180

    # ---- 成本 (D30–D32) ----
    maker_fee: float = 0.0002
    taker_fee: float = 0.0005
    funding_hours: int = 8
    slip_large_bp: float = 5.0      # 24h 成交额 > 1e8
    slip_mid_bp: float = 10.0       # 1e7–1e8
    slip_small_bp: float = 25.0     # < 1e7
    slip_large_qv: float = 1e8
    slip_mid_qv: float = 1e7

    # ---- 样本 (D7–D12) ----
    start: str = "2022-11-01"
    end: str = "2026-10-31"
    exclude_top_mcap: int = 20
    top_gainers: int = 50
    gainers_lookback_bars: int = 6   # 4h × 6 = 24h

    # ---- 蒙特卡洛 (D34–D41) ----
    mc_paths: int = 10_000
    mc_cut: float = 0.0
    mc_method: str = "iid"
    mc_block: int = 10
    seed: int = 42

    # ---- 元信息 ----
    tags: tuple[str, ...] = field(default_factory=tuple)

    # ---- 派生 ----
    @property
    def ruin_equity(self) -> float:
        """D2：破产线 = 初始本金的 25%。"""
        return self.initial_capital * self.ruin_pct_of_initial

    def risk_amount(self, equity: float) -> float:
        """D3：开仓时点判定，固定 200 直到权益跨过 2 万，之后 2% 复利。"""
        if equity <= self.risk_switch_equity:
            return self.risk_fixed
        return equity * self.risk_pct

    def slippage_rate(self, quote_volume_24h: float) -> float:
        """D31：按信号日 24h 成交额分档，返回单边比例。"""
        if quote_volume_24h >= self.slip_large_qv:
            return self.slip_large_bp / 10_000
        if quote_volume_24h >= self.slip_mid_qv:
            return self.slip_mid_bp / 10_000
        return self.slip_small_bp / 10_000

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ruin_equity"] = self.ruin_equity
        return d
