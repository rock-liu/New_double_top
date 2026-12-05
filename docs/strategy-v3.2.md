# V3.2 完整策略（审计版）—— V3 base = C2

- `VERSION`：**3.2.0**
- 用户裁定：**C2 定为 v3 base**（回滚 V3.1 的两处改动：EMA 带回踩、≥5R 止盈）
- 代码：`dtbacktest/strategy_v3.py`；`config.py` 的 `v3_*` 段默认值即本版本口径

## 0. 基础定义

- 周期 4H（UTC）；指标只用收盘价
- `EMA20` = EMA(20)，α = 2/21
- `MACD(12,26,9)`：`DIF = EMA12 − EMA26`，`DEA = EMA9(DIF)`
- `pump_start` = 条件1 触发那根的**最低价**（起涨点）
- `first_peak` = 拉升最高价（首峰），`peak_idx` = 其下标

## 1. 条件 1 —— 识别拉升

```
high[t] ≥ 1.5 × min(low[t-50 … t-1])     # double_mult = 1.5（C2 口径）
且 EMA20[t] > EMA20[t-20]
```

→ 进入 WATCH；`pump_start = low[t]`，`first_peak = high[t]`。

## 2. 观察期规则

| 事件 | 动作 |
|---|---|
| `close[t] < pump_start` | 重置回 IDLE |
| `high[t] > first_peak × 1.03` | 重开一浪（首峰更新） |
| `low[t] ≤ first_peak × 0.92` | 标记"已回踩"（距首峰回撤 ≥ 8%） |
| 观察期寿命 | 无时限（`v3_watch_bars = 0`） |

## 3. 条件 2 —— 第二峰入场

同一根 4H 收盘同时满足：

```
① close[t] ≥ 0.98 × first_peak        # 回到首峰 98%，无上限
② DIF[t] ≤ 0.80 × DIF[peak_idx]
③ DEA[t] ≤ 0.80 × DEA[peak_idx]
④ 已回踩（≥8%）
⑤ t > peak_idx
⑥ 当根 24h 成交额 ≥ 5000 万 USDT     # v3_min_qv24 = 5e7
```

→ **下一根开盘**做空。

## 4. 止损 / 止盈

| 项 | 规则 |
|---|---|
| 止损 | `first_peak × 1.20`；默认**收盘价** > 止损价才平（可切盘中） |
| 止盈 | `pump_start × 1.20`；`low ≤` 止盈价时按 `min(open, 止盈价)` 成交 |
| 时间止损 | 180 根 4H |
| 冷却 | 20 根 |
| R | `止损 − 入场` ≈ 11% |

## 5. 成本与仓位

- 入场 maker 0.02%，离场 taker 0.05%
- 资金费：真实 8h 费率逐点计提
- 单笔风险 200U（权益≤2万）/ 2%（>2万）
- 名义 = 风险 / R距离（R=11% 时 ≈ 0.18 × 权益）
- 组合：并发 ≤5、日亏 10% 或连亏 5 笔停手、排除市值前 20

绩效与样本口径见[历版重测](conclusion.md)。
