# dtbacktest — 4H 双顶做空：回测与蒙特卡洛

最新研究见 [V4.0 分钟成交审计及前向模拟](docs/strategy-v4.0.md)。九组均未通过实盘验收。另见 [V3.8 研究](docs/strategy-v3.8.md)。

对币安山寨币的"4H 双顶做空"策略做离线回测，并按参考图的版式输出蒙特卡洛报告。
需求原文见 `需求.txt`，决策登记表见 [docs/spec.md](docs/spec.md)，术语见 [GLOSSARY.md](GLOSSARY.md)。

V1.0 至 V3.7 的策略规则、版本变化及蒙特卡洛结果见[历版策略总览](docs/conclusion.md)。复跑命令为 `python -m scripts.version_audit`。

## 当前策略入口

- 实时 Telegram 通知使用 V3.4。双击 [Start-Telegram-Monitor.bat](Start-Telegram-Monitor.bat) 启动本机计划任务。前台运行使用 `python -m scripts.monitor`，本地观察加 `--paper-only`。
- V3.4 历史验证运行 `python -m scripts.validate_v34`，15M 执行对照运行 `python -m scripts.validate_v34_15m`。详见 [V3.4 规则](docs/strategy-v3.4.md)。
- V3.5 风控与 V3.6 低二峰属于离线研究。已验证的结果见 [V3.5 报告](runs/v3.5/REPORT.md) 和 [V3.6 结论](docs/strategy-v3.6.md)。
- 早期版本的研究脚本可在清理前的提交 `ed2022d` 中查看。下方 CLI 用于维护历史基线。

## 历史基线 CLI

用 bundled Python（3.12，带 numpy/pandas/pyarrow/pytest）：

```bash
PY="C:/Users/cao70/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe"

"$PY" -m dtbacktest fetch      --workers 14               # 拉全池 4h 月档并缓存
"$PY" -m dtbacktest probe      --symbols 120             # 容量探针：信号/成交密度
"$PY" -m dtbacktest replay     SOLUSDT --from 2024-01-01 --to 2025-12-31
"$PY" -m dtbacktest backtest   --symbols 120             # 交易日志 → out/trades.csv
"$PY" -m dtbacktest report     --mc-paths 10000          # 报告 → out/report.txt
"$PY" -m pytest tests -q
```

## 结构

| 文件 | 职责 |
|---|---|
| `dtbacktest/config.py` | 全部可调参数，每条对应 spec 的一条决策 |
| `dtbacktest/store.py` | S3 归档枚举、月档拉取、parquet 缓存 |
| `dtbacktest/universe.py` | USDT 永续过滤、缩比币归一、市值前 20 剔除 |
| `dtbacktest/indicators.py` | EMA / MACD / ATR / 滚动极值 |
| `dtbacktest/signals.py` | 状态机：观察池 → 观察池1 → 开仓准备 → 成交 → 离场 |
| `dtbacktest/engine.py` | 组合层：准入、定仓、成本、停机 |
| `dtbacktest/montecarlo.py` | 交易级重采样 + 路径内规则重放 |
| `dtbacktest/report.py` | 等宽文本报告（中英双语按显示宽度对齐） |

## 两条铁律

1. **逐币交易与权益无关**：`signals.py` 只输出 R 倍数，仓位、停机、并发全在 `engine.py`。
   这样蒙特卡洛可以直接复用同一批 R 倍数，报告与回测同源。
2. **回测里没有未来函数**：信号在收盘确认、下单在下一根；同 bar 止损优先；跳空按 open 成交。

## 数据

- 源：`data.binance.vision` 月档 zip（4h），已下架合约同样可取。
- 缓存：`data/cache/{SYMBOL}/4h.parquet`，逐月增量补齐。
- 校验：`python scripts/check_data.py 120`（重复/乱序/OHLC/缺口）。
