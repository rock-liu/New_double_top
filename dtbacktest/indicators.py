"""指标：纯 numpy/pandas 实现，不引 TA-Lib。全部以收盘价/OHLC 数组为输入、等长数组为输出。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(values: np.ndarray, length: int) -> np.ndarray:
    """标准 EMA，α = 2/(n+1)，以首值初始化（与 pandas ewm(adjust=False) 一致）。"""
    return pd.Series(values, dtype="float64").ewm(span=length, adjust=False).mean().to_numpy()


def macd(
    close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (DIF, DEA, 柱)。柱 = DIF - DEA，不乘 2（需求按 DIF/DEA 判定，见 spec D18）。"""
    dif = ema(close, fast) - ema(close, slow)
    dea = ema(dif, signal)
    return dif, dea, dif - dea


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    """Wilder ATR：TR 的 α=1/n 平滑。"""
    prev_close = np.concatenate(([close[0]], close[:-1]))
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    return pd.Series(tr, dtype="float64").ewm(alpha=1.0 / length, adjust=False).mean().to_numpy()


def rolling_min_exclusive(values: np.ndarray, window: int) -> np.ndarray:
    """out[t] = min(values[t-window : t])，不含当前值；窗口不足时为 NaN。"""
    s = pd.Series(values, dtype="float64")
    return s.rolling(window).min().shift(1).to_numpy()


def rolling_max_exclusive(values: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(values, dtype="float64")
    return s.rolling(window).max().shift(1).to_numpy()
