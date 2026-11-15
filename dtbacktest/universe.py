"""标的池：USDT 永续过滤、基础币种归一、市值前 20 排除（季度级手工名单）。"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MCAP_CSV = ROOT / "data" / "mcap_top20.csv"

# 指数型合约，不是单币标的，不进标的池
INDEX_PRODUCTS = {"BTCDOMUSDT", "DEFIUSDT", "BLUEBIRDUSDT"}

# 代币化股票与杠杆代币：不是"山寨币"，2025 年后才开始上架，波动结构与加密标的不同源。
# 依据：P1 探针在随机抽样里抽到 CSOPSAMSUNG2L / HK0992 / TENCENT / JPM / META 等。
STOCK_TICKERS = {
    "AAPL", "AMZN", "AMD", "AVGO", "BABA", "BIDU", "BRKB", "COIN", "CRM", "CSCO",
    "CSOPSAMSUNG", "DIS", "DJT", "GOOGL", "HOOD", "HYUNDAI", "IBM", "INTC", "JD",
    "JPM", "KLAC", "KO", "LRCX", "MA", "META", "MSTR", "MSFT", "MU", "NFLX",
    "NKE", "NVDA", "NVO", "ORCL", "PANW", "PEP", "PFE", "PLTR", "PYPL", "QCOM",
    "SKHYNIX", "SNAP", "SONY", "SPY", "QQQ", "TENCENT", "TSLA", "TSM", "UBER",
    "USAR", "V", "WMT", "XOM", "ZM",
}
_HK = re.compile(r"^HK\d+$")
_LEVERAGED = re.compile(r"^.+[0-9](L|S)$")

_MULT = re.compile(r"^(1000000|100000|1000|100)([A-Z].*)$")


def is_stock_like(base: str) -> bool:
    """代币化股票 / 杠杆代币 / 港股价签，一律不开。"""
    return bool(_HK.match(base) or _LEVERAGED.match(base) or base in STOCK_TICKERS)


def is_usdt_perp(symbol: str) -> bool:
    return symbol.endswith("USDT") and symbol not in INDEX_PRODUCTS


def base_asset(symbol: str) -> str:
    """1000BONKUSDT → BONK；BTCUSDT → BTC。用于对齐市值名单。"""
    body = symbol[:-4] if symbol.endswith("USDT") else symbol
    m = _MULT.match(body)
    return m.group(2) if m else body


def scale_of(symbol: str) -> float:
    """缩比倍数：1000BONK → 1000。价格口径全部按"合约报价"处理，不做换算。"""
    body = symbol[:-4] if symbol.endswith("USDT") else symbol
    m = _MULT.match(body)
    return float(m.group(1)) if m else 1.0


def load_mcap_table(path: Path | None = None) -> pd.DataFrame:
    path = path or MCAP_CSV
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.sort_values(["date", "rank"])


def top_mcap_by_quarter(df: pd.DataFrame) -> dict[pd.Timestamp, set[str]]:
    """CSV 每季度只登记前 20 名，直接整体作为排除集。"""
    return {
        date: set(grp["base"].astype(str).str.upper())
        for date, grp in df.groupby("date", sort=True)
    }


def excluded_bases(ts: pd.Timestamp, table: dict[pd.Timestamp, set[str]]) -> set[str]:
    """按"信号日所在季度"取名单：取 <= ts 的最近一个季度锚点。"""
    date = max((k for k in table if k <= ts), default=None)
    return table[date] if date is not None else set()


def select_universe(symbols: list[str], include_stocks: bool = False) -> list[str]:
    out = [s for s in symbols if is_usdt_perp(s)]
    if not include_stocks:
        out = [s for s in out if not is_stock_like(base_asset(s))]
    return sorted(out)


def probe_sample(symbols: list[str], n: int) -> list[str]:
    """确定性等距抽样：可审计、可复现，不用随机数。"""
    if n >= len(symbols):
        return list(symbols)
    step = len(symbols) / n
    return [symbols[int(i * step)] for i in range(n)]
