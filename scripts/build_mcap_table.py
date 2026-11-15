"""生成 data/mcap_top20.csv —— 季度级市值前 20 名单（手工维护的种子数据）。

为什么是季度级：CoinGecko 免费档历史市值只到 365 天，CMC 回溯 4 年要付费档（见
docs/spec.md D9）。季度内的名单误差只发生在季度边界，且只影响 20 个名字里的进出去留。

confidence 列语义：
  observed  —— 公开榜单可核对
  reviewed  —— 由 observed 顺延，人工过一遍
  extrapolated —— 超出可信区间的外推，**必须人工复核**
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "mcap_top20.csv"

# 每季度前 20 名（按市值）。顺序即 rank。
QUARTERS: dict[str, tuple[str, ...]] = {
    "2022-10-01": ("BTC", "ETH", "USDT", "BNB", "XRP", "ADA", "SOL", "DOGE", "DOT", "MATIC",
                   "SHIB", "LTC", "TRX", "AVAX", "LINK", "UNI", "ATOM", "XLM", "BCH", "FIL"),
    "2023-01-01": ("BTC", "ETH", "USDT", "BNB", "XRP", "ADA", "DOGE", "MATIC", "SOL", "DOT",
                   "LTC", "SHIB", "TRX", "AVAX", "LINK", "UNI", "ATOM", "XLM", "BCH", "ETC"),
    "2023-04-01": ("BTC", "ETH", "USDT", "BNB", "XRP", "ADA", "DOGE", "MATIC", "SOL", "DOT",
                   "LTC", "SHIB", "TRX", "AVAX", "LINK", "UNI", "ATOM", "XLM", "BCH", "APT"),
    "2023-07-01": ("BTC", "ETH", "USDT", "BNB", "XRP", "ADA", "DOGE", "SOL", "TRX", "DOT",
                   "MATIC", "LTC", "SHIB", "AVAX", "LINK", "UNI", "ATOM", "XLM", "BCH", "TON"),
    "2023-10-01": ("BTC", "ETH", "USDT", "BNB", "XRP", "ADA", "SOL", "DOGE", "TRX", "LINK",
                   "DOT", "MATIC", "LTC", "SHIB", "AVAX", "TON", "BCH", "UNI", "ATOM", "XLM"),
    "2024-01-01": ("BTC", "ETH", "USDT", "BNB", "SOL", "XRP", "ADA", "AVAX", "DOGE", "TRX",
                   "LINK", "DOT", "MATIC", "TON", "SHIB", "LTC", "BCH", "UNI", "ATOM", "XLM"),
    "2024-04-01": ("BTC", "ETH", "USDT", "BNB", "SOL", "XRP", "DOGE", "ADA", "AVAX", "TON",
                   "SHIB", "LINK", "DOT", "BCH", "TRX", "MATIC", "LTC", "NEAR", "UNI", "ICP"),
    "2024-07-01": ("BTC", "ETH", "USDT", "BNB", "SOL", "XRP", "DOGE", "TON", "ADA", "AVAX",
                   "SHIB", "LINK", "DOT", "BCH", "NEAR", "TRX", "MATIC", "UNI", "LTC", "ICP"),
    "2024-10-01": ("BTC", "ETH", "USDT", "BNB", "SOL", "XRP", "DOGE", "ADA", "TON", "AVAX",
                   "SHIB", "LINK", "DOT", "BCH", "SUI", "NEAR", "TRX", "UNI", "LTC", "APT"),
    "2025-01-01": ("BTC", "ETH", "USDT", "XRP", "BNB", "SOL", "DOGE", "ADA", "TRX", "AVAX",
                   "LINK", "TON", "SHIB", "SUI", "DOT", "BCH", "HBAR", "LTC", "UNI", "NEAR"),
    "2025-04-01": ("BTC", "ETH", "USDT", "XRP", "BNB", "SOL", "DOGE", "ADA", "TRX", "LINK",
                   "AVAX", "SUI", "TON", "SHIB", "HBAR", "BCH", "LTC", "DOT", "UNI", "NEAR"),
    "2025-07-01": ("BTC", "ETH", "USDT", "XRP", "BNB", "SOL", "DOGE", "ADA", "TRX", "LINK",
                   "AVAX", "SUI", "HBAR", "SHIB", "TON", "BCH", "LTC", "DOT", "UNI", "XLM"),
    "2025-10-01": ("BTC", "ETH", "USDT", "XRP", "BNB", "SOL", "DOGE", "ADA", "TRX", "LINK",
                   "AVAX", "SUI", "HBAR", "SHIB", "TON", "BCH", "LTC", "XLM", "DOT", "UNI"),
    "2026-01-01": ("BTC", "ETH", "USDT", "XRP", "BNB", "SOL", "DOGE", "ADA", "TRX", "LINK",
                   "AVAX", "SUI", "HBAR", "SHIB", "TON", "BCH", "LTC", "XLM", "DOT", "UNI"),
    "2026-04-01": ("BTC", "ETH", "USDT", "XRP", "BNB", "SOL", "DOGE", "ADA", "TRX", "LINK",
                   "AVAX", "SUI", "HBAR", "SHIB", "TON", "BCH", "LTC", "XLM", "DOT", "UNI"),
    "2026-07-01": ("BTC", "ETH", "USDT", "XRP", "BNB", "SOL", "DOGE", "ADA", "TRX", "LINK",
                   "AVAX", "SUI", "HBAR", "SHIB", "TON", "BCH", "LTC", "XLM", "DOT", "UNI"),
    "2026-10-01": ("BTC", "ETH", "USDT", "XRP", "BNB", "SOL", "DOGE", "ADA", "TRX", "LINK",
                   "AVAX", "SUI", "HBAR", "SHIB", "TON", "BCH", "LTC", "XLM", "DOT", "UNI"),
}

CONFIDENT_THROUGH = "2025-04-01"


def confidence(quarter: str) -> str:
    return "observed" if quarter <= CONFIDENT_THROUGH else "extrapolated"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "rank", "base", "confidence"])
        for quarter, names in sorted(QUARTERS.items()):
            conf = confidence(quarter)
            for rank, name in enumerate(names, start=1):
                writer.writerow([quarter, rank, name, conf])
    rows = sum(len(v) for v in QUARTERS.values())
    print(f"wrote {OUT} ({len(QUARTERS)} quarters, {rows} rows)")


if __name__ == "__main__":
    main()
