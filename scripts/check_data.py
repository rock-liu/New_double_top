"""数据质量校验：重复、乱序、OHLC 自洽、时间缺口。P1 之后每次全量拉取都要跑一遍。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from dtbacktest import store, universe


def check_symbol(df: pd.DataFrame, cfg_lookback: int = 0) -> list[str]:
    issues: list[str] = []
    if df.empty:
        return ["empty"]
    if df["ts"].duplicated().any():
        issues.append(f"duplicate_ts={int(df['ts'].duplicated().sum())}")
    if not df["ts"].is_monotonic_increasing:
        issues.append("ts_not_sorted")

    bad = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    )
    if bad.any():
        issues.append(f"ohlc_inconsistent={int(bad.sum())}")

    zero = (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    if zero.any():
        issues.append(f"non_positive_price={int(zero.sum())}")

    gaps = df["ts"].diff().dropna()
    if len(gaps):
        typical = gaps.mode().iloc[0]
        missed = int((gaps > typical * 1.5).sum())
        if missed:
            issues.append(f"gaps={missed} (max {gaps.max()})")
    return issues


def main(argv: list[str]) -> int:
    n = int(argv[0]) if argv else 0
    start = argv[1] if len(argv) > 1 else "2022-11-01"
    end = argv[2] if len(argv) > 2 else "2026-10-31"
    symbols = universe.select_universe(store.list_symbols())
    sample = universe.probe_sample(symbols, n) if n else symbols
    bad = 0
    rows = 0
    for sym in sample:
        try:
            df = store.ensure(sym, start, end)
        except Exception as exc:  # noqa: BLE001
            print(f"{sym:<16} fetch_error={type(exc).__name__}")
            bad += 1
            continue
        issues = check_symbol(df)
        rows += len(df)
        if issues:
            bad += 1
            print(f"{sym:<16} bars={len(df):<6} {', '.join(issues)}")
    print(f"\nchecked {len(sample)} symbols, {rows:,} bars, {bad} with issues")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
