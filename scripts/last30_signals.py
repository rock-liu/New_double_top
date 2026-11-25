"""最近 30 天所有完整信号：收益统计 + 逐笔 1080p 图。"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases_v3_chart import draw  # noqa: E402
from monitor import active_symbols, klines  # noqa: E402

from dtbacktest import store  # noqa: E402
from dtbacktest.config import Config  # noqa: E402
from dtbacktest.strategy_v3 import detect_v3  # noqa: E402

OUT = store.ROOT / "out" / "cases_last30"


def main() -> int:
    cfg = replace(Config(), double_mult=1.5)
    now = pd.Timestamp.now(tz="UTC")
    cutoff = now - pd.Timedelta(days=30)
    rows = []
    for s in active_symbols():
        try:
            b = klines(s)
        except Exception:  # noqa: BLE001
            continue
        if len(b) < 300:
            continue
        try:
            tr, _ = detect_v3(b, s, cfg)
        except Exception:  # noqa: BLE001
            continue
        for t in tr:
            if t.ts_entry < cutoff:
                continue
            if t.qv24 < 5e7:
                continue
            rows.append({**t.__dict__, "still_open": t.exit_reason == "time"})
    if not rows:
        print("最近 30 天没有完整信号")
        return 0

    df = pd.DataFrame(rows).sort_values("ts_entry")
    OUT.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(df.itertuples(), start=1):
        draw(pd.Series(r._asdict()), cfg, i)
    cols = ["symbol", "ts_entry", "entry", "stop", "target", "exit_ts",
            "exit_price", "exit_reason", "net_r"]
    print(df[cols].to_string(index=False))
    print(f"\n共 {len(df)} 笔 | 均值 {df.net_r.mean():+.3f}R | 胜率 {(df.net_r > 0).mean():.1%} "
          f"| 合计 {df.net_r.sum():+.1f}R")
    print(f"位置 {OUT}")
    df.to_csv(OUT / "signals_last30.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
