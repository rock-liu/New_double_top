"""Public futures data for the V3.7 case replay, UTC, closed bars only."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from dtbacktest import store

SYMBOLS = ("BLESSUSDT", "BIGTIMEUSDT", "MMTUSDT")
START = pd.Timestamp("2026-09-01", tz="UTC")
END = pd.Timestamp("2026-12-04", tz="UTC")
CACHE = store.CACHE_DIR / "v37"


def fetch(symbol, endpoint, interval, start, end):
    step = pd.Timedelta(interval.replace("m", "min"))
    cursor = start
    rows = []
    while cursor < end:
        query = urlencode(dict(symbol=symbol, interval=interval, startTime=cursor.value//10**6,
                               endTime=end.value//10**6-1, limit=1500))
        part = json.loads(store._get("https://fapi.binance.com/fapi/v1/"+endpoint+"?"+query))
        if not part:
            break
        rows.extend(part)
        cursor = pd.to_datetime(part[-1][0], unit="ms", utc=True)+step
    frame = pd.DataFrame(rows, columns=store.KLINE_COLS)
    frame = store._normalize(frame).set_index("ts")
    if list(frame.index) != list(pd.date_range(start,end-step,freq=step)):
        raise ValueError(f"Incomplete {symbol} {endpoint} {start} {end}")
    return frame


def cached(symbol, endpoint, interval, start, end):
    path = CACHE/f"{symbol}_{endpoint}_{interval}_{int(start.timestamp())}_{int(end.timestamp())}.parquet"
    if not path.exists():
        result = fetch(symbol,endpoint,interval,start,end)
        CACHE.mkdir(parents=True,exist_ok=True)
        result.to_parquet(path)
    return pd.read_parquet(path)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(cached,s,e,"15m",START,END) for s in SYMBOLS
                for e in ("klines","markPriceKlines")]
        for job in jobs:
            print(len(job.result()),flush=True)
