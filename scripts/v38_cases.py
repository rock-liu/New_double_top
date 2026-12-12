"""Reproduce the six selected examples using separate mark and trade candles."""
import json
import pandas as pd
from scripts.v38 import CACHE, OUT, STEP, replay
from scripts.v37_data import cached
from dtbacktest import store


def candles(sym, kind, end):
    parts = []
    for i in reversed(range(4)):
        until = end-i*999*STEP
        saved = CACHE/"v37_monitor"/f"{sym}_{kind}_15m_999_{int(until.timestamp())}.parquet"
        parts.append(pd.read_parquet(saved) if saved.exists() else
                     cached(sym,kind,"15m",until-999*STEP,until))
    return pd.concat(parts)


def funding(sym,start,end):
    path = CACHE/"v38"/f"{sym}_{int(end.timestamp())}.parquet"
    if not path.exists():
        url = (f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}"
               f"&startTime={start.value//10**6}&endTime={end.value//10**6-1}&limit=1000")
        frame = pd.DataFrame(json.loads(store._get(url)))
        if frame.empty or len(frame)>=1000:
            raise ValueError(sym)
        frame.index = pd.to_datetime(frame.fundingTime,unit="ms",utc=True)
        path.parent.mkdir(exist_ok=True,parents=True)
        frame.to_parquet(path)
    return pd.read_parquet(path).fundingRate.astype(float)


def main():
    rows = []
    for base in "BIGTIME MMT EUL EVAA CKB RIVER".split():
        sym = base+"USDT"
        end = pd.Timestamp("2026-12-12 04:00",tz="UTC")
        if base not in ("EVAA","CKB"):
            end += STEP
        mark = candles(sym,"markPriceKlines",end)
        trade = candles(sym,"klines",end)
        rows.extend(replay(sym,mark,funding(sym,mark.index[0],end),trade))
    OUT.mkdir(exist_ok=True,parents=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"cases.csv",index=False)
    print(frame[frame.version.isin(["V3.7","V3.8"])][
        ["symbol","version","entry_time","peak","top","reason","net_r"]].to_string(index=False))


if __name__ == "__main__":
    main()
