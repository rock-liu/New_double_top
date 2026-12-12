"""Public Binance UM monthly archives. No account credentials."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import os
import io
import json
import time
from urllib.parse import urlencode, quote
import pandas as pd
from dtbacktest import store, universe
from scripts.version_audit import segments, FOUR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs/v4"
CACHE = store.CACHE_DIR/"v4"
ONE = pd.Timedelta(minutes=1)


def history():
    for sym in universe.select_universe([p.parent.name for p in store.CACHE_DIR.glob("*/4h.parquet")]):
        for bars in segments(store.CACHE_DIR/sym/"4h.parquet", FOUR):
            if len(bars) >= 86:
                yield sym,bars


@lru_cache(maxsize=8)
def minute(sym, month):
    path = CACHE/f"{sym}-{month}.parquet"
    if not path.exists():
        CACHE.mkdir(parents=True,exist_ok=True)
        url = quote(store.month_url(sym, month, "1m"),safe=":/")
        data = store._normalize(store._parse_zip(store._get(url,retries=2,timeout=20)))
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        data.set_index("ts")[["open","high","low","close"]].to_parquet(temp)
        temp.replace(path)
    return pd.read_parquet(path)


@lru_cache(maxsize=32)
def funding(sym, month):
    path = CACHE/f"{sym}-{month}-rates.csv"
    if not path.exists():
        url = (f"{store.S3_HOST}/{store.S3_BUCKET}/data/futures/um/monthly/fundingRate/"
               f"{sym}/{sym}-fundingRate-{month}.zip")
        frame = pd.read_csv(io.BytesIO(store._get(quote(url,safe=":/"),retries=2,timeout=15)),compression="zip")
        frame.to_csv(path,index=False)
    df = pd.read_csv(path)
    return dict(zip(pd.to_datetime(df.calc_time,unit="ms",utc=True).dt.floor("min"),df.last_funding_rate))


def public(endpoint, **params):
    url = "https://fapi.binance.com/fapi/v1/"+endpoint+"?"+urlencode(params)
    return json.loads(store._get(url,retries=2,timeout=15))


def recent(sym, interval, end, limit):
    rows = public("klines",symbol=sym,interval=interval,endTime=end.value//10**6-1,limit=limit)
    return store._normalize(pd.DataFrame(rows,columns=store.KLINE_COLS)).set_index("ts")


def snapshot(end):
    """Collect all active symbols at a fixed close. Retry missing files on rerun."""
    folder = CACHE/end.strftime("snapshot-%Y%m%d%H")
    folder.mkdir(exist_ok=True,parents=True)
    manifest = folder/"universe.json"
    if not manifest.exists():
        pool = universe.select_universe([r["symbol"] for r in public("exchangeInfo")["symbols"]
                if r["contractType"]=="PERPETUAL" and r["status"]=="TRADING"])
        manifest.write_text(json.dumps(pool))
    def get(sym):
        path = folder/(sym+".parquet")
        if path.exists():
            return
        time.sleep(.5)
        try:
            data = recent(sym,"4h",end,499)
            if data.index[-1]!=end-FOUR:
                raise ValueError("stale")
            data.to_parquet(path)
        except Exception as e:
            print(sym,str(e)[:130],flush=True)
    pool = json.loads(manifest.read_text())
    print(len(pool),"contracts",flush=True)
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(get,pool))
    return folder


def preload():
    # Old executions are only download hints. The simulator requests missing
    # windows independently, including entries previously hidden by lookahead.
    d = pd.read_csv(ROOT/"runs/version-audit/executions.csv")
    keys = sorted(set((s,t[:7]) for s,t,v in zip(d.symbol,d.entry,d.version) if v.startswith("V1")))
    def job(key):
        try:
            minute(*key)
            funding(*key)
            return 1
        except Exception as exc:
            print(key,str(exc)[:150],flush=True)
            return 0
    print(len(keys),flush=True)
    with ThreadPoolExecutor(6) as pool:
        n = 0
        for i,ok in enumerate(pool.map(job,keys),1):
            n += ok
            if i%100==0 or i==len(keys):
                print(i,n,flush=True)


if __name__=="__main__":
    preload()
