"""Read-only historical UM metrics, indexed by publication timestamp in UTC."""
import io
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import pandas as pd
from dtbacktest import store
from scripts.v4_failure_audit import DEST
from scripts.v4_data import CACHE as V4_CACHE, funding, public

CACHE=store.CACHE_DIR/"v41"
OUT=store.ROOT/"runs/v41"


def download(pair):
    sym,day=pair
    path=CACHE/f"{sym}-{day}.parquet"
    if path.exists():
        return
    url=f"{store.S3_HOST}/{store.S3_BUCKET}/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{day}.zip"
    try:
        data=pd.read_csv(io.BytesIO(store._get(quote(url,safe=":/"),retries=2,timeout=12)),compression="zip")
        data.index=pd.to_datetime(data.create_time,utc=True)
        data.sort_index().to_parquet(path)
    except Exception as exc:
        print(sym,day,str(exc)[:70],flush=True)


def times(t):
    end=t.floor("4h")-pd.Timedelta(minutes=10)
    return end-pd.Timedelta(hours=4),end


def main():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True,parents=True)
    for sym,month in [("PEOPLEUSDT","2024-05"),("RLCUSDT","2022-11")]:
        funding(sym,month)
    for sym in ["FIGHTUSDT","TAGUSDT"]:
        file=V4_CACHE/(sym+"-dec-sample.csv")
        if not file.exists():
            rows=public("fundingRate",symbol=sym,startTime=pd.Timestamp("2026-12-01",tz="UTC").value//10**6,
                        endTime=pd.Timestamp("2026-12-12 04:00",tz="UTC").value//10**6,limit=1000)
            pd.DataFrame(rows).to_csv(file,index=False)
    d=pd.concat([pd.read_csv(DEST/f,parse_dates=["entry"]) for f in ["features.csv","recent.csv"]])
    keys=sorted({(r.symbol,t.date()) for r in d.itertuples() for t in times(r.entry)})
    with ThreadPoolExecutor(6) as pool:
        for i,_ in enumerate(pool.map(download,keys)):
            if i%200==0:
                print(i,len(keys),flush=True)
    rows=[]
    for r in d.itertuples():
        start,end=times(r.entry)
        row=dict(symbol=r.symbol,entry=r.entry,asof=end)
        try:
            a,b=[pd.read_parquet(CACHE/f"{r.symbol}-{t.date()}.parquet").loc[t] for t in (start,end)]
            if a.sum_open_interest>0 and b.sum_open_interest>0:
                row.update(oi=b.sum_open_interest/a.sum_open_interest-1,
                           taker=b.sum_taker_long_short_vol_ratio,crowd=b.count_long_short_ratio)
        except (KeyError,FileNotFoundError,ValueError):
            pass
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"metrics.csv",index=False)


if __name__=="__main__":
    main()
