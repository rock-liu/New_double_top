"""H21. Price-specific capacity bounds on predetermined stress batches."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.parse import quote
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scripts.v41_prints import OUT, CACHE, store, daily

RAW = CACHE/"trades"


def selected():
    data = pd.read_csv(OUT/"h20-capacity.csv",parse_dates=["entry","stamp"],
                       float_precision="round_trip")
    a = data.sort_values(["participation","symbol","stamp"],ascending=[False,True,True])
    d = pd.concat([a[a.side==s].head(n) for s,n in [("sell_limit",24),("buy_limit",12)]])
    if len(d)!=36 or d.duplicated(["symbol","stamp","side"]).any():
        raise ValueError("unexpected selection")
    return d


def fetch(key):
    symbol,day = key
    name = f"{symbol}-trades-{day}.zip"
    url = quote(f"{store.S3_HOST}/{store.S3_BUCKET}/data/futures/um/daily/trades/{symbol}/{name}",safe=":/")
    path = RAW/name
    checksum = path.with_suffix(".sha")
    if not path.exists() or not checksum.exists():
        digest = store._get(url+".CHECKSUM",retries=3,timeout=15).decode().split()[0]
        blob = store._get(url,retries=3,timeout=75)
        if sha256(blob).hexdigest()!=digest:
            raise ValueError("checksum mismatch")
        path.write_bytes(blob)
        checksum.write_text(digest)
    if sha256(path.read_bytes()).hexdigest()!=checksum.read_text():
        raise ValueError("bad cache")
    return path


def download():
    RAW.mkdir(exist_ok=True,parents=True)
    keys = sorted({(t.symbol,t.stamp.date()) for t in selected().itertuples()})
    def run(key):
        try:
            path = fetch(key)
            with ZipFile(path) as archive, archive.open(archive.namelist()[0]) as f:
                print(key[0],key[1],path.stat().st_size,f.readline().decode().strip()[:100],flush=True)
        except Exception as exc:
            print("error",key,str(exc)[:150],flush=True)
            return key
    with ThreadPoolExecutor(3) as pool:
        missing = list(filter(None,pool.map(run,keys)))
    if missing:
        raise RuntimeError(missing)



def read_minute(path,stamp):
    fields = ["id","price","qty","quote_qty","time","is_buyer_maker"]
    ms = stamp.value//1_000_000
    with ZipFile(path) as archive, archive.open(archive.namelist()[0]) as f:
        head = f.readline().decode("utf-8-sig").strip().split(",")
    if head!=fields and (len(head)!=6 or not head[0].isdigit()):
        raise ValueError(f"bad tape header {head}")
    chunks = pd.read_csv(path,header=None,names=fields,skiprows=int(head==fields),
                         chunksize=200000,float_precision="round_trip")
    with chunks:
        parts = [g[(g.time>=ms)&(g.time<ms+60000)] for g in chunks]
    return pd.concat(parts,ignore_index=True)


def reconcile(g,b):
    if (not len(g) or not g.id.is_monotonic_increasing or not g.id.is_unique
            or not g.time.is_monotonic_increasing or len(g)!=int(b["count"])
            or g.is_buyer_maker.dtype!=bool or not (g[["price","qty"]]>0).all().all()):
        raise ValueError("bad trade tape")
    buys = g[~g.is_buyer_maker]
    actual = [g.price.iloc[0],g.price.max(),g.price.min(),g.price.iloc[-1],g.qty.sum(),buys.qty.sum()]
    np.testing.assert_allclose(actual,b[["open","high","low","close","volume","taker_buy_volume"]],
                               rtol=1e-10,atol=1e-12)


def bounds(g,limits,quantity,sell):
    """Demand is cumulative across eligible prices; a print can be used only once."""
    tape = g[g.is_buyer_maker== (not sell)]
    if quantity<=0 or not limits or min(limits)<=0:
        raise ValueError("bad order")
    levels = sorted(limits,reverse=sell)
    tests = []
    for i,price in enumerate(levels,1):
        signed = (tape.price/price-1)*(1 if sell else -1)
        need = quantity*i/len(levels)
        matched = tape.loc[signed>=-1e-12,"qty"].sum()
        crossed = tape.loc[signed>1e-12,"qty"].sum()
        tests.append((matched/need,crossed/need))
    inclusive,strict = np.min(tests,axis=0)
    return dict(inclusive=controlled(inclusive),strict=controlled(strict),
                shortfall=bool(inclusive<1-1e-10),strict_short=bool(strict<1-1e-10))


def controlled(x):
    if not np.isfinite(x) or x<0:
        raise ValueError("bad volume ratio")
    return float(x)


def main():
    d = selected()
    cols = ["symbol","entry","second","exit","first","peak","price","reason"]
    trades = pd.read_parquet(CACHE/"strict-standing.parquet",columns=cols).dropna(subset=["entry"])
    d = d.merge(trades,on=["symbol","entry"],how="left",validate="m:1")
    rows = []
    for t in d.itertuples():
        sell = t.side=="sell_limit"
        limits = []
        if sell:
            if t.entry==t.stamp:
                limits.append(t.first)
            if t.second==t.stamp:
                limits.append(t.peak)
        elif t.reason=="tp" and t.exit-pd.Timedelta(minutes=1)==t.stamp:
            limits.append(t.price)
        if t.legs!=len(limits):
            raise ValueError("order mismatch")
        path = fetch((t.symbol,t.stamp.date()))
        g = read_minute(path,t.stamp)
        b = daily(t.symbol,t.stamp.date())[0].loc[t.stamp]
        reconcile(g,b)
        volume = g.loc[g.is_buyer_maker== (not sell),"qty"].sum()
        np.testing.assert_allclose(volume,t.available,rtol=1e-10,atol=1e-10)
        result = bounds(g,limits,t.quantity,sell)
        rows.append(dict(symbol=t.symbol,entry=t.entry,stamp=t.stamp,side=t.side,legs=t.legs,
                         limits="|".join(map(str,limits)),quantity=t.quantity,available=t.available,
                         participation=t.participation,prints=len(g),sha256=path.with_suffix(".sha").read_text(),
                         **result))
    out = pd.DataFrame(rows)
    out.to_csv(OUT/"h21-bounds.csv",index=False)
    print(out.groupby("side").agg(batches=("stamp","size"),short=("shortfall","sum"),
                                 strict_short=("strict_short","sum"),worst=("inclusive","min")))
    print(out[out.strict_short][["symbol","stamp","side","inclusive","strict"]].to_string(index=False))


if __name__=="__main__":
    download()
    main()
