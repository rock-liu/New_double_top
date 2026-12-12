"""D05: check simulated execution minutes against public daily UM prints."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.parse import quote
import numpy as np
import pandas as pd
from dtbacktest import store
from scripts.v41_metrics import CACHE, OUT
from scripts.v4_data import CACHE as MONTHLY

DAILY = CACHE/"prints"


def legs(d):
    for t in d.itertuples():
        yield t.symbol,t.entry,"first",t.entry,t.first
        if pd.notna(t.second):
            yield t.symbol,t.entry,"second",t.second,t.peak
        yield t.symbol,t.entry,t.reason,t.exit-pd.Timedelta(minutes=1),t.price


def fetch(key):
    symbol,day = key
    name = f"{symbol}-1m-{day}.zip"
    path = DAILY/name
    checksum = path.with_suffix(".sha")
    url = quote(store.month_url(symbol,str(day),"1m").replace("/monthly/","/daily/"),safe=":/")
    try:
        if path.exists() and checksum.exists():
            blob, digest = path.read_bytes(), checksum.read_text()
        else:
            digest = store._get(url+".CHECKSUM",retries=2,timeout=12).decode().split()[0]
            blob = store._get(url,retries=2,timeout=18)
            if sha256(blob).hexdigest()==digest:
                path.write_bytes(blob)
                checksum.write_text(digest)
        if sha256(blob).hexdigest()!=digest:
            raise ValueError("checksum")
        return digest
    except Exception as exc:
        return "error: "+str(exc)[:200]


def download(d):
    DAILY.mkdir(exist_ok=True,parents=True)
    keys = sorted({(s,stamp.date()) for s,_,_,stamp,_ in legs(d)})
    for n in (8,5,3,2,1):
        print("pending",len(keys),flush=True)
        if not keys:
            return
        with ThreadPoolExecutor(n) as pool:
            failures = {k:v for k,v in zip(keys,pool.map(fetch,keys)) if v.startswith("error:")}
        keys = list(failures)
    if keys:
        raise RuntimeError(failures)


def inputs():
    return pd.read_csv(OUT/"features-joined.csv",parse_dates=["entry","exit","second"])


def classify(kind, price, bar):
    o,h,l,c,v,q,n = (bar[k] for k in ["open","high","low","close","volume","quote_volume","count"])
    if not np.isfinite([o,h,l,c,v,q,n,price]).all() or min(o,l,c,price)<=0 or min(v,q,n)<0:
        raise ValueError("invalid price or volume")
    if min(v,q,n)==0:
        return "empty"
    if h<max(o,c) or l>min(o,c):
        raise ValueError("bad range")
    # Allow for binary rounding of 0.95 * P, not for tick-size differences.
    equal = lambda x: np.isclose(x,price,rtol=1e-12,atol=0)
    if kind in ("first","second","tp"):
        sign = -1 if kind=="tp" else 1
        extreme = l if kind=="tp" else h
        if equal(extreme):
            return "touch"
        if (extreme-price)*sign<0:
            return "unreached"
        if not equal(o) and (o-price)*sign>0:
            return "opened_beyond"
        return "cross"
    if kind=="time":
        return "market" if equal(o) else "unreached"
    if kind=="stop":
        return "market" if (l<=price<=h or equal(l) or equal(h)) else "unreached"
    raise ValueError(kind)


def daily(symbol,day):
    path = DAILY/f"{symbol}-1m-{day}.zip"
    blob = path.read_bytes()
    digest = sha256(blob).hexdigest()
    if path.with_suffix(".sha").read_text()!=digest:
        raise ValueError("archive changed")
    d = store._parse_zip(blob)
    d.index = pd.to_datetime(d.open_time,unit="ms",utc=True)
    if (not d.index.is_unique or not d.index.floor("min").equals(d.index)
            or not (d.index.date==day).all() or not (d.close_time-d.open_time==59999).all()):
        raise ValueError(path.name)
    return d,digest


def report(d):
    a = pd.DataFrame(legs(d),columns=["symbol","entry","kind","stamp","price"])
    ledger = pd.read_csv(OUT/"reserve-full.csv",parse_dates=["entry"])
    a = a.merge(ledger[["symbol","entry","original","reserved"]],on=["symbol","entry"],
                how="left",validate="m:1")
    assert not a[["original","reserved"]].isna().any(axis=None)
    records = []
    cols = ["open","high","low","close"]
    for (symbol,month), group in a.groupby(["symbol",a.stamp.dt.strftime("%Y-%m")]):
        cached = pd.read_parquet(MONTHLY/f"{symbol}-{month}.parquet")
        for day, subset in group.groupby(group.stamp.dt.date):
            bars,digest = daily(symbol,day)
            for row in subset.itertuples():
                result = dict(idx=row.Index,sha256=digest)
                if row.stamp not in bars.index:
                    result.update(status="missing",consistent=False)
                else:
                    b = bars.loc[row.stamp]
                    result.update(status=classify(row.kind,row.price,b),volume=b.volume,
                                  quote_volume=b.quote_volume,trades=int(b["count"]),
                                  taker_buy=b.taker_buy_volume,
                                  consistent=np.allclose(b[cols],cached.loc[row.stamp,cols],
                                                         rtol=1e-12,atol=0))
                records.append(result)
    a = a.join(pd.DataFrame(records).set_index("idx"),validate="1:1")
    assert a.status.notna().all()
    a.to_csv(OUT/"print-audit.csv",index=False)
    rows = []
    for label, sample in [("all",a),("original",a[a.original]),("reserved",a[a.reserved])]:
        for kind, g in sample.groupby("kind"):
            rows.append(dict(group=label,kind=kind,n=len(g),mismatch=int((~g.consistent).sum()),
                **{k:int(g.status.eq(k).sum()) for k in
                   ["missing","empty","unreached","touch","cross","opened_beyond","market"]}))
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    summary.to_csv(OUT/"print-study.csv",index=False)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached",action="store_true")
    d = inputs()
    if not parser.parse_args().cached:
        download(d)
    report(d)
