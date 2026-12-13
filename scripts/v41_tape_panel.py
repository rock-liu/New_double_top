"""H24. Recover and reconcile the exact minutes needed for all H20 limits."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from tempfile import SpooledTemporaryFile
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile
import pandas as pd
import numpy as np
from scripts.v41_tape_bounds import OUT, CACHE, RAW, store, daily, bounds, reconcile

SLICES = CACHE/"h24-tape"
COLS = ["id","price","qty","quote_qty","time","is_buyer_maker"]
KEY = ["symbol","entry","stamp","side"]


def orders():
    cap = pd.read_csv(OUT/"h20-capacity.csv",parse_dates=["entry","stamp"],float_precision="round_trip")
    cols = ["symbol","entry","exit","second","peak","first","price","reason"]
    trades = pd.read_parquet(CACHE/"strict-standing.parquet",columns=cols).dropna(subset=["entry"])
    d = cap[cap.side!="market"].merge(trades,on=["symbol","entry"],how="left",validate="m:1")
    if len(d)!=605 or d.duplicated(KEY).any() or d.peak.isna().any():
        raise ValueError("unexpected H20 ledger")
    return d


def extract(stream,targets):
    """Scan whole file, keeping only requested minutes. Handle headerless early days."""
    with ZipFile(stream) as archive:
        if len(archive.namelist())!=1:
            raise ValueError("unexpected archive contents")
        item = archive.namelist()[0]
        with archive.open(item) as f:
            header = f.readline().decode("utf-8-sig").strip().split(",")
        if header!=COLS and (len(header)!=6 or not header[0].isdigit()):
            raise ValueError(f"unrecognized header {header}")
        parts = []
        with archive.open(item) as f, pd.read_csv(f,header=None,names=COLS,
                skiprows=int(header==COLS),chunksize=200000,float_precision="round_trip") as chunks:
            for g in chunks:
                keep = (g.time//60000).isin(targets)
                if keep.any():
                    parts.append(g[keep])
    if not parts:
        raise ValueError("empty tape")
    return pd.concat(parts,ignore_index=True)


def source(s,day,targets):
    name = f"{s}-trades-{day}.zip"
    old = RAW/name
    if old.exists() and old.with_suffix(".sha").exists():
        expected = old.with_suffix(".sha").read_text()
        if sha256(old.read_bytes()).hexdigest()!=expected:
            raise ValueError("cached archive mismatch")
        return extract(old,targets),expected
    url = quote(f"{store.S3_HOST}/{store.S3_BUCKET}/data/futures/um/daily/trades/{s}/{name}",safe=":/")
    expected = store._get(url+".CHECKSUM",retries=2,timeout=25).decode().split()[0]
    h = sha256()
    with SpooledTemporaryFile(max_size=16*1024**2,dir=SLICES) as stream:
        with urlopen(Request(url,headers=store._UA),timeout=60) as response:
            while block := response.read(1024**2):
                h.update(block)
                stream.write(block)
        if h.hexdigest()!=expected:
            raise ValueError("published SHA256 mismatch")
        stream.seek(0)
        return extract(stream,targets),expected


def group(job):
    (sym,day),d = job
    targets = {t.value//60_000_000_000 for t in d.stamp}
    path = SLICES/f"{sym}-{day}.parquet"
    fresh = not path.exists()
    if fresh:
        tape,digest = source(sym,day,targets)
        tape["digest"] = digest
    else:
        tape = pd.read_parquet(path)
        if tape.digest.nunique()!=1:
            raise ValueError("inconsistent source")
        digest = tape.digest.iloc[0]
    frame,minute_sha = daily(sym,day)
    rows = []
    for t in d.itertuples():
        sells = t.side=="sell_limit"
        prices = []
        if sells:
            if t.stamp==t.entry:
                prices.append(t.first)
            if t.stamp==t.second:
                prices.append(t.peak)
            leg = "both" if len(prices)==2 else "first" if t.stamp==t.entry else "second"
        else:
            if t.reason!="tp" or t.exit-pd.Timedelta(minutes=1)!=t.stamp:
                raise ValueError("invalid exit")
            prices = [t.price]
            leg = "tp"
        if len(prices)!=t.legs:
            raise ValueError("leg mismatch")
        g = tape[tape.time//60000==t.stamp.value//60_000_000_000]
        reconcile(g,frame.loc[t.stamp])
        available = g.loc[g.is_buyer_maker==(not sells),"qty"].sum()
        np.testing.assert_allclose(available,t.available,rtol=1e-10,atol=1e-10)
        result = bounds(g,prices,t.quantity,sells)
        rows.append(dict(symbol=sym,entry=t.entry,stamp=t.stamp,side=t.side,leg=leg,
                         quantity=t.quantity,available=t.available,prices="|".join(map(str,prices)),
                         prints=len(g),sha256=digest,minute_sha=minute_sha,**result))
    if fresh:
        tmp = path.with_suffix(".tmp")
        tape.to_parquet(tmp,index=False)
        tmp.replace(path)
    return rows


def recover(jobs):
    SLICES.mkdir(exist_ok=True,parents=True)
    complete = []
    for workers in [4,3,2,1]:
        pending,errors = [],[]
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(group,j):j for j in jobs}
            for i,task in enumerate(as_completed(futures),1):
                try:
                    complete.extend(task.result())
                except Exception as e:
                    pending.append(futures[task])
                    errors.append((str(futures[task][0]),str(e)[:160]))
                    if len(errors)<=4:
                        print("sample error",errors[-1],flush=True)
                if i%30==0 or i==len(jobs):
                    print(i,len(jobs),"batches",len(complete),"retry",len(pending),flush=True)
        if not pending:
            return pd.DataFrame(complete)
        jobs = pending
    raise RuntimeError(errors[:10])


def summarize(d):
    h21 = pd.read_csv(OUT/"h21-bounds.csv",parse_dates=["entry","stamp"])
    d = d.sort_values(KEY).reset_index(drop=True)
    if len(d)!=605 or d.duplicated(KEY).any():
        raise ValueError("incomplete tape coverage")
    match = d.merge(h21[KEY+["inclusive","strict","sha256"]],on=KEY,how="left",
                    suffixes=("","_old"),validate="1:1")
    keep = match.sha256_old.notna()
    if keep.sum()!=36 or not match.sha256[keep].eq(match.sha256_old[keep]).all():
        raise ValueError("unexpected H21 tape")
    for col in ["inclusive","strict"]:
        np.testing.assert_allclose(match.loc[keep,col],match.loc[keep,col+"_old"],rtol=1e-10,atol=1e-12)
    d["screened"] = keep
    d.to_csv(OUT/"h24-bounds.csv",index=False)
    parts = []
    early = d.entry<pd.Timestamp("2022-11-01",tz="UTC")
    for label,g in [("all",d),("early",d[early]),("later",d[~early]),("outside",d[~keep])]:
        for leg,b in [("all",g),*g.groupby("leg")]:
            parts.append(dict(period=label,leg=leg,batches=len(b),prints=b.prints.sum(),
                              short=b.shortfall.sum(),strict_short=b.strict_short.sum(),
                              worst=b.inclusive.min(),worst_strict=b.strict.min(),
                              trades_short=len(b[b.shortfall].drop_duplicates(["symbol","entry"]))))
    result = pd.DataFrame(parts)
    result.to_csv(OUT/"h24-summary.csv",index=False)
    print(result.to_string(index=False))


def main():
    d = orders()
    jobs = list(d.groupby(["symbol",d.stamp.dt.date]))
    if len(jobs)!=464:
        raise ValueError("unexpected day count")
    summarize(recover(jobs))


if __name__=="__main__":
    main()
