"""H05. Audit missing 4H slots against independent daily archives."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.error import HTTPError
from urllib.parse import quote
import pandas as pd
import numpy as np
from scripts.v41_history import OUT, EARLY, FOUR, decode, store
from scripts.v41_early_minutes import verified, RAW


def restore(sym,d,records):
    parts = [d]
    for row in records:
        if row.status!="verified":
            continue
        blob = (RAW/f"{sym}-4h-{row.day}.zip").read_bytes()
        if sha256(blob).hexdigest()!=row.digest:
            raise ValueError("daily digest changed")
        day = pd.Timestamp(row.day,tz="UTC")
        more = recover(d,decode(store._parse_zip(blob),row.day[:7]),day)
        if len(more)!=row.restored:
            raise ValueError("restored count changed")
        parts.append(more)
    return pd.concat(parts,verify_integrity=True).sort_index()


def recover(d,bars,day):
    if bars.empty or not (bars.index.normalize()==day).all():
        raise ValueError("wrong daily archive")
    common = d.index.intersection(bars.index)
    if not np.allclose(d.loc[common],bars.loc[common],rtol=1e-10,atol=0):
        raise ValueError("archive conflict")
    return bars.loc[bars.index.difference(d.index)].loc[d.index.min():d.index.max()]


def check(item):
    sym,d,day,n = item
    url = store.month_url(sym,str(day.date())).replace("/monthly/","/daily/")
    row = dict(symbol=sym,day=str(day.date()),missing=n,restored=0)
    try:
        for attempt in range(3):
            try:
                blob = verified(quote(url,safe=":/"))
                break
            except RuntimeError:
                if attempt==2:
                    raise
        bars = decode(store._parse_zip(blob),day.strftime("%Y-%m"))
        more = recover(d,bars,day)
        return dict(row,restored=len(more),status="verified",digest=sha256(blob).hexdigest())
    except HTTPError as exc:
        if exc.code==404:
            return dict(row,status="no_archive")
        raise


def main():
    tasks = []
    for t in pd.read_csv(OUT/"history-coverage.csv").itertuples():
        if t.gaps:
            d = pd.read_parquet(EARLY/f"{t.symbol}.parquet")
            missing = pd.date_range(d.index.min(),d.index.max(),freq=FOUR).difference(d.index)
            assert len(missing)==t.gaps
            for day,n in missing.normalize().value_counts().sort_index().items():
                tasks.append((t.symbol,d,day,n))
    print("days",len(tasks),flush=True)
    with ThreadPoolExecutor(6) as pool:
        audit = pd.DataFrame(pool.map(check,tasks))
    print(audit.groupby("status")[["missing","restored"]].sum())
    audit.to_csv(OUT/"early-gaps.csv",index=False)


if __name__=="__main__":
    main()
