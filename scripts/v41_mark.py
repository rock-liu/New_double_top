"""D03: same trades, settlement-minute mark versus contract open."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.parse import quote
import io
import numpy as np
import pandas as pd
from dtbacktest import store
from scripts.v41_metrics import CACHE, OUT
from scripts.v41_carry import events, reconcile

MARK = CACHE/"mark"


def decode(blob, month):
    d = pd.read_csv(io.BytesIO(blob), compression="zip", header=None,
                    names=store.KLINE_COLS, usecols=["open_time","open","close_time"])
    if str(d.open_time.iloc[0])=="open_time":
        d = d.iloc[1:]
    ts = pd.DatetimeIndex(pd.to_datetime(d.open_time.astype("int64"), unit="ms", utc=True))
    if (not ts.is_unique or not ts.is_monotonic_increasing or not ts.floor("min").equals(ts)
            or not (ts.strftime("%Y-%m")==month).all()
            or not (d.close_time.astype("int64")-d.open_time.astype("int64")==59999).all()):
        raise ValueError("invalid mark timestamps")
    return pd.Series(d.open.to_numpy(dtype=float), index=ts)


def download(item):
    (sym, month), times = item
    filename = f"{sym}-1m-{month}.zip"
    path = MARK/filename
    url = quote(store.month_url(sym,month,"1m").replace("/klines/","/markPriceKlines/"),safe=":/")
    checksum = path.with_suffix(".sha")
    try:
        if path.exists() and checksum.exists():
            blob, expected = path.read_bytes(), checksum.read_text()
        else:
            expected = store._get(url+".CHECKSUM",retries=2,timeout=15).decode().split()[0]
            blob = store._get(url,retries=2,timeout=25)
        if sha256(blob).hexdigest()!=expected:
            raise ValueError("checksum")
        if not path.exists() or not checksum.exists():
            path.write_bytes(blob)
            checksum.write_text(expected)
        prices = decode(blob,month).reindex(sorted(times))
        return prices, expected
    except Exception as exc:
        return None, str(exc)[:180]


def schedule(t):
    months = pd.date_range(t.entry.normalize().replace(day=1),
                           t.exit-pd.Timedelta(minutes=1),freq="MS")
    rates = pd.concat([events(t.symbol,m)[0] for m in months])
    return rates[(rates.index>t.entry) & (rates.index<t.exit)]


def collect(d):
    MARK.mkdir(exist_ok=True,parents=True)
    needed = {}
    for t in d.itertuples():
        for ts in schedule(t).index:
            needed.setdefault((t.symbol,ts.strftime("%Y-%m")),set()).add(ts)
    completed = {}
    for workers in (6,3,2,1):
        pending = [(k,v) for k,v in needed.items() if k not in completed or completed[k][0] is None]
        if not pending:
            break
        print("pending",len(pending),flush=True)
        with ThreadPoolExecutor(workers) as pool:
            for i, (item,result) in enumerate(zip(pending,pool.map(download,pending)),1):
                completed[item[0]] = result
                if i%50==0:
                    print(i,flush=True)
    rows = []
    for (symbol,month),(prices,info) in completed.items():
        if prices is None:
            print(symbol,month,info)
            continue
        rows.append(pd.DataFrame(dict(symbol=symbol,time=prices.index,price=prices.values,sha256=info)))
    pd.concat(rows).to_csv(MARK/"events.csv",index=False)
    print("matched",sum(int(p.notna().sum()) for p,_ in completed.values() if p is not None),
          "required",sum(map(len,needed.values())))


def effect(t, rates, prices):
    if len(rates)!=t.events:
        raise ValueError("funding schedule changed")
    paired = prices.reindex(rates.index)
    missing = int(paired.isna().sum())
    if missing:
        return dict(missing=missing, mark_fee=np.nan, delta=np.nan, mark_r=np.nan)
    fee = reconcile(t, rates, paired)["reconstructed"]
    delta = fee-t.funding
    return dict(missing=0, mark_fee=fee, delta=delta, mark_r=t.r+delta)


def report(d):
    keys = ["symbol","entry"]
    audit = pd.read_csv(OUT/"carry-audit.csv",parse_dates=["entry"])
    ledger = pd.read_csv(OUT/"reserve-full.csv",parse_dates=["entry"])
    d = d.merge(audit[keys+["events"]],on=keys,how="left",validate="1:1")
    d = d.merge(ledger[keys+["original","reserved"]],on=keys,how="left",validate="1:1")
    assert d[["original","reserved","events"]].notna().all().all()
    marks = pd.read_csv(MARK/"events.csv",parse_dates=["time"])
    if marks.duplicated(["symbol","time"]).any():
        raise ValueError("ambiguous mark price")
    manifest = marks.groupby(["symbol",marks.time.dt.strftime("%Y-%m").rename("month")])
    if not manifest.sha256.nunique().eq(1).all():
        raise ValueError("conflicting archive versions")
    manifest.agg(events=("time","size"),matched=("price","count"),
                 sha256=("sha256","first")).to_csv(OUT/"mark-sources.csv")
    by_symbol = {s:g.set_index("time").price for s,g in marks.groupby("symbol")}
    rows = []
    for t in d.itertuples():
        prices = by_symbol.get(t.symbol,pd.Series(dtype=float))
        rows.append(effect(t,schedule(t),prices))
    a = d[keys+["events","original","reserved","funding","r"]].join(pd.DataFrame(rows))
    a.to_csv(OUT/"mark-audit.csv",index=False)
    result = []
    for label, selected in [("all",a),("original",a[a.original]),("reserved",a[a.reserved])]:
        g = selected[selected.missing==0]
        if g.empty:
            raise ValueError("no matched observations")
        worst = g.loc[g.delta.abs().idxmax()]
        result.append(dict(group=label,n=len(selected),complete=len(g),events=selected.events.sum(),
                           missing=selected.missing.sum(),old_r=g.r.sum(),new_r=g.mark_r.sum(),
                           old_mean=g.r.mean(),new_mean=g.mark_r.mean(),delta=g.delta.sum(),
                           flips=((g.r>0)!=(g.mark_r>0)).sum(),max_abs=g.delta.abs().max(),
                           symbol=worst.symbol,entry=worst.entry))
    summary = pd.DataFrame(result)
    summary.to_csv(OUT/"mark-study.csv",index=False)
    print(summary.to_string(index=False))
    print(a[a.symbol=="SENTUSDT"].to_string(index=False))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached",action="store_true")
    data = pd.read_csv(OUT/"features-joined.csv",parse_dates=["entry","exit","second"])
    if not parser.parse_args().cached:
        collect(data)
    report(data)
