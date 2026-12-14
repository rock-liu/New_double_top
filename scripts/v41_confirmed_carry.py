"""H43. Reconstruct H39 funding on its original clock; compare mark and trade opens."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_early_minutes import minutes,rates
from scripts.v41_carry import events
from scripts.v41_mark import MARK,download
from scripts.v41_market_capacity import load_book,minute,MIN,BEGIN,CUT,OUT,metrics


def gather(job):
    (s,m),times = job
    month = m.strftime("%Y-%m")
    if m<CUT:
        fee,kind = pd.Series(rates(s,month)),"early"
    else:
        fee,kind = events(s,m)
    if (fee.empty or not fee.index.is_unique or not np.isfinite(fee).all()
            or (fee.index.strftime("%Y-%m")!=month).any()):
        raise ValueError("invalid fee records "+s+" "+month)
    fee = fee.sort_index()
    selected = pd.Series(False,index=fee.index)
    for entry,exit_time in times:
        selected |= (fee.index>entry)&(fee.index<exit_time)
    fee = fee[selected]
    info = dict(symbol=s,month=month,rates=kind,n=len(fee),sha256="",missing=0)
    if fee.empty:
        return info,None
    trades = (minutes if m<CUT else minute)(s,month).open.reindex(fee.index)
    if trades.isna().any() or not trades.gt(0).all():
        raise ValueError("missing contract open")
    marks,digest = download(((s,month),set(fee.index)))
    if marks is None:
        raise ValueError(digest)
    info.update(sha256=digest,missing=int(marks.isna().sum()))
    return info,pd.DataFrame(dict(rate=fee,trade=trades,mark=marks))


def collect(book):
    MARK.mkdir(exist_ok=True,parents=True)
    jobs = {}
    for t in book.itertuples():
        for m in pd.date_range(t.entry.normalize().replace(day=1),t.exit-MIN,freq="MS"):
            jobs.setdefault((t.symbol,m),[]).append((t.entry,t.exit))
    items = sorted(jobs.items())
    records = {}
    for n in (4,2,1):
        todo = [j for j in items if j[0] not in records]
        if not todo:
            break
        with ThreadPoolExecutor(n) as pool:
            queue = [(key,pool.submit(gather,(key,ranges))) for key,ranges in todo]
            for i,(key,task) in enumerate(queue,1):
                try:
                    records[key] = task.result()
                except Exception as e:
                    print(key,str(e)[:120],flush=True)
                if i%60==0 or i==len(todo):
                    print(i,len(todo),len(records),flush=True)
    if len(records)!=len(jobs):
        raise ValueError("missing public months "+str(set(jobs)-set(records)))
    sources = pd.DataFrame([a for a,b in records.values()]).sort_values(["symbol","month"])
    sources.to_csv(OUT/"h43-sources.csv",index=False)
    frames = {}
    for (sym,m),(info,d) in sorted(records.items()):
        if d is not None:
            frames.setdefault(sym,[]).append(d)
    return {s:pd.concat(g,verify_integrity=True) for s,g in frames.items()}


def adjustment(t,d):
    g = d[(d.index>t.entry)&(d.index<t.exit)]
    times = pd.DatetimeIndex([t.entry,*g.index,t.exit])
    gap = times.to_series().diff().max()/pd.Timedelta(hours=1)
    base = (g.rate*g.trade).sum()/(.06*t.peak)
    details = dict(symbol=t.symbol,entry=t.entry,events=len(g),max_gap_hours=gap,
                   off_hour=int((g.index.minute!=0).sum()),missing=int(g.mark.isna().sum()),
                   ledger=t.funding,recomputed=base,difference=base-t.funding)
    if (g.mark.isna().any() or not np.isfinite(g.mark).all() or (g.mark<=0).any()
            or gap>8 or g.index.has_duplicates or abs(base-t.funding)>1e-8 or details["off_hour"]):
        return details,None
    diffs = g.rate*(g.mark-g.trade)/(.06*t.peak)
    path = np.zeros(len(t.path)+1)
    if t.exit-t.entry!=len(path)*MIN:
        raise ValueError("path length")
    path[((diffs.index-t.entry)/MIN).astype(int)] = diffs
    delta = path.cumsum()
    details.update(delta=delta[-1],mark_fee=base+delta[-1])
    return details,t.path+delta[:-1]


def main():
    book = load_book("h39")
    frames = collect(book)
    empty = pd.DataFrame(columns=["trade","rate","mark"],dtype=float,index=pd.DatetimeIndex([],tz="UTC"))
    rows,paths = zip(*(adjustment(t,frames.get(t.symbol,empty)) for t in book.itertuples()))
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT/"h43-carry.csv",index=False)
    print(detail[["events","off_hour","missing","ledger","recomputed"]].sum())
    print("max gap",detail.max_gap_hours.max(),"max error",detail.difference.abs().max())
    if any(p is None for p in paths):
        raise ValueError("incomplete reconciliation, no portfolio substitution")
    paired = book.assign(path=list(paths),r=book.r+detail.delta,stress=book.stress+detail.delta)
    data = []
    for name,d in [("trade",book),("mark",paired)]:
        d = d.assign(net=d.r,affected=True)
        for period,start in [("full",BEGIN),("later",CUT)]:
            g = d[d.entry>=start]
            stats = metrics(g,start)
            stats.pop("affected")
            data.append(dict(model=name,period=period,**stats))
    table = pd.DataFrame(data)
    table.to_csv(OUT/"h43-results.csv",index=False)
    print(table.round(7).to_string(index=False))


if __name__=="__main__":
    main()
