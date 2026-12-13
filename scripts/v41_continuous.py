"""H07. One historical clock and one portfolio across the archive boundary."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_replication import (BEGIN, END as CUT, Market, FOUR, shrink, PLANS,
                                     OUT, EarlyLoader, tradable, reserve, describe,
                                     measure, minute_dd, universe, restore)
from scripts.v41_reserve import TABLE, HISTORY, END, store, CACHE
from scripts.v41_history import keys, symbol_bars
from scripts.v4_replay import Loader


def calendar():
    table = universe.top_mcap_by_quarter(universe.load_mcap_table(OUT/"early-top20.csv"))
    table.update({k:v for k,v in TABLE.items() if k>CUT})
    table[CUT] = universe.excluded_bases(CUT,TABLE)
    return table


def history(job):
    sym,months,digest,patches,later = job
    parts = []
    if months:
        d,source = symbol_bars(sym,months)
        if source!=digest or d.index.max()>=CUT:
            raise ValueError(sym)
        parts.append(restore(sym,d,patches))
    if later:
        d = pd.read_parquet(store.CACHE_DIR/sym/"4h.parquet").set_index("ts").sort_index()
        parts.append(d.loc[(d.index>=CUT)&(d.index<END),store.OUT_COLS])
    bars = pd.concat(parts,verify_integrity=True)
    if not bars.index.is_monotonic_increasing:
        raise ValueError(sym)
    return bars


def process(job):
    sym = job[0]
    bars = history(job)
    early,late = EarlyLoader(sym),Loader(sym,None)
    def load(ts):
        return (early if ts<CUT else late)(ts)
    rows = []
    joined = False
    for part in tradable([bars]):
        if len(part)<86:
            continue
        joined |= part.index[0]<CUT<=part.index[-1]
        for r in Market(part,load).run(PLANS["primary"]):
            if "entry" not in r or not shrink(part,r["entry"]):
                continue
            if r["reason"]=="open":
                i = part.index.get_loc(r["entry"].floor("4h"))
                r.update(exit=part.index[-1]+FOUR,r=0.,stress=0.,
                         priority=part.close.iloc[i-1]/part.close.iloc[i-7]-1)
            rows.append(dict(r,symbol=sym,placed=r["entry"]))
    return rows,joined


def evaluate(d):
    table = calendar()
    book,_ = reserve(d,table=table)
    stress,_ = reserve(d,True,table)
    d["selected"] = d.index.isin(book.index)
    d.drop(columns="path").to_csv(OUT/"continuous-signals.csv",index=False)
    base = book[book.reason!="open"].copy()
    dd,floor = minute_dd(base,BEGIN,END)
    months = pd.date_range(BEGIN,END,freq="MS").strftime("%Y-%m").tolist()
    base["factor"] = base.balance/base.balance.shift(fill_value=10000.)
    mc = measure(base,months=months)["touch_25pct"] if len(base)>=100 and base.net.mean()>0 else np.nan
    label = base.entry.dt.strftime("%Y-%m")
    best = base.groupby(label).net.sum().idxmax()
    result = [dict(sample="full",**describe(base),dd=dd,floor=floor,mc25=mc,
                   stress_mean=stress.loc[stress.reason!="open","net"].mean(),
                   ret=base.balance.iloc[-1]/10000-1,unresolved=len(book)-len(base)),
              dict(sample="omit-"+best,**describe(base[label!=best]))]
    for year,g in base.groupby(base.entry.dt.year):
        result.append(dict(sample=str(year),**describe(g)))
    summary = pd.DataFrame(result)
    summary.to_csv(OUT/"continuous-results.csv",index=False)
    print(summary.iloc[:,:7].round(5).to_string(index=False))


def inventory():
    groups = {}
    for sym,m in keys():
        groups.setdefault(sym,[]).append(m)
    digests = pd.read_csv(OUT/"history-coverage.csv").set_index("symbol").archive_digest
    audit = pd.read_csv(OUT/"early-gaps.csv")
    patches = {s:list(g.itertuples()) for s,g in audit.groupby("symbol")}
    later = pd.read_csv(HISTORY/"coverage-history.csv")
    assert list(later.loc[later.error.notna(),"symbol"])==["TURBOUSDT"]
    pool = set(later.loc[later.error.isna(),"symbol"])
    return [(s,groups.get(s),digests.get(s),patches.get(s,[]),s in pool)
            for s in sorted(pool.union(groups))]


def main():
    jobs = inventory()
    events,joined = [],0
    with ThreadPoolExecutor(4) as workers:
        for i,(rows,crossed) in enumerate(workers.map(process,jobs),1):
            joined += int(crossed)
            events.extend(rows)
            if i%150==0:
                print(i,len(events),flush=True)
    print(len(jobs),joined,len(events),flush=True)
    d = pd.DataFrame(events)
    d.to_parquet(CACHE/"continuous.parquet",index=False)
    evaluate(d)


if __name__=="__main__":
    main()
