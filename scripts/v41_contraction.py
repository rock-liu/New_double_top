"""H36. Keep the same parent trigger stream and isolate the volume decision."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_trigger import one,inventory,combine,OUT,CACHE,BEGIN,CUT,END,MIN,ranks
from scripts.v41_reserve import PLANS,_decay_ok,reserve,describe
from scripts.v41_liquidity_stress import metrics

LAST = pd.Timestamp("2026-09-30",tz="UTC")
KEY = ["symbol","placed"]


def raw(m,symbol,execute,*,max_age=None):
    state,t,deadline = "idle",85,0
    q = m.bars.quote_volume.to_numpy()
    while t<len(m.c):
        if state!="idle" and max_age is not None and t-anchor>max_age:
            state = "idle"
        if state=="idle":
            i = m.triggers.searchsorted(t)
            if i==len(m.triggers):
                return
            anchor = m.triggers[i]
            state,t = "watch",anchor+1
            continue
        peak = m.c[anchor]
        def decay(i):
            return _decay_ok(m.dif[i],m.dea[i],m.dif[anchor],m.dea[anchor],PLANS["primary"].ratio)
        if state=="ready" and t<=deadline and m.c[t-1]<.95*peak and decay(t-1):
            yield dict(placed=m.bars.index[t],anchor_time=m.bars.index[anchor],
                       limit=.95*peak,previous_close=m.c[t-1],
                       shrink=bool(q[t-1]<=q[t-7:t-1].mean()))
            if m.h[t]>=.95*peak:
                trade = execute(m,symbol,t,anchor)
                if trade is not None:
                    t = m.bars.index.get_loc((trade.exit-MIN).floor("4h"))+21
                    state = "idle"
                    continue
        if m.h[t]>m.h[anchor]:
            anchor,state = t,"watch"
        elif state=="watch" and m.l[t]<=1.1*m.ema[t]:
            state = "pull"
        elif state=="pull":
            if m.c[t]<.9*m.ema[t]:
                state = "watch"
            elif decay(t):
                state,deadline = "ready",t+20
        elif state=="ready" and t>deadline:
            state = "pull"
        t += 1


def worker(job):
    flags = []
    def stream(m,symbol,_fills,_seen,execute):
        for row in raw(m,symbol,execute):
            flags.append(row["shrink"])
            yield row
    plans,events = one(job,stream)
    if len(plans)!=len(flags):
        raise ValueError("tag alignment")
    return plans,events,flags


def replay():
    plans,events,flags = [],[],[]
    with ThreadPoolExecutor(4) as pool:
        for i,(p,e,f) in enumerate(pool.map(worker,inventory()),1):
            plans.extend(p)
            events.extend(e)
            flags.extend(f)
            if i%150==0:
                print(i,len(plans),len(events),flush=True)
    d = combine(plans,events)
    d["shrink"] = flags
    del plans,events,flags
    fields = KEY+["limit","previous_close","cap","entry","exit","r","stress"]
    ref = pd.read_parquet(CACHE/"h27-market.parquet",columns=fields)
    pd.testing.assert_frame_equal(d.loc[d.shrink,fields].reset_index(drop=True),ref,check_exact=True)
    d = d[d.placed<LAST].copy()
    if d.entry.notna().ne(d.exit.notna()).any():
        raise ValueError("censored position")
    d.to_parquet(CACHE/"h36-panel.parquet",index=False)
    return d


def cohorts(d):
    yield "shrink",d[d.shrink]
    yield "other",d[~d.shrink]
    yield "all",d


def main(d):
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    results = []
    for label,g in cohorts(d):
        rawbook = g[g.entry.notna()].copy()
        rawbook["net"] = rawbook.r
        base,sent = reserve(g,table=table,size_cap=True)
        double,_ = reserve(g,True,table,size_cap=True)
        base["affected"] = True
        print(label,len(g),len(sent),len(base),flush=True)
        for period,start in [("full",BEGIN),("later",CUT)]:
            mother = rawbook[rawbook.entry>=start]
            info = describe(mother)
            results.append(dict(group=label,stage="parent",period=period,
                                **{k:info[k] for k in ("n","mean","lo","hi","win")},
                                stress_mean=mother.stress.mean()))
            book = base[base.entry>=start]
            stats = metrics(book,start)
            stats.pop("affected")
            stats["reallocated_double_mean"] = double.net[double.entry>=start].mean()
            results.append(dict(group=label,stage="portfolio",period=period,**stats))
        base[KEY+["entry","exit","r","stress","risk","balance"]].to_csv(OUT/f"h36-{label}.csv",index=False)
    result = pd.DataFrame(results)
    result.to_csv(OUT/"h36-results.csv",index=False)
    print(result[["group","stage","period","n","mean","lo","hi","dd","mc25"]].round(6).to_string(index=False))


if __name__=="__main__":
    main(replay())
