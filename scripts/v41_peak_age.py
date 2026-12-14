"""H41/H42. Reconstruct parent anchor clocks with and without expiry, outside locked arms."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys
import numpy as np
import pandas as pd
from scripts.v41_contraction import raw,one,inventory,combine,OUT,CACHE,BEGIN,CUT,END,LAST,ranks,reserve
from scripts.v41_confirmed import activate,audit,score,attribution,FOUR

HORIZON = 180


def rebuild(job,expiry):
    anchors = []
    def stream(m,symbol,_fills,_seen,execute):
        for row in raw(m,symbol,execute,max_age=expiry):
            if row["shrink"]:
                anchors.append(row["anchor_time"])
                yield row
    plans,events = one(job,stream)
    if len(plans)!=len(anchors):
        raise ValueError("anchor alignment")
    return plans,events,anchors


def replay(expiry):
    jobs = inventory()
    records = {}
    for workers in [4,2,1]:
        failed = []
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(rebuild,j,expiry):j for j in jobs}
            for i,f in enumerate(as_completed(futures),1):
                j = futures[f]
                try:
                    records[j[0]] = f.result()
                except Exception as exc:
                    print(j[0],str(exc)[:160],flush=True)
                    failed.append(j)
                if i%100==0 or i==len(jobs):
                    print(i,len(jobs),"retry",len(failed),flush=True)
        if not failed:
            break
        jobs = failed
    if failed or len(records)!=len(inventory()):
        raise RuntimeError([j[0] for j in failed])
    orders,events,anchors = [],[],[]
    for s in sorted(records):
        o,f,a = records[s]
        orders.extend(o)
        events.extend(f)
        anchors.extend(a)
    d = combine(orders,events)
    d["anchor_time"] = anchors
    d["age"] = (d.placed-d.anchor_time)/FOUR
    if (not d.age.gt(0).all() or (expiry and d.age.max()>expiry)
            or d.loc[d.entry.notna(),"anchor_time"].ne(d.loc[d.entry.notna(),"anchor"]).any()):
        raise ValueError("anchor clock mismatch")
    if not expiry:
        fields = ["symbol","placed","limit","previous_close","cap","priority","entry","exit","anchor","r","stress"]
        pd.testing.assert_frame_equal(d[fields],pd.read_parquet(CACHE/"h27-market.parquet",columns=fields),
                                      check_exact=True)
    return d


def summarize(d):
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    a,ids = reserve(d,table=table,size_cap=True)
    old = pd.read_csv(OUT/"h27-book.csv",parse_dates=["entry"],float_precision="round_trip")
    if list(zip(a.symbol,a.entry))!=list(zip(old.symbol,old.entry)):
        raise ValueError("H27 selection mismatch")
    np.testing.assert_array_equal(a.risk,old.risk)
    g = d[["age","entry","placed","r"]].copy()
    g["reserved"] = g.index.isin(ids)
    g["settled"] = g.index.isin(a.index)
    g["age_days"] = pd.cut(g.age/6,[0,7,30,90,365,np.inf],labels=["<=7","7-30","30-90","90-365",">365"])
    rows = []
    for period,z in [("full",g),("later",g[g.placed>=CUT])]:
        for label,b in [*z.groupby("age_days",observed=False),(">30 total",z[z.age>HORIZON]),("all",z)]:
            rows.append(dict(period=period,age=label,plans=len(b),reserved=int(b.reserved.sum()),
                reserved_share=b.reserved.sum()/z.reserved.sum(),confirmed=b.entry.count(),
                settled=int(b.settled.sum()),mean=b.r[b.settled].mean(),net_r=b.r[b.settled].sum()))
    report = pd.DataFrame(rows)
    report.to_csv(OUT/"h41-age.csv",index=False)
    print(report.round(6).to_string(index=False))


def expire(d):
    pending = d[d.entry.notna() & d.exit.isna()]
    print("H42 total",len(d),"confirmed",d.entry.count(),"open",len(pending),flush=True)
    pending[["symbol","placed","entry","anchor","unrealized"]].to_csv(OUT/"h42-open.csv",index=False)
    base = "h39"
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    if len(pending):
        d = d[d.placed<LAST].copy()
        old = pd.read_parquet(CACHE/"h27-market.parquet")
        base = "h42-control"
        score(activate(old[old.entry.notna() & (old.placed<LAST)]),table,base)
    cand = d[d.entry.notna()]
    confirmed = activate(cand)
    audit(cand)
    book = score(confirmed,table,"h42")
    attribution(book,"h42",base)


def main():
    expiry = "--expire" in sys.argv
    path = CACHE/("h42-market.parquet" if expiry else "h41-market.parquet")
    if "--reuse" not in sys.argv:
        d = replay(HORIZON if expiry else None)
        d.to_parquet(path,index=False)
    else:
        d = pd.read_parquet(path)
    if expiry:
        expire(d)
    else:
        summarize(d)


if __name__=="__main__":
    main()
