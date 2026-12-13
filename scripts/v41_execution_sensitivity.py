"""H18. Compare strict sell crosses to capped H17 at fixed risk."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_continuous import (inventory,history,EarlyLoader,Loader,BEGIN,CUT,END,OUT,
                                    CACHE,calendar,reserve,describe,minute_dd,measure)
from scripts.v41_replay_orders import generate,combine,KEY


def worker(job):
    s = job[0]
    early,late = EarlyLoader(s),Loader(s,None)
    def load(ts):
        return (early if ts<CUT else late)(ts)
    return generate(s,history(job),load,BEGIN,True)


def replay():
    orders,fills = [],[]
    with ThreadPoolExecutor(4) as pool:
        for i,(o,f) in enumerate(pool.map(worker,inventory()),1):
            orders.extend(o)
            fills.extend(f)
            if i%150==0:
                print(i,len(orders),len(fills),flush=True)
    d = combine(orders,fills)
    d.to_parquet(CACHE/"strict-standing.parquet",index=False)
    return d


def score(d,table,name):
    if d.entry.notna().ne(d.exit.notna()).any():
        raise ValueError("unresolved trade")
    a,sent = reserve(d,table=table,size_cap=True)
    b,_ = reserve(d,True,table,size_cap=True)
    dd,floor = minute_dd(a,BEGIN,END)
    months = pd.date_range(BEGIN,END,freq="MS").strftime("%Y-%m").tolist()
    a["factor"] = a.balance/a.balance.shift(fill_value=10000.)
    mc = measure(a,months=months)["touch_25pct"] if len(a)>=100 and a.net.mean()>0 else np.nan
    rows = [dict(period="full",**describe(a),dd=dd,floor=floor,mc25=mc,
                 ret=a.balance.iloc[-1]/10000-1,stress_mean=b.net.mean(),
                 stress_ret=b.balance.iloc[-1]/10000-1,sent=len(sent),offers=len(d))]
    for label,g in [("early",a[a.entry<CUT]),("later",a[a.entry>=CUT])]:
        rows.append(dict(period=label,**describe(g)))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/f"{name}-results.csv",index=False)
    fields = KEY+["entry","exit","anchor","reason","second","r","stress","risk","balance"]
    a[fields].to_csv(OUT/f"{name}-book.csv",index=False)
    print(summary[["period","n","mean","lo","hi","dd","mc25","stress_mean","ret"]].round(6).to_string(index=False))
    return a


if __name__=="__main__":
    score(replay(),calendar(),"strict-standing")
