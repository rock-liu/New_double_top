"""H14. Charge standing limit orders against risk before their possible fills."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
import sys
from scripts.v41_continuous import (CUT, FOUR, PLANS, Loader, EarlyLoader, Market, OUT,
                                    inventory, history, tradable, calendar, reserve,
                                    describe, minute_dd, BEGIN, END, CACHE)
from scripts.v41_reserve import offers, nearest


def generate(job):
    sym = job[0]
    early,late = EarlyLoader(sym),Loader(sym,None)
    def load(ts):
        return (early if ts<CUT else late)(ts)
    rows = []
    for part in tradable([history(job)]):
        if len(part)<86:
            continue
        m = Market(part,load)
        fills,seen = {},set()
        for r in m.run(PLANS["primary"]):
            if "entry" not in r:
                continue
            if r["reason"]=="open":
                r.update(exit=part.index[-1]+FOUR,first=.95*r["peak"])
            fills[sym,r["entry"].floor("4h")] = SimpleNamespace(**r)
        v = part.volume.rolling(6).sum().shift().to_numpy()
        for row in offers(m,sym,fills,seen):
            i = part.index.get_loc(row["placed"])
            rows.append((row["placed"],row["priority"],row["limit"],row["previous_close"],
                         v[i]/28800*.035*row["limit"]/.95,m.h[i]>=row["limit"]))
        if seen!=fills.keys():
            raise ValueError(sym)
    if not rows:
        return None
    return pd.DataFrame(rows,columns=["placed","priority","limit","previous_close","cap","hit"]).assign(symbol=sym)


def report(distance=False):
    all_orders = pd.read_parquet(CACHE/"standing.parquet")
    ref = pd.read_parquet(CACHE/"continuous.parquet")
    ref["placed"] = ref.entry.dt.floor("4h")
    keys = ["symbol","placed"]
    d = all_orders.merge(ref.drop(columns="priority"),on=keys,how="left",validate="1:1")
    if not d.hit.equals(d.entry.notna()) or d.hit.sum()!=len(ref) or len(ref)!=512:
        raise ValueError("H07 fill mismatch")
    np.testing.assert_allclose(d.loc[d.hit,"limit"],d.loc[d.hit,"first"],atol=0,rtol=1e-12)
    control,_ = reserve(d[d.hit].assign(placed=lambda x:x.entry),table=calendar())
    check = pd.read_csv(OUT/"continuous-signals.csv",parse_dates=["entry"])
    if set(zip(control.symbol,control.entry))!=set(zip(check.symbol[check.selected],check.entry[check.selected])):
        raise ValueError("control allocation mismatch")
    if distance:
        d = nearest(d)
    rows = []
    flags = d.loc[d.hit,keys+["entry","r"]].copy()
    for label,capped in [("reserve",False),("reserve_cap",True)]:
        book,sent = reserve(d,table=calendar(),size_cap=capped)
        stress,_ = reserve(d,True,calendar(),size_cap=capped)
        dd,floor = minute_dd(book,BEGIN,END)
        rows.append(dict(model=label,offers=len(d),sent=len(sent),dd=dd,floor=floor,
                         ret=book.balance.iloc[-1]/10000-1,stress_mean=stress.net.mean(),
                         stress_ret=stress.balance.iloc[-1]/10000-1,**describe(book)))
        flags[label] = flags.index.isin(book.index)
        flags[label+"_risk"] = book.risk
    summary = pd.DataFrame(rows)
    print(summary.iloc[:,:14].round(5).to_string(index=False))
    prefix = "standing-nearest" if distance else "commitment"
    summary.to_csv(OUT/f"{prefix}-results.csv",index=False)
    flags.to_csv(OUT/f"{prefix}-signals.csv",index=False)


def main(distance=False):
    frames = []
    with ThreadPoolExecutor(4) as pool:
        for i,d in enumerate(pool.map(generate,inventory()),1):
            if d is not None:
                frames.append(d)
            if i%150==0:
                print(i,flush=True)
    pd.concat(frames,ignore_index=True).to_parquet(CACHE/"standing.parquet")
    report(distance)


if __name__=="__main__":
    if "--nearest" in sys.argv and "--cached" in sys.argv:
        report(True)
    else:
        main("--nearest" in sys.argv)
