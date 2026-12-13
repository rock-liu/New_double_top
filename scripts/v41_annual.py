"""H11. Annual seed sensitivity, with identical yearly portfolio resets."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from scripts.v41_continuous import (CUT, FOUR, PLANS, Loader, EarlyLoader, Market, OUT,
                                    inventory, history, tradable, shrink, calendar, reserve,
                                    describe, BEGIN, END, CACHE)

YEARS = pd.date_range(BEGIN,END,freq="YS")


def windows(part):
    for start in YEARS:
        end = min(start+pd.DateOffset(years=1),END)
        if part.index[-1]<start or part.index[0]>=end:
            continue
        window = part.loc[start-499*FOUR:end+181*FOUR]
        if len(window)>=86:
            yield start,end,window


def replay(job):
    for attempt in range(4):
        try:
            return replay_once(job)
        except RuntimeError as exc:
            if attempt==3 or not str(exc).startswith("GET failed:"):
                raise


def replay_once(job):
    sym = job[0]
    early,late = EarlyLoader(sym),Loader(sym,None)
    def load(ts):
        return (early if ts<CUT else late)(ts)
    rows = []
    for part in tradable([history(job)]):
        for start,end,window in windows(part):
            for r in Market(window,load).run(PLANS["primary"]):
                if "entry" not in r or not start<=r["entry"]<end or not shrink(window,r["entry"]):
                    continue
                if r["reason"]=="open":
                    i = window.index.get_loc(r["entry"].floor("4h"))
                    r.update(exit=window.index[-1]+FOUR,r=0.,stress=0.,
                             priority=window.close.iloc[i-1]/window.close.iloc[i-7]-1)
                r.pop("path",None)
                rows.append(dict(r,symbol=sym,placed=r["entry"]))
    return rows


def annual(d,label):
    results,books = [],[]
    for year,g in d.groupby(d.entry.dt.year):
        a,_ = reserve(g,table=calendar())
        b,_ = reserve(g,True,calendar())
        books.append(a.assign(model=label))
        closed = a[a.reason!="open"]
        results.append(dict(year=year,model=label,candidates=len(g),unresolved=len(a)-len(closed),
                            stress_mean=b.loc[b.reason!="open","net"].mean(),
                            ret=a.balance.iloc[-1]/10000-1,**describe(closed)))
    return pd.DataFrame(results),pd.concat(books)


def report(short):
    base = pd.read_csv(OUT/"continuous-signals.csv",parse_dates=["placed","entry","exit","anchor"],
                       float_precision="round_trip")
    a,long = annual(base,"continuous")
    b,seed = annual(short,"annual_seed")
    keys = ["symbol","entry"]
    fields = keys+["anchor","r","reason"]
    diff = long[fields].merge(seed[fields],on=keys,how="outer",indicator=True,validate="1:1",
                               suffixes=("_continuous","_seed"))
    diff["year"] = diff.entry.dt.year
    first = diff[diff.year==2020]
    assert first._merge.eq("both").all() and first.r_continuous.eq(first.r_seed).all()
    print(diff.groupby(["year","_merge"],observed=True).size().unstack(fill_value=0))
    summary = pd.concat([a,b]).sort_values(["year","model"])
    print(summary.iloc[:,:11].round(4).to_string(index=False))
    diff.to_csv(OUT/"annual-comparison.csv",index=False)
    summary.to_csv(OUT/"annual-results.csv",index=False)


def main():
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for i,events in enumerate(pool.map(replay,inventory()),1):
            rows.extend(events)
            if i%150==0:
                print(i,len(rows),flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(CACHE/"annual.parquet")
    report(d)


if __name__=="__main__":
    main()
