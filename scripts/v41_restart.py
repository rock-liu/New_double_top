"""H08. Conditional reproduction, not a backtest of restarting every bar."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from scripts.v41_continuous import (CUT, FOUR, PLANS, EarlyLoader, Loader, Market,
                                    OUT, inventory, history, tradable)


def reproduce(part,t,load):
    ts = t.entry.floor("4h")
    i = part.index.get_loc(ts)
    window = part.iloc[max(0,i-499):i+182]
    for row in Market(window,load).run(PLANS["primary"]):
        if "entry" not in row or row["entry"]<ts:
            continue
        if row["entry"]>=ts+FOUR:
            return None
        return row
    return None


def check(item):
    job,g = item
    sym = job[0]
    early,late = EarlyLoader(sym),Loader(sym,None)
    def load(ts):
        return (early if ts<CUT else late)(ts)
    records = []
    for part in tradable([history(job)]):
        if len(part)<86:
            continue
        for t in g[(g.entry>=part.index[0])&(g.entry<part.index[-1]+FOUR)].itertuples():
            i = part.index.get_loc(t.entry.floor("4h"))
            result = reproduce(part,t,load)
            if result is None:
                status = "missing"
            elif result["entry"]!=t.entry or result["peak"]!=t.peak:
                status = "different"
            elif "anchor" not in result:
                status = "unresolved"
            elif result["anchor"]!=t.anchor:
                status = "different"
            else:
                status = "same"
            if i<=499 and status!="same":
                raise ValueError((sym,t.entry,status))
            records.append(dict(symbol=sym,entry=t.entry,selected=t.selected,
                                available=i,age=i-part.index.get_loc(t.anchor),status=status,
                                restart_entry=(result or {}).get("entry"),
                                restart_anchor=(result or {}).get("anchor")))
    if len(records)!=len(g):
        raise ValueError(sym)
    return records


def main():
    d = pd.read_csv(OUT/"continuous-signals.csv",parse_dates=["entry","anchor"],
                    float_precision="round_trip")
    jobs = {job[0]:job for job in inventory()}
    tasks = [(jobs[s],g) for s,g in d.groupby("symbol")]
    records = []
    with ThreadPoolExecutor(4) as pool:
        for i,rows in enumerate(pool.map(check,tasks),1):
            records.extend(rows)
            if i%100==0:
                print(i,len(records),flush=True)
    a = pd.DataFrame(records)
    print(a.groupby([a.available>499,a.selected,a.status]).size())
    print("older anchors",a.age.gt(499).sum())
    a.to_csv(OUT/"restart.csv",index=False)


if __name__=="__main__":
    main()
