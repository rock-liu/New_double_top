"""H13. Conditional size diagnostic. Never replace an order or infer fill priority."""
import heapq
import numpy as np
import pandas as pd
from scripts.v41_continuous import (inventory, history, calendar, reserve, minute_dd,
                                    CACHE, OUT, BEGIN, END)
from scripts.v41_liquidity_warning import fraction
from scripts.v41_capacity import KEY


def resize(g,stress=False):
    balance = 10000.
    queue,rows = [],[]
    def close():
        nonlocal balance
        _,_,idx,risk = heapq.heappop(queue)
        net = g.at[idx,"stress" if stress else "r"]
        balance += risk*net
        rows.append((idx,balance,risk,net))
    for t in g.sort_values(["entry","priority","symbol"],ascending=[True,False,True]).itertuples():
        while queue and queue[0][0]<=t.entry:
            close()
        available = .025*balance-sum(x[3] for x in queue)
        risk = min(t.original,t.cap,.0025*balance,available)
        if not np.isfinite(risk) or risk<=0 or balance<=2500:
            raise ValueError("cannot preserve order set")
        heapq.heappush(queue,(t.exit,t.symbol,t.Index,risk))
    while queue:
        close()
    return pd.DataFrame(rows,columns=["idx","balance","risk","net"]).set_index("idx").join(g)


def main():
    d = pd.read_parquet(CACHE/"continuous.parquet")
    original,_ = reserve(d,table=calendar())
    ref = pd.read_csv(OUT/"continuous-signals.csv",parse_dates=["entry"])
    if set(zip(original.symbol,original.entry))!=set(zip(ref.symbol[ref.selected],ref.entry[ref.selected])):
        raise ValueError("H07 mismatch")
    g = original.drop(columns=["balance","net"]).rename(columns={"risk":"original"})
    jobs = {j[0]:j for j in inventory()}
    for sym,group in g.groupby("symbol"):
        volume = history(jobs[sym]).volume
        for t in group.itertuples():
            g.at[t.Index,"cap"] = 25*.1/fraction(volume,t.entry,t.peak)
    control = resize(g.assign(cap=1e12))
    np.testing.assert_allclose(control.balance,original.balance)
    book,stress = resize(g),resize(g,True)
    dd,floor = minute_dd(book,BEGIN,END)
    capacity = pd.read_csv(OUT/"continuous-capacity.csv",parse_dates=["entry"])
    scaled = capacity.merge(book[KEY+["risk","original"]],on=KEY,validate="m:1")
    assert len(scaled)==len(capacity) and len(book)==len(scaled.groupby(KEY))
    scaled["adjusted"] = scaled.participation*scaled.risk/scaled.original
    print(scaled.groupby("side").adjusted.agg(["max",lambda s:(s>1).sum()]))
    summary = dict(n=len(book),volume_limited=int((book.cap<book.original).sum()),
                   utilization=book.risk.sum()/book.original.sum(),ret=book.balance.iloc[-1]/10000-1,
                   double_ret=stress.balance.iloc[-1]/10000-1,dd=dd,floor=floor,
                   maximum=scaled.adjusted.max(),shortfalls=int((scaled.adjusted>1).sum()))
    print(summary)
    pd.DataFrame([summary]).to_csv(OUT/"size-results.csv",index=False)
    book[KEY+["cap","original","risk","balance"]].to_csv(OUT/"size-ledger.csv",index=False)


if __name__=="__main__":
    main()
