"""H01: pre-window opportunity ceiling, deliberately no performance calculations."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scripts.v41_reserve import (offers,Market,FOUR,START,OUT,TABLE,store,universe,tradable)


def ceiling(m,symbol,table):
    # Any new idle-to-watch transition starts from a trigger. Allow every such
    # restart independently, then bound disjoint sequences using minimum cooldown.
    triggers = m.triggers[m.triggers>=85]
    candidates = {}
    q = m.bars.quote_volume.to_numpy()
    def first_touch(m,symbol,t,anchor):
        if q[t-1]<=q[t-7:t-1].mean():
            candidates[t] = max(candidates.get(t,-1),initial)
        # End this hypothetical run after its first primary touch, even if not shrunk.
        return SimpleNamespace(anchor=m.bars.index[anchor],first=.95*m.c[anchor],
                               exit=m.bars.index[-1]+FOUR)
    original = m.triggers
    try:
        for initial in triggers:
            m.triggers = np.array([initial])
            for _ in offers(m,"",None,set(),first_touch):
                pass
    finally:
        m.triggers = original
    def count(filtered):
        next_start, bound = 85, 0
        for t, anchor in sorted(candidates.items()):
            if filtered and universe.base_asset(symbol) in universe.excluded_bases(m.bars.index[t],table):
                continue
            if anchor>=next_start:
                bound += 1
                next_start = t+21
        return bound
    return len(triggers),len(candidates),count(False),count(True)


def main():
    rows = []
    ranks = pd.read_csv(OUT/"early-top20.csv")
    table = {pd.Timestamp(k,tz="UTC"):set(g.base) for k,g in ranks.groupby("date")}
    assert len(table)==12 and all(len(v)==20 for v in table.values())
    symbols = universe.select_universe([p.parent.name for p in store.CACHE_DIR.glob("*/4h.parquet")])
    for symbol in symbols:
        d = pd.read_parquet(store.CACHE_DIR/symbol/"4h.parquet").set_index("ts").sort_index()
        d = d[d.index<START]
        if d.empty:
            continue
        assert d.index.is_unique
        parts = [p for p in tradable([d]) if len(p)>=86]
        assert d.index.min()>=min(table)
        totals = [ceiling(Market(p,None),symbol,table) for p in parts]
        counts = np.sum(totals,axis=0) if totals else (0,0,0,0)
        rows.append(dict(symbol=symbol,first=d.index[0],last=d.index[-1],bars=len(d),
                         gaps=int((d.index[-1]-d.index[0])/FOUR)+1-len(d),
                         inactive=int((d.quote_volume<=0).sum()),segments=len(parts),
                         triggers=counts[0],possible=counts[1],upper=counts[2],filtered_upper=counts[3]))
    table = pd.DataFrame(rows)
    print(len(table),table["first"].min(),table["last"].max(),"first mcap",min(TABLE))
    print(table.sum(numeric_only=True))
    print(table.nlargest(5,"upper").to_string(index=False))
    table.to_csv(OUT/"early-coverage.csv",index=False)


if __name__=="__main__":
    main()
