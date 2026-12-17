"""H116. Replay the H73 clock through a closed cutoff, including unfinished trades."""
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_trigger import (FOUR, MIN, ReferenceActive, Market, CFG, crosses, offers,
                                  tradable, history, inventory, EarlyLoader, Loader,
                                  CUT, END, CACHE, OUT)


def trial(start, end, peak, slip, load):
    block, rates = load(start)
    hit = next((i for i,b in enumerate(block) if crosses(b[1],.95*peak)), None)
    if hit is None or hit>=237 or block[hit,3]>=1.01*peak:
        return None
    entry = start+(hit+3)*MIN
    pos = ReferenceActive(peak,entry,block[hit+3,0],slip)
    stamp = start
    while stamp<end:
        if stamp!=start:
            block,rates = load(stamp)
        for j in range(hit+3 if stamp==start else 0,240):
            ts = stamp+j*MIN
            closed = pos.step(ts,block[j],rates.get(j,0.),ts>=pos.expires)
            if closed is not None:
                return closed
        stamp += FOUR
    return dict(entry=entry,first=pos.first,reason="open",stop=pos.stop,
                unrealized=pos.path[-1],exit_next=pos.exit_next)


def replay(symbol, bars, load, cutoff, start=None):
    if cutoff!=cutoff.floor("4h") or str(cutoff.tz)!="UTC" or not bars.index.is_unique:
        raise ValueError("invalid cutoff or duplicate bars")
    rows = []
    for part in tradable([bars.loc[bars.index<cutoff]]):
        if len(part)<86:
            continue
        end = part.index[-1]+FOUR
        market = Market(part,load)
        prior = part.volume.rolling(6).sum().shift().to_numpy()/28800
        events = []

        def execute(m,sym,i,anchor):
            stamp,peak = part.index[i],m.c[anchor]
            def fetch(t):
                return m.block(part.index.get_loc(t))[:2]
            r = trial(stamp,end,peak,CFG.slippage_rate(m.qv[i]),fetch)
            if r is None:
                return None
            if r["reason"]=="open" and end!=cutoff:
                raise ValueError("uncertain position through a gap")
            r.update(symbol=sym,window=stamp,placed=r["entry"]-MIN,confirm=r["entry"]-3*MIN,
                     anchor=part.index[anchor],limit=.95*peak,peak=peak,
                     previous_close=m.c[i-1],prior_qty=prior[i])
            events.append(r)
            return SimpleNamespace(first=.95*peak,anchor=r["anchor"],exit=r.get("exit",end))

        allowed = {p["placed"] for p in offers(market,symbol,None,set(),execute)}
        for row in events:
            row["eligible"] = row["window"] in allowed
            if start is None or row["window"]>=start:
                rows.append(row)
    return rows


def historical(job):
    sym = job[0]
    early,late = EarlyLoader(sym), Loader(sym,None)
    return replay(sym,history(job),lambda t:(early if t<CUT else late)(t),END)


def main():
    jobs = inventory()
    with ThreadPoolExecutor(4) as pool:
        rows = [r for batch in pool.map(historical,jobs) for r in batch]
    keys = ["symbol","window"]
    a = pd.read_parquet(CACHE/"h73-mother.parquet").set_index(keys).sort_index()
    b = pd.DataFrame(rows).set_index(keys).sort_index()
    if not a.index.is_unique or not a.index.equals(b.index): raise ValueError("mother keys changed")
    assert a.eligible.eq(True).equals(b.eligible)
    for c in ["entry","placed","confirm","anchor","reason"]:
        assert (a[c]==b[c]).all(), c
    closed = a.reason.ne("open")
    for c in ["exit","be_time"]:
        assert (a.loc[closed,c].fillna(END)==b.loc[closed,c].fillna(END)).all(), c
    for c in ["prior_qty","peak","limit","previous_close","first","stop","price","r","stress",
              "fee","funding","slip","mfe","mae"]:
        np.testing.assert_allclose(a.loc[closed,c],b.loc[closed,c],rtol=1e-12,atol=0)
    for x,y in zip(a.loc[closed,"path"],b.loc[closed,"path"]):
        np.testing.assert_allclose(x,y,rtol=1e-12,atol=0)
    report = pd.DataFrame([dict(symbols=len(jobs),mother=len(b),eligible=b.eligible.sum(),
                                 closed=closed.sum(),eligible_open=(b.eligible&~closed).sum(),
                                 path_minutes=sum(map(len,b.loc[closed,"path"])))])
    report.to_csv(OUT/"h116-clock.csv",index=False)
    print(report.to_string(index=False))


if __name__=="__main__":
    main()
