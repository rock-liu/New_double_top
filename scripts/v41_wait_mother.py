"""H73. Rebuild the mother signal stream for the extra wait."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import pandas as pd
from scripts.v41_trigger import (ReferenceActive, EarlyLoader, Loader, Market, CFG, offers,
                                  crosses, tradable, history, inventory, CUT, END, OUT,
                                  CACHE, FOUR, MIN)


def scan(job, source=offers):
    symbol = job[0]
    early, late = EarlyLoader(symbol), Loader(symbol,None)
    rows = []
    for bars in tradable([history(job)]):
        if len(bars) < 86:
            continue
        market = Market(bars, lambda ts: (early if ts<CUT else late)(ts))
        volumes = bars.volume.rolling(6).sum().shift().to_numpy()
        end = bars.index[-1]+FOUR

        def execution(market, sym, i, anchor):
            stamp = bars.index[i]
            peak = market.c[anchor]
            block, rates, *_ = market.block(i)
            hit = next((j for j, bar in enumerate(block) if crosses(bar[1],.95*peak)),None)
            if hit is None or hit+3>=240 or block[hit,3]>=1.01*peak:
                return None
            offset = hit+3
            entry = stamp+offset*MIN
            position = ReferenceActive(peak,entry,block[offset,0],CFG.slippage_rate(market.qv[i]))
            for index in range(i,len(bars)):
                if index != i:
                    block,rates,*_ = market.block(index)
                for j in range(offset if index==i else 0,240):
                    ts = bars.index[index]+j*MIN
                    result = position.step(ts,block[j],rates.get(j,0.),ts>=position.expires)
                    if result is not None:
                        break
                else:
                    continue
                break
            else:
                if end!=END:
                    raise ValueError("censored position before history end")
                result = dict(entry=entry,reason="open")
            row = dict(symbol=sym,window=stamp,placed=entry-MIN,anchor=bars.index[anchor],
                       limit=.95*peak,previous_close=market.c[i-1],peak=peak,
                       prior_qty=volumes[i]/28800,confirm=entry-3*MIN,**{
                           k:v for k,v in result.items() if k!="peak"})
            rows.append(row)
            return SimpleNamespace(first=.95*peak,anchor=row["anchor"],exit=result.get("exit",end))

        plans = {order["placed"] for order in source(market,symbol,None,set(),execution)}
        for row in rows:
            if row["window"] in plans:
                row["eligible"] = True
    return rows


def main():
    rows = []
    jobs = inventory()
    with ThreadPoolExecutor(4) as pool:
        for i, result in enumerate(pool.map(scan,jobs),1):
            rows.extend(result)
            if i%150==0:
                print(i,len(jobs),len(rows),flush=True)
    d = pd.DataFrame(rows)
    if d.duplicated(["symbol","window"]).any():
        raise ValueError("duplicate mother signal")
    selected = d[d.eligible.eq(True)]
    original = pd.read_csv(OUT/"h51-limits.csv",parse_dates=["entry"])
    before = set(zip(original.symbol,original.entry.dt.floor("4h")))
    after = set(zip(selected.symbol,selected.window))
    table = pd.DataFrame([dict(original=len(before),regenerated=len(after),persisted=len(before&after),
                               removed=len(before-after),added=len(after-before),
                               eligible_open=int(selected.reason.eq("open").sum()), mother=len(d))])
    d.to_parquet(CACHE/"h73-mother.parquet",index=False)
    table.to_csv(OUT/"h73-mother.csv",index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

