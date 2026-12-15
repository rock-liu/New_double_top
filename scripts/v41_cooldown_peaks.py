"""H94. Retain peaks first detected while flat during cooldown."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import pandas as pd
from dtbacktest.v4 import PLANS, _decay_ok
from scripts.v41_wait_mother import scan, inventory, MIN, CACHE, OUT


def offers(m, symbol, fills, seen, execute):
    state, t, deadline = "idle",85,0
    q = m.bars.quote_volume.to_numpy()
    while t<len(m.c):
        if state=="idle":
            i=m.triggers.searchsorted(t)
            if i==len(m.triggers):
                return
            anchor=m.triggers[i]
            state,t="watch",anchor+1
            continue
        peak=m.c[anchor]

        def decay(i):
            return _decay_ok(m.dif[i],m.dea[i],m.dif[anchor],m.dea[anchor],PLANS["primary"].ratio)

        if state=="ready" and t<=deadline and m.c[t-1]<.95*peak and decay(t-1):
            stamp=m.bars.index[t]
            if q[t-1]<=q[t-7:t-1].mean():
                yield dict(symbol=symbol,placed=stamp)
            if m.h[t]>=.95*peak:
                result=execute(m,symbol,t,anchor)
                if result is not None:
                    if result.anchor!=m.bars.index[anchor]:
                        raise ValueError("anchor mismatch")
                    exited=m.bars.index.get_loc((result.exit-MIN).floor("4h"))
                    t=exited+21
                    left=m.triggers.searchsorted(exited+1)
                    right=m.triggers.searchsorted(t)
                    state="idle"
                    if left<right:
                        candidate=m.triggers[right-1]
                        high=int(m.h[candidate:t].argmax())+candidate
                        anchor=high
                        state="watch"
                    continue
        if m.h[t]>m.h[anchor]:
            anchor,state=t,"watch"
        elif state=="watch" and m.l[t]<=1.1*m.ema[t]:
            state="pull"
        elif state=="pull":
            if m.c[t]<.9*m.ema[t]:
                state="watch"
            elif decay(t):
                state,deadline="ready",t+20
        elif state=="ready" and t>deadline:
            state="pull"
        t+=1


def main():
    jobs=inventory()
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for i,group in enumerate(pool.map(partial(scan,source=offers),jobs),1):
            rows.extend(group)
            if i%150==0:
                print(i,len(jobs),len(rows),flush=True)
    d=pd.DataFrame(rows)
    ref=pd.read_parquet(CACHE/"h73-mother.parquet")
    def keys(x):
        a=x[x.eligible.eq(True)]
        if a.duplicated(["symbol","window"]).any():
            raise ValueError("duplicate eligible signal")
        return set(zip(a.symbol,a.window))
    old,new=keys(ref),keys(d)
    result=pd.DataFrame([dict(baseline=len(old),candidate=len(new),added=len(new-old),
                              removed=len(old-new),open_eligible=int((d.eligible.eq(True)&d.exit.isna()).sum()))])
    d.to_parquet(CACHE/"h94-mother.parquet",index=False)
    result.to_csv(OUT/"h94-mother.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()

