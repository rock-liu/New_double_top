"""Research on frozen V4 primary fills. No signal or live process changes."""
import pandas as pd
import numpy as np
from functools import lru_cache
from scripts.v4_report import OUT,store,TABLE,universe,describe,drawdown,FOUR,MIN,read_run,minute_dd,START,END
import heapq
from scripts.version_audit import measure
from scripts.v4_data import CACHE

DEST=OUT/"failure"
DEST.mkdir(exist_ok=True)

RECENT=False
@lru_cache(2)
def bars(sym):
    if RECENT:
        return pd.read_parquet(CACHE/"snapshot-2026121204"/(sym+".parquet"))
    return pd.read_parquet(store.CACHE_DIR/sym/"4h.parquet").set_index("ts").sort_index()

def features(t):
    b=bars(t.symbol)
    start=t.entry.floor("4h")
    pre=b.loc[:start-FOUR].tail(50)
    assert len(pre)==50 and pre.index[-1]==start-FOUR
    a=b.loc[t.anchor]
    end=start+6*FOUR
    after=b.loc[start:end-FOUR]
    # Outcome only: omit entry bar for rebound path; final close at 20-24h.
    if len(after)!=6 or (after.quote_volume<=0).any() or (not RECENT and end>END):
        kind="unknown"
    else:
        high=after.high.iloc[1:].max()/t.peak
        if high>=1.10 and after.close.iloc[-1]>=1.05*t.peak:
            kind="sustain"
        elif high>=1.10:
            kind="spike"
        else:
            kind="other"
    return dict(kind=kind,age=(start-t.anchor)/FOUR,wick=a.high/t.peak-1,
                rise4=pre.close.iloc[-1]/pre.open.iloc[-1]-1,
                vol=pre.quote_volume.iloc[-1]/pre.quote_volume.iloc[-7:-1].mean(),
                gap=pre.close.iloc[-1]/t.peak,depth=pre.low.min()/t.peak,
                qv=pre.quote_volume.iloc[-6:].sum())

def load():
    d=pd.read_csv(OUT/("signals-2026121204.csv" if RECENT else "signals-history.csv"),parse_dates=["entry","exit","anchor"])
    d=d[d.version=="primary"].sort_values(["symbol","entry"]).reset_index(drop=True)
    assert d.r.notna().all()
    d=d.join(pd.DataFrame([features(t) for t in d.itertuples()]))
    d["month"]=d.entry.dt.strftime("%Y-%m")
    d["hard"]=d.r<=-.9
    d["fast"]=d.hard & ((d.exit-d.entry)<=pd.Timedelta(hours=1))
    d["repeat"]=d.hard & (d.mfe>=.5)
    d.to_csv(DEST/("recent.csv" if RECENT else "features.csv"),index=False)
    return d

def allocate(g,slots,stress=False):
    queue,ledger=[],[]
    balance=opening=10000.
    date=None
    losses=0
    halted=False
    def roll(ts):
        nonlocal date,opening,losses,halted
        day=ts.tz_convert("Asia/Shanghai").date()
        if date!=day:
            date,opening,losses,halted=day,balance,0,False
    def close():
        nonlocal balance,losses,halted
        stamp,sym,idx,risk=heapq.heappop(queue)
        roll(stamp)
        r=g.at[idx,"stress" if stress else "r"]
        balance+=r*risk
        losses=losses+1 if r<0 else 0
        halted |= losses>=5 or balance<=.9*opening
        ledger.append((idx,risk,balance,r))
    for t in g.sort_values(["entry","priority","symbol"],ascending=[True,False,True]).itertuples():
        while queue and queue[0][0]<=t.entry:
            close()
        roll(t.entry)
        limit=slots or (10 if t.burst else 5)
        if halted or balance<=2500 or len(queue)>=limit or any(q[1]==t.symbol for q in queue):
            continue
        if universe.base_asset(t.symbol) in universe.excluded_bases(t.entry,TABLE):
            continue
        risk=min(.025*balance/limit,.025*balance-sum(q[3] for q in queue))
        if risk>0:
            heapq.heappush(queue,(t.exit,t.symbol,t.Index,risk))
    while queue:
        close()
    return pd.DataFrame(ledger,columns=["idx","risk","balance","net"]).set_index("idx").join(g)

def experiment(d,key):
    paths=read_run(key)
    paths=paths[(paths.version=="primary") & paths.entry.notna()][["symbol","entry","path"]]
    d=d.merge(paths,on=["symbol","entry"],validate="1:1",how="left")
    assert d.path.notna().all()
    d["burst"]=[d.loc[(d.entry>=ts-pd.Timedelta(days=1))&(d.entry<ts),"symbol"].nunique()>=5 for ts in d.entry]
    results=[]
    for label,mask in dict(all=d.vol>=0,low=d.vol<=1,high=d.vol>1,low08=d.vol<=.8,
                           low12=d.vol<=1.2,near=d.gap>.85,quiet=d.rise4<=.05).items():
        for slots in [5,10,20,0]:
            if slots==0 and label not in ("all","low"):
                continue
            for period,keep in dict(full=d.entry.notna(),outside=d.month!="2025-10").items():
                g=d[mask&keep]
                a=allocate(g,slots)
                if a.empty:
                    continue
                s=allocate(g,slots,True)
                dd,floor=minute_dd(a,START,END) if key=="history" else minute_dd(a,pd.Timestamp("2026-11-01",tz="UTC"),pd.Timestamp("2026-12-12 04:00",tz="UTC"))
                octo=a[a.month=="2025-10"]
                a["factor"]=a.balance/a.balance.shift(fill_value=10000.)
                mc=measure(a)["touch_25pct"] if len(a)>=100 and a.r.mean()>0 else np.nan
                results.append(dict(label=label,slots=slots,period=period,mc25=mc,**describe(a),
                           ret=a.balance.iloc[-1]/1e4-1,dd=dd,hit25=int(floor<=2500),
                           stress=s.balance.iloc[-1]/1e4-1,oct_n=len(octo),oct_net=(octo.r*octo.risk).sum()))
                if period=="full" and label in ["all","low"]:
                    a.drop(columns="path").to_csv(DEST/f"{key}-{label}-{slots}.csv",index=False)
    report=pd.DataFrame(results)
    report.to_csv(DEST/f"{key}.csv",index=False)
    print(report.query('label in ["all","low"]')[["label","slots","period","n","mean","lo","hi","ret","dd","stress","oct_n","oct_net"]].round(4).to_string(index=False))

if __name__=="__main__":
    experiment(load(),"history")
    RECENT=True
    bars.cache_clear()
    experiment(load(),"2026121204")
