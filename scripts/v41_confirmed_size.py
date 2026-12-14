"""H46. Use only aggressive sell volume printed in the completed trigger minute."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_confirmed import activate,score,ranks,CACHE,OUT,BEGIN,END,CUT,minute,minutes,MIN,crosses
from scripts.v41_prints import fetch,daily
from scripts.v41_market_capacity import load_book,inspect


def cap_for(bar,peak,prior):
    v,b = bar.volume,bar.taker_buy_volume
    if not np.isfinite([v,b,peak,prior]).all() or not 0<=b<=v or min(peak,prior)<=0:
        raise ValueError("invalid quantity")
    if not crosses(bar.high,.95*peak) or bar.close>=1.01*peak:
        raise ValueError("missing trigger")
    return min(prior,(v-b)*.05*.06*peak)


def sources(d,delay=0):
    stamps = d.entry-(1+delay)*MIN
    tasks = sorted(set(zip(d.symbol,stamps.dt.date)))
    for n in (5,3,1):
        with ThreadPoolExecutor(n) as pool:
            pending = [j for j,k in zip(tasks,pool.map(fetch,tasks)) if k.startswith("error:")]
        print("daily",len(tasks),"pending",len(pending),flush=True)
        tasks = pending
        if not tasks:
            return
    raise ValueError(f"missing days {tasks[:10]}")


def capacity(d,delay=0,prefix="h46"):
    sources(d,delay)
    rows = []
    for (s,m),g in d.groupby(["symbol",d.placed.dt.strftime("%Y-%m")]):
        monthly = (minutes if g.placed.min()<CUT else minute)(s,m)
        for day,byday in g.groupby((g.entry-(1+delay)*MIN).dt.date):
            frame,digest = daily(s,day)
            for t in byday.itertuples():
                ts = t.entry-(1+delay)*MIN
                b = frame.loc[ts]
                cols = ["open","high","low","close"]
                np.testing.assert_allclose(b[cols],monthly.loc[ts,cols],rtol=1e-12,atol=0)
                extra = {"confirm_close":b.close} if delay else {}
                rows.append(dict(idx=t.Index,symbol=s,entry=t.entry,observed=ts,prior=t.cap,**extra,
                    sell_volume=b.volume-b.taker_buy_volume,cap=cap_for(b,t.peak,t.cap),sha256=digest))
    result = pd.DataFrame(rows).set_index("idx").loc[d.index]
    if not result.entry.equals(d.entry) or not result.symbol.equals(d.symbol):
        raise ValueError("misaligned risk caps")
    result.to_csv(OUT/f"{prefix}-limits.csv",index=False)
    return result


def main():
    stream = pd.read_parquet(CACHE/"h27-market.parquet")
    cand = stream[stream.entry.notna()]
    if len(cand)!=513:
        raise ValueError("wrong confirmation count")
    d = activate(cand)
    x = capacity(cand)
    print("no volume",x.cap.eq(0).sum(),"tighter",x.cap.lt(x.prior).sum(),flush=True)
    d["cap"] = x.cap
    book = score(d[d.cap>0],ranks(OUT/"historical-ranks.csv",BEGIN,END),"h46")
    if not book.risk.le(book.cap).all():
        raise ValueError("quantity limit exceeded")
    inspect(load_book("h46"),"h46")
    rows = []
    for name in ("h39","h46"):
        df = load_book(name)
        refs = pd.read_csv(OUT/("h40-market-capacity.csv" if name=="h39" else "h46-market-capacity.csv"),
                           parse_dates=["entry"])
        if len(refs)!=2*len(df):
            raise ValueError("missing execution")
        for period,start in [("full",BEGIN),("later",CUT)]:
            b = df[df.entry>=start]
            a = refs[refs.entry>=start]
            rows.append(dict(arm=name,period=period,n=len(b),mean=b.r.mean(),double=b.stress.mean(),
                pnl=(b.r*b.risk).sum(),risk=b.risk.sum(),sell=a[a.side=="sell"].above_direction.sum(),
                buy=a[a.side=="buy"].above_direction.sum(),over_total=a.above_total.sum(),
                zero=a.reference.eq(0).sum()))
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"h46-audit.csv",index=False)
    print(results.round(6).to_string(index=False))


if __name__=="__main__":
    main()
