"""H85. Test reduced sizing for negative funding combined with rising OI."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from scripts.v41_metrics import CACHE, download, times
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks, summarize
from scripts.v41_wait_size_feedback import scenario


@lru_cache(maxsize=128)
def read(symbol, day):
    path = CACHE/f"{symbol}-{day}.parquet"
    if not path.exists():
        return None
    data = pd.read_parquet(path)
    if not data.index.is_unique:
        raise ValueError("duplicate metrics timestamps")
    return data


def oi(symbol, stamp):
    d = read(symbol,stamp.date())
    return d.at[stamp,"sum_open_interest"] if d is not None and stamp in d.index else np.nan


def main():
    g=sized_signals()
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    f=pd.read_csv(OUT/"h80-funding-panel.csv",parse_dates=["entry","placed","rate_time"])
    g=g[g.symbol.isin(roster)].merge(f,on=["symbol","entry","placed"],validate="1:1")
    if len(g)!=len(f) or not (g.placed-g.rate_time).between(pd.Timedelta(minutes=1),pd.Timedelta(hours=12)).all():
        raise ValueError("funding coverage mismatch")
    keys=sorted({(t.symbol,at.date()) for t in g.itertuples() for at in times(t.window)
                 if at>=CUT})
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(download,keys))
    rows=[]
    for t in g.itertuples():
        start,end=times(t.window)
        a,b=(oi(t.symbol, at) for at in [start,end]) if start>=CUT else (np.nan,np.nan)
        value=b/a-1 if np.isfinite([a,b]).all() and min(a,b)>0 else np.nan
        rows.append(dict(symbol=t.symbol,entry=t.entry,oi_asof=end,oi=value,rate=t.rate))
    panel=pd.DataFrame(rows,index=g.index)
    panel.to_csv(OUT/"h85-oi-panel.csv",index=False)
    for name in ("fee","funding","slip"):
        g[name]*=.06*g.peak/g.unit
    caps=pd.read_csv(OUT/"h75-market-capacity.csv",parse_dates=["entry","stamp"]).set_index(["symbol","entry"]).sort_index()
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    stats=[]
    for arm,mask in [("base",g.rate.isna()),("all_negative",g.rate.lt(0)),
                    ("negative_rising_oi",g.rate.lt(0)&panel.oi.gt(0))]:
        reduced=g.index[mask]
        a, _, short=scenario(g,table,caps,False,reduced_risk=reduced)
        b, _, _=scenario(g,table,caps,True,reduced_risk=reduced)
        for period,start in [("full",BEGIN),("later",CUT)]:
            d=a[a.entry>=start]
            stats.append(dict(arm=arm,period=period,flagged=int(d.index.isin(reduced).sum()),
                        oi_covered=int(panel.loc[d.index,"oi"].notna().sum()),short=short,**summarize(a,b,start)))
    out=pd.DataFrame(stats)
    out.to_csv(OUT/"h85-oi-risk.csv",index=False)
    print(out[["arm","period","n","flagged","oi_covered","mean","lo","dd","stress_mean","usd","short"]]
          .round(5).to_string(index=False))


if __name__=="__main__":
    main()

