"""H80. Test whether the last settled funding sign predicts trade expectancy."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks, summarize
from scripts.v41_early_minutes import rates
from scripts.v41_carry import events


@lru_cache(maxsize=1500)
def month_rates(symbol, month):
    d = pd.Series(rates(symbol,month.strftime("%Y-%m"))) if month<CUT else events(symbol,month)[0]
    if not d.index.is_unique or not np.isfinite(d).all():
        raise ValueError("invalid archived rates")
    return d


def observe(t):
    # At least one completed minute for the public settlement record to arrive.
    limit = t.placed - pd.Timedelta(minutes=1)
    start = limit-pd.Timedelta(hours=12)
    months = {v.normalize().replace(day=1) for v in (start,limit)}
    parts = [month_rates(t.symbol,m) for m in sorted(months)]
    series = pd.concat([v for v in parts if len(v)]) if any(len(v) for v in parts) else None
    if series is None:
        return t.Index,pd.NaT,np.nan
    available = series[(series.index>=start)&(series.index<=limit)].sort_index()
    if available.empty:
        return t.Index,pd.NaT,np.nan
    return t.Index,available.index[-1],available.iloc[-1]


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    g = g[g.symbol.isin(roster)].copy()
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(observe,g.itertuples()))
    features = pd.DataFrame(rows,columns=["idx","rate_time","rate"]).set_index("idx")
    g = g.join(features,validate="1:1")
    g["carry_r"] = g.funding*.06*g.peak/g.unit
    g[["symbol","placed","entry","rate_time","rate"]].to_csv(OUT/"h80-funding-panel.csv",index=False)
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    base,_ = allocate(g,table,"h51")
    info=[]
    for arm,data in [("base",g),("nonnegative",g[g.rate.ge(0)])]:
        a,_ = allocate(data,table,"h51")
        b,_ = allocate(data,table,"h51",True)
        for period,start in [("full",BEGIN),("later",CUT)]:
            d = a[a.entry>=start]
            info.append(dict(arm=arm,period=period,missing=int(d.rate.isna().sum()),
                        gross_of_funding=(d.r-d.carry_r).mean(),
                        **summarize(a,b,start)))
    attribution=[]
    for period,data in [("early",base[base.entry<CUT]),("later",base[base.entry>=CUT])]:
        for sign,d in [("negative",data[data.rate.lt(0)]),("nonnegative",data[data.rate.ge(0)]),
                       ("missing",data[data.rate.isna()])]:
            attribution.append(dict(period=period,sign=sign,n=len(d),net=d.r.mean(),
                                    excluding_carry=(d.r-d.carry_r).mean(),carry=d.carry_r.mean()))
    output=pd.DataFrame(info)
    output.to_csv(OUT/"h80-funding-replay.csv",index=False)
    groups=pd.DataFrame(attribution)
    groups.to_csv(OUT/"h80-funding-groups.csv",index=False)
    print(output[["arm","period","n","missing","mean","lo","dd","stress_mean","gross_of_funding"]].round(5).to_string(index=False))
    print(groups.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

