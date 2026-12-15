"""H92. Sensitivity to skipping the unresolved historical entry."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks, summarize
from scripts.v41_wait_size_feedback import scenario


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    a=sized_signals()
    f=pd.read_csv(OUT/"h80-funding-panel.csv",parse_dates=["entry","placed"])
    g=a[a.symbol.isin(roster)].merge(f,on=["symbol","entry","placed"],validate="1:1")
    if len(g)!=len(f) or g.rate.isna().any():
        raise ValueError("prior rates missing")
    for field in ("fee","funding","slip"):
        g[field]*=.06*g.peak/g.unit
    keys=["symbol","entry"]
    exceptions=pd.read_csv(OUT/"h91-joint-depth.csv",parse_dates=["entry"])
    target=exceptions[keys].drop_duplicates()
    mask=pd.MultiIndex.from_frame(g[keys]).isin(pd.MultiIndex.from_frame(target))
    if mask.sum()!=1 or not exceptions.side.eq("sell").all():
        raise ValueError("expected a single unresolved entry")
    reference=pd.concat([pd.read_csv(OUT/f,parse_dates=["entry","stamp"])
                         for f in ["h75-market-capacity.csv","h88-added-market-capacity.csv"]])
    reference=reference.set_index(keys).sort_index()
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    results=[]
    for arm,data in [("stress",g),("no_fill",g[~mask])]:
        reduced=data.index[data.rate.lt(0)]
        a,its,short=scenario(data,table,reference,False,total_fraction=.0125,reduced_risk=reduced)
        b,_,double_short=scenario(data,table,reference,True,total_fraction=.0125,reduced_risk=reduced)
        for period,start in [("full",BEGIN),("later",CUT)]:
            results.append(dict(arm=arm,period=period,iterations=its,short=short,double_short=double_short,
                                **summarize(a,b,start)))
    out=pd.DataFrame(results)
    out.to_csv(OUT/"h92-no-fill.csv",index=False)
    print(out[["arm","period","n","mean","lo","dd","stress_mean","usd","short"]].round(5).to_string(index=False))


if __name__=="__main__":
    main()

