"""H90. Combine the predeclared funding and aggregate risk controls."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks, summarize
from scripts.v41_wait_size_feedback import scenario


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    g=sized_signals()
    f=pd.read_csv(OUT/"h80-funding-panel.csv",parse_dates=["entry","placed","rate_time"])
    g=g[g.symbol.isin(roster)].merge(f,on=["symbol","entry","placed"],validate="1:1")
    if len(g)!=len(f) or g.rate.isna().any() or not (
            g.placed-g.rate_time).between(pd.Timedelta(minutes=1),pd.Timedelta(hours=12)).all():
        raise ValueError("funding panel incomplete")
    for field in ("slip","fee","funding"):
        g[field]*=.06*g.peak/g.unit
    caps=pd.concat([pd.read_csv(OUT/name,parse_dates=["entry","stamp"],float_precision="round_trip")
                    for name in ["h75-market-capacity.csv","h88-added-market-capacity.csv"]])
    caps=caps.set_index(["symbol","entry"]).sort_index()
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    # Reuse the declared risk controls, without tuning intermediate thresholds.
    out=[]
    for label,total,reduce in [("standard",.025,False),("funding",.025,True),
                               ("aggregate",.0125,False),("joint",.0125,True)]:
        reduced=g.index[g.rate.lt(0)] if reduce else ()
        a,rounds,short=scenario(g,table,caps,False,total_fraction=total,reduced_risk=reduced)
        b,double_rounds,double_short=scenario(g,table,caps,True,total_fraction=total,reduced_risk=reduced)
        for period,start in [("full",BEGIN),("later",CUT)]:
            out.append(dict(arm=label,period=period,rounds=rounds,double_rounds=double_rounds,
                            short=short,double_short=double_short,**summarize(a,b,start)))
    result=pd.DataFrame(out)
    result.to_csv(OUT/"h90-risk-interaction.csv",index=False)
    print(result[["arm","period","n","mean","lo","dd","stress_mean","top3","usd","short"]]
          .round(5).to_string(index=False))


if __name__=="__main__":
    main()

