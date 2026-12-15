"""H98. Propagate preflight exclusions through quantity-dependent execution."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks, summarize
from scripts.v41_wait_size_feedback import scenario


def main():
    g=sized_signals()
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    exclusions=set(pd.read_csv(OUT/"h96-preflight.csv").symbol)
    if len(exclusions)!=5 or not exclusions<=roster:
        raise ValueError("preflight roster mismatch")
    rates=pd.read_csv(OUT/"h80-funding-panel.csv",parse_dates=["entry","placed","rate_time"])
    g=g[g.symbol.isin(roster-exclusions)].merge(rates,on=["symbol","entry","placed"],validate="1:1",how="left")
    if g.rate.isna().any() or not (g.placed-g.rate_time).between(
            pd.Timedelta(minutes=1),pd.Timedelta(hours=12)).all():
        raise ValueError("invalid prior fee")
    for field in ("fee","funding","slip"):
        g[field]*=.06*g.peak/g.unit
    caps=pd.concat([pd.read_csv(OUT/file,parse_dates=["entry","stamp"],float_precision="round_trip")
                    for file in ["h75-market-capacity.csv","h88-added-market-capacity.csv"]])
    caps=caps.set_index(["symbol","entry"]).sort_index()
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    output=[]
    annual=[]
    for arm,total,reduced in [("standard",.025,()),("joint",.0125,g.index[g.rate.lt(0)])]:
        a,k,short=scenario(g,table,caps,False,total_fraction=total,reduced_risk=reduced)
        b,k2,short2=scenario(g,table,caps,True,total_fraction=total,reduced_risk=reduced)
        for period,start in [("full",BEGIN),("later",CUT)]:
            normal=a[a.entry>=start]
            double=b[b.entry>=start]
            for year,group in normal.groupby(normal.entry.dt.year):
                others=normal[normal.entry.dt.year!=year]
                stressed=double[double.entry.dt.year==year]
                annual.append(dict(arm=arm,period=period,year=year,n=len(group),
                    mean=group.net.mean(),usd=(group.net*group.risk).sum(),
                    double_n=len(stressed),double_mean=stressed.net.mean(),
                    others_n=len(others),mean_without_year=others.net.mean()))
        for label,start in [("full",BEGIN),("later",CUT)]:
            output.append(dict(arm=arm,period=label,iterations=k,double_iterations=k2,
                               short_full=short,double_short_full=short2,**summarize(a,b,start)))
    result=pd.DataFrame(output)
    result.to_csv(OUT/"h98-preflight-execution.csv",index=False)
    years=pd.DataFrame(annual)
    years.to_csv(OUT/"h100-annual.csv",index=False)
    print(years[years.period.eq("later")].round(5).to_string(index=False))
    print(result[["arm","period","n","mean","lo","dd","stress_mean","mc25","short_full"]]
          .round(5).to_string(index=False))


if __name__=="__main__":
    main()

