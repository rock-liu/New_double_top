"""H98. Propagate preflight exclusions through quantity-dependent execution."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks, summarize
from scripts.v41_wait_size_feedback import scenario


def main(regime_risk=False, wait_close_risk=False):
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
    per_symbol=[]
    from scripts.v41_regime_risk import regime, inventory, history, FOUR
    btc=history(next(job for job in inventory() if job[0]=="BTCUSDT")).close
    if not btc.index.to_series().diff().dropna().eq(FOUR).all():
        raise ValueError("incomplete BTC series")
    regimes=[]
    paths=[]
    choices=[("standard",.025,()),("joint",.0125,g.index[g.rate.lt(0)])]
    if regime_risk:
        rising = g.window.map(lambda t:regime(t,btc)=="up")
        choices.append(("joint_up_half",.0125,g.index[g.rate.lt(0)|rising]))
    if wait_close_risk:
        panel=pd.read_csv(OUT/"h109-wait-close-panel.csv",parse_dates=["entry"])
        flags=panel.set_index(["symbol","entry"]).fell_back
        back=flags.reindex(pd.MultiIndex.from_frame(g[["symbol","entry"]]))
        if len(flags)!=len(g) or not flags.index.is_unique or back.isna().any():
            raise ValueError("incomplete wait-close panel")
        choices.append(("joint_back_half",.0125,g.index[g.rate.lt(0)|back.to_numpy(dtype=bool)]))
    for arm,total,reduced in choices:
        a,k,short=scenario(g,table,caps,False,total_fraction=total,reduced_risk=reduced)
        b,k2,short2=scenario(g,table,caps,True,total_fraction=total,reduced_risk=reduced)
        held=a[a.entry>=CUT].copy()
        held["usd"]=held.net*held.risk
        for period,start in [("early",BEGIN),("later",CUT)]:
            subset=a[a.entry<CUT] if period=="early" else held
            buckets=pd.cut(subset.mfe,[-float("inf"),1,2,float("inf")],
                           right=False,labels=["below_1R","1_to_2R","at_least_2R"])
            for bucket,d in subset.groupby(buckets,observed=True):
                losses=d[d.net<0]
                paths.append(dict(arm=arm,period=period,max_favorable=bucket,n=len(d),
                                  losses=len(losses),first_hour_losses=int(
                                      (losses.exit-losses.entry).le(pd.Timedelta(hours=1)).sum()),
                                  loss_r=losses.net.sum(),net_r=d.net.sum(),
                                  loss_usd=(losses.risk*losses.net).sum()))
        held["regime"]=[regime(t,btc) for t in held.window]
        for name,d in held.groupby("regime"):
            regimes.append(dict(arm=arm,regime=name,n=len(d),mean=d.net.mean(),
                                win=d.net.gt(0).mean(),usd=d.usd.sum(),
                                year2025=int(d.entry.dt.year.eq(2025).sum())))
        for (year,symbol),d in held.groupby([held.entry.dt.year,"symbol"]):
            per_symbol.append(dict(arm=arm,year=year,symbol=symbol,n=len(d),
                                   sum_r=d.net.sum(),usd=d.usd.sum()))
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
    if regime_risk or wait_close_risk:
        name="h110-wait-close-risk.csv" if wait_close_risk else "h104-btc-risk.csv"
        result.to_csv(OUT/name,index=False)
        print(result[["arm","period","n","mean","lo","dd","stress_mean","usd","short_full"]]
              .round(5).to_string(index=False))
        return
    result.to_csv(OUT/"h98-preflight-execution.csv",index=False)
    years=pd.DataFrame(annual)
    years.to_csv(OUT/"h100-annual.csv",index=False)
    p=pd.DataFrame(per_symbol)
    p.to_csv(OUT/"h102-symbol-year.csv",index=False)
    states=pd.DataFrame(regimes)
    states.to_csv(OUT/"h103-market-regime.csv",index=False)
    path_table=pd.DataFrame(paths)
    path_table.to_csv(OUT/"h105-exit-path.csv",index=False)
    print(path_table[path_table.arm.eq("joint")].round(5).to_string(index=False))
    print(states.round(5).to_string(index=False))
    for arm,sub in p[p.year.eq(2025)].groupby("arm"):
        worst=sub.nsmallest(3,"sum_r")
        remaining=sub.drop(worst.index)
        print(arm,"symbols",len(sub),"negative",int(sub.sum_r.lt(0).sum()),
              "repeated",int(sub.n.gt(1).sum()),"worst3",worst.symbol.tolist(),
              "mean_without_worst3",remaining.sum_r.sum()/remaining.n.sum())
    print(years[years.period.eq("later")].round(5).to_string(index=False))
    print(result[["arm","period","n","mean","lo","dd","stress_mean","mc25","short_full"]]
          .round(5).to_string(index=False))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--regime-risk",action="store_true")
    group.add_argument("--wait-close-risk",action="store_true")
    args=parser.parse_args()
    main(args.regime_risk,args.wait_close_risk)

