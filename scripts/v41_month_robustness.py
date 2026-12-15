"""H93. Paired monthly robustness of joint risk controls."""
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks
from scripts.v41_wait_size_feedback import scenario


def main():
    g=sized_signals()
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    f=pd.read_csv(OUT/"h80-funding-panel.csv",parse_dates=["entry","placed"])
    g=g[g.symbol.isin(roster)].merge(f,on=["symbol","entry","placed"],validate="1:1")
    if len(g)!=len(f) or g.rate.isna().any():
        raise ValueError("incomplete funding")
    for field in ("slip","fee","funding"):
        g[field]*=.06*g.peak/g.unit
    names=["h75-market-capacity.csv","h88-added-market-capacity.csv"]
    tape=pd.concat([pd.read_csv(OUT/n,parse_dates=["entry","stamp"]) for n in names]).set_index(["symbol","entry"]).sort_index()
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    months=pd.date_range(CUT.normalize().replace(day=1),END-pd.Timedelta(minutes=1),freq="MS").strftime("%Y-%m")
    reports=[]
    for label,budget,reduced in [("standard",.025,()),("joint",.0125,g.index[g.rate.lt(0)])]:
        a,_,_=scenario(g,table,tape,False,total_fraction=budget,reduced_risk=reduced)
        d=a[a.entry>=CUT].assign(usd=lambda x:x.net*x.risk)
        by=d.groupby(d.entry.dt.strftime("%Y-%m")).agg(n=("net","size"),r=("net","sum"),usd=("usd","sum"))
        reports.append(by.reindex(months,fill_value=0).add_prefix(label+"_"))
    panel=pd.concat(reports,axis=1).rename_axis("month")
    panel.to_csv(OUT/"h93-months.csv")
    # Circular blocks, shared draws to preserve market-regime pairing.
    size=len(panel)
    starts=np.random.default_rng(42).integers(size,size=(10000,(size+2)//3))
    sample=((starts[:,:,None]+np.arange(3))%size).reshape(len(starts),-1)[:,:size]
    draws={}
    summary=[]
    for label in ["standard","joint"]:
        n,r=(panel[label+"_"+name].to_numpy() for name in ("n","r"))
        totals=n[sample].sum(axis=1)
        draws[label]=r[sample].sum(axis=1)/totals
        omit=(r.sum()-r)/(n.sum()-n)
        top=np.argsort(r)[-3:]
        summary.append(dict(group=label,months=size,losing=int((r<0).sum()),empty=int((n==0).sum()),
                            omitted_worst=float(omit.min()),omitted_best=float(omit.max()),
                            omit_top3=(r.sum()-r[top].sum())/(n.sum()-n[top].sum()),
                            above_015=float((draws[label]>=.15).mean()),
                            lo=np.quantile(draws[label],.025),hi=np.quantile(draws[label],.975)))
    delta=draws["joint"]-draws["standard"]
    summary.append(dict(group="paired_difference",months=size,lo=np.quantile(delta,.025),
                        hi=np.quantile(delta,.975),above_zero=(delta>0).mean()))
    out=pd.DataFrame(summary)
    out.to_csv(OUT/"h93-month-robustness.csv",index=False)
    print(out.round(5).to_string(index=False))


if __name__=="__main__":
    main()

