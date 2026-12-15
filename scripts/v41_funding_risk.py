"""H81. Reduce risk on negative pre-entry funding without deleting signals."""
import pandas as pd
from scripts.v41_wait_size_feedback import scenario
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks, summarize


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    funding = pd.read_csv(OUT/"h80-funding-panel.csv",parse_dates=["entry","placed","rate_time"])
    g = g[g.symbol.isin(roster)].merge(funding,on=["symbol","entry","placed"],validate="1:1",how="left")
    if len(g)!=len(funding) or g.rate_time.isna().any() or not (
            g.placed-g.rate_time).between(pd.Timedelta(minutes=1),pd.Timedelta(hours=12)).all():
        raise ValueError("incomplete prior funding references")
    for field in ("fee","funding","slip"):
        g[field] *= .06*g.peak/g.unit
    caps = pd.read_csv(OUT/"h75-market-capacity.csv",parse_dates=["entry","stamp"])
    caps = caps.set_index(["symbol","entry"]).sort_index()
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    rows=[]
    for arm, reduced in [("baseline",()),("half",g.index[g.rate<0])]:
        a,iterations,short = scenario(g,table,caps,False,reduced_risk=reduced)
        b,_,double_short = scenario(g,table,caps,True,reduced_risk=reduced)
        for period,start in [("full",BEGIN),("later",CUT)]:
            d = a[a.entry>=start]
            rows.append(dict(arm=arm,period=period,iterations=iterations,short=short,
                             double_short=double_short,funding_usd=(d.funding*d.risk).sum(),
                             **summarize(a,b,start)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT/"h81-funding-risk.csv",index=False)
    print(out[["arm","period","n","mean","lo","dd","stress_mean","weighted","usd","funding_usd","short"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()

