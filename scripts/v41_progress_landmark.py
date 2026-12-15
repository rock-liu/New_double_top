"""H107. Compare observed progress paths at a fixed one-hour landmark."""
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    excluded=set(pd.read_csv(OUT/"h96-preflight.csv").symbol)
    g=sized_signals()
    book,_=allocate(g[g.symbol.isin(roster-excluded)],ranks(OUT/"historical-ranks.csv",BEGIN,END),"h51")
    rows=[]
    for t in book.itertuples():
        path=np.asarray(t.path,dtype=float)
        if len(path)+1!=int((t.exit-t.entry)/pd.Timedelta(minutes=1)) or not np.isfinite(path).all():
            raise ValueError("unreconciled minute path")
        hits=np.flatnonzero(path>=1)
        rows.append(dict(symbol=t.symbol,entry=t.entry,r=t.net,
                         at_hour=path[59] if len(path)>=60 else np.nan,
                         first_net_1r=int(hits[0]+1) if len(hits) else np.nan))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"h107-progress-paths.csv",index=False)
    out=[]
    for period,start in [("full",BEGIN),("later",CUT)]:
        group=d[d.entry>=start]
        for label,z in [("closed_before_landmark",group[group.at_hour.isna()]),
                        ("nonpositive",group[group.at_hour.le(0)]),("positive",group[group.at_hour.gt(0)])]:
            for winner,q in z.groupby(z.r.gt(0)):
                out.append(dict(period=period,hour=label,winner=winner,n=len(q),mean=q.r.mean(),
                    ever_1r=q.first_net_1r.notna().sum(),within_hour=q.first_net_1r.le(60).sum(),
                    median_hit_min=q.first_net_1r.median() if q.first_net_1r.notna().any() else np.nan))
    result=pd.DataFrame(out)
    result.to_csv(OUT/"h107-landmark.csv",index=False)
    print(result.round(5).to_string(index=False))


if __name__=="__main__":
    main()

