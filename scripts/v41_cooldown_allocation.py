"""H95. Allocate the rebuilt cooldown variant with the H74 sizing rule."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks, summarize

KEY=["symbol","window"]


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    rows=[]
    for label,name in [("base","h73-mother.parquet"),("retain","h94-mother.parquet")]:
        g=sized_signals(name)
        for population,d in [("all",g),("roster",g[g.symbol.isin(roster)])]:
            a,_=allocate(d,table,"h51")
            b,_=allocate(d,table,"h51",True)
            ids=pd.MultiIndex.from_frame(a[KEY])
            if label=="base":
                if population=="all":
                    baseline={}
                baseline[population]=ids
            for period,start in [("full",BEGIN),("later",CUT)]:
                chosen=a[a.entry>=start]
                added=chosen[~pd.MultiIndex.from_frame(chosen[KEY]).isin(baseline[population])]
                rows.append(dict(arm=label,population=population,period=period,offers=len(d),
                                 added=len(added),added_mean=added.r.mean(),**summarize(a,b,start)))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"h95-cooldown-replay.csv",index=False)
    print(out[["arm","population","period","offers","n","added","added_mean","mean","lo","dd","stress_mean"]]
          .round(5).to_string(index=False))


if __name__=="__main__":
    main()

