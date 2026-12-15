"""H87. Test a smaller aggregate short risk cap across signal windows."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks, summarize


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    signals=sized_signals()
    g=signals[signals.symbol.isin(roster)]
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    benchmark,_=allocate(g,table,"h51")
    rows=[]
    for limit in [.025,.0125]:
        a,_=allocate(g,table,"h51",total_fraction=limit)
        b,_=allocate(g,table,"h51",True,total_fraction=limit)
        for label,start in [("full",BEGIN),("later",CUT)]:
            ref=benchmark[benchmark.entry>=start]
            current=a[a.entry>=start]
            rows.append(dict(total_fraction=limit,period=label,
                added=int((~current.index.isin(ref.index)).sum()),removed=int((~ref.index.isin(current.index)).sum()),
                resized=int((current.risk!=ref.risk.reindex(current.index)).sum()),**summarize(a,b,start)))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"h87-overlap-budget.csv",index=False)
    print(out[["total_fraction","period","n","added","removed","resized","mean","lo",
               "dd","stress_mean","top3","usd"]].round(5).to_string(index=False))


if __name__=="__main__":
    main()

