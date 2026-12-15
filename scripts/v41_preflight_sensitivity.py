"""H97. Measure historical sensitivity to the five H96 preflight exceptions."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks, allocate, summarize


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    excluded=set(pd.read_csv(OUT/"h96-preflight.csv").symbol)
    if len(roster)!=521 or len(excluded)!=5 or not excluded<=roster:
        raise ValueError("unexpected preflight roster")
    g=sized_signals()
    g=g[g.symbol.isin(roster)]
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    rows=[]
    for label, pool in [("original",g),("preflight",g[~g.symbol.isin(excluded)])]:
        book,_=allocate(pool,table,"h51")
        double,_=allocate(pool,table,"h51",True)
        if label=="original":
            base=book.index
            excluded_book=book[book.symbol.isin(excluded)]
            excluded_book[["symbol","entry","exit","risk","net"]].to_csv(OUT/"h97-removed.csv",index=False)
        for period,start in [("full",BEGIN),("later",CUT)]:
            segment=book[book.entry>=start]
            rows.append(dict(arm=label,period=period,offers=len(pool),
                             newly_allocated=int((~segment.index.isin(base)).sum()),
                             **summarize(book,double,start)))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"h97-roster-sensitivity.csv",index=False)
    print(result[["arm","period","offers","newly_allocated","n","mean","lo","dd","stress_mean","mc25"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()

