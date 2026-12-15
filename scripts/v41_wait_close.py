"""H109. Rebuild risk allocation after a close back below the entry trigger."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks, summarize
from scripts.v41_confirmed_size import daily, MIN


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    excluded=set(pd.read_csv(OUT/"h96-preflight.csv").symbol)
    g=sized_signals()
    g=g[g.symbol.isin(roster-excluded)].copy()
    panel=[]
    for (symbol,day),group in g.groupby(["symbol",g.confirm.dt.date]):
        frame,digest=daily(symbol,day)
        for t in group.itertuples():
            timestamp=t.confirm+MIN
            if timestamp+MIN!=t.placed:
                raise ValueError("invalid decision clock")
            close=float(frame.at[timestamp,"close"])
            if not 0<close<float("inf"):
                raise ValueError("invalid close")
            panel.append(dict(idx=t.Index,symbol=symbol,entry=t.entry,wait_close=close,limit=t.limit,
                              fell_back=close<t.limit,sha256=digest))
    data=pd.DataFrame(panel).set_index("idx")
    if len(data)!=len(g) or not data.index.is_unique:
        raise ValueError("missing wait prices")
    d=g.join(data[["fell_back"]],validate="1:1")
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    out=[]
    for arm,group in [("all",d),("fell_back",d[d.fell_back]),("kept_above",d[~d.fell_back])]:
        a,_=allocate(group,table,"h51")
        b,_=allocate(group,table,"h51",True)
        for period,start in [("full",BEGIN),("later",CUT)]:
            out.append(dict(arm=arm,period=period,offers=len(group),**summarize(a,b,start)))
    result=pd.DataFrame(out)
    data.to_csv(OUT/"h109-wait-close-panel.csv",index=False)
    result.to_csv(OUT/"h109-wait-close.csv",index=False)
    print(result[["arm","period","n","mean","lo","dd","stress_mean","mc25"]].round(5).to_string(index=False))


if __name__=="__main__":
    main()

