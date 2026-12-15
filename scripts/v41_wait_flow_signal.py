"""H84. Test execution-time directional confirmation using completed candles."""
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks, summarize
from scripts.v41_confirmed_size import daily, MIN


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    g = g[g.symbol.isin(roster)].copy()
    rows=[]
    for (symbol, day), part in g.groupby(["symbol",g.confirm.dt.date]):
        bars, digest = daily(symbol,day)
        for t in part.itertuples():
            select = bars.loc[[t.confirm,t.confirm+MIN]]
            if t.confirm+2*MIN!=t.placed:
                raise ValueError("feature clock mismatch")
            total = select.volume.sum()
            buys = select.taker_buy_volume.sum()
            if not 0<=buys<=total or not np.isfinite(total) or total<=0:
                raise ValueError("invalid flow")
            rows.append(dict(idx=t.Index,symbol=symbol,entry=t.entry,sell_share=1-buys/total,source=digest))
    panel = pd.DataFrame(rows).set_index("idx")
    if len(panel)!=len(g):
        raise ValueError("incomplete feature panel")
    g["sell_share"] = panel.sell_share
    panel.to_csv(OUT/"h84-flow-panel.csv",index=False)
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    out=[]
    for name,d in [("base",g),("sell_majority",g[g.sell_share>.5]),("buy_or_tie",g[g.sell_share<=.5])]:
        a,_=allocate(d,table,"h51")
        b,_=allocate(d,table,"h51",True)
        for period,start in [("full",BEGIN),("later",CUT)]:
            book=a[a.entry>=start]
            out.append(dict(arm=name,period=period,offers=len(d),target_share=book.reason.eq("tp_market").mean(),
                            **summarize(a,b,start)))
    result=pd.DataFrame(out)
    result.to_csv(OUT/"h84-flow-replay.csv",index=False)
    print(result[["arm","period","n","mean","lo","win","target_share","dd","stress_mean","mc25"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()

