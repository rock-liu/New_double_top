"""H75. Reconcile size and chronology on the rebuilt execution clock."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, END, allocate, ranks
from scripts.v41_market_capacity import inspect
from scripts.v41_after_trigger import STORE, SLICES, audit, collect


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    book,_ = allocate(g[g.symbol.isin(roster)],ranks(OUT/"historical-ranks.csv",BEGIN,END),"h51")
    if len(book)!=309:
        raise ValueError("rebuilt roster changed")
    inspect(book,"h75")
    legs = pd.read_csv(OUT/"h75-market-capacity.csv",parse_dates=["entry","stamp"],
                        float_precision="round_trip")
    exceptions = legs[legs.above_direction]
    stops = legs[(legs.reason=="stop") & ~legs.above_direction].sort_values(
        ["ratio","stamp","symbol"],ascending=[False,True,True]).head(24)
    sample = pd.concat([exceptions,stops]).merge(book[["symbol","entry","stop","be_time"]],
        on=["symbol","entry"],how="left",validate="m:1")
    if len(legs)!=618 or len(stops)!=24:
        raise ValueError("incomplete roster reconciliation")
    STORE.mkdir(parents=True,exist_ok=True)
    SLICES.mkdir(parents=True,exist_ok=True)
    out = pd.DataFrame(collect(sample,audit)).sort_values(["stamp","symbol"])
    if len(out)!=len(sample):
        raise ValueError("incomplete tape panel")
    out.to_csv(OUT/"h75-post-trigger.csv",index=False)
    for reason,x in out.groupby(out.reason.eq("stop")):
        print("stop" if reason else "opening-price actions",len(x),
              {k:int(x[k].lt(x.quantity*(1-1e-12)).sum()) for k in ["q1","q10","remaining","q60"]})


if __name__=="__main__":
    main()

