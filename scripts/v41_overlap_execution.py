"""H88. Quantity-dependent tape stress at the narrower aggregate cap."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks, allocate, summarize
from scripts.v41_wait_size_feedback import scenario
from scripts.v41_market_capacity import inspect
from scripts.v41_after_trigger import STORE, SLICES, collect, audit


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    g=sized_signals()
    g=g[g.symbol.isin(roster)].reset_index(drop=True)
    for field in ("fee","funding","slip"):
        g[field] *= .06*g.peak/g.unit
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    normal,_=allocate(g,table,"h51",total_fraction=.0125)
    double,_=allocate(g,table,"h51",True,total_fraction=.0125)
    caps=pd.read_csv(OUT/"h75-market-capacity.csv",parse_dates=["entry","stamp"],float_precision="round_trip")
    keys=["symbol","entry"]
    covered=pd.MultiIndex.from_frame(caps[keys].drop_duplicates())
    used=pd.concat([normal,double]).loc[lambda d:~d.index.duplicated()]
    fresh=used[~pd.MultiIndex.from_frame(used[keys]).isin(covered)]
    if len(normal)!=303 or fresh.empty:
        raise ValueError("unexpected allocation")
    inspect(fresh,"h88-added")
    extra=pd.read_csv(OUT/"h88-added-market-capacity.csv",parse_dates=["entry","stamp"],float_precision="round_trip")
    sample=extra.merge(fresh[keys+["be_time","stop"]],on=keys,validate="m:1")
    STORE.mkdir(exist_ok=True,parents=True)
    SLICES.mkdir(exist_ok=True,parents=True)
    tape=pd.DataFrame(collect(sample,audit))
    tape.to_csv(OUT/"h88-added-tape.csv",index=False)
    caps=pd.concat([caps,extra]).set_index(keys).sort_index()
    a,rounds,short=scenario(g,table,caps,False,total_fraction=.0125)
    b,double_rounds,double_short=scenario(g,table,caps,True,total_fraction=.0125)
    result=[]
    for period,start in [("full",BEGIN),("later",CUT)]:
        result.append(dict(period=period,rounds=rounds,double_rounds=double_rounds,
            short=short,double_short=double_short,new_tape_n=len(fresh),**summarize(a,b,start)))
    output=pd.DataFrame(result)
    output.to_csv(OUT/"h88-overlap-execution.csv",index=False)
    print(output.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

