"""H91. Read-only depth cross-check for H90's surviving volume exceptions."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, END, ranks
from scripts.v41_wait_size_feedback import scenario
from scripts.v41_after_trigger import collect
from scripts.v41_snapshot import inspect


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    g=sized_signals()
    f=pd.read_csv(OUT/"h80-funding-panel.csv",parse_dates=["entry","placed","rate_time"])
    g=g[g.symbol.isin(roster)].merge(f,on=["symbol","entry","placed"],validate="1:1")
    if len(g)!=len(f):
        raise ValueError("incomplete funding panel")
    for name in ("fee","funding","slip"):
        g[name]*=.06*g.peak/g.unit
    keys=["symbol","entry"]
    cap=pd.concat([pd.read_csv(OUT/name,parse_dates=["entry","stamp"],float_precision="round_trip")
                   for name in ["h75-market-capacity.csv","h88-added-market-capacity.csv"]])
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    cases=[]
    for double in [False,True]:
        book,_,flagged=scenario(g,table,cap.set_index(keys).sort_index(),double,
                                total_fraction=.0125,reduced_risk=g.index[g.rate.lt(0)])
        merged=book[keys+["risk","unit"]].merge(cap.drop(columns="quantity"),on=keys,validate="1:m")
        if len(merged)!=2*len(book):
            raise ValueError("missing reference")
        merged["quantity"]=merged.risk/merged.unit
        targets=merged[merged.quantity>merged.reference]
        if len(targets[keys].drop_duplicates())!=flagged or targets.empty:
            raise ValueError("unreconciled capacity exception")
        cases.append(targets.assign(double=double))
    x=pd.concat(cases,ignore_index=True)
    # Fetch a depth archive only once per symbol/time/side.
    sample=x.sort_values("quantity").drop_duplicates(["symbol","stamp","side"],keep="last")
    depth=pd.DataFrame(collect(sample,inspect))
    depth=depth.drop(columns=["qty","price"]).rename(columns={"sha256":"depth_sha"})
    rows=x[["symbol","entry","stamp","side","quantity","reference","double"]].merge(
        depth,on=["symbol","stamp","side"],validate="m:1")
    if "depth" in rows:
        observed = rows.status.eq("observed")
        rows.loc[observed,"fraction"] = rows.loc[observed,"quantity"] / rows.loc[observed,"depth"]
        rows.loc[observed,"covered"] = rows.loc[observed,"quantity"].le(rows.loc[observed,"depth"])
    rows.to_csv(OUT/"h91-joint-depth.csv",index=False)
    print(rows.drop(columns=["depth_sha"],errors="ignore").to_string(index=False))


if __name__=="__main__":
    main()

