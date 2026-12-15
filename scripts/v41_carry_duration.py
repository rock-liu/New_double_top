"""H82. Attribute actual carry exposure by holding duration without selecting trades."""
import numpy as np
import pandas as pd
from scripts.v41_wait_size_feedback import scenario
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks


def main():
    g=sized_signals()
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    features=pd.read_csv(OUT/"h80-funding-panel.csv",parse_dates=["entry","placed"])
    g=g[g.symbol.isin(roster)].merge(features[["symbol","entry","placed","rate"]],
                     on=["symbol","entry","placed"],validate="1:1")
    if len(g)!=len(features) or g.rate.isna().any():
        raise ValueError("missing prior rates")
    for var in ("fee","funding","slip"):
        g[var] *= .06*g.peak/g.unit
    caps=pd.read_csv(OUT/"h75-market-capacity.csv",parse_dates=["entry","stamp"]).set_index(["symbol","entry"]).sort_index()
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    rows=[]
    for label,reduced in [("base",()),("half",g.index[g.rate<0])]:
        book,_,_=scenario(g,table,caps,False,reduced_risk=reduced)
        d=book[book.entry>=CUT].copy()
        d["duration"]=pd.cut((d.exit-d.entry).dt.total_seconds()/3600,
                             [0,24,72,168,np.inf],labels=["0-24h","24-72h","3-7d",">7d"])
        d["funding_usd"]=d.funding*d.risk
        d["ex_carry_usd"]=(d.net-d.funding)*d.risk
        d["usd"]=d.net*d.risk
        if d.duration.isna().any():
            raise ValueError("invalid holding interval")
        for (negative,duration),part in d.groupby([d.rate.lt(0),d.duration],observed=True):
            rows.append(dict(arm=label,negative=negative,duration=duration,n=len(part),
                             funding_usd=part.funding_usd.sum(),ex_carry_usd=part.ex_carry_usd.sum(),
                             usd=part.usd.sum(),net_r=part.net.mean()))
    out=pd.DataFrame(rows)
    np.testing.assert_allclose(out.usd,out.ex_carry_usd+out.funding_usd,atol=1e-10)
    out.to_csv(OUT/"h82-carry-duration.csv",index=False)
    print(out.round(4).to_string(index=False))


if __name__=="__main__":
    main()

