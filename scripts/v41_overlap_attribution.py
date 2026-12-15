"""H89. Separate event profit concentration from offsetting losses."""
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, ranks
from scripts.v41_wait_size_feedback import scenario
from scripts.v41_joint_stress import components

KEY=["symbol","entry"]


def exposure(d,start):
    begin=d.placed.clip(lower=start)
    ends=pd.Series(-d.risk.to_numpy(),index=d.exit)
    starts=pd.Series(d.risk.to_numpy(),index=begin)
    held=pd.concat([starts,ends]).groupby(level=0).sum().sort_index().cumsum()
    np.testing.assert_allclose(held.iloc[-1],0,atol=1e-8)
    hours=(held.index.to_series().shift(-1)-held.index.to_series()).dt.total_seconds()/3600
    return held.max(),(hours*held).sum()


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    g=sized_signals()
    g=g[g.symbol.isin(roster)].reset_index(drop=True)
    for name in ("fee","funding","slip"):
        g[name] *= .06*g.peak/g.unit
    files=["h75-market-capacity.csv","h88-added-market-capacity.csv"]
    caps=pd.concat([pd.read_csv(OUT/f,parse_dates=["entry","stamp"]) for f in files])
    caps=caps.set_index(KEY).sort_index()
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    rows=[]
    for limit in [.025,.0125]:
        book,_,_=scenario(g,table,caps,False,total_fraction=limit)
        for period,start in [("full",BEGIN),("later",CUT)]:
            d=book[book.entry>=start].copy()
            d["usd"]=d.risk*d.net
            groups=d.groupby(components(d))[["net","usd"]].sum()
            max_risk,risk_hours=exposure(book[book.exit>start],start)
            for field in ["net","usd"]:
                e=groups[field]
                wins=e[e>0]
                top=wins.nlargest(3).sum()
                rows.append(dict(cap=limit,period=period,unit=field,events=len(e),net=e.sum(),
                    gross_profit=wins.sum(),gross_loss=-e[e<0].sum(),top3=top,
                    top3_profit_share=top/wins.sum(),top3_net_share=top/e.sum(),
                    rest=e.sum()-top,max_open_usd=max_risk,usd_risk_hours=risk_hours))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"h89-concentration.csv",index=False)
    print(out.round(5).to_string(index=False))


if __name__=="__main__":
    main()

