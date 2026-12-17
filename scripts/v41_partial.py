"""H120. Entry quantity stress with delayed release of unfilled reservations."""
import pandas as pd
from scripts.v41_delayed import portfolio, inputs, MIN, OUT, deferred, tape
from scripts.v41_wait_rebuilt import CUT


def main():
    g,table,caps,_ = inputs()
    results,details = [],[]
    for double in (False,True):
        for share in (1.,.05):
            fills = []

            def fill(t,requested,stamp):
                legs = caps.loc[(t.symbol,t.entry)]
                leg = legs[legs.side=="sell"]
                if len(leg)!=1 or leg.stamp.iloc[0]+MIN!=stamp:
                    raise ValueError("entry reference clock")
                available = leg.reference.iloc[0]
                if not 0<=available<float("inf"):
                    raise ValueError("invalid volume")
                qty = min(requested,available*share)
                fills.append(dict(symbol=t.symbol,entry=t.entry,requested=requested,qty=qty,
                                  nominal=qty*t.first,same_minute=t.exit==stamp,
                                  released=(requested-qty)*t.unit))
                return qty

            def settle(t,qty,stress,stamp):
                legs = caps.loc[(t.symbol,t.entry)]
                if len(legs)!=2 or dict(zip(legs.side,legs.stamp))!={"sell":t.entry,"buy":t.exit-MIN}:
                    raise ValueError("exit reference clock")
                return deferred(t,qty,stress,stamp,dict(zip(legs.side,legs.reference)),lambda s,m:tape(s,m)[0])

            book = portfolio(g.itertuples(),table,(g.exit.max()+MIN).ceil("4h"),double,
                             settle_at=settle,fill_at=fill)
            f = pd.DataFrame(fills)
            d = pd.DataFrame(book["settled"])
            d.entry = pd.to_datetime(d.entry)
            if book["opened"] or len(f)!=len(book["entries"]) or f.qty.gt(0).sum()!=len(d):
                raise ValueError("unreconciled fills")
            details.append(f[f.qty<f.requested].assign(double=double,share=share))
            for name,a,x in [("full",f,d),("later",f[f.entry>=CUT],d[d.entry>=CUT])]:
                partial = (a.qty<a.requested)&(a.qty>0)
                results.append(dict(double=double,share=share,period=name,n=len(x),partial=partial.sum(),
                                    zero=(a.qty==0).sum(),tiny=a.nominal.between(0,5,inclusive="neither").sum(),
                                    partial_same=(partial&a.same_minute).sum(),released=a.released.sum(),
                                    mean=x.net.mean(),usd=(x.net*x.risk).sum()))
    out = pd.DataFrame(results)
    print(out.to_string(index=False))
    out.to_csv(OUT/"h120-partial.csv",index=False)
    pd.concat(details).to_csv(OUT/"h120-releases.csv",index=False)


if __name__=="__main__":
    main()
