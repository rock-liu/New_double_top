"""H120. Entry quantity stress with delayed release of unfilled reservations."""
import pandas as pd
from scripts.v41_delayed import portfolio, inputs, MIN, OUT, deferred, tape
from scripts.v41_wait_rebuilt import CUT


from scripts.v41_prints import daily
from dtbacktest.v4 import CFG


def main(stress_test=False, lot=False, collect=False):
    if lot:
        from scripts.v41_lot_stress import align, rules
        grid = rules()
        stress_test = True
    g,table,caps,_ = inputs()
    results,details = [],[]
    ledgers = {}
    for double in (False,True):
        for share,adverse in ([(.05,False),(.05,True)] if stress_test else [(1.,False),(.05,False)]):
            changes = {}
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
                if lot:
                    qty = align(grid[t.symbol],qty)
                price = t.first
                if adverse and qty<requested and qty>0:
                    bars,digest = daily(t.symbol,t.entry.date())
                    if digest!=leg.sha256.iloc[0] or t.exit<=stamp:
                        raise ValueError("unverified archive or ambiguous intraminute sequence")
                    price = bars.at[t.entry,"low"]
                    if not 0<price<=t.first:
                        raise ValueError("invalid low")
                    changes[t.symbol,t.entry] = price-t.first
                fills.append(dict(symbol=t.symbol,entry=t.entry,requested=requested,qty=qty,
                                  nominal=qty*price,same_minute=t.exit==stamp,
                                  released=(requested-qty)*t.unit))
                return qty

            def settle(t,qty,stress,stamp):
                legs = caps.loc[(t.symbol,t.entry)]
                if len(legs)!=2 or dict(zip(legs.side,legs.stamp))!={"sell":t.entry,"buy":t.exit-MIN}:
                    raise ValueError("exit reference clock")
                net = deferred(t,qty,stress,stamp,dict(zip(legs.side,legs.reference)),lambda s,m:tape(s,m)[0])

                if net is None:
                    return None
                slip = t.slip*t.unit/(t.first+t.price)
                return net+changes.get((t.symbol,t.entry),0.)*(1-CFG.taker_fee-(1+int(stress))*slip)/t.unit

            book = portfolio(g.itertuples(),table,(g.exit.max()+MIN).ceil("4h"),double,
                             settle_at=settle,fill_at=fill,min_notional=5. if stress_test and not lot else 0.,
                             size_at=(lambda t,q:align(grid[t.symbol],q,t.confirm_close)) if lot else None)
            f = pd.DataFrame(fills)
            d = pd.DataFrame(book["settled"])
            d.entry = pd.to_datetime(d.entry)
            if book["opened"] or len(f)!=len(book["entries"]) or f.qty.gt(0).sum()!=len(d):
                raise ValueError("unreconciled fills")
            if collect:
                d["entry_delta"] = [changes.get((t.symbol,t.entry),0.) for t in d.itertuples()]
                ledgers[double,adverse] = d.set_index(["symbol","entry"])
            details.append(f[f.qty<f.requested].assign(double=double,share=share))
            for name,a,x in [("full",f,d),("later",f[f.entry>=CUT],d[d.entry>=CUT])]:
                partial = (a.qty<a.requested)&(a.qty>0)
                results.append(dict(**({"adverse":adverse} if stress_test else {}),double=double,share=share,period=name,n=len(x),partial=partial.sum(),
                                    zero=(a.qty==0).sum(),tiny=a.nominal.between(0,5,inclusive="neither").sum(),
                                    partial_same=(partial&a.same_minute).sum(),released=a.released.sum(),
                                    mean=x.net.mean(),usd=(x.net*x.risk).sum()))
    if collect:
        return ledgers
    out = pd.DataFrame(results)
    print(out.to_string(index=False))
    if lot:
        out.to_csv(OUT/"h122-lot.csv",index=False)
        pd.concat(details).query("qty == 0").drop_duplicates().to_csv(OUT/"h122-zero.csv",index=False)
        return
    if stress_test:
        out.to_csv(OUT/"h121-price-floor.csv",index=False)
        return
    out.to_csv(OUT/"h120-partial.csv",index=False)
    pd.concat(details).to_csv(OUT/"h120-releases.csv",index=False)


if __name__=="__main__":
    import sys
    main("--price-floor" in sys.argv,"--lot" in sys.argv)
