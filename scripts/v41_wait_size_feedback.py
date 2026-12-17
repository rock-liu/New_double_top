"""H78. Reprice each stop using the quantity allocated under stress."""
from functools import lru_cache
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks
from scripts.v41_stop_stress import reprice, KEY, MIN, metrics
from scripts.v41_after_trigger import tape_slice, flow

tape = lru_cache(maxsize=400)(tape_slice)


def scenario(g, table, caps, double, *, mode="h51", reduced_risk=(), total_fraction=.025):
    current,_ = allocate(g,table,mode,double,reduced_risk=reduced_risk,total_fraction=total_fraction)
    source = g.set_index(KEY)
    for rounds in range(1,16):
        prices = g.price.copy()
        penalties = []
        for t in current.itertuples():
            qty = t.risk/t.unit
            data = caps.loc[(t.symbol,t.entry)]
            if len(data)!=2:
                raise ValueError("missing per-leg reference")
            if (qty>data.reference).any():
                penalties.append(t.Index)
            if t.reason=="stop":
                stamp = t.exit-MIN
                prints,_,_ = tape(t.symbol,stamp)
                stop = source.at[(t.symbol,t.entry),"stop"]
                estimates = flow(prints,stamp.value//1_000_000,qty,False,stop)
                proxy = estimates["vwap"] if np.isfinite(estimates["vwap"]) else estimates["peak60"]
                if not np.isfinite(proxy):
                    raise ValueError("missing price after stop")
                prices.at[t.Index] = max(t.price,proxy)
        updated = reprice(g,g["first"],prices).drop(columns="net")
        updated.loc[penalties,["r","stress"]] = updated.loc[penalties,["r","stress"]].clip(upper=-1.10)
        check,_ = allocate(updated,table,mode,double,reduced_risk=reduced_risk,total_fraction=total_fraction)
        if check.index.equals(current.index) and np.allclose(check.risk,current.risk,rtol=0,atol=1e-10):
            return check,rounds,len(penalties)
        keys = pd.MultiIndex.from_frame(check[KEY])
        if not keys.isin(caps.index).all():
            raise ValueError("new allocation requires additional trade references")
        current = check
    raise ValueError("quantity-dependent stress did not converge")


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    g = g[g.symbol.isin(roster)].reset_index(drop=True)
    for name in ("fee","funding","slip"):
        g[name] *= .06*g.peak/g.unit
    legs = pd.read_csv(OUT/"h75-market-capacity.csv",parse_dates=["entry","stamp"])
    if len(legs)!=618:
        raise ValueError("invalid execution legs")
    caps = legs.set_index(KEY).sort_index()
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    rows = []
    for double in [False,True]:
        executed,rounds,exceptions = scenario(g,table,caps,double)
        b = executed.copy()
        if double:
            b["r"] = b.net
        for name,start in [("full",BEGIN),("later",CUT)]:
            d = b[b.entry>=start]
            stats = metrics(d,start)
            if double:
                stats.pop("stress_mean")
                stats.pop("fixed_stress_ret")
            rows.append(dict(double=double,period=name,rounds=rounds,exceptions_full=exceptions,**stats))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"h78-size-feedback.csv",index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()

