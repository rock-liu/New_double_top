"""H26. Bounds on executable minute volume from directional notional, not a signal."""
import sys
import pandas as pd
import numpy as np
from scripts.v41_tape_panel import orders,daily,OUT,KEY


def eligible_range(low,high,volume,quote,limit,sell,rounding):
    """Bound the mass with nonnegative signed distance from the price threshold."""
    if (not np.isfinite([low,high,volume,quote,limit,rounding]).all() or low<=0
            or high<low or limit<=0 or volume<0 or rounding<0):
        raise ValueError("invalid directional quote")
    if quote<volume*low-rounding or quote>volume*high+rounding:
        raise ValueError("directional VWAP outside range")
    sign = 1 if sell else -1
    price = limit*(1-sign*1e-12)
    a,b = sorted([sign*(low-price),sign*(high-price)])
    if a>=0:
        return volume,volume
    if b<0:
        return 0.,0.
    total = sign*(quote-volume*price)
    # All nonqualifying volume has distance <= 0; qualifying distance <= b.
    lower = max(0.,(total-rounding)/b) if b>0 else 0.
    # All qualifying volume has distance >= 0; the rest has distance >= a.
    upper = min(volume,volume-(total+rounding)/a)
    return min(volume,lower),max(0.,upper)


def batch(t,b):
    sell = t.side=="sell_limit"
    if sell:
        volume,quote = b.taker_buy_volume,b.taker_buy_quote_volume
        limits = []
        if t.stamp==t.entry:
            limits.append(t.first)
        if t.stamp==t.second:
            limits.append(t.peak)
    else:
        volume,quote = b.volume-b.taker_buy_volume,b.quote_volume-b.taker_buy_quote_volume
        limits = [t.price]
    if len(limits)!=t.legs or not np.isclose(volume,t.available,rtol=1e-10,atol=1e-10):
        raise ValueError("capacity mismatch")
    rounding = max(1e-6,b.quote_volume*1e-8)
    ranges = []
    for i,price in enumerate(sorted(limits,reverse=sell),1):
        need = t.quantity*i/len(limits)
        lo,hi = eligible_range(b.low,b.high,volume,quote,price,sell,rounding)
        ranges.append((lo/need,hi/need))
    lo,hi = np.min(ranges,axis=0)
    if lo>hi+1e-9:
        raise ValueError("inverted interval")
    return dict(lo=lo,hi=hi,status="insufficient" if hi<1-1e-10 else
                "sufficient_volume" if lo>=1-1e-10 else "ambiguous")


def validate(d,source):
    tape = pd.read_csv(OUT/source,parse_dates=["entry","stamp"])
    joined = d.merge(tape[KEY+["inclusive","shortfall"]],on=KEY,how="inner",validate="1:1")
    if len(joined)!=len(tape):
        raise ValueError("missing comparison")
    bad = joined[(joined.inclusive<joined.lo-1e-7)|(joined.inclusive>joined.hi+1e-7)]
    if len(bad):
        raise ValueError(bad.head().to_string(index=False))
    print(source,pd.crosstab(joined.status,joined.shortfall))


def main():
    rows = []
    d = orders()
    for (s,day),group in d.groupby(["symbol",d.stamp.dt.date]):
        data,_ = daily(s,day)
        for t in group.itertuples():
            result = batch(t,data.loc[t.stamp])
            rows.append(dict(**{k:getattr(t,k) for k in KEY},**result))
    out = pd.DataFrame(rows)
    validate(out,"h21-bounds.csv")
    if "--all" in sys.argv:
        validate(out,"h24-bounds.csv")
    print(pd.crosstab(out.side,out.status))
    out.to_csv(OUT/"h26-volume.csv",index=False)


if __name__=="__main__":
    main()
