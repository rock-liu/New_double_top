"""H113. Stress capacity against the weakest completed minute of the past hour."""
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, END, CUT, ranks, summarize
from scripts.v41_wait_size_feedback import scenario
from scripts.v41_confirmed_size import sources, daily
from scripts.v41_cohort import allocate
from scripts.v41_market_capacity import inspect


def floor_qty(bars, placed):
    index = pd.date_range(end=placed, periods=61, freq="min")[:-1]
    d = bars.loc[index]
    if (len(d)!=60 or not (d.index==index).all() or not np.isfinite(d[["volume","taker_buy_volume"]]).all().all()
            or not d.taker_buy_volume.between(0,d.volume).all()):
        raise ValueError((placed,d[~d.taker_buy_volume.between(0,d.volume)][["volume","taker_buy_volume"]].head(),len(d)))
    return .05*(d.volume-d.taker_buy_volume).min()


def constrain(g):
    sources(g,60)
    limits = {}
    for t in g.itertuples():
        days = sorted({(t.placed-pd.Timedelta(hours=1)).date(), (t.placed-pd.Timedelta(minutes=1)).date()})
        bars = pd.concat([daily(t.symbol,day)[0] for day in days])
        limits[t.Index] = floor_qty(bars,t.placed)*t.unit
    return g.assign(cap=np.minimum(g.cap,pd.Series(limits)))


def inputs():
    g = sized_signals()
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)-set(pd.read_csv(OUT/"h96-preflight.csv").symbol)
    rates = pd.read_csv(OUT/"h80-funding-panel.csv", parse_dates=["entry","placed","rate_time"])
    g = g[g.symbol.isin(roster)].merge(rates, on=["symbol","entry","placed"], how="left", validate="1:1")
    if g.rate.isna().any() or not (g.placed-g.rate_time).between(
            pd.Timedelta(minutes=1), pd.Timedelta(hours=12)).all():
        raise ValueError("invalid funding clock")
    for field in ("fee","funding","slip"):
        g[field] *= .06*g.peak/g.unit
    caps = pd.concat([pd.read_csv(OUT/file, parse_dates=["entry","stamp"],float_precision="round_trip")
                      for file in ["h75-market-capacity.csv","h88-added-market-capacity.csv"]])
    caps = caps.set_index(["symbol","entry"]).sort_index()
    table = ranks(OUT/"historical-ranks.csv", BEGIN, END)
    joint = dict(total_fraction=.0125,reduced_risk=g.index[g.rate.lt(0)])
    return g, table, caps, joint


def main():
    g, table, caps, joint = inputs()
    d = constrain(g)
    books = [allocate(d,table,"h51",stress,**joint)[0] for stress in (False,True)]
    union = pd.concat(books).drop_duplicates(["symbol","entry"])
    missing = union[~pd.MultiIndex.from_frame(union[["symbol","entry"]]).isin(caps.index)]
    if len(missing):
        inspect(missing,"h113-added")
        added = pd.read_csv(OUT/"h113-added-market-capacity.csv",parse_dates=["entry","stamp"],
                            float_precision="round_trip")
        caps = pd.concat([caps, added.set_index(["symbol","entry"])]).sort_index()
    output = []
    for name, frame in [("joint",g),("hour",d)]:
        (a,_,s),(b,_,t) = [scenario(frame,table,caps,double,**joint) for double in (False,True)]
        bat = a[(a.symbol=="BATUSDT") & (a.entry==pd.Timestamp("2020-03-23T12:14Z"))]
        for period,start in [("full",BEGIN),("later",CUT)]:
            x = a[a.entry>=start]
            output.append(dict(arm=name,period=period,short_full=s,double_short_full=t,
                               bat_qty_full=(bat.risk/bat.unit).sum(),tiny=(x.risk/x.unit*x["first"]<5).sum(),
                               **summarize(a,b,start)))
    result = pd.DataFrame(output)
    result.to_csv(OUT/"h113-hour-capacity.csv",index=False)
    print(result[["arm","period","n","mean","lo","dd","stress_mean","usd","short_full","bat_qty_full","tiny"]].to_string(index=False))


if __name__ == "__main__":
    main()


