"""H124. Reconcile filled paper equity at minute closes under the H122 lot stress."""
import numpy as np
import pandas as pd
from scripts.v41_partial import main as replay, CFG, CUT, OUT, daily, MIN
from scripts.v41_hour_capacity import inputs
from scripts.v41_continuous import BEGIN, END, minute_dd, describe, measure
from scripts.v41_mtm_blocks import equity, block, simulate


def marked(t, double):
    rate = t.slip*t.unit/(t.first+t.price)
    px = t.first+t.entry_delta
    cost = CFG.taker_fee+(1+int(double))*rate
    diff = (t.entry_delta*(1-CFG.taker_fee-rate)-int(double)*px*rate)/t.unit
    path = t.path.astype(float)+diff
    if t.exit!=t.original_exit:
        if t.exit!=t.original_exit+MIN or t.reason!="stop":
            raise ValueError("invalid delay")
        stamp = t.original_exit-MIN
        bars,_ = daily(t.symbol,stamp.date())
        mark = bars.at[stamp,"close"]
        path = np.append(path,(px-mark-px*cost)/t.unit+t.funding)
    return path


def risk(d,start):
    d = d.copy()
    d["balance"] = 10000+(d.risk*d.net).cumsum()
    d["factor"] = d.balance/d.balance.shift(fill_value=10000.)
    eq = equity(d,start,END)
    dd,floor = minute_dd(d,start,END)
    np.testing.assert_allclose(dd,(1-eq/np.maximum.accumulate(eq)).max(),atol=1e-10)
    edges = pd.date_range(start,END,freq="MS").union(pd.DatetimeIndex([start,END])).sort_values()
    offsets = [int((e-start)/MIN) for e in edges]
    blocks = np.array([block(eq[i:j+1]) for i,j in zip(offsets,offsets[1:])])
    mtm = simulate(blocks,3)
    months = pd.period_range(start.strftime("%Y-%m"),(END-MIN).strftime("%Y-%m"),freq="M").astype(str)
    cash = measure(d,months=list(months))["touch_25pct"]
    s = describe(d)
    return dict(n=len(d),mean=s["mean"],lo=s["lo"],hi=s["hi"],win=s["win"],dd=dd,
                floor=floor,usd=eq[-1]-10000,mc25=cash,mtm25=mtm["mc25"],dd95=mtm["p95_dd"])


def main():
    books = replay(True,True,True)
    g = inputs()[0].set_index(["symbol","entry"])
    source = g[["exit","price","first","unit","slip","funding","path","reason","mfe","mae"]]
    control = pd.read_csv(OUT/"h122-lot.csv")
    results = []
    for (double,adverse),book in books.items():
        d = book.join(source.rename(columns={"exit":"original_exit"}),validate="1:1").reset_index()
        d.exit = pd.to_datetime(d.exit)
        d["path"] = [marked(t,double) for t in d.itertuples()]
        d["r"] = d.net
        for period,start in [("full",BEGIN),("later",CUT)]:
            stats = risk(d[d.entry>=start],start)
            old = control[(control.double==double)&(control.adverse==adverse)&(control.period==period)].iloc[0]
            np.testing.assert_allclose([stats[k] for k in ("n","mean","usd")],
                                       [old.n,old["mean"],old.usd],rtol=1e-10)
            results.append(dict(double=double,adverse=adverse,period=period,**stats))
    out = pd.DataFrame(results)
    print(out.round(5).to_string(index=False))
    out.to_csv(OUT/"h124-lot-risk.csv",index=False)


if __name__=="__main__":
    main()
