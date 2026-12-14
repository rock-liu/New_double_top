"""H30. Ex post price stresses at fixed H27 exposure and unchanged exit timestamps."""
import numpy as np
import pandas as pd
from scripts.v41_market_capacity import load_book,CFG,MIN,daily,BEGIN,CUT,OUT,metrics


def prices(b,sell,base,qty,stop=False):
    v = b.volume-b.taker_buy_volume if sell else b.taker_buy_volume
    quote = b.quote_volume-b.taker_buy_quote_volume if sell else b.taker_buy_quote_volume
    adverse = float(b.low if sell else b.high)
    if v<0 or qty<=0 or not np.isfinite([v,quote,qty,adverse]).all():
        raise ValueError("invalid bar")
    if v==0:
        avg = adverse
    else:
        eps = max(1e-6,b.quote_volume*1e-8)
        if quote>b.high*v+eps or quote<b.low*v-eps:
            raise ValueError("price outside bar")
        avg = float(np.clip(quote/v,b.low,b.high))
    # A stop cannot use the lower pre-trigger part of its bar for an improvement.
    if stop:
        avg = max(avg,base)
    return dict(average=avg,thin=adverse if qty>v else avg,adverse=adverse,zero=int(v==0))


def scenarios(d):
    events = []
    for t in d.itertuples():
        for leg,ts,p in [("entry",t.entry,t.first),("exit",t.exit-MIN,t.price)]:
            events.append(dict(idx=t.Index,symbol=t.symbol,stamp=ts,leg=leg,p=p,quantity=t.risk/getattr(t,"unit",.06*t.peak),
                               stop=leg=="exit" and t.reason=="stop"))
    panel = pd.DataFrame(events)
    rows = []
    for (s,day),g in panel.groupby(["symbol",panel.stamp.dt.date]):
        frame,_ = daily(s,day)
        for t in g.itertuples():
            values = prices(frame.loc[t.stamp],t.leg=="entry",t.p,t.quantity,t.stop)
            rows.append(dict(idx=t.idx,leg=t.leg,**values))
    a = pd.DataFrame(rows)
    if len(a)!=2*len(d):
        raise ValueError("missing leg")
    print("zero directional",a.groupby("leg").zero.sum().to_dict())
    return a.pivot(index="idx",columns="leg")


def reprice(book,first,last):
    d = book.copy()
    risk = d.get("unit",d.peak*.06)
    rate = d.slip*risk/(d["first"]+d.price)
    if (not first.index.equals(d.index) or not last.index.equals(d.index)
            or not np.isfinite([first,last,rate]).all() or (rate<0).any()):
        raise ValueError("execution alignment")
    delta = (first-d["first"])*(1-CFG.taker_fee-rate)/risk
    d["path"] = [path+change for path,change in zip(d.path,delta)]
    d["fee"] = (first+last)*CFG.taker_fee/risk
    d["slip"] = (first+last)*rate/risk
    d["net"] = d["r"] = (first-last)/risk+d.funding-d.fee-d.slip
    d["stress"] = d.r-d.slip
    d["affected"] = True
    return d


def main(book=None,prefix="h30"):
    if book is None:
        book = load_book()
    check = reprice(book,book["first"],book.price)
    np.testing.assert_allclose(check.r,book.r,rtol=1e-11,atol=1e-12)
    a = scenarios(book)
    rows = []
    for name in ["base","average","thin","adverse"]:
        d = check if name=="base" else reprice(book,a[name].entry,a[name].exit)
        for period,start in [("full",BEGIN),("later",CUT)]:
            g = d[d.entry>=start]
            stats = metrics(g,start)
            stats.pop("affected")
            rows.append(dict(scenario=name,period=period,**stats))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/f"{prefix}-prices.csv",index=False)
    print(table.round(6).to_string(index=False))


if __name__=="__main__":
    main()
