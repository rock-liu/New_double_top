"""H32. Fixed notional BTC overlay to diagnose market direction exposure."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_early_minutes import minutes,rates
from scripts.v41_market_capacity import load_book,CFG,MIN,BEGIN,CUT,OUT,metrics


def load_month(month):
    prices = minutes("BTCUSDT",month)[["open","close"]].copy()
    start = pd.Timestamp(month+"-01",tz="UTC")
    until = start+pd.offsets.MonthBegin(1)
    if not prices.index.equals(pd.date_range(start,until,freq=MIN,inclusive="left").as_unit(prices.index.unit)):
        raise ValueError("BTC coverage "+month)
    r = pd.Series(rates("BTCUSDT",month)).sort_index()
    if not r.index.equals(pd.date_range(start,until,freq="8h",inclusive="left").as_unit(r.index.unit)):
        raise ValueError("BTC funding clock "+month)
    prices["carry"] = r.reindex(prices.index,fill_value=0.)*prices.open
    return prices


def load_prices(book):
    months = sorted({m.strftime("%Y-%m") for t in book.itertuples()
                     for m in pd.date_range(t.entry.normalize().replace(day=1),t.exit-MIN,freq="MS")})
    frames = {}
    for workers in (3,2,1):
        missing = []
        with ThreadPoolExecutor(workers) as pool:
            tasks = [(m,pool.submit(load_month,m)) for m in months]
            for i,(m,f) in enumerate(tasks,1):
                try:
                    frames[m] = f.result()
                except Exception as e:
                    print(m,str(e)[:180],flush=True)
                    missing.append(m)
                if i%10==0:
                    print(i,len(months),len(missing),flush=True)
        months = missing
        if not missing:
            break
    if months:
        raise ValueError(f"missing {months}")
    return pd.concat([frames[m] for m in sorted(frames)],verify_integrity=True)


def overlay(t,prices):
    g = prices.loc[t.entry:t.exit-MIN]
    if (len(g)!=len(t.path)+1 or g.index[0]!=t.entry or g.index[-1]!=t.exit-MIN
            or not np.isfinite(g.to_numpy()).all()):
        raise ValueError("missing BTC data")
    start = g.open.iloc[0]
    end = g.close.iloc[-1] if t.reason=="stop" else g.open.iloc[-1]
    qty = .95/(.06*start)
    carry = (g.carry.to_numpy()).copy()
    carry[0] = 0.
    slip = CFG.slip_large_bp/10000
    marks = (g.close.to_numpy()-start-carry.cumsum()-start*(CFG.taker_fee+slip))*qty
    gross = (end-start)*qty
    cost = (start+end)*qty
    net = gross-carry.sum()*qty-cost*(CFG.taker_fee+slip)
    return dict(path=t.path+marks[:-1],btc_gross=gross,btc_net=net,
                btc_funding=-carry.sum()*qty,btc_drag=cost*slip,
                r=t.r+net,stress=t.stress+net-cost*slip)


def main():
    book = load_book()
    prices = load_prices(book)
    hedge = pd.DataFrame(overlay(t,prices) for t in book.itertuples())
    paired = book.copy()
    for k in hedge:
        paired[k] = hedge[k]
    paired[["symbol","entry","exit","btc_gross","btc_net","btc_funding","btc_drag","r","stress"]].to_csv(
        OUT/"h32-overlay.csv",index=False)
    rows = []
    for label,d in [("original",book),("paired",paired)]:
        d["net"] = d.r
        d["affected"] = True
        d["day"] = pd.to_datetime(d.placed,utc=True).dt.tz_convert("Asia/Shanghai").dt.date
        for period,start in [("full",BEGIN),("later",CUT)]:
            a = d[d.entry>=start]
            largest = a.groupby("day").r.sum().sort_values(ascending=False,kind="stable").head(3)
            for omit,g in [(False,a),(True,a[~a.day.isin(largest.index)])]:
                stats = metrics(g,start)
                stats.pop("affected")
                rows.append(dict(arm=label,period=period,omit_top3=omit,**stats))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"h32-results.csv",index=False)
    print(table.round(6).to_string(index=False))


if __name__=="__main__":
    main()
