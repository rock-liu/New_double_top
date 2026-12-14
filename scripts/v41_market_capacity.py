"""H28. Inspect H27 market participation and conditional cost exposure."""
import numpy as np
import pandas as pd
from scripts.v41_continuous import BEGIN,CUT,END,OUT,CACHE
from scripts.v41_liquidity_stress import metrics
from scripts.v41_prints import daily,download
from scripts.v41_early_minutes import minutes
from scripts.v4_data import minute
from dtbacktest.v4 import CFG,MIN


def load_book(name="h27",source="h27"):
    book = pd.read_csv(OUT/f"{name}-book.csv",parse_dates=["entry","exit"],float_precision="round_trip")
    cols = ["symbol","entry","peak","first","price","slip","fee","funding","path","mae","mfe"]
    trades = pd.read_parquet(CACHE/f"{source}-market.parquet",columns=cols).dropna(subset=["entry"])
    d = book.merge(trades,on=["symbol","entry"],how="left",validate="1:1")
    if d.peak.isna().any() or d.second.notna().any():
        raise ValueError("invalid execution ledger")
    gross = (d["first"]-d.price)/(.06*d.peak)
    np.testing.assert_allclose(gross+d.funding-d.fee-d.slip,d.r,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose((d["first"]+d.price)*CFG.taker_fee/(.06*d.peak),d.fee,rtol=1e-12)
    np.testing.assert_allclose(d.r-d.slip,d.stress,rtol=1e-12,atol=1e-12)
    return d


def inspect(d,name="h28"):
    download(d)
    rows = []
    for t in d.itertuples():
        for side,ts,price in [("sell",t.entry,t.first),("buy",t.exit-MIN,t.price)]:
            rows.append(dict(symbol=t.symbol,entry=t.entry,stamp=ts,side=side,price=price,
                             quantity=t.risk/getattr(t,"unit",.06*t.peak),reason="entry" if side=="sell" else t.reason))
    events = pd.DataFrame(rows)
    audit = []
    for (s,m),g in events.groupby(["symbol",events.stamp.dt.strftime("%Y-%m")]):
        frame = (minutes if g.stamp.min()<CUT else minute)(s,m)
        for day,byday in g.groupby(g.stamp.dt.date):
            data,digest = daily(s,day)
            for t in byday.itertuples():
                b = data.loc[t.stamp]
                cols = ["open","high","low","close"]
                np.testing.assert_allclose(b[cols],frame.loc[t.stamp,cols],rtol=1e-12,atol=0)
                if not (b.low<=t.price<=b.high):
                    raise ValueError(f"market price outside bar {s} {t.stamp}")
                if t.reason!="stop" and not np.isclose(t.price,b.open,rtol=1e-12,atol=0):
                    raise ValueError("not an opening print")
                qty = b.taker_buy_volume if t.side=="buy" else b.volume-b.taker_buy_volume
                if not np.isfinite(qty) or qty<0:
                    raise ValueError("invalid market reference")
                audit.append(dict(idx=t.Index,volume=b.volume,reference=qty,
                                  ratio=t.quantity/qty if qty else np.inf,
                                  above_direction=t.quantity>qty,above_total=t.quantity>b.volume,sha256=digest))
    result = events.join(pd.DataFrame(audit).set_index("idx"),validate="1:1")
    result.to_csv(OUT/f"{name}-market-capacity.csv",index=False)
    print(result.groupby("side").agg(n=("ratio","size"),maximum=("ratio","max"),
           above_direction=("above_direction","sum"),above_total=("above_total","sum")))
    print(result[result.above_direction][["symbol","stamp","side","ratio"]].head(10))


def stress(book,k):
    g = book.copy()
    g["r"] = g["net"] = g.r-(k-1)*g.slip
    g["affected"] = True
    if k!=1:
        g["path"] = [t.path-(k-1)*t.slip*t.first/(t.first+t.price) for t in g.itertuples()]
    return g


def costs(book,prefix="h28"):
    output = []
    for k in [1,2,4]:
        d = stress(book,k)
        for begin,name in [(BEGIN,"full"),(CUT,"later")]:
            g = d[d.entry>=begin]
            info = metrics(g,begin)
            for col in ["stress_mean","fixed_stress_ret","affected"]:
                info.pop(col)
            output.append(dict(slippage=k,period=name,**info,mean_fee=g.fee.mean(),
                               mean_funding=g.funding.mean(),mean_slip=k*g.slip.mean()))
    x = pd.DataFrame(output)
    x.to_csv(OUT/f"{prefix}-costs.csv",index=False)
    print(x.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    book = load_book()
    costs(book)
    inspect(book)
