"""H52-H53. Fixed H51 exposures; no changes to the frozen policy."""
import numpy as np
import pandas as pd
from scripts.v41_budget import OUT,CACHE,BEGIN,activate,scale,MIN
from scripts.v41_continuous import CUT
from scripts.v41_price_stress import scenarios,reprice
from scripts.v41_liquidity_stress import metrics,shock

KEY = ["symbol","entry"]


def original():
    ref = pd.read_csv(OUT/"h51-book.csv",parse_dates=["entry","placed","exit"],float_precision="round_trip")
    x = pd.read_csv(OUT/"h51-limits.csv",parse_dates=["observed","entry"],float_precision="round_trip")
    d = pd.read_parquet(CACHE/"h48-market.parquet").dropna(subset=["entry"]).reset_index(drop=True)
    trades = scale(activate(d,1),x)
    a = ref.merge(trades[KEY+["first","peak","unit","path","mae","mfe","slip","fee","funding",
                              "price","r","stress","exit"]],on=KEY,how="left",validate="1:1",suffixes=("","_ref"))
    if (not a.exit.eq(a.exit_ref).all() or not a.exit.is_monotonic_increasing
            or not (a.entry-a.placed).eq(MIN).all()):
        raise ValueError("broken pairing")
    for col in ["r","stress"]:
        np.testing.assert_allclose(a[col],a[col+"_ref"],atol=1e-11,rtol=1e-11)
    np.testing.assert_allclose(10000+(a.r*a.risk).cumsum(),a.balance,rtol=1e-11)
    return a.assign(net=a.r,affected=True)


def components(book):
    if book.empty or not book.placed.lt(book.exit).all() or not book.index.is_unique:
        raise ValueError("cannot cluster empty or invalid holding intervals")
    ordered = book.sort_values(["placed","exit"])
    previous = ordered.exit.cummax().shift()
    return (previous.isna()|ordered.placed.ge(previous)).cumsum().reindex(book.index)


def concentration(book):
    out,peaks = [],[]
    for period,start in [("full",BEGIN),("later",CUT)]:
        b = book[book.entry>=start].copy()
        b["day"] = b.entry.dt.tz_convert("Asia/Shanghai").dt.date
        b["component"] = components(b)
        for key in ["day","component"]:
            totals = b.groupby(key).agg(start=("placed","min"),end=("exit","max"),
                    n=("symbol","size"),symbols=("symbol","nunique"),net_r=("r","sum"))
            totals["share"] = totals.net_r/b.r.sum()
            top = totals.nlargest(3,"net_r")
            peaks.extend(dict(period=period,group=key,**r) for r in top.to_dict("records"))
            remaining = b[~b[key].isin(top.index)]
            stats = metrics(remaining,start)
            stats.pop("affected")
            out.append(dict(period=period,group=key,groups=len(totals),largest=totals.n.max(),
                            omitted=len(b)-len(remaining),share=top.share.sum(),**stats))
    table = pd.DataFrame(out)
    table.to_csv(OUT/"h52-omitted.csv",index=False)
    pd.DataFrame(peaks).to_csv(OUT/"h52-top.csv",index=False)
    print(table.round(6).to_string(index=False),flush=True)


def joint(book):
    refs = pd.read_csv(OUT/"h51-market-capacity.csv",parse_dates=["entry"])
    targets = refs[refs.above_direction]
    if len(refs)!=2*len(book) or len(targets)!=6:
        raise ValueError("incomplete capacity references")
    a = scenarios(book)["average"]
    repriced = reprice(book,a.entry,a.exit)
    rows = []
    for name,b in [("original",book),("average",repriced)]:
        for shocked,subset in [(False,targets.iloc[:0]),(True,targets)]:
            g = shock(b.drop(columns="affected"),subset)
            for period,start in [("full",BEGIN),("later",CUT)]:
                stats = metrics(g[g.entry>=start],start)
                rows.append(dict(price=name,shock=shocked,period=period,**stats))
    output = pd.DataFrame(rows)
    output.to_csv(OUT/"h53-joint.csv",index=False)
    print(output.round(6).to_string(index=False))


if __name__=="__main__":
    book = original()
    concentration(book)
    joint(book)
