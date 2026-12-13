"""H31. Attribute fixed historical risk using information at the 4h order decision."""
import pandas as pd
import numpy as np
from scripts.v41_continuous import history,inventory,BEGIN,CUT,OUT
from scripts.v41_market_capacity import load_book
from scripts.v41_liquidity_stress import ledger,metrics
from dtbacktest.v4 import FOUR


def regime(t,btc):
    at = t-FOUR
    change = btc.at[at]/btc.at[at-pd.Timedelta(days=30)]-1
    return "up" if change>.1 else "down" if change<-.1 else "range"


def groups(d):
    yield "base",d
    for name,g in d.groupby("regime"):
        yield name,g
    peak = d.groupby("day").r.sum().sort_values(ascending=False,kind="stable").head(3)
    yield "omit_top3",d[~d.day.isin(peak.index)]


def compare(name,book,btc):
    d = book.copy()
    d["placed"] = pd.to_datetime(d.placed,utc=True)
    d["regime"] = [regime(t,btc) for t in d.placed]
    d["day"] = d.placed.dt.tz_convert("Asia/Shanghai").dt.date
    d["net"] = d.r
    d["affected"] = True
    output,peaks = [],[]
    for period,start in [("full",BEGIN),("later",CUT)]:
        a = d[d.entry>=start]
        top = a.groupby("day").r.agg(["sum","size"]).sort_values("sum",ascending=False,kind="stable").head(3)
        for day,row in top.iterrows():
            peaks.append(dict(arm=name,period=period,day=day,n=int(row["size"]),total_r=row["sum"],
                              share_of_total=row["sum"]/a.r.sum()))
        for key,g in groups(a):
            res = metrics(g,start)
            res.pop("affected")
            output.append(dict(arm=name,period=period,group=key,days=g.day.nunique(),**res))
    return output,peaks


def main():
    btc = history(next(j for j in inventory() if j[0]=="BTCUSDT")).close
    if not btc.index.to_series().diff().dropna().eq(FOUR).all():
        raise ValueError("missing BTC 4h bars")
    data,days = [],[]
    for label,d in [("H20",ledger()),("H27",load_book())]:
        a,b = compare(label,d,btc)
        data.extend(a)
        days.extend(b)
    table = pd.DataFrame(data)
    table.to_csv(OUT/"h31-regimes.csv",index=False)
    pd.DataFrame(days).to_csv(OUT/"h31-top-days.csv",index=False)
    print(table[["arm","period","group","n","mean","lo","hi","dd","mc25"]].round(5).to_string(index=False))


if __name__=="__main__":
    main()
