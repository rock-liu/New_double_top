"""H23 and H24. Fixed dollar exposure shocks, not an executable selection rule."""
import sys
import numpy as np
import pandas as pd
from scripts.v41_continuous import BEGIN,CUT,END,OUT,CACHE,describe,minute_dd,measure

KEY = ["symbol","entry"]


def ledger():
    official = pd.read_csv(OUT/"h20-book.csv",parse_dates=["entry","exit"],float_precision="round_trip")
    cols = KEY+["path","mae","mfe","r","stress"]
    fills = pd.read_parquet(CACHE/"strict-standing.parquet",columns=cols).dropna(subset=["entry"])
    d = official.merge(fills,on=KEY,how="left",suffixes=("","_source"),validate="1:1")
    if len(d)!=371 or not d.exit.is_monotonic_increasing:
        raise ValueError("wrong book")
    for field in ["r","stress"]:
        np.testing.assert_allclose(d[field],d[field+"_source"],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(10000+(d.r*d.risk).cumsum(),d.balance,rtol=1e-12)
    return d


def shock(book,targets):
    keys = targets[KEY].drop_duplicates()
    d = book.merge(keys.assign(affected=True),how="left",on=KEY,validate="1:1")
    affected = d.affected.notna()
    if affected.sum()!=len(keys):
        raise ValueError("unmatched exposure")
    for col in ["r","stress"]:
        d.loc[affected,col] = d.loc[affected,col].clip(upper=-1.10)
    d["net"] = d.r
    return d


def metrics(d,begin):
    d = d.copy()
    d["balance"] = 10000+(d.r*d.risk).cumsum()
    d["factor"] = d.balance/d.balance.shift(fill_value=10000.)
    dd,floor = minute_dd(d,begin,END)
    months = pd.date_range(begin,END,freq="MS").strftime("%Y-%m").tolist()
    prob = measure(d,months=months)["touch_25pct"] if len(d)>=100 and d.net.mean()>0 else np.nan
    stats = describe(d)
    return dict(**{k:stats[k] for k in ("n","mean","lo","hi","win")},affected=d.affected.notna().sum(),
                ret=d.balance.iloc[-1]/10000-1,dd=dd,floor=floor,mc25=prob,
                stress_mean=d.stress.mean(),fixed_stress_ret=(d.stress*d.risk).sum()/10000)


def main(all_limits=False):
    path = OUT/("h24-bounds.csv" if all_limits else "h21-bounds.csv")
    rows = pd.read_csv(path,parse_dates=["entry"])
    if len(rows)!=(605 if all_limits else 36):
        raise ValueError("unexpected tape size")
    book = ledger()
    tests = [("baseline",rows.iloc[:0]),("short",rows[rows.shortfall])]
    tests += [("strict",rows[rows.strict_short])] if all_limits else [("panel",rows)]
    result = []
    for name,subset in tests:
        d = shock(book,subset)
        for period,begin in [("full",BEGIN),("later",CUT)]:
            stats = metrics(d[d.entry>=begin],begin)
            result.append(dict(test=name,period=period,**stats))
    summary = pd.DataFrame(result)
    summary.to_csv(OUT/("h24-loss.csv" if all_limits else "h23-loss.csv"),index=False)
    print(summary.round(6).to_string(index=False))


if __name__=="__main__":
    main("--all" in sys.argv)
