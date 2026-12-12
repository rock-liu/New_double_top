"""T01: compare the frozen taker observation with an hour of five-minute votes."""
import numpy as np
import pandas as pd

from scripts.v41_metrics import CACHE, OUT, times
from scripts.v4_failure_audit import allocate, describe, minute_dd, read_run, START, END, measure


def votes(series, end):
    stamps = pd.date_range(end=end, periods=13, freq="5min")
    x = series.reindex(stamps).to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        return None
    return float(x[-1]), int(sum(x[1:] > 1)), int(sum(x[:-1] > 1)), float(x[-2])


def sample(t):
    _, end = times(t.entry)
    assert end == t.asof
    path = CACHE / f"{t.symbol}-{end.date()}.parquet"
    if not path.exists():
        return None
    # The window always ends at xx:50 UTC immediately before a 4h boundary.
    x = pd.read_parquet(path, columns=["sum_taker_long_short_vol_ratio"]).iloc[:, 0]
    return votes(x, end)


def report():
    d = pd.read_csv(OUT/"features-joined.csv", parse_dates=["entry", "exit", "asof"])
    observations = [sample(t) for t in d.itertuples()]
    d[["last", "hour", "earlier", "previous"]] = pd.DataFrame(
        [v or (np.nan,)*4 for v in observations], index=d.index)
    d[["symbol","entry","asof","last","hour","earlier","previous"]].to_csv(OUT/"flow-input.csv",index=False)
    d = d.dropna(subset=["hour","taker","oi","rate"])
    assert np.allclose(d["last"], d.taker)
    last, hour = d.taker > 1, d.hour >= 7
    compare(d, {"matched":d.hour.notna(), "last":last, "hour":hour,
                        "both":last & hour, "last_only":last & ~hour,
                        "earlier":d.earlier>=7, "previous":d.previous>1,
                        "adjacent":last & (d.previous>1)}, "flow")


def compare(d, masks, name):
    for mask in masks.values():
        assert mask.index.equals(d.index) and not mask.isna().any()
    paths = read_run("history")
    paths = paths[(paths.version=="primary") & paths.entry.notna()]
    d = d.merge(paths[["symbol","entry","path"]],on=["symbol","entry"],how="left",validate="1:1")
    assert d.path.notna().all()
    results = []
    for label, mask in masks.items():
        for outside in (False, True):
            g = d[mask.to_numpy(dtype=bool) & (~d.month.eq("2025-10") if outside else True)]
            a = allocate(g,10)
            stress = allocate(g,10,True)
            dd,floor = minute_dd(a,START,END)
            a["factor"] = a.balance/a.balance.shift(fill_value=10000.)
            mc = measure(a)["touch_25pct"] if len(a)>=100 and a.r.mean()>0 else np.nan
            results.append(dict(label=label, outside=outside, candidates=len(g), **describe(a),
                                ret=a.balance.iloc[-1]/10000-1, dd=dd, hit25=floor<=2500,
                                stress_mean=stress.net.mean(), stress=stress.balance.iloc[-1]/10000-1, mc25=mc, fast=a.fast.mean()))
    summary = pd.DataFrame(results)
    summary.to_csv(OUT/f"{name}-study.csv",index=False)
    print(summary[["label","outside","candidates","n","mean","lo","hi","ret","dd","stress_mean","stress","mc25"]]
          .round(4).to_string(index=False))


if __name__=="__main__":
    report()
