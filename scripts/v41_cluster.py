"""C01: fixed-fill attribution. Never reallocate after removing profitable days."""
import numpy as np
import pandas as pd
from scripts.v41_metrics import OUT
from scripts.v4_failure_audit import allocate


def summarize(g):
    daily = g.groupby(g.entry.dt.tz_convert("Asia/Shanghai").dt.date).r.agg(["sum","size"])
    n = len(g)
    rng = np.random.default_rng(4101)
    idx = rng.integers(len(daily), size=(10000, len(daily)))
    means = daily["sum"].to_numpy()[idx].sum(1) / daily["size"].to_numpy()[idx].sum(1)
    lo, hi = np.quantile(means, [.025,.975])
    top = daily.nlargest(3,"sum")
    width = 1.96*g.r.std()/np.sqrt(n)
    return dict(n=n, days=len(daily), peak_count=daily["size"].max(),
                total=g.r.sum(), mean=g.r.mean(), lo=g.r.mean()-width, hi=g.r.mean()+width,
                day_lo=lo, day_hi=hi, top_days="|".join(map(str,top.index)),
                top_r=top["sum"].sum(), remaining_r=g.r.sum()-top["sum"].sum(),
                remaining_n=n-top["size"].sum())


def main():
    d = pd.read_csv(OUT/"features-joined.csv", parse_dates=["entry","exit"])
    audit = pd.read_csv(OUT/"spot-input.csv", parse_dates=["entry"])
    a = allocate(d,10).merge(audit,on=["symbol","entry"],how="left",validate="1:1")
    assert a.status.isin(["ok","multiplier","missing_bar","no_archive"]).all()
    matched = a.status.eq("ok")
    rows = [dict(group=name, **summarize(g)) for name,g in
            [("all",a),("matched",a[matched]),("unmatched",a[~matched])]]
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"cluster-study.csv",index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
