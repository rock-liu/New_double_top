"""H25. Calendar accrual and dependent resampling for H20, no parameter selection."""
import numpy as np
import pandas as pd
from scripts.v41_continuous import BEGIN,CUT,END,OUT,describe

STOP = END.normalize().replace(day=1)
REPS = 10000


def windows(d,begin,stop):
    rows = []
    for start in pd.date_range(begin,stop,freq="MS",inclusive="left"):
        g = d[(d.entry>=start)&(d.exit<=stop)].sort_values("exit")
        until = start+pd.DateOffset(months=3)
        three = g[g.exit<=until] if until<=stop else None
        days = ((g.exit.iloc[99]-start)/pd.Timedelta(days=1)) if len(g)>=100 else np.nan
        rows.append(dict(start=start,days_observed=(stop-start).days,settled=len(g),
                         days_100=days,right_censored=bool(len(g)<100),
                         n_3m=len(three) if three is not None else np.nan,
                         r_3m=three.r.mean() if three is not None and len(three) else np.nan))
    return pd.DataFrame(rows)


def sample(values,span,rng):
    n = len(values)
    if n<span or values["size"].sum()==0:
        raise ValueError("too few blocks")
    offsets = rng.integers(n,size=(REPS,(n+span-1)//span))
    indices = ((offsets[:,:,None]+np.arange(span))%n).reshape(REPS,-1)[:,:n]
    count = values["size"].to_numpy()[indices].sum(axis=1)
    total = values["sum"].to_numpy()[indices].sum(axis=1)
    means = total[count>0]/count[count>0]
    lo,hi = np.quantile(means,[.025,.975])
    return dict(blocks=n,empty=(count==0).sum(),lo=lo,hi=hi,nonpositive=(means<=0).mean(),
                under_line=(means<.15).mean())


def compare(d,begin,label):
    g = d[(d.entry>=begin)&(d.exit<=STOP)]
    dates = pd.date_range(begin,STOP,freq="MS",inclusive="left").strftime("%Y-%m")
    months = g.groupby(g.entry.dt.strftime("%Y-%m")).r.agg(["size","sum"]).reindex(dates,fill_value=0)
    symbols = g.groupby("symbol").r.agg(["size","sum"])
    if months["size"].sum()!=len(g):
        raise ValueError("calendar mismatch")
    results = []
    rng = np.random.default_rng(4125)
    for name,series,width in [("three_months",months,3),("symbol",symbols,1)]:
        results.append(dict(period=label,method=name,n=len(g),mean=g.r.mean(),
                            **sample(series,width,rng)))
    calendar = windows(d,begin,STOP)
    complete = calendar.dropna(subset=["n_3m"])
    print(label,"months",len(calendar),"censored",calendar.right_censored.sum(),
          "3m count/median/max/at least 100",len(complete),complete.n_3m.median(),complete.n_3m.max(),
          complete.n_3m.ge(100).sum(),"median days among completed",calendar.days_100.median(),
          "negative windows",complete.r_3m.lt(0).sum(),"nonempty",complete.r_3m.notna().sum())
    years = []
    for year in sorted(g.entry.dt.year.unique()):
        rest = g[g.entry.dt.year!=year].copy()
        info = describe(rest.assign(net=rest.r,mfe=np.nan,mae=np.nan))
        years.append(dict(period=label,omit_year=int(year),removed=len(g)-len(rest),
                          **{k:info[k] for k in ("n","mean","lo","hi")}))
    return results,years,calendar


def main():
    d = pd.read_csv(OUT/"h20-book.csv",parse_dates=["entry","exit"],float_precision="round_trip")
    if len(d)!=371 or not (d.entry<d.exit).all():
        raise ValueError("H20 book changed")
    all_results,all_years = [],[]
    for begin,label in [(BEGIN,"full"),(CUT,"later")]:
        results,years,calendar = compare(d,begin,label)
        if label=="full":
            calendar.to_csv(OUT/"h25-calendar.csv",index=False)
        all_results.extend(results)
        all_years.extend(years)
    for rows,file in [(all_results,"h25-clusters.csv"),(all_years,"h25-years.csv")]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT/file,index=False)
        print(table.round(6).to_string(index=False))


if __name__=="__main__":
    main()
