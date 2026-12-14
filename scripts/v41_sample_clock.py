"""H45. Closed-trade arrivals per full local month; never add simulated months to the ledger."""
import numpy as np
import pandas as pd
from scripts.v41_continuous import BEGIN,CUT,END,OUT

ZONE = "Asia/Shanghai"


def counts(exit_times,start,end):
    start,end = (x.tz_convert(ZONE).tz_localize(None) for x in (start,end))
    first = pd.offsets.MonthBegin().rollforward(start.normalize())
    if first<start:
        first += pd.offsets.MonthBegin()
    stop = end.to_period("M").start_time
    months = pd.date_range(first,stop,freq="MS",inclusive="left").to_period("M")
    local = exit_times.dt.tz_convert(ZONE).dt.tz_localize(None)
    return local.dt.to_period("M").value_counts().reindex(months,fill_value=0)


def simulate(values,n=10000):
    rng = np.random.default_rng(42)
    origins = rng.integers(len(values),size=(n,20,1))
    idx = ((origins+np.arange(3))%len(values)).reshape(n,60)
    totals = np.asarray(values)[idx].cumsum(axis=1)
    duration = np.maximum(3,1+np.sum(totals<100,axis=1))
    lo,median,hi = np.quantile(duration,[.1,.5,.9],method="inverted_cdf")
    def reported(x):
        return int(x) if x<=60 else ">60"
    return dict(p100_3mo=float(np.mean(duration==3)),p10=reported(lo),p50=reported(median),
                p90=reported(hi),censored_60=int(np.sum(duration>60)))


def main():
    summaries,monthly = [],[]
    for arm in ["h20","h39"]:
        book = pd.read_csv(OUT/f"{arm}-book.csv",parse_dates=["exit"])
        for period,start in [("full",BEGIN),("later",CUT)]:
            series = counts(book.exit,start,END)
            summaries.append(dict(arm=arm,period=period,first=str(series.index[0]),last=str(series.index[-1]),
                months=len(series),closed=int(series.sum()),zero=int(series.eq(0).sum()),
                mean=series.mean(),peak3=int(series.rolling(3).sum().max()),**simulate(series)))
            if period=="full":
                monthly.append(series.rename(arm))
    pd.concat(monthly,axis=1).to_csv(OUT/"h45-monthly.csv",index_label="month")
    table = pd.DataFrame(summaries)
    table.to_csv(OUT/"h45-duration.csv",index=False)
    print(table.round(4).to_string(index=False))


if __name__=="__main__":
    main()
