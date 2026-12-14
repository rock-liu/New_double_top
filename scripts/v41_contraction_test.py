"""H37. Matched calendar inference; do not treat parent and portfolio as independent."""
import pandas as pd
import numpy as np
from scripts.v41_contraction import LAST,CUT,BEGIN,OUT,CACHE,cohorts
from scripts.v41_paired import resample


def compare(books,start,rng):
    months = pd.date_range(start,LAST,freq="MS").strftime("%Y-%m")
    arrays = []
    for d in books.values():
        g = d[d.entry>=start]
        rows = g.groupby(g.entry.dt.strftime("%Y-%m")).r.agg(["size","sum"]).reindex(months,fill_value=0)
        if rows["size"].sum()!=len(g):
            raise ValueError("entry outside calibration months")
        arrays.append(rows)
    totals,counts = (np.stack([a[k].to_numpy() for a in arrays],axis=1) for k in ["sum","size"])
    mean,samples,_ = resample(totals,counts,rng)
    i = list(books).index("shrink")
    for j,key in enumerate(books):
        if key=="shrink":
            continue
        lo,hi = np.quantile(samples[:,i]-samples[:,j],[.025,.975])
        yield dict(reference=key,shrink_n=counts[:,i].sum(),other_n=counts[:,j].sum(),
                   difference=mean[i]-mean[j],lo=lo,hi=hi)


def main():
    d = pd.read_parquet(CACHE/"h36-panel.parquet",columns=["entry","r","shrink"]).dropna(subset=["entry"])
    parents = dict(cohorts(d))
    books = {key:pd.read_csv(OUT/f"h36-{key}.csv",parse_dates=["entry"]) for key in parents}
    rng = np.random.default_rng(4137)
    result = []
    for stage,group in [("parent",parents),("portfolio",books)]:
        for period,start in [("full",BEGIN),("later",CUT)]:
            result.extend(dict(stage=stage,period=period,**r) for r in compare(group,start,rng))
    summary = pd.DataFrame(result)
    summary.to_csv(OUT/"h37-pairs.csv",index=False)
    print(summary.round(6).to_string(index=False))


if __name__=="__main__":
    main()
