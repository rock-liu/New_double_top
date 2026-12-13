"""H34. Calendar-paired diagnostics for the five predeclared complete books."""
import numpy as np
import pandas as pd
from scripts.v41_continuous import BEGIN,END,CUT,OUT

NAMES = {"H18":"strict-standing","H19":"snapshot-standing","H20":"h20","H22":"h22","H27":"h27"}


def resample(totals,counts,rng,reps=20000):
    if (totals.shape!=counts.shape or (counts<0).any() or len(counts)<3
            or (counts.sum(axis=0)<=0).any() or not np.isfinite(totals).all()):
        raise ValueError("invalid monthly inputs")
    n = len(totals)
    batches = []
    for i in range(0,reps,500):
        offsets = rng.integers(n,size=(min(500,reps-i),(n+2)//3))
        ids = ((offsets[:,:,None]+np.arange(3))%n).reshape(len(offsets),-1)[:,:n]
        denom = counts[ids].sum(axis=1)
        if (denom<=0).any():
            raise ValueError("empty bootstrap book")
        batches.append(totals[ids].sum(axis=1)/denom)
    avg = totals.sum(axis=0)/counts.sum(axis=0)
    means = np.vstack(batches)
    radius = np.quantile(np.abs(means-avg).max(axis=1),.95)
    return avg,means,radius


def study(books,start,period,rng):
    calendar = pd.date_range(start,END,freq="MS").strftime("%Y-%m")
    monthly = []
    for g in books.values():
        g = g[g.entry>=start]
        stats = g.groupby(g.entry.dt.strftime("%Y-%m")).r.agg(["sum","size"]).reindex(calendar,fill_value=0)
        if stats["size"].sum()!=len(g):
            raise ValueError("coverage mismatch")
        monthly.append(stats)
    totals,counts = (np.stack([a[k].to_numpy() for a in monthly],axis=1) for k in ("sum","size"))
    avg,means,radius = resample(totals,counts,rng)
    ref = list(books).index("H20")
    rows = []
    for j,name in enumerate(books):
        delta = means[:,j]-means[:,ref]
        lo,hi = np.quantile(delta,[.025,.975])
        rows.append(dict(arm=name,period=period,n=counts[:,j].sum(),mean=avg[j],excess=avg[j]-.15,
                         joint_lo=avg[j]-radius,joint_hi=avg[j]+radius,delta=avg[j]-avg[ref],
                         paired_lo=lo,paired_hi=hi))
    return rows


def main():
    books = {k:pd.read_csv(OUT/(v+"-book.csv"),parse_dates=["entry"],float_precision="round_trip")
             for k,v in NAMES.items()}
    rng = np.random.default_rng(4134)
    result = pd.DataFrame(study(books,BEGIN,"full",rng)+study(books,CUT,"later",rng))
    result.to_csv(OUT/"h34-paired.csv",index=False)
    print(result.round(6).to_string(index=False))


if __name__=="__main__":
    main()
