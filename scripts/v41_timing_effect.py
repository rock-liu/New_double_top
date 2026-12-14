"""H47. Attribute net changes at matched decision times without using future data to select orders."""
import numpy as np
import pandas as pd
from scripts.v41_paired import resample
from scripts.v41_market_capacity import load_book,OUT,MIN,BEGIN,CUT
from scripts.v41_contraction import LAST

PARTS = ["sale","cover","carry","fees","slippage"]
KEY = ["symbol","decision"]


def events(name,source):
    d = load_book(name,source)
    d["decision"] = pd.to_datetime(d.placed,utc=True)
    d["anchor"] = pd.to_datetime(d.anchor,utc=True)
    if d.decision.max()>=LAST or d.duplicated(KEY).any():
        raise ValueError("mismatched window")
    return d[KEY+["entry","exit","anchor","peak","first","price","funding","fee","slip","reason","r"]]


def pair(a,b):
    d = a.merge(b,on=KEY,validate="1:1",suffixes=("_a","_b"))
    if not d.anchor_a.eq(d.anchor_b).all() or not d.peak_a.eq(d.peak_b).all():
        raise ValueError("unmatched reference")
    d["anchor"] = d.anchor_a
    risk = .06*d.peak_a
    d["sale"] = (d.first_b-d.first_a)/risk
    d["cover"] = (d.price_a-d.price_b)/risk
    d["carry"] = d.funding_b-d.funding_a
    d["fees"] = d.fee_a-d.fee_b
    d["slippage"] = d.slip_a-d.slip_b
    d["delta"] = d.r_b-d.r_a
    np.testing.assert_allclose(d.delta,d[PARTS].sum(axis=1),rtol=1e-11,atol=1e-12)
    d["changed_exit"] = d.exit_a.ne(d.exit_b)
    d["lost_tp"] = d.reason_a.eq("tp_market") & d.reason_b.ne("tp_market")
    d["added_tp"] = d.reason_b.eq("tp_market") & d.reason_a.ne("tp_market")
    return d


def describe(pairs,start,rng):
    g = pairs[pairs.decision>=start]
    cols = PARTS+["delta"]
    calendar = pd.date_range(start,LAST,freq="MS").strftime("%Y-%m")
    by = g.groupby(g.decision.dt.strftime("%Y-%m"))
    totals = by[cols].sum().reindex(calendar,fill_value=0).to_numpy()
    count = by.size().reindex(calendar,fill_value=0).to_numpy()[:,None]
    if count.sum()!=len(g):
        raise ValueError("calendar alignment")
    avg,dist,_ = resample(totals,np.broadcast_to(count,totals.shape),rng)
    lo,hi = np.quantile(dist,[.025,.975],axis=0)
    return [dict(component=c,n=len(g),mean=v,lo=l,hi=h,changed_exit=g.changed_exit.sum(),
        lost_tp=g.lost_tp.sum(),added_tp=g.added_tp.sum()) for c,v,l,h in zip(cols,avg,lo,hi)]


def main():
    a,b = events("h44-control","h27"),events("h44","h44")
    d = pair(a,b)
    if len(d)!=365 or not (d.entry_b-d.entry_a).eq(MIN).all():
        raise ValueError("unexpected overlap")
    d[KEY+["anchor","exit_a","exit_b","reason_a","reason_b","r_a","r_b",*PARTS,"delta"]].to_csv(
        OUT/"h47-paths.csv",index=False)
    rng = np.random.default_rng(4147)
    out = pd.DataFrame([dict(period=p,**row) for p,t in [("full",BEGIN),("later",CUT)]
                        for row in describe(d,t,rng)])
    out.to_csv(OUT/"h47-components.csv",index=False)
    print(out.round(6).to_string(index=False))


if __name__=="__main__":
    main()
