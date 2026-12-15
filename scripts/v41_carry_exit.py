"""H83. Fixed-book test of a causal funding-cost exit."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, END, CUT, ranks, allocate
from scripts.v41_trigger import EarlyLoader, Loader, ReferenceActive, FOUR, MIN
from scripts.v41_stop_stress import metrics


def trial(t, progress_exit=False, *, fixed_hour=False):
    if fixed_hour and not progress_exit:
        raise ValueError("fixed_hour requires the progress-exit clock")
    early, late = EarlyLoader(t.symbol), Loader(t.symbol,None)
    model = ReferenceActive(t.peak,t.entry,t.first,t.slip*t.unit/(t.first+t.price))
    request = None
    negative = 0
    for at in pd.date_range(t.entry.floor("4h"),(t.exit-MIN).floor("4h"),freq=FOUR):
        bars, rates, *_ = (early if at<CUT else late)(at)
        for j in range(max(0,int((t.entry-at)/MIN)),240):
            now = at+j*MIN
            rate = rates.get(j,0.)
            if request is not None and now == request:
                model.carry += rate*model.qty*bars[j,0]
                result = model.close(now,bars[j,0],"progress_exit" if progress_exit else "funding_exit")
            else:
                result = model.step(now,bars[j],rate,now>=model.expires)
            if result is not None:
                factor = .06*t.peak/t.unit
                for col in ["r","stress","funding","mae","mfe"]:
                    result[col] *= factor
                result["path"] = np.asarray(result["path"])*factor
                if result["reason"] not in ("funding_exit","progress_exit"):
                    np.testing.assert_allclose(result["r"],t.r,atol=1e-10)
                    if result["exit"]!=t.exit or result["reason"]!=t.reason:
                        raise ValueError("baseline diverged before funding exit")
                return result
            if progress_exit and now==t.entry+59*MIN:
                if fixed_hour or (model.mfe*.06*t.peak/t.unit < .5 and model.path[-1]<=0):
                    request = now+2*MIN
            if not progress_exit and now>t.entry and j in rates:
                negative = negative+1 if rate<0 else 0
                if request is None and negative>=2 and model.carry/t.unit<=-.25:
                    request = now+2*MIN
    raise ValueError("unresolved trial")


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    g = g[g.symbol.isin(roster)]
    g["slip"] = g.slip*.06*g.peak/g.unit
    a,_ = allocate(g,ranks(OUT/"historical-ranks.csv",BEGIN,END),"h51")
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(trial,a.itertuples()))
    d=pd.DataFrame(rows,index=a.index).assign(
        symbol=a.symbol,risk=a.risk,old_r=a.r,
        old_funding=a.funding*.06*a.peak/a.unit)
    d["net"]=d.r
    d["affected"]=True
    d=d.sort_values(["exit","symbol"])
    stats=[]
    for label,start in [("full",BEGIN),("later",CUT)]:
        group=d[d.entry>=start]
        changed=group[group.reason=="funding_exit"]
        stats.append(dict(period=label,changed=len(changed),base_mean=group.old_r.mean(),
                          carry_saved=(group.funding-group.old_funding).sum(),
                          changed_delta=(changed.r-changed.old_r).sum(),
                          **metrics(group,start)))
    out=pd.DataFrame(stats)
    out.to_csv(OUT/"h83-carry-exit.csv",index=False)
    d.loc[d.reason=="funding_exit",["symbol","entry","exit","old_r","r","old_funding","funding"]].to_csv(
        OUT/"h83-carry-exits.csv",index=False)
    print(out.round(5).to_string(index=False))


if __name__=="__main__":
    main()

