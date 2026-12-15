"""H106. Paired diagnostic of a one-hour lack-of-progress exit."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import pandas as pd
from scripts.v41_carry_exit import trial, sized_signals, BASE, OUT, BEGIN, CUT, END, ranks, allocate, metrics


def main():
    roster=set(pd.read_csv(BASE/"seed.csv").symbol)
    excluded=set(pd.read_csv(OUT/"h96-preflight.csv").symbol)
    g=sized_signals()
    g=g[g.symbol.isin(roster-excluded)].copy()
    g["slip"]*=.06*g.peak/g.unit
    a,_=allocate(g,ranks(OUT/"historical-ranks.csv",BEGIN,END),"h51")
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(partial(trial,progress_exit=True),a.itertuples()))
    b=pd.DataFrame(rows,index=a.index).assign(symbol=a.symbol,risk=a.risk,old_r=a.r,affected=True)
    b["net"]=b.r
    b=b.sort_values(["exit","symbol"])
    summary=[]
    for period,start in [("full",BEGIN),("later",CUT)]:
        d=b[b.entry>=start]
        changed=d[d.reason.eq("progress_exit")]
        summary.append(dict(period=period,changed=len(changed),baseline=d.old_r.mean(),
                            cut_winners=int(changed.old_r.gt(0).sum()),delta_sum=(changed.r-changed.old_r).sum(),
                            **metrics(d,start)))
    out=pd.DataFrame(summary)
    out.to_csv(OUT/"h106-progress-exit.csv",index=False)
    print(out.round(5).to_string(index=False))


if __name__=="__main__":
    main()

