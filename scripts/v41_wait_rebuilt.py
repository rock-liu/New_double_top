"""H74. Allocate rebuilt signals at the close of the waiting minute."""
import numpy as np
import pandas as pd
from scripts.v41_confirmed_size import daily, sources
from scripts.v41_cohort import allocate, summarize, ranks, CACHE, OUT, BEGIN, CUT, END
from scripts.v41_h51_paper import BASE
from scripts.v41_trigger import MIN


def size(row, bars):
    trigger = bars.loc[row.confirm]
    waiting = bars.loc[row.confirm+MIN]
    sells = [bar.volume-bar.taker_buy_volume for bar in (trigger,waiting)]
    if not np.isfinite(sells).all() or min(sells)<0 or trigger.close>=1.01*row.peak:
        raise ValueError("invalid planned sizing bar")
    unit = max(.06*row.peak,1.01*row.peak-trigger.close)
    return unit, min(row.prior_qty,.05*min(sells))*unit, float(trigger.close)


def sized_signals(archive="h73-mother.parquet"):
    cand = pd.read_parquet(CACHE/archive)
    g = cand[cand.eligible.eq(True)].copy()
    if g.exit.isna().any() or not (g.entry-g.confirm).eq(3*MIN).all():
        raise ValueError("open position or broken data clock")
    sources(g,2)
    sizes = {}
    for (symbol,day), group in g.groupby(["symbol",g.confirm.dt.date]):
        bars,_ = daily(symbol,day)
        for row in group.itertuples():
            sizes[row.Index] = size(row,bars)
    sized = pd.DataFrame.from_dict(sizes,orient="index",columns=["unit","cap","confirm_close"])
    g = g.join(sized,validate="1:1")
    g = g[g.cap>0].copy()
    g["priority"] = -(g.limit/g.previous_close-1)
    factor=.06*g.peak/g.unit
    for col in ["r","stress","mfe","mae"]:
        g[col] *= factor
    g["path"] = [path*f for path,f in zip(g.path,factor)]
    return g


def main():
    g = sized_signals()
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    results=[]
    for mode,pool in [("all",g),("roster",g[g.symbol.isin(roster)])]:
        a,_ = allocate(pool,table,"h51")
        b,_ = allocate(pool,table,"h51",True)
        for period,start in [("full",BEGIN),("later",CUT)]:
            results.append(dict(mode=mode,period=period,**summarize(a,b,start)))
    output=pd.DataFrame(results)
    output.to_csv(OUT/"h74-rebuilt-allocation.csv",index=False)
    print(output.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

