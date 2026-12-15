"""H72. Joint wait-volume cap and one extra minute on the H51 signal stream."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_wait_delay import pair, MIN
from scripts.v41_cohort import signals, allocate, summarize, ranks, BEGIN, CUT, END, OUT
from scripts.v41_h51_paper import BASE
from scripts.v41_confirmed_size import daily


def replay(t):
    updated = pair(t)
    if updated is None:
        return None
    stamp = t.entry-MIN
    frame,digest = daily(t.symbol,stamp.date())
    if digest!=t.confirm_sha:
        raise ValueError("input archive changed")
    b = frame.loc[stamp]
    sell = b.volume-b.taker_buy_volume
    if not np.isfinite(sell) or sell<0:
        raise ValueError("invalid waiting flow")
    values = {k:updated[k] for k in ("entry","exit","r","stress","path","mfe","mae")}
    return dict(**values, placed=t.entry, waited_sell=sell,
                cap=min(t.cap,.05*sell*t.unit), idx=t.Index)


def main():
    old = signals()
    caps = pd.read_csv(OUT/"h51-limits.csv",parse_dates=["entry"])
    old = old.merge(caps[["symbol","entry","sha256"]].rename(columns={"sha256":"confirm_sha"}),
                    on=["symbol","entry"],validate="1:1")
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(replay,old.itertuples()))
    changed = pd.DataFrame([r for r in rows if r is not None]).set_index("idx")
    g = old.loc[changed.index].copy()
    for col in changed:
        g[col] = changed[col]
    g = g[g.cap>0]
    if not (g.entry-g.placed).eq(MIN).all() or not g.entry.dt.floor("4h").eq(g.window).all():
        raise ValueError("entry clock invalid")
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    results = []
    for mode,d in [("all",g),("roster",g[g.symbol.isin(roster)])]:
        a,_ = allocate(d,table,"h51")
        b,_ = allocate(d,table,"h51",True)
        for period,start in [("full",BEGIN),("later",CUT)]:
            results.append(dict(mode=mode,period=period,eligible=len(d),out_of_block=len(old)-len(changed),
                                zero=int(changed.cap.eq(0).sum()),**summarize(a,b,start)))
    out = pd.DataFrame(results)
    out.to_csv(OUT/"h72-wait-replay.csv",index=False)
    print(out[["mode","period","eligible","out_of_block","zero","n","mean","lo","dd","stress_mean","mc25"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()

