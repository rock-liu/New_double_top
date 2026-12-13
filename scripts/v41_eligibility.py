"""H10. Observe limit eligibility without simulating any post-cutoff fill."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from scripts.v41_shadow import (STOP, FOUR, PAPER, PLANS, Market, OUT, inventory,
                                history, tradable, shrink, CUT, EarlyLoader, Loader, store)
from scripts.v41_continuous import calendar, universe


class ProbeReached(Exception):
    pass


def eligible(part,load,peak):
    if part.index[-1]!=STOP-FOUR:
        raise ValueError("incomplete prefix")
    if not shrink(part,STOP) or part.close.iloc[-1]>=.95*peak:
        return False
    sentinel = part.iloc[[-1]].copy()
    sentinel.index = pd.DatetimeIndex([STOP])
    sentinel["high"] = max(float(part.high.max()),peak)*2
    def guard(ts):
        if ts==STOP:
            raise ProbeReached
        return load(ts)
    try:
        for _ in Market(pd.concat([part,sentinel]),guard).run(PLANS["primary"]):
            pass
    except ProbeReached:
        return True
    return False


def compare(item):
    t,job = item
    s = t.symbol
    result = dict(symbol=s,seed=False,long=False)
    if t.seed_state!="ready" and t.long_state!="ready":
        return result
    seed = pd.read_parquet(PAPER/f"{s}.parquet")
    seed = seed.loc[seed.index<STOP,store.OUT_COLS]
    early,late = EarlyLoader(s),Loader(s,STOP)
    def load(ts):
        return (early if ts<CUT else late)(ts)
    for name in ["seed","long"]:
        if getattr(t,name+"_state")!="ready":
            continue
        data = seed
        if name=="long":
            past = history(job)
            data = pd.concat([past[past.index<seed.index[0]],seed])
        part = list(tradable([data]))[-1]
        peak = getattr(t,name+"_peak")
        result[name] = eligible(part,load,peak)
        if result[name]:
            result[name+"_distance"] = .95*peak/part.close.iloc[-1]-1
    return result


def main():
    frame = pd.read_csv(OUT/"shadow-2026121300.csv",float_precision="round_trip")
    d = frame[frame.status.isin(["match","changed"])]
    if len(d)!=515 or not set(d.seed_state).union(d.long_state)<={"ready","none"}:
        raise ValueError("expected closed H09 cohort")
    jobs = {j[0]:j for j in inventory()}
    with ThreadPoolExecutor(4) as workers:
        result = pd.DataFrame(workers.map(compare,[(t,jobs[t.symbol]) for t in d.itertuples()]))
    excluded = universe.excluded_bases(STOP,calendar())
    result["excluded"] = result.symbol.map(universe.base_asset).isin(excluded)
    print(result.groupby(["excluded","seed","long"]).size())
    print(result.filter(like="_distance").describe())
    result.to_csv(OUT/"eligibility-2026121300.csv",index=False)


if __name__=="__main__":
    main()
