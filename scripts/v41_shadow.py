"""H09. Read-only comparison of visible terminal signals at a fixed paper cutoff."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_continuous import (CUT, FOUR, PLANS, Loader, EarlyLoader, Market, OUT,
                                    inventory, history, tradable, shrink, store)
from scripts.v41_forward import BEGIN, LOCK, RULES, fingerprint
from scripts.v4_forward import PAPER

STOP = BEGIN+2*FOUR


def observe(bars,load):
    state,anchor,peak = "none",None,None
    hits = []
    for part in tradable([bars]):
        if len(part)<86:
            continue
        for r in Market(part,load).run(PLANS["primary"]):
            if r.get("entry",BEGIN-FOUR)>=BEGIN and shrink(part,r["entry"]):
                hits.append(str(r["entry"]))
            if part.index[-1]+FOUR==STOP and r["reason"] in ("open","ready"):
                state,anchor,peak = r["reason"],r.get("anchor",r.get("entry")),r["peak"]
    return dict(state=state,origin=anchor,peak=peak,entries="|".join(hits))


def compare(item):
    sym,job = item
    base = dict(symbol=sym)
    try:
        seed = pd.read_parquet(PAPER/f"{sym}.parquet")
        seed = seed.loc[seed.index<STOP,store.OUT_COLS]
        if seed.index[-1]+FOUR!=STOP:
            raise ValueError("stale seed")
        early,late = EarlyLoader(sym),Loader(sym,STOP)
        def load(ts):
            return (early if ts<CUT else late)(ts)
        short = observe(seed,load)
        base.update({"seed_"+k:v for k,v in short.items()})
        if job is None:
            return dict(base,status="unavailable")
        original = history(job)
        idx = seed.index.intersection(original.index)
        base.update(overlap=len(idx))
        if idx.empty:
            return dict(base,status="no_overlap")
        mismatch = ~np.isclose(seed.loc[idx],original.loc[idx],rtol=1e-10,atol=0)
        if mismatch.any():
            return dict(base,status="mismatch",conflicts=int(mismatch.any(axis=1).sum()))
        past = original[original.index<seed.index[0]]
        long = observe(pd.concat([past,seed],verify_integrity=True),load)
        base.update({"long_"+k:v for k,v in long.items()})
        return dict(base,extra=len(past),status="match" if short==long else "changed")
    except Exception as exc:
        return dict(base,status="error",error=str(exc)[:180])


def main():
    if fingerprint()!=json.loads(RULES.read_text())["digest"]:
        raise ValueError("paper fingerprint")
    jobs = {j[0]:j for j in inventory()}
    symbols = json.loads(LOCK.read_text())["symbols"]
    assert len(set(symbols))==len(symbols)==521
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for i,r in enumerate(pool.map(compare,[(s,jobs.get(s)) for s in symbols]),1):
            rows.append(r)
            if i%100==0:
                print(i,flush=True)
    d = pd.DataFrame(rows)
    print(d.status.value_counts())
    print(pd.crosstab(d.seed_state,d.long_state))
    if (d.status=="error").any():
        print(d.loc[d.status=="error",["symbol","error"]].head())
    d.to_csv(OUT/"shadow-2026121300.csv",index=False)


if __name__=="__main__":
    main()
