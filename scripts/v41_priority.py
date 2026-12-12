"""C02: change the within-minute tie breaker only, at fixed V4.1 risk."""
import numpy as np
import pandas as pd
from scripts.v41_metrics import OUT
from scripts.v4_failure_audit import (
    allocate, bars, FOUR, describe, minute_dd, read_run, START, END, measure,
)


def previous_volume(frame, entry):
    value = frame.at[entry.floor("4h") - FOUR, "quote_volume"]
    if not np.isfinite(value) or value <= 0:
        raise ValueError("invalid prior quote volume")
    return value


def evaluation(g, outside):
    rows, changes = [], []
    ties = g.entry.value_counts()
    base = allocate(g, 10)
    for label, priority in [("momentum", g.priority), ("volume", g.prev_qv)]:
        ranked = g.assign(priority=priority)
        a = allocate(ranked, 10)
        stress = allocate(ranked, 10, True)
        added = a.index.difference(base.index)
        removed = base.index.difference(a.index)
        for action, ids in [("in", added), ("out", removed)]:
            for idx in ids:
                row = g.loc[idx]
                changes.append(dict(outside=outside, action=action, symbol=row.symbol,
                                    entry=row.entry, prior_qv=row.prev_qv, r=row.r))
        dd, floor = minute_dd(a, START, END)
        a["factor"] = a.balance/a.balance.shift(fill_value=10000.)
        mc = measure(a)["touch_25pct"] if len(a)>=100 and a.r.mean()>0 else np.nan
        rows.append(dict(label=label, outside=outside, candidates=len(g),
                         tied_minutes=int((ties>1).sum()), max_batch=int(ties.max()),
                         added=len(added), removed=len(removed), fast=a.fast.mean(),
                         stress_mean=stress.net.mean(), ret=a.balance.iloc[-1]/10000-1,
                         dd=dd, hit25=floor<=2500, mc25=mc, **describe(a)))
    return rows, changes


def main():
    d = pd.read_csv(OUT/"features-joined.csv", parse_dates=["entry","exit"])
    paths = read_run("history")
    paths = paths[(paths.version=="primary") & paths.entry.notna()]
    d = d.merge(paths[["symbol","entry","path"]],on=["symbol","entry"],how="left",validate="1:1")
    assert d.path.notna().all()
    d["prev_qv"] = [previous_volume(bars(t.symbol), t.entry) for t in d.itertuples()]
    results, changes = [], []
    for outside in (False, True):
        rows, delta = evaluation(d[~d.month.eq("2025-10")] if outside else d, outside)
        results.extend(rows)
        changes.extend(delta)
    summary = pd.DataFrame(results)
    summary.to_csv(OUT/"priority-study.csv", index=False)
    pd.DataFrame(changes, columns=["outside","action","symbol","entry","prior_qv","r"]
                 ).to_csv(OUT/"priority-changes.csv", index=False)
    print(summary.iloc[:,:17].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
