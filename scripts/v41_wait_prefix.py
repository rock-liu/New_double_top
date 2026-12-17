"""H116. Truncate every historical mother trade at its first four-hour close."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_wait_clock import (inventory, history, EarlyLoader, Loader, CUT, FOUR,
                                    MIN, OUT, CACHE, replay)


def check(item):
    job, group = item
    symbol = job[0]
    bars = history(job)
    early,late = EarlyLoader(symbol), Loader(symbol,None)
    rows = []
    for t in group.itertuples():
        end = t.window+FOUR

        def load(stamp):
            if stamp>=end:
                raise ValueError("future minute request")
            return (early if stamp<CUT else late)(stamp)

        events = replay(symbol,bars,load,end,start=t.window)
        if len(events)!=1:
            raise ValueError((symbol,end,len(events)))
        event = events[0]
        for key in ("entry","anchor","confirm","placed","eligible","window"):
            if event[key]!=getattr(t,key):
                raise ValueError((symbol,end,key))
        n = int((end-t.entry)/MIN)
        if t.exit>end:
            if event["reason"]!="open" or "exit" in event or "r" in event:
                raise ValueError("premature settlement")
            np.testing.assert_equal(np.float32(event["unrealized"]),t.path[n-1])
        else:
            if event["reason"]!=t.reason or event["exit"]!=t.exit:
                raise ValueError("close mismatch")
            np.testing.assert_allclose(event["r"],t.r,rtol=1e-12,atol=0)
        rows.append(dict(eligible=t.eligible,open_at_cut=t.exit>end,minutes=n))
    return rows


def main():
    a = pd.read_parquet(CACHE/"h73-mother.parquet")
    a["eligible"] = a.eligible.eq(True)
    jobs = {j[0]:j for j in inventory()}
    items = [(jobs[s],g) for s,g in a[a.exit.notna()].groupby("symbol")]
    with ThreadPoolExecutor(4) as pool:
        rows = [r for batch in pool.map(check,items) for r in batch]
    if len(rows)!=995:
        raise ValueError("unexpected closed count")
    report = pd.DataFrame(rows).groupby(["eligible","open_at_cut"]).minutes.agg(["size","min","max"])
    report.to_csv(OUT/"h116-prefix.csv")
    print(report)


if __name__=="__main__":
    main()

