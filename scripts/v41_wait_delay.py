"""H71. Paired fixed-book impact of giving the extra data one minute to arrive."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from scripts.v41_trigger import ReferenceActive, EarlyLoader, Loader, FOUR, MIN, END, BEGIN, CUT, OUT
from scripts.v41_stop_stress import original, metrics


def pair(t):
    early, late = EarlyLoader(t.symbol), Loader(t.symbol,None)
    def replay(entry):
        at = entry.floor("4h")
        model = None
        while at+FOUR <= END:
            bars,rates,*_ = (early if at<CUT else late)(at)
            offset = max(0,int((entry-at)/MIN))
            if model is None:
                price = bars[offset,0]
                model = ReferenceActive(t.peak,entry,price,t.slip*t.unit/(t.first+t.price))
            for i in range(offset,240):
                stamp = at+i*MIN
                closed = model.step(stamp,bars[i],rates.get(i,0.),stamp>=model.expires)
                if closed is not None:
                    factor = .06*t.peak/t.unit
                    for field in ("r","stress","path","mfe","mae"):
                        closed[field] = np.asarray(closed[field])*factor if field=="path" else closed[field]*factor
                    return closed
            at += FOUR
        raise ValueError("censored delayed trade")
    base = replay(t.entry)
    np.testing.assert_allclose([base[k] for k in ("first","price","r","stress")],
                              [t.first,t.price,t.r,t.stress],atol=1e-10,rtol=1e-10)
    if base["exit"]!=t.exit or base["reason"]!=t.reason:
        raise ValueError("baseline timing drift")
    delayed_entry=t.entry+MIN
    if delayed_entry.floor("4h")!=t.entry.floor("4h"):
        return None
    return replay(delayed_entry)


def main():
    book = original()
    with ThreadPoolExecutor(4) as pool:
        changes = list(pool.map(pair,book.itertuples(index=False)))
    rows = []
    for old,new in zip(book.itertuples(), changes):
        row = dict(symbol=old.symbol, old_entry=old.entry, old_exit=old.exit, old_r=old.r, old_risk=old.risk)
        if new:
            row.update({k:new[k] for k in ("entry","exit","first","price","reason","r","stress","path","mfe","mae")})
        rows.append(row)
    output = pd.DataFrame(rows)
    output.drop(columns="path").to_csv(OUT/"h71-pairs.csv",index=False)
    results = []
    for label,start in [("full",BEGIN),("later",CUT)]:
        group = output[output.old_entry>=start]
        matched = group.dropna(subset=["entry"]).sort_values(["exit","symbol"]).copy()
        stats = metrics(matched.assign(net=matched.r,risk=matched.old_risk,affected=True),start)
        results.append(dict(period=label,lost=len(group)-len(matched),base_matched=matched.old_r.mean(),**stats))
    summary = pd.DataFrame(results)
    summary.to_csv(OUT/"h71-delay-paired.csv",index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

