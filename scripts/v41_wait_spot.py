"""H86. Prior completed 4h spot/futures comparison for delayed signals."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import numpy as np
import pandas as pd
from dtbacktest import store
from scripts.v41_spot import SPOT, fetch, paired, FOUR
from scripts.v41_continuous import history, inventory
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks, summarize


def complete_bars(key, result):
    if not isinstance(result,str) or result!="invalid_times":
        return result
    symbol,month = key
    archive = SPOT/f"{symbol}-4h-{month}.zip"
    blob = archive.read_bytes()
    if sha256(blob).hexdigest()!=archive.with_suffix(".sha").read_text():
        raise ValueError("changed spot archive")
    d = pd.read_csv(BytesIO(blob),compression="zip",header=None,names=store.KLINE_COLS)
    unit = "us" if month>="2025-01" else "ms"
    d.index = pd.to_datetime(d.open_time,unit=unit,utc=True)
    close = pd.Series(pd.to_datetime(d.close_time.to_numpy(),unit=unit,utc=True),index=d.index)
    if (not d.index.is_unique or not d.index.is_monotonic_increasing
            or (close.iloc[:-1].to_numpy()>=d.index[1:].to_numpy()).any()):
        return result
    good = ((d.index.floor("4h")==d.index)&(d.index.strftime("%Y-%m")==month)
            &(close==d.index+FOUR-pd.Timedelta(1,unit=unit)))
    return d[good]


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    g = g[g.symbol.isin(roster)].copy()
    g["prior"] = g.window-FOUR
    SPOT.mkdir(exist_ok=True,parents=True)
    keys = sorted({(t.symbol,t.prior.strftime("%Y-%m")) for t in g.itertuples()
                   if not t.symbol.startswith("1000")})
    with ThreadPoolExecutor(6) as pool:
        files = dict(zip(keys,pool.map(fetch,keys)))
    files = {key:complete_bars(key,result) for key,result in files.items()}
    jobs = {t[0]:t for t in inventory()}
    rows=[]
    for symbol, group in g.groupby("symbol"):
        future = history(jobs[symbol])
        for t in group.itertuples():
            spot=files.get((symbol,t.prior.strftime("%Y-%m")),"multiplier")
            if isinstance(spot,str):
                status,diff=spot,np.nan
            elif t.prior not in spot.index or t.prior not in future.index:
                status,diff="missing_bar",np.nan
            else:
                status,diff=paired(future.loc[t.prior],spot.loc[t.prior])
            rows.append(dict(idx=t.Index,symbol=symbol,entry=t.entry,prior=t.prior,status=status,diff=diff))
    reference=pd.DataFrame(rows).set_index("idx").reindex(g.index)
    if len(reference)!=len(g) or not reference.status.eq("ok").equals(reference["diff"].notna()):
        raise ValueError("incomplete spot pairing")
    reference.to_csv(OUT/"h86-spot-panel.csv",index=False)
    comparison=reference["diff"]
    table=ranks(OUT/"historical-ranks.csv",BEGIN,END)
    out=[]
    for label,pool in [("all",g),("matched",g[comparison.notna()]),
                       ("outperform",g[comparison.gt(0)]),("other_matched",g[comparison.le(0)])]:
        a,_=allocate(pool,table,"h51")
        b,_=allocate(pool,table,"h51",True)
        for period,start in [("full",BEGIN),("later",CUT)]:
            out.append(dict(arm=label,period=period,offers=len(pool),**summarize(a,b,start)))
    result=pd.DataFrame(out)
    result.to_csv(OUT/"h86-spot-replay.csv",index=False)
    print(reference.status.value_counts().to_string())
    print(result[["arm","period","n","mean","lo","dd","stress_mean","mc25"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

