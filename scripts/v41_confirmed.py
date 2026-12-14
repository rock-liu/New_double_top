"""H39. Decide at completion of the first qualifying minute; mark risk before the open."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_trigger import MIN,FOUR,crosses,CACHE,OUT,BEGIN,CUT,END,ranks,score
from scripts.v41_market_capacity import minutes,minute
from scripts.v41_regime_risk import compare,history,inventory
from scripts.v41_reserve import nearest

KEY = ["symbol","entry"]


def confirmed(prefix,placed,peak):
    """prefix includes only completed minutes and ends with the trigger minute."""
    if (not 1<=len(prefix)<240 or not (prefix.index==
            pd.date_range(placed,periods=len(prefix),freq=MIN)).all() or
            not np.isfinite(prefix[["high","close"]]).all().all()):
        raise ValueError("invalid confirmation prefix")
    hit = crosses(prefix.high.to_numpy(),.95*peak)
    return bool(hit[-1] and not hit[:-1].any() and prefix.close.iloc[-1]<1.01*peak)


def check_group(job,delay=0):
    (symbol,month),d = job
    tape = (minutes if d.placed.min()<CUT else minute)(symbol,month)
    for t in d.itertuples():
        if not confirmed(tape.loc[t.placed:t.entry-(1+delay)*MIN],t.placed,t.peak):
            raise ValueError(f"first cross mismatch {symbol} {t.placed}")
        if tape.at[t.entry,"open"]!=t.first:
            raise ValueError(f"next minute mismatch {symbol} {t.placed}")
    return len(d)


def activate(d,delay=0):
    if (d.entry.isna().any() or d.exit.isna().any() or d.duplicated(["symbol","placed"]).any()
            or (d.exit<=d.entry).any() or (d.entry<=d.placed+delay*MIN).any()
            or d.entry.dt.floor("4h").ne(d.placed).any()
            or not d.entry.dt.floor("min").equals(d.entry)):
        raise ValueError("invalid trigger clock")
    g = nearest(d)
    np.testing.assert_allclose(g.priority,d.priority,rtol=0,atol=0)
    g["window"] = g.placed
    g["placed"] = g.entry-delay*MIN
    return g


def audit(d,delay=0):
    np.testing.assert_allclose(d.limit,.95*d.peak,rtol=1e-14,atol=0)
    groups = d.groupby(["symbol",d.placed.dt.strftime("%Y-%m")])
    with ThreadPoolExecutor(4) as pool:
        if sum(pool.map(lambda job: check_group(job,delay),groups))!=len(d):
            raise ValueError("incomplete trigger audit")


def attribution(a,name,baseline,*,by_decision=False):
    old = pd.read_csv(OUT/f"{baseline}-book.csv",parse_dates=["entry"],float_precision="round_trip")
    cols = KEY+["risk","r"]
    current = a.assign(entry=a.placed) if by_decision else a
    if by_decision:
        old["entry"] = pd.to_datetime(old.placed,utc=True)
    diff = current[cols].merge(old[cols],on=KEY,how="outer",validate="1:1",indicator=True,
                         suffixes=("","_old"))
    diff["change"] = diff.pop("_merge").map(dict(left_only="added",right_only="lost",both="same"))
    same = diff.change=="same"
    if baseline=="h27":
        np.testing.assert_allclose(diff.r[same],diff.r_old[same],rtol=0,atol=0)
    if by_decision:
        diff = diff.rename(columns={"entry":"decision"})
    diff.to_csv(OUT/f"{name}-changes.csv",index=False)
    print(diff.groupby("change",observed=True).agg(n=("symbol","size"),mean=("r","mean"),prior=("r_old","mean")))
    btc = history(next(j for j in inventory() if j[0]=="BTCUSDT")).close
    results,days = compare(name.upper(),a.assign(placed=a.window),btc)
    table = pd.DataFrame(results)
    table.to_csv(OUT/f"{name}-regimes.csv",index=False)
    pd.DataFrame(days).to_csv(OUT/f"{name}-top-days.csv",index=False)
    print(table[["period","group","n","mean","lo","hi","dd"]].round(6).to_string(index=False))


def main():
    d = pd.read_parquet(CACHE/"h27-market.parquet")
    if d.entry.notna().ne(d.exit.notna()).any() or d.entry.count()!=513:
        raise ValueError("unexpected H27 stream")
    cand = d.dropna(subset=["entry"]).copy()
    active = activate(cand)
    audit(cand)
    print("confirmed",len(active),"of",len(d),flush=True)
    book = score(active,ranks(OUT/"historical-ranks.csv",BEGIN,END),"h39")
    attribution(book,"h39","h27")


if __name__=="__main__":
    main()
