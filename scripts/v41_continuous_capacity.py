"""H12. Recompute actual historical simulated size on the continuous ledger."""
import numpy as np
import pandas as pd
from scripts.v41_continuous import OUT, CUT, reserve, calendar
from scripts.v41_capacity import KEY, capacity
from scripts.v41_prints import download, daily, classify, legs
from scripts.v41_early_minutes import minutes
from scripts.v4_data import minute


def main():
    events = pd.read_csv(OUT/"continuous-signals.csv",parse_dates=["entry","exit","second","placed"],
                         float_precision="round_trip")
    book,_ = reserve(events,table=calendar())
    if set(book.index)!=set(events.index[events.selected]) or (book.reason=="open").any():
        raise ValueError("unexpected ledger")
    audit(book,"continuous")


def audit(book,prefix):
    download(book)
    a = pd.DataFrame(legs(book),columns=["symbol","entry","kind","stamp","price"])
    a = a.merge(book[KEY+["peak","risk","second"]],on=KEY,validate="m:1")
    records = []
    cols = ["open","high","low","close"]
    for (sym,month),group in a.groupby(["symbol",a.stamp.dt.strftime("%Y-%m")]):
        source = minutes if group.stamp.min()<CUT else minute
        frame = source(sym,month)
        for day,subset in group.groupby(group.stamp.dt.date):
            data,digest = daily(sym,day)
            for t in subset.itertuples():
                b = data.loc[t.stamp]
                match = np.allclose(b[cols].astype(float),frame.loc[t.stamp,cols].astype(float),
                                    rtol=1e-12,atol=0)
                records.append(dict(idx=t.Index,volume=b.volume,taker_buy=b.taker_buy_volume,
                                    status=classify(t.kind,t.price,b),consistent=match,sha256=digest))
    a = a.join(pd.DataFrame(records).set_index("idx"),validate="1:1")
    print(pd.crosstab(a.kind,a.status))
    result = capacity(a)
    print(result.groupby("side").agg(batches=("legs","size"),shortfalls=("shortfall","sum"),
                                      maximum=("participation","max")))
    print(result[result.shortfall][KEY+["side","participation"]].to_string(index=False))
    result.to_csv(OUT/f"{prefix}-capacity.csv",index=False)
    a[~a.status.isin(["market","cross"])].to_csv(OUT/f"{prefix}-exceptions.csv",index=False)
    return result


if __name__=="__main__":
    main()
