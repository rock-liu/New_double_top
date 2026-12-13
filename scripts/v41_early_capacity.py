"""H04. Compare early selected execution sizes with directional minute volumes."""
from hashlib import sha256
import pandas as pd
import numpy as np
from scripts.v41_replication import OUT, reserve, universe
from scripts.v41_early_minutes import RAW, store
from scripts.v41_prints import classify, legs, daily, download
from scripts.v41_capacity import capacity, KEY


def main():
    events = pd.read_csv(OUT/"early-signals.csv",float_precision="round_trip",
                         parse_dates=["entry","exit","placed","second"])
    table = universe.top_mcap_by_quarter(universe.load_mcap_table(OUT/"early-top20.csv"))
    book,_ = reserve(events[events.shrunk],table=table)
    if set(book.index)!=set(events.index[events.selected]):
        raise ValueError("allocation mismatch")
    closed = book[book.reason!="open"]
    download(closed)
    a = pd.DataFrame(legs(closed),columns=["symbol","entry","kind","stamp","price"])
    a = a.merge(closed[KEY+["risk","peak","second"]],on=KEY,validate="m:1")
    records = []
    for (sym,month),group in a.groupby(["symbol",a.stamp.dt.strftime("%Y-%m")]):
        path = RAW/f"{sym}-1m-{month}.zip"
        data = path.read_bytes()
        if sha256(data).hexdigest()!=path.with_suffix(".sha").read_text():
            raise ValueError(path.name)
        frame = store._parse_zip(data)
        frame.index = pd.to_datetime(frame.open_time,unit="ms",utc=True)
        cols = store.OUT_COLS+["count","taker_buy_volume"]
        for day,subset in group.groupby(group.stamp.dt.date):
            check,digest = daily(sym,day)
            for t in subset.itertuples():
                b = frame.loc[t.stamp]
                match = np.allclose(b[cols].astype(float),check.loc[t.stamp,cols].astype(float),
                                    rtol=1e-12,atol=0)
                records.append(dict(idx=t.Index,volume=b.volume,taker_buy=b.taker_buy_volume,
                                    status=classify(t.kind,t.price,b),consistent=match,sha256=digest))
    a = a.join(pd.DataFrame(records).set_index("idx"),validate="1:1")
    print(pd.crosstab(a.kind,a.status))
    a.to_csv(OUT/"early-legs.csv",index=False)
    result = capacity(a)
    print(result.groupby("side").agg(batches=("legs","size"),shortfalls=("shortfall","sum"),
                                      maximum=("participation","max")))
    result.to_csv(OUT/"early-capacity.csv",index=False)


if __name__=="__main__":
    main()
