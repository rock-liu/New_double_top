"""H06. Test a fixed pre-order liquidity warning without filtering returns."""
import pandas as pd
import numpy as np
from scripts.v41_history import OUT, EARLY, FOUR, store
from scripts.v41_capacity import KEY


def fraction(volume,stamp,peak):
    end = stamp.floor("4h")
    index = pd.date_range(end-6*FOUR,periods=6,freq=FOUR)
    history = volume.reindex(index).to_numpy()
    if not np.isfinite(history).all() or min(history)<=0 or not np.isfinite(peak) or peak<=0:
        raise ValueError("incomplete prior volume")
    return (25/(.035*peak))/(history.sum()/2880)


def warning(early):
    trades = pd.read_csv(OUT/("early-signals.csv" if early else "features-joined.csv"),
                         parse_dates=["entry"],float_precision="round_trip")
    actual = pd.read_csv(OUT/("early-capacity.csv" if early else "capacity.csv"),parse_dates=["entry"])
    if early:
        trades = trades[trades.selected]
    else:
        actual = actual[actual.cohort=="original"]
    observed = actual.groupby(KEY).participation.max().reset_index()
    d = observed.merge(trades[KEY+["peak"]],on=KEY,validate="1:1")
    if len(d)!=(144 if early else 245):
        raise ValueError("coverage changed")
    for sym,g in d.groupby("symbol"):
        bars = (pd.read_parquet(EARLY/f"{sym}.parquet") if early else
                pd.read_parquet(store.CACHE_DIR/sym/"4h.parquet").set_index("ts"))
        for t in g.itertuples():
            d.at[t.Index,"predicted"] = fraction(bars.volume,t.entry,t.peak)
    return d.assign(alarm=d.predicted>.10,shortfall=d.participation>1,
                    sample="early" if early else "later")


def main():
    d = pd.concat([warning(True),warning(False)],ignore_index=True)
    print(d.groupby(["sample","alarm","shortfall"]).size())
    print(d[d.shortfall].to_string(index=False))
    d.to_csv(OUT/"liquidity-warning.csv",index=False)


if __name__=="__main__":
    main()
