"""H76. All-stop chronological stress for the rebuilt delayed portfolio."""
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks
from scripts.v41_after_trigger import STORE, SLICES, audit, collect
from scripts.v41_stop_stress import adjust, breakdown, metrics, reprice, shock, KEY


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    book,_ = allocate(g[g.symbol.isin(roster)],ranks(OUT/"historical-ranks.csv",BEGIN,END),"h51")
    book = book.reset_index(drop=True)
    for k in ("fee","funding","slip"):
        book[k] *= .06*book.peak/book.unit
    np.testing.assert_allclose(reprice(book,book["first"],book.price).r,book.r,atol=1e-10,rtol=1e-10)
    legs = pd.read_csv(OUT/"h75-market-capacity.csv",parse_dates=["entry","stamp"],float_precision="round_trip")
    targets = legs[legs.above_direction]
    sample = legs[legs.reason=="stop"].merge(book[["symbol","entry","stop","be_time"]],on=KEY,validate="1:1")
    if len(legs)!=618 or len(targets)!=2 or len(sample)!=book.reason.eq("stop").sum():
        raise ValueError("incomplete panel")
    STORE.mkdir(parents=True,exist_ok=True)
    SLICES.mkdir(parents=True,exist_ok=True)
    d = pd.DataFrame(collect(sample,audit)).sort_values(["stamp","symbol"])
    if len(d)!=len(sample):
        raise ValueError("incomplete replay")
    check = pd.read_csv(OUT/"h75-post-trigger.csv",parse_dates=["entry","stamp"],float_precision="round_trip")
    cols = KEY+["trade_sha","minute_sha","wait_ms","offset_ms","q60"]
    expected = check[check.reason=="stop"][cols].reset_index(drop=True)
    observed = expected[KEY].merge(d[cols],on=KEY,validate="1:1")
    pd.testing.assert_frame_equal(expected,observed,check_dtype=False,check_exact=True)
    d["adverse"] = adjust(d)
    prices = book.merge(d[KEY+["adverse"]],on=KEY,how="left",validate="1:1")
    stressed = reprice(book,book["first"],prices.adverse.fillna(book.price))
    out=[]
    for policy,b in [("base",book.assign(net=book.r,affected=True)),
                     ("post_stop",stressed),
                     ("joint",shock(stressed.drop(columns="affected"),targets))]:
        for period,start in [("full",BEGIN),("later",CUT)]:
            out.append(dict(policy=policy,period=period,**metrics(b[b.entry>=start],start)))
    result = pd.DataFrame(out)
    result.to_csv(OUT/"h76-impact.csv",index=False)
    d.to_csv(OUT/"h76-stops.csv",index=False)
    coverage = breakdown(d)
    coverage.to_csv(OUT/"h76-coverage.csv",index=False)
    print(coverage.round(4).to_string(index=False))
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

