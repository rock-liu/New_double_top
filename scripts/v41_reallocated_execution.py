"""H66. Check reallocated H64 sizes against reconciled minute and stop data."""
import numpy as np
import pandas as pd
from scripts.v41_roster_replay import BASE, BEGIN, END, OUT, allocate, ranks, signals
from scripts.v41_after_trigger import audit, collect
from scripts.v41_stop_stress import adjust, reprice, shock, metrics, CUT, KEY


def load(name):
    return pd.read_csv(OUT/name, parse_dates=["entry","stamp"], float_precision="round_trip")


def main(reduced=False):
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = signals()
    pool = g[g.symbol.isin(roster)]
    reduced_risk = ()
    if reduced:
        from dtbacktest.v4 import CFG
        bp = pool.slip*pool.unit/(pool["first"]+pool.price)*10000
        tier = bp.round().astype(int)
        np.testing.assert_allclose(bp,tier,atol=1e-10,rtol=0)
        reduced_risk = pool.index[tier==CFG.slip_small_bp]
    book, _ = allocate(pool, ranks(OUT/"historical-ranks.csv", BEGIN, END), "h51",
                       reduced_risk=reduced_risk)
    d = book.reset_index(drop=True)
    sources = pd.concat([load("h51-market-capacity.csv"),load("h65-market-capacity.csv")])
    legs = d[KEY+["risk","unit","stop","be_time"]].merge(
        sources.drop(columns=["quantity","ratio","above_direction","above_total"]), on=KEY, validate="1:m")
    if len(d)!=311 or not legs.groupby(KEY).side.agg(set).map(lambda s:s=={"buy","sell"}).all() or len(legs)!=622:
        raise ValueError("missing capacity references")
    legs["quantity"] = legs.risk/legs.unit
    legs["ratio"] = legs.quantity/legs.reference
    legs["above_direction"] = legs.quantity>legs.reference
    legs["above_total"] = legs.quantity>legs.volume
    stops = pd.DataFrame(collect(legs[legs.reason=="stop"],audit))
    stops["adverse"] = adjust(stops)
    panel = d.merge(stops[KEY+["adverse"]],on=KEY,how="left",validate="1:1")
    if not panel.adverse.notna().eq(panel.reason.eq("stop")).all():
        raise ValueError("missing stops")
    stressed = reprice(d,d["first"],panel.adverse.fillna(panel.price))
    targets = legs[legs.above_direction]
    combined = shock(stressed.drop(columns="affected"),targets)
    rows = []
    for name,b in [("post_stop",stressed),("joint",combined)]:
        for period,start in [("full",BEGIN),("later",CUT)]:
            stats = metrics(b[b.entry>=start],start)
            rows.append(dict(policy=name,period=period,**stats))
    result = pd.DataFrame(rows)
    prefix = "h69" if reduced else "h66"
    result.to_csv(OUT/f"{prefix}-impact.csv",index=False)
    targets.to_csv(OUT/f"{prefix}-size-exceptions.csv",index=False)
    print("legs",len(legs),"stops",len(stops),"direction",len(targets),"total",int(legs.above_total.sum()))
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reduced", action="store_true")
    main(parser.parse_args().reduced)

