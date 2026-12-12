"""E05: hindsight-only cardinality bound. Never select trades for execution."""
import pandas as pd
from scripts.v41_reserve import CACHE, OUT, TABLE, universe


def maximum(intervals, slots):
    # At each overflow, retaining the earliest ends leaves the most future room.
    active = []
    dropped = 0
    for start,end in sorted(intervals):
        if end<=start:
            raise ValueError("nonpositive lifetime")
        active = [e for e in active if e>start]
        active.append(end)
        if len(active)>slots:
            active.remove(max(active))
            dropped += 1
    return len(intervals)-dropped


def main():
    rows = []
    for model in ["control","strict"]:
        orders = pd.read_parquet(CACHE/f"{model}-orders.parquet",columns=["symbol","placed"])
        trades = pd.read_parquet(CACHE/f"{model}-fills.parquet",columns=["symbol","placed","entry","exit"])
        d = trades.merge(orders,on=["symbol","placed"],validate="1:1")
        assert len(d)==374 and (d.placed<=d.entry).all()
        for col in ("entry","placed"):
            g = d[[universe.base_asset(r.symbol) not in universe.excluded_bases(getattr(r,col),TABLE)
                   for r in d.itertuples()]].sort_values(col)
            assert not (g.groupby("symbol").exit.shift()>g[col]).any()
            bound = maximum(list(zip(g[col],g.exit)),10)
            rows.append(dict(model=model,start=col,candidates=len(d),eligible=len(g),
                             excluded=len(d)-len(g),overlap_loss=len(g)-bound,
                             upper_bound=bound,shortfall=max(0,300-bound)))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT/"capacity-bound.csv",index=False)


if __name__=="__main__":
    main()
