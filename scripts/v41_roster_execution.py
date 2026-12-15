"""H65. Public minute and trade reconciliation for orders added in H64."""
import pandas as pd
from scripts.v41_roster_replay import BASE, BEGIN, END, OUT, allocate, ranks, signals
from scripts.v41_market_capacity import inspect
from scripts.v41_after_trigger import STORE, SLICES, audit, collect


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = signals()
    table = ranks(OUT/"historical-ranks.csv", BEGIN, END)
    full, _ = allocate(g, table, "h51")
    restricted, _ = allocate(g[g.symbol.isin(roster)], table, "h51")
    added = restricted[~restricted.index.isin(full.index)]
    if len(added) != 5:
        raise ValueError("unexpected added orders")
    inspect(added, "h65")
    legs = pd.read_csv(OUT/"h65-market-capacity.csv", parse_dates=["entry","stamp"],
                       float_precision="round_trip")
    legs = legs.merge(added[["symbol","entry","stop","be_time"]], on=["symbol","entry"],
                      how="left", validate="m:1")
    STORE.mkdir(parents=True, exist_ok=True)
    SLICES.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(collect(legs, audit)).sort_values(["stamp","symbol"])
    if len(result) != 10:
        raise ValueError("incomplete legs")
    result.to_csv(OUT/"h65-post-trigger.csv", index=False)
    print(result[["symbol","side","reason","quantity","q1","q10","q60","remaining","wait_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()

