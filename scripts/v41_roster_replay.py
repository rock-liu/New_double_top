"""H64: rerun H51 allocation on the retrospective forward roster."""
import pandas as pd
from scripts.v41_cohort import signals, allocate, summarize, ranks, BEGIN, CUT, END, OUT
from scripts.v41_h51_paper import BASE


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    if len(roster) != 521:
        raise ValueError("unexpected roster")
    candidates = signals()
    exclusions = ranks(OUT/"historical-ranks.csv", BEGIN, END)
    full, _ = allocate(candidates, exclusions, "h51")
    if len(full) != 379:
        raise ValueError("unexpected reference")
    g = candidates[candidates.symbol.isin(roster)]
    actual, _ = allocate(g, exclusions, "h51")
    double, _ = allocate(g, exclusions, "h51", True)
    known = full.index.intersection(actual.index)
    rows = []
    for name, start in [("full", BEGIN), ("later", CUT)]:
        current = actual[actual.entry >= start]
        new = current[~current.index.isin(known)]
        rows.append(dict(period=name, added=len(new), added_r=new.r.sum(),
                         **summarize(actual,double,start)))
    output = pd.DataFrame(rows)
    output.to_csv(OUT/"h64-roster-replay.csv", index=False)
    print(output.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

