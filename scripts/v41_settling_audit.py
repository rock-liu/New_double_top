"""Read-only audit of unavailable symbol-blocks after the H51 start."""
import json
import pandas as pd
from scripts.v41_coverage import COLS, DEST, FOUR, inspect_frame, PAPER
from scripts.v41_h51_paper import BASE, BEGIN, OUT
from scripts.v41_paper_grid import load_chain


def main(cutoff):
    end = pd.Timestamp(cutoff)
    expected = pd.date_range(BEGIN, end, freq=FOUR, inclusive="left")
    if expected.empty or expected[-1]+FOUR != end:
        raise ValueError("expected closed H51 blocks")
    roster = sorted(pd.read_csv(BASE/"seed.csv").symbol)
    status = json.loads((DEST/f"{end:%Y%m%d%H}"/"status.json").read_text())
    if len(set(roster)) != 521 or status["errors"] or pd.Timestamp(status["cutoff"]) != end:
        raise ValueError("incomplete parent replay")
    snapshots = load_chain(roster)
    seen, digest, grid = snapshots[-1]
    rows = []
    for symbol in roster:
        bars = pd.read_parquet(PAPER/f"{symbol}.parquet", columns=COLS)
        for stamp in expected:
            if stamp not in bars.index:
                issue = "missing"
            else:
                one = bars.loc[[stamp]]
                issue = "zero_volume" if inspect_frame(one, stamp+FOUR)["zero"] else ""
            if issue:
                rows.append([symbol, stamp, issue, grid.at[symbol,"status"], seen, digest])
    result = pd.DataFrame(rows, columns=["symbol","block_utc","issue","status_observed",
                                         "status_observed_at","status_snapshot_hash"])
    result.to_csv(OUT/f"h60-coverage-{end:%Y%m%d%H}.csv", index=False)
    print(len(expected)*len(roster), "symbol-blocks;", len(result), "unavailable")
    print(result.to_string(index=False))


if __name__ == "__main__":
    import sys
    main(sys.argv[1])

