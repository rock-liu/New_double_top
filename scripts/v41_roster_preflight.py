"""H96. Read-only launch roster preflight against observed public restrictions."""
import argparse
import pandas as pd
from scripts.v41_paper_grid import SEEDS, OUT, load_chain


def check(launch, history, events):
    if launch.tzinfo is None or launch != launch.floor("4h"):
        raise ValueError("launch must be a timezone-aware 4h boundary")
    available = [row for row in history if pd.Timedelta(0)<launch-row[0]<=pd.Timedelta(days=1)]
    if not available:
        raise ValueError("no fresh snapshot before launch")
    observed, digest, grid = available[-1]
    known = events[(events.public_by<launch)&(events.entry_cutoff<=launch)]
    reasons = pd.DataFrame(dict(status=grid.status, control=grid.control, observed=observed, snapshot=digest,
                                announced_stop=grid.index.isin(known.symbol)))
    reasons["eligible"] = (grid.status.eq("TRADING") & grid.contract.eq("PERPETUAL")
        & grid.quote.eq("USDT") & grid.market.eq("1") & grid.control.eq("NONE")
        & ~reasons.announced_stop)
    return reasons


def main(launch):
    roster = sorted(pd.read_csv(SEEDS).symbol)
    events = pd.read_csv(OUT/"h61-delisting.csv",parse_dates=["public_by","entry_cutoff"])
    result = check(pd.Timestamp(launch),load_chain(roster),events)
    result.loc[~result.eligible].to_csv(OUT/"h96-preflight.csv")
    print("inspected",len(result),"ineligible",int((~result.eligible).sum()))
    print(result.loc[~result.eligible].to_string())


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("launch")
    main(parser.parse_args().launch)

