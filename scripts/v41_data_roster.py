"""H112. Freeze an independent prospective data roster, without strategy credit."""
from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
from scripts.v41_roster_preflight import check, SEEDS, OUT, load_chain
from scripts.v41_h51_paper import digest, write_once

LOCK = OUT/"h112-data-roster.json"
EVENTS = OUT/"h61-delisting.csv"


def build(at, revision):
    launch = at.floor("4h")+pd.Timedelta(hours=4)
    roster = sorted(pd.read_csv(SEEDS).symbol)
    history = [x for x in load_chain(roster) if x[0]<=at]
    events = pd.read_csv(EVENTS,parse_dates=["public_by","entry_cutoff"])
    grid = check(launch, history, events[events.public_by<=at])
    pool = sorted(grid.index[grid.eligible])
    if len(set(roster))!=521 or not pool or history[-1][0]<at-pd.Timedelta(hours=1):
        raise ValueError("missing roster or stale capture")
    return dict(observed=str(at), earliest_block=str(launch), inputs_commit=revision,
                grid=history[-1][1], seed=digest(SEEDS), events=digest(EVENTS),
                code={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name(
                    "v41_roster_preflight.py"),Path(__file__).with_name("v41_paper_grid.py"))},
                symbols=pool, excluded=sorted(set(roster)-set(pool)),
                strategy_credit=False, live_orders=False)


def main():
    now = pd.Timestamp.now(tz="UTC")
    if sys.argv[1:]==["--freeze"]:
        revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        data = build(now, revision)
        if pd.Timestamp.now(tz="UTC")>=pd.Timestamp(data["earliest_block"]):
            raise ValueError("boundary passed")
        write_once(LOCK,data)
    elif sys.argv[1:]:
        raise ValueError("unsupported operation")
    saved = json.loads(LOCK.read_text())
    at = pd.Timestamp(saved["observed"])
    if at>now or saved!=build(at,saved["inputs_commit"]):
        raise ValueError("invalid prospective record")
    print(saved["earliest_block"],len(saved["symbols"]),saved["excluded"])


if __name__=="__main__":
    main()
