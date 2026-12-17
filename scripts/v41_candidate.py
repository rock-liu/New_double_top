"""Pin the paper research candidate separately from any future activation."""
from pathlib import Path
import json
import sys
import pandas as pd
from scripts.v41_data_roster import LOCK, OUT, build, digest, write_once
from scripts.v41_lot_stress import rules

ROOT = OUT.parent.parent
HOME = OUT/"h125-paper"
SPEC = HOME/"candidate.json"
BASELINE = "819d61d2eeac598457f3fc181dd8f90321122b96"


def manifest(at):
    roster = json.loads(LOCK.read_text())
    observed = pd.Timestamp(roster["observed"])
    if not observed<=at or build(observed,roster["inputs_commit"])!=roster or len(rules())!=516:
        raise ValueError("invalid inputs")
    report = pd.read_csv(OUT/"h124-lot-risk.csv")
    d = report[report.adverse & report.period.eq("full")].set_index("double")
    if len(d)!=2 or not d.index.is_unique:
        raise ValueError("invalid history")
    x = d.iloc[d.index.get_loc(False)]
    y = d.iloc[d.index.get_loc(True)]
    if not (x.n>=300 and x["mean"]>=.15 and x.lo>0 and x.dd<=.25 and
            y["mean"]>0 and x.mc25<.01 and x.mtm25<.01):
        raise ValueError("historical numeric screen failed")
    names = ("wait_clock trigger reserve cross wait_rebuilt joint_book after_trigger "
             "settlement delayed partial lot_stress lot_risk quarters h20 h20_paper "
             "prospective_coverage data_roster paper_grid roster_preflight").split()
    paths = [ROOT/"scripts"/f"v41_{name}.py" for name in names]
    paths += [ROOT/"dtbacktest"/f"{name}.py" for name in ("v4","signals","indicators","config","universe")]
    paths += [ROOT/"docs"/"h125-paper.md",ROOT/"docs"/"v4-protocol.md",LOCK,
              OUT/"h115-coverage"/"seed.json",OUT/"h124-lot-risk.csv",OUT/"historical-ranks.csv",
              Path(__file__).resolve()]
    return dict(candidate="H125",baseline=BASELINE,registered=str(at),live_orders=False,
                activation_required=True,history_audit="pending",adverse=True,lot=True,
                files={p.relative_to(ROOT).as_posix():digest(p) for p in paths})


def verify():
    data = json.loads(SPEC.read_text())
    at = pd.Timestamp(data["registered"])
    if at>pd.Timestamp.now(tz="UTC") or data!=manifest(at):
        raise ValueError("candidate changed")
    return data


if __name__=="__main__":
    if sys.argv[1:]==["--register"]:
        payload = manifest(pd.Timestamp.now(tz="UTC"))
        HOME.mkdir(exist_ok=True)
        write_once(SPEC,payload)
    print(verify()["registered"],digest(SPEC))
