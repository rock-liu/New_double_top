"""Frozen, read-only paper cohort. No order, user account or messaging APIs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import time
import pandas as pd
from dtbacktest.v4 import FOUR, Market, PLANS
from scripts.v4_data import CACHE, OUT, ROOT, recent
from scripts.v4_replay import Loader, tradable
from scripts.v4_report import summarize

SEED = pd.Timestamp("2026-12-12 04:00",tz="UTC")
START = SEED+FOUR
PAPER = ROOT/"out/v4-paper"
LOCK = OUT/"forward.json"


def digest():
    h = sha256()
    for f in ("VERSION","dtbacktest/v4.py","dtbacktest/indicators.py","dtbacktest/signals.py",
              "dtbacktest/config.py","dtbacktest/universe.py","data/mcap_top20.csv",
              "scripts/v4_report.py","scripts/v4_data.py","scripts/v4_replay.py","scripts/v4_forward.py"):
        h.update((ROOT/f).read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def freeze():
    if LOCK.exists():
        raise ValueError("existing lock")
    folder = CACHE/"snapshot-2026121204"
    pool = json.loads((folder/"universe.json").read_text())
    assert len(pool)==521
    lock = dict(start=str(START),variant="primary",sha256=digest(),symbols=pool)
    LOCK.write_text(json.dumps(lock,indent=2),encoding="utf8")


def extend(sym,seed,cutoff):
    path = PAPER/f"{sym}.parquet"
    source = path if path.exists() else seed/(sym+".parquet")
    if not source.exists():
        recent(sym,"4h",SEED,499).to_parquet(source)
    frame = pd.read_parquet(source)
    cursor = frame.index[-1]+FOUR
    while cursor<cutoff:
        edge = min(cutoff,cursor+499*FOUR)
        time.sleep(.55)
        fresh = recent(sym,"4h",edge,int((edge-cursor)/FOUR))
        if fresh.empty or fresh.index[0]!=cursor or fresh.index[-1]+FOUR!=edge:
            raise ValueError("incomplete public series")
        if not fresh.index.to_series().diff().dropna().eq(FOUR).all():
            raise ValueError("data gap")
        frame = pd.concat([frame,fresh])
        cursor = edge
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp)
    tmp.replace(path)
    return frame[frame.index<cutoff]


def check(history, forward, elapsed, complete):
    return dict(history_n=history["n"]>=300,forward_n=forward.get("n",0)>=100,
                three_months=bool(elapsed),data_complete=complete,
                **{f"{label}_{metric}":bool(test(row.get(metric,float("nan"))))
                   for label,row in [("history",history),("forward",forward)]
                   for metric,test in [("mean",lambda v:v>=.15),("lo",lambda v:v>0),
                                       ("dd_minute",lambda v:v<=.25),("stress_mean",lambda v:v>0),
                                       ("mc25",lambda v:v<.01)]})


def run():
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    if digest()!=lock["sha256"] or lock["start"]!=str(START) or lock["variant"]!="primary":
        raise ValueError("Frozen paper rules changed")
    cutoff = pd.Timestamp.now(tz="UTC").floor("4h")
    PAPER.mkdir(exist_ok=True,parents=True)
    seed = CACHE/"snapshot-2026121204"
    seed.mkdir(exist_ok=True,parents=True)
    run_dir = PAPER/cutoff.strftime("%Y%m%d%H")
    run_dir.mkdir(exist_ok=True)
    rows,errors = [],[]
    if cutoff>START:
        def collect(sym):
            try:
                data = extend(sym,seed,cutoff)
                market_loader = Loader(sym,cutoff)
                events = []
                for bars in tradable([data]):
                    if len(bars)<86:
                        continue
                    for r in Market(bars,market_loader).run(PLANS["primary"]):
                        if r.get("entry",SEED)>=START:
                            events.append(dict(r,symbol=sym))
                return events,None
            except Exception as exc:
                return [],[sym,str(exc)]
        with ThreadPoolExecutor(3) as pool:
            for events,error in pool.map(collect,lock["symbols"]):
                rows.extend(events)
                if error:
                    errors.append(error)
    forward = dict(n=0)
    frame = pd.DataFrame(rows)
    frame.drop(columns="path",errors="ignore").to_csv(run_dir/"signals.csv",index=False)
    if "exit" in frame:
        forward,ledger = summarize(frame[frame.exit.notna()],START,cutoff)
        ledger.drop(columns="path",errors="ignore").to_csv(run_dir/"ledger.csv",index=False)
    history = pd.read_csv(OUT/"summary-history.csv").set_index("version").loc["primary"].to_dict()
    coverage = pd.read_csv(OUT/"coverage-history.csv")
    checks = check(history,forward,cutoff>=START+pd.DateOffset(months=3),
                   not errors and coverage.error.isna().all())
    status = dict(as_of=str(cutoff),start=str(START),forward=forward,errors=errors,
                  checks=checks,manual_review=all(checks.values()),live_orders=False)
    status["forward"] = {k:None if pd.isna(v) else v for k,v in forward.items()}
    text = json.dumps(status,indent=2,default=lambda x:x.item(),allow_nan=False)
    (run_dir/"status.json").write_text(text,encoding="utf8")
    print(text,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true",help="refresh every four hours")
    args = parser.parse_args()
    while True:
        run()
        if not args.watch:
            break
        now = pd.Timestamp.now(tz="UTC")
        time.sleep((now.floor("4h")+FOUR-now).total_seconds()+60)
