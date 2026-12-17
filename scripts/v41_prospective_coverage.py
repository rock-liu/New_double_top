"""H115. Append-only coverage chain for H112, independent of parent portfolio state."""
from hashlib import sha256
import json
from pathlib import Path
import pandas as pd
from scripts.v41_data_roster import LOCK, OUT, build, digest, write_once
from scripts.v41_coverage import PAPER, FOUR, COLS, inspect_frame

HOME = OUT/"h115-coverage"


def root(rows):
    return sha256(json.dumps(rows, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def audit(frames, seed, end):
    if not frames or seed > end or any(t != t.floor("4h") for t in (seed,end)):
        raise ValueError("invalid coverage interval")
    prefix, cold = {}, {}
    blocks = {t:{} for t in pd.date_range(seed,end,freq=FOUR)[:-1]}
    for sym, frame in frames.items():
        first = frame.loc[frame.index<seed]
        info = inspect_frame(first,seed)
        prefix[sym] = info["sha256"]
        if info["warm"]<86:
            cold[sym] = info["warm"]
        tail = frame.loc[(frame.index>=seed)&(frame.index<end)]
        if list(tail.index)!=list(blocks):
            raise ValueError(f"missing or duplicate 4h bar {sym}")
        for stamp in blocks:
            bar = inspect_frame(tail.loc[[stamp]],stamp+FOUR)
            blocks[stamp][sym] = (bar["sha256"],bar["zero"])
    return root(prefix), cold, blocks


def record(stamp, launch, data, prev):
    return dict(start=str(stamp), cutoff=str(stamp+FOUR), previous=prev,
                kind="warmup" if stamp<launch else "data", count=len(data),
                zero=sorted(s for s,(_,z) in data.items() if z), bars=root(data),
                strategy_credit=False, live_orders=False)


def reconcile(folder, blocks, launch, previous):
    files = sorted(folder.glob("block-*.json"))
    planned = [folder/f"block-{t:%Y%m%d%H}.json" for t in blocks]
    if files!=planned[:len(files)]:
        raise ValueError("broken chain or future record")
    problems = []
    for (stamp,data),path in zip(blocks.items(),planned):
        row = record(stamp,launch,data,previous)
        if path.exists():
            if json.loads(path.read_text())!=row:
                raise ValueError("changed coverage record")
        else:
            write_once(path,row)
        previous = digest(path)
        problems.extend((stamp,s) for s in row["zero"])
    if problems:
        raise ValueError(f"zero volume: {problems[:10]}")


def main():
    now = pd.Timestamp.now(tz="UTC")
    manifest = json.loads(LOCK.read_text())
    at = pd.Timestamp(manifest["observed"])
    if at>now or build(at,manifest["inputs_commit"])!=manifest:
        raise ValueError("roster changed")
    launch = pd.Timestamp(manifest["earliest_block"])
    seed, end = launch-FOUR, now.floor("4h")
    HOME.mkdir(exist_ok=True)
    path = HOME/"seed.json"
    if not path.exists() and (end!=seed or list(HOME.glob("block-*.json"))):
        raise ValueError("late or missing seed")
    frames = {s:pd.read_parquet(PAPER/f"{s}.parquet",columns=COLS) for s in manifest["symbols"]}
    prefix,cold,blocks = audit(frames,seed,end)
    expected = dict(roster=digest(LOCK), cutoff=str(seed), bars=prefix, cold=cold,
                    count=len(frames), strategy_credit=False, live_orders=False,
                    code={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name("v41_coverage.py"))})
    if not path.exists():
        if pd.Timestamp.now(tz="UTC")>=launch:
            raise ValueError("late freeze")
        write_once(path,expected)
    if json.loads(path.read_text())!=expected:
        raise ValueError("changed warmup or audit code")
    reconcile(HOME,blocks,launch,digest(path))
    print(end,len(frames),"symbols",len(cold),"cold",sum(t>=launch for t in blocks),"data blocks")


if __name__=="__main__":
    main()
