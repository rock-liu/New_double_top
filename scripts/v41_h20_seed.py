"""Freeze input prefixes for paper research. Never modify the parent cache."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scripts.v41_continuous import inventory,history,OUT,CACHE,CUT,EarlyLoader,Loader
from scripts.v41_coverage import inspect_frame,COLS,PAPER,LOCK,FOUR,RULES,fingerprint,SEED,MANIFEST
from scripts.v41_checkpoint import verify_previous
from scripts.v41_replay_orders import generate

SEED_AT = pd.Timestamp("2026-12-13 12:00",tz="UTC")
BEGIN = SEED_AT+FOUR
BASE = OUT/"h20-paper"
INPUTS = CACHE/"h20-seed"


def prepare(job):
    symbol,task,seed_hash = job
    path = INPUTS/f"{symbol}.parquet"
    tail = pd.read_parquet(PAPER/f"{symbol}.parquet")
    tail = tail.loc[tail.index<SEED_AT,COLS]
    if inspect_frame(tail[tail.index<SEED],SEED)["sha256"]!=seed_hash:
        raise ValueError(f"original seed changed {symbol}")
    audit = inspect_frame(tail,SEED_AT)
    if audit["gaps"] or audit["zero"]:
        raise ValueError("gap in original seed")
    data = tail
    if task is not None:
        original = history(task)
        idx = original.index.intersection(tail.index)
        if idx.empty or not np.allclose(original.loc[idx],tail.loc[idx],rtol=1e-10,atol=0):
            raise ValueError(f"warmup conflict {symbol}")
        data = pd.concat([original[original.index<tail.index[0]],tail],verify_integrity=True)
    info = inspect_frame(data,SEED_AT)
    data.to_parquet(path)
    return dict(symbol=symbol,extended=task is not None,**info)


def hydrate():
    BASE.mkdir(exist_ok=True)
    INPUTS.mkdir(exist_ok=True,parents=True)
    if fingerprint()!=json.loads(RULES.read_text())["digest"]:
        raise ValueError("parent code drift")
    verify_previous(OUT/"checkpoints"/"2026121312.json")
    jobs = {j[0]:j for j in inventory()}
    seed = pd.read_csv(MANIFEST).set_index("symbol").sha256
    symbols = sorted(json.loads(LOCK.read_text())["symbols"])
    if len(set(symbols))!=521 or symbols!=sorted(seed.index):
        raise ValueError("wrong roster")
    with ThreadPoolExecutor(4) as pool:
        table = pd.DataFrame(pool.map(prepare,[(s,jobs.get(s),seed[s]) for s in symbols]))
    path = BASE/"seed.csv"
    if path.exists():
        pd.testing.assert_frame_equal(table,pd.read_csv(path))
    else:
        table.to_csv(path,index=False,mode="x")
    print("seed",len(table),"extended",table.extended.sum(),"bars",table.rows.sum())


def collect(job):
    record,cutoff,previous = job
    s = record.symbol
    seed = pd.read_parquet(INPUTS/f"{s}.parquet")
    if inspect_frame(seed,SEED_AT)["sha256"]!=record.sha256:
        raise ValueError(f"seed hash {s}")
    fresh = pd.read_parquet(PAPER/f"{s}.parquet")
    bars = pd.concat([seed,fresh.loc[(fresh.index>=SEED_AT)&(fresh.index<cutoff),COLS]])
    current = inspect_frame(bars,cutoff)
    if current["gaps"]!=record.gaps or current["zero"]!=record.zero:
        raise ValueError(f"incomplete extension {s}")
    prefix = inspect_frame(bars[bars.index<previous],previous)
    early,late = EarlyLoader(s),Loader(s,cutoff)
    minutes,prior = sha256(),sha256()
    def load(ts):
        if ts>=cutoff:
            raise ValueError("post-cutoff read")
        values,rates = (early if ts<CUT else late)(ts)
        fee = np.array([rates.get(i,0.) for i in range(240)],dtype="<f8")
        if not np.isfinite(fee).all():
            raise ValueError("invalid funding")
        chunk = str(ts).encode()+values.astype("<f8").tobytes()+fee.tobytes()
        minutes.update(chunk)
        if ts<previous:
            prior.update(chunk)
        return values,rates
    orders,events = generate(s,bars,load,min(cutoff,BEGIN),True,preview=True)
    return (s,current["sha256"],minutes.hexdigest(),prefix["sha256"],prior.hexdigest(),
            [o for o in orders if o[1]>=BEGIN],[r for r in events if r["placed"]>=BEGIN])


if __name__=="__main__":
    hydrate()
