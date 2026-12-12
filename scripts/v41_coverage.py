"""Read-only seed and closed 4h coverage audit. Does not certify minute fills."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scripts.v4_forward import CACHE, LOCK, PAPER, SEED, FOUR
from scripts.v41_forward import BEGIN, DEST, RULES, fingerprint

SOURCE = CACHE/"snapshot-2026121204"
MANIFEST = RULES.parent/"seed-audit.csv"
COLS = ["open","high","low","close","volume","quote_volume"]


def inspect_frame(frame, cutoff):
    idx = frame.index
    if (idx.empty or str(idx.tz) != "UTC" or idx[-1]+FOUR != cutoff
            or not idx.floor("4h").equals(idx) or not idx.is_monotonic_increasing
            or not idx.is_unique):
        raise ValueError("invalid timestamps or stale tail")
    values = frame[COLS].to_numpy(dtype="<f8")
    o,h,l,c,v,q = values.T
    if (not np.isfinite(values).all() or (l<=0).any() or (h<np.maximum(o,c)).any()
            or (l>np.minimum(o,c)).any() or (v<0).any() or (q<0).any()
            or ((v==0)!=(q==0)).any()):
        raise ValueError("invalid OHLCV")
    gaps = int((idx[-1]-idx[0])/FOUR)+1-len(frame)
    breaks = np.flatnonzero((q==0) | idx.to_series().diff().shift(-1).gt(FOUR).to_numpy())
    warm = len(idx)-1-int(breaks[-1]) if len(breaks) else len(idx)
    digest = sha256(idx.as_unit("ns").asi8.astype("<i8").tobytes()+values.tobytes()).hexdigest()
    return dict(rows=len(frame), gaps=gaps, zero=int((q==0).sum()), warm=warm, sha256=digest)


def audit():
    rules = json.loads(RULES.read_text())
    symbols = json.loads(LOCK.read_text())["symbols"]
    if (rules["digest"]!=fingerprint() or len(set(symbols))!=521
            or len(symbols)!=521 or symbols!=json.loads((SOURCE/"universe.json").read_text())):
        raise ValueError("frozen inputs changed")
    cutoff = pd.Timestamp.now(tz="UTC").floor("4h")
    folder = DEST/cutoff.strftime("%Y%m%d%H")
    status = json.loads((folder/"status.json").read_text())
    if (pd.Timestamp(status["cutoff"])!=cutoff or pd.Timestamp(status["begin"])!=BEGIN
            or status["live_orders"] is not False or status["errors"]):
        raise ValueError("paper run incomplete")
    try:
        ledger = pd.read_csv(folder/"paper.csv", parse_dates=["entry","exit"])
    except pd.errors.EmptyDataError:
        ledger = pd.DataFrame(columns=["entry","exit","symbol","reason"])
    if (len(ledger)!=status["executed"] or ledger.reason.ne("open").sum()!=status["closed"]
            or ledger.duplicated(["symbol","entry"]).any() or not ledger.symbol.isin(symbols).all()
            or ledger[["entry","exit","reason"]].isna().any(axis=None)
            or (len(ledger) and ((ledger.entry<BEGIN) | (ledger.entry>=ledger.exit)
                | (ledger.exit>cutoff) | (ledger.reason.eq("open") & ledger.exit.ne(cutoff))).any())):
        raise ValueError("paper ledger inconsistent")
    records, live = [], []
    for sym in symbols:
        seed = pd.read_parquet(SOURCE/f"{sym}.parquet")
        info = inspect_frame(seed, SEED)
        records.append(dict(symbol=sym, **info))
        if cutoff>BEGIN:
            frame = pd.read_parquet(PAPER/f"{sym}.parquet")
            if inspect_frame(frame[frame.index<SEED], SEED)!=info:
                raise ValueError(f"seed drift: {sym}")
            fresh = frame[frame.index>=SEED]
            current = inspect_frame(fresh, cutoff)
            if fresh.index[0]!=SEED or current["gaps"] or current["zero"]:
                raise ValueError(f"incomplete extension: {sym}")
            live.append(dict(symbol=sym, **current))
    table = pd.DataFrame(records).sort_values("symbol").reset_index(drop=True)
    pd.testing.assert_frame_equal(table, pd.read_csv(MANIFEST))
    if live:
        pd.DataFrame(live).to_csv(folder/"coverage.csv", index=False)
    print(dict(seed=len(table), gaps=int(table.gaps.sum()), zero=int(table.zero.sum()),
               warm85=int((table.warm>=85).sum()), extended=len(live), executed=len(ledger)))


if __name__ == "__main__":
    audit()
