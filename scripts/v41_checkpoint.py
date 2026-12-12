"""Persist one compact paper checkpoint after auditing new and prior 4H bars."""
from hashlib import sha256
import json
import pandas as pd
from scripts.v41_coverage import audit, inspect_frame, BEGIN, FOUR, DEST, RULES, SEED, PAPER


def root(table):
    if not table.symbol.is_unique:
        raise ValueError("duplicate symbol")
    text = table.sort_values("symbol")[["symbol","sha256"]].to_csv(index=False,lineterminator="\n")
    return sha256(text.encode()).hexdigest()


def verify_previous(path):
    record = json.loads(path.read_text())
    cutoff = pd.Timestamp(record["cutoff"])
    folder = DEST/cutoff.strftime("%Y%m%d%H")
    previous = pd.read_csv(folder/"coverage.csv")
    if sha256((folder/"paper.csv").read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=record["ledger_digest"]:
        raise ValueError("previous ledger changed")
    if len(previous)!=521 or root(previous)!=record["price_digest"]:
        raise ValueError("previous coverage changed")
    for t in previous.itertuples():
        frame = pd.read_parquet(PAPER/f"{t.symbol}.parquet")
        prefix = frame[(frame.index>=SEED)&(frame.index<cutoff)]
        if inspect_frame(prefix,cutoff)["sha256"]!=t.sha256:
            raise ValueError(f"paper history changed: {t.symbol}")


def main():
    cutoff = pd.Timestamp.now(tz="UTC").floor("4h")
    if cutoff<=BEGIN:
        raise ValueError("no complete paper bar")
    dest = RULES.parent/"checkpoints"
    dest.mkdir(exist_ok=True)
    paths = sorted(dest.glob("*.json"))
    if paths:
        verify_previous(paths[-1])
    audit()
    folder = DEST/cutoff.strftime("%Y%m%d%H")
    status = json.loads((folder/"status.json").read_text())
    coverage = pd.read_csv(folder/"coverage.csv")
    if len(coverage)!=521 or pd.Timestamp(status["cutoff"])!=cutoff:
        raise ValueError("insufficient coverage")
    previous = pd.Timestamp(json.loads(paths[-1].read_text())["cutoff"]) if paths else BEGIN
    if previous>cutoff:
        raise ValueError("out of order")
    data = dict(**status,symbols=len(coverage),paper_blocks=int((cutoff-BEGIN)/FOUR),
                price_digest=root(coverage),strategy_digest=json.loads(RULES.read_text())["digest"],
                ledger_digest=sha256((folder/"paper.csv").read_bytes().replace(b"\r\n",b"\n")).hexdigest())
    target = dest/(folder.name+".json")
    if target.exists():
        existing = json.loads(target.read_text())
        if any(existing[k]!=v for k,v in data.items()):
            raise ValueError("checkpoint changed")
    else:
        data.update(reviewed_at=str(pd.Timestamp.now(tz="UTC")),new_blocks=int((cutoff-previous)/FOUR))
        with target.open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    print(target)


if __name__=="__main__":
    main()
