"""Append-only simulation. Uses only verified public bars, never an exchange account."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import sys
import pandas as pd
from scripts.v41_h20_seed import SEED_AT, BEGIN, BASE, OUT, FOUR, collect, fingerprint
from scripts.v41_checkpoint import verify_previous
from scripts.v41_quarters import snapshot
from scripts.v41_h20 import ranks
from scripts.v41_replay_orders import combine
from scripts.v41_reserve import reserve, store

LOCKFILE = BASE/"arm.json"
RECORDS = BASE/"records"
RANKS = OUT/"historical-ranks.csv"


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def rules():
    extra = ["scripts/v41_"+name+".py" for name in (
        "reserve","replay_orders","cross","h20","h20_seed","h20_paper",
        "coverage","checkpoint","early_minutes","quarters","continuous","execution_sensitivity",
        "metrics","archives","replication","history","daily_gaps")]
    paths = [store.ROOT/p for p in extra+["dtbacktest/store.py"]]
    paths.extend([RANKS,BASE/"seed.csv",OUT/"h20-results.csv",OUT/"h20-book.csv"])
    return dict(arm="H20",begin=str(BEGIN),seed_at=str(SEED_AT),parent=fingerprint(),
                files={p.relative_to(store.ROOT).as_posix():digest(p) for p in paths},
                strict_sell=True,live_orders=False)


def freeze():
    if pd.Timestamp.now(tz="UTC")>=BEGIN:
        raise ValueError("paper start passed")
    seed = pd.read_csv(BASE/"seed.csv")
    if len(seed)!=521 or seed.symbol.nunique()!=521:
        raise ValueError("incomplete seed")
    checkpoint = OUT/"checkpoints"/f"{SEED_AT:%Y%m%d%H}.json"
    verify_previous(checkpoint)
    content = rules()
    with ThreadPoolExecutor(4) as pool:
        data = []
        for row in pool.map(collect,[(r,SEED_AT,SEED_AT) for r in seed.itertuples()]):
            if row[1:3]!=row[3:5] or row[5] or row[6]:
                raise ValueError("nonempty seed book or replay mismatch")
            data.append(row[:3])
    content["warmup"] = root(data)
    content["checkpoint"] = digest(checkpoint)
    content["created_at"] = str(pd.Timestamp.now(tz="UTC"))
    if pd.Timestamp(content["created_at"])>=BEGIN or LOCKFILE.exists():
        raise ValueError("late or duplicate freeze")
    with LOCKFILE.open("x",encoding="utf8") as file:
        json.dump(content,file,indent=2,sort_keys=True)
        file.write("\n")
    print(LOCKFILE)


def verify_rules():
    lock = json.loads(LOCKFILE.read_text())
    warmup = lock.pop("warmup")
    if lock.pop("checkpoint")!=digest(OUT/"checkpoints"/f"{SEED_AT:%Y%m%d%H}.json"):
        raise ValueError("parent seed changed")
    if pd.Timestamp(lock.pop("created_at"))>=BEGIN or rules()!=lock:
        raise ValueError("frozen H20 rules or inputs changed")
    return warmup


def exclusions(end):
    paths = []
    first = pd.Timestamp("2027-01-01",tz="UTC")
    for q in pd.date_range(first,end-pd.Timedelta(days=1),freq="QS"):
        path = BASE/f"ranks-{q:%Y%m%d}.csv"
        if not path.exists():
            pd.DataFrame(snapshot(q)).to_csv(path,index=False,mode="x")
        paths.append(path)
    table = ranks(RANKS,BEGIN,max(BEGIN,end),paths)
    return table,{p.name:digest(p) for p in paths}


def root(rows):
    return sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def portfolio(d,table,stress=False):
    if d.empty:
        return [],[],[],[]
    risk = {}
    closed,ids = reserve(d,stress,table,size_cap=True,commitments=risk)
    orders,entries,opened = [],[],[]
    for idx in ids:
        row = d.loc[idx]
        orders.append(dict(at=str(row.placed),symbol=row.symbol,limit=float(row.limit),
                           risk=float(risk[idx]),cap=float(row.cap)))
        if pd.notna(row.entry):
            entries.append(dict(at=str(row.entry),symbol=row.symbol,first=float(row["first"])))
            if pd.isna(row.exit):
                if row.reason!="open":
                    raise ValueError("position without exit")
                opened.append(dict(symbol=row.symbol,entry=str(row.entry),avg=float(row.avg),
                                   fraction=float(row.qty),stop=float(row.stop),pending=bool(row.pending),
                                   risk=float(risk[idx]),mark_r=float(row.unrealized)))
    settled = [dict(symbol=t.symbol,entry=str(t.entry),exit=str(t.exit),reason=t.reason,
                    risk=float(t.risk),net_r=float(t.net),pnl=float(t.risk*t.net),balance=float(t.balance))
               for t in closed.itertuples()]
    return orders,entries,settled,opened


def ledgers(d,table):
    books = {}
    for label in ("normal","double"):
        plans,entries,settled,opened = portfolio(d,table,label=="double")
        books[label] = dict(plans=plans,entries=entries,settled=settled,opened=opened)
    return books


def verify_prefix(previous,books,data_hash,extensions):
    if previous["inputs"]!=data_hash or previous["lock"]!=digest(LOCKFILE):
        raise ValueError("past market data or lock drift")
    if any(extensions.get(k)!=v for k,v in previous["quarters"].items()):
        raise ValueError("prior rank snapshot changed")
    end = pd.Timestamp(previous["cutoff"])
    for label,ledger in books.items():
        for field in ("plans","entries","settled"):
            items = ledger[field]
            def in_prefix(row):
                if field=="settled":
                    return pd.Timestamp(row["exit"])<=end
                stamp = pd.Timestamp(row["at"])
                return stamp<=end if field=="plans" else stamp<end
            if [r for r in items if in_prefix(r)]!=previous["books"][label][field]:
                raise ValueError(f"paper prefix changed: {label}/{field}")


def validate_chain(paths,warmup):
    prior = None
    latest = None
    for path in paths:
        row = json.loads(path.read_text())
        cutoff = pd.Timestamp(row["cutoff"])
        if (row["previous"]!=prior or row["lock"]!=digest(LOCKFILE)
                or row["parent"]!=digest(OUT/"checkpoints"/path.name)
                or row["live_orders"] is not False or row["arm"]!="H20"
                or path.name!=f"{cutoff:%Y%m%d%H}.json" or cutoff.floor("4h")!=cutoff
                or row["blocks"]!=max(0,int((cutoff-BEGIN)/FOUR))
                or (not prior and (cutoff!=SEED_AT or row["inputs"]!=warmup))):
            raise ValueError("broken audit chain")
        prior,latest = digest(path),row
    return latest


def run():
    warmup = verify_rules()
    cutoff = pd.Timestamp.now(tz="UTC").floor("4h")
    stamp = cutoff.strftime("%Y%m%d%H")
    checkpoint = OUT/"checkpoints"/(stamp+".json")
    info = json.loads(checkpoint.read_text())
    if (pd.Timestamp(info["cutoff"])!=cutoff or info["errors"] or info["symbols"]!=521
            or info["strategy_digest"]!=fingerprint() or info["live_orders"] is not False):
        raise ValueError("parent checkpoint invalid")
    verify_previous(checkpoint)
    RECORDS.mkdir(exist_ok=True)
    paths = sorted(RECORDS.glob("*.json"))
    prev = validate_chain(paths,warmup)
    previous = pd.Timestamp(prev["cutoff"]) if prev else SEED_AT
    if previous>cutoff or (prev is None and cutoff!=SEED_AT):
        raise ValueError("invalid H20 initial cutoff or clock")
    table,extensions = exclusions(cutoff)
    records = pd.read_csv(BASE/"seed.csv")
    data,old,orders,fills = [],[],[],[]
    with ThreadPoolExecutor(4) as pool:
        for s,h,m,h0,m0,o,f in pool.map(collect,[(r,cutoff,previous) for r in records.itertuples()]):
            data.append((s,h,m))
            old.append((s,h0,m0))
            orders.extend(o)
            fills.extend(f)
    d = combine(orders,fills)
    books = ledgers(d,table)
    if prev:
        verify_prefix(prev,books,root(old),extensions)
    elif root(data)!=warmup:
        raise ValueError("warmup differs from frozen inputs")
    regular = books["normal"]
    blocks = max(0,int((cutoff-BEGIN)/FOUR))
    result = dict(arm="H20",lock=digest(LOCKFILE),cutoff=str(cutoff),begin=str(BEGIN),
                  inputs=root(data),quarters=extensions,symbols=len(data),blocks=blocks,
                  offers=len(d),closed=len(regular["settled"]),entries=len(regular["entries"]),
                  books=books,live_orders=False,parent=digest(checkpoint))
    target = RECORDS/(stamp+".json")
    if target.exists():
        if any(prev[k]!=v for k,v in result.items()):
            raise ValueError("existing checkpoint differs")
    else:
        result.update(observed_at=str(pd.Timestamp.now(tz="UTC")),
                      previous=digest(paths[-1]) if paths else None,
                      recorded_before_close=int(bool(prev and previous>=BEGIN and cutoff>previous
                                                       and pd.Timestamp(prev["observed_at"])<previous+FOUR)))
        with target.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
    print({k:result[k] for k in ("begin","cutoff","blocks","offers","entries","closed","symbols")})


if __name__=="__main__":
    if sys.argv[1:]==["--freeze"]:
        freeze()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("usage: python -m scripts.v41_h20_paper [--freeze]")
