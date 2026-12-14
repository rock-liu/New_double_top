"""Append-only H51 shadow ledger. Uses public candles, never account access."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import sys
import numpy as np
import pandas as pd
from scripts.v41_h20_seed import (BASE,INPUTS,SEED_AT,PAPER,COLS,FOUR,inspect_frame,
                                  EarlyLoader,Loader,CUT,verify_previous)
from scripts.v41_h20_paper import (LOCKFILE,RECORDS,validate_chain,verify_rules,exclusions,
                                   digest,root,store,OUT)
from scripts.v41_trigger import generate,combine,MIN,CACHE
from scripts.v41_paper_bars import check,public
from scripts.v41_h51_ledger import signals,portfolio,verify_prefix

SEED = pd.Timestamp("2026-12-14 12:00",tz="UTC")
BEGIN = SEED+FOUR
HOME = OUT/"h51-paper"
LOCK = HOME/"arm.json"
FILES = HOME/"records"


def spec():
    names = ["trigger","budget","h51_ledger","h51_paper","paper_bars","h51_parity"]
    paths = [store.ROOT/"scripts"/f"v41_{name}.py" for name in names]
    paths += [OUT/f"h51-{name}.csv" for name in ("results","book","units","parity","risk","limits")]
    paths += [LOCKFILE,RECORDS/f"{SEED:%Y%m%d%H}.json"]
    return dict(arm="H51",seed=str(SEED),begin=str(BEGIN),live_orders=False,opening_equity=10000,
        risk_fraction=.0025,slots=10,total_fraction=.025,
        files={p.relative_to(store.ROOT).as_posix():digest(p) for p in paths})


def verify_history():
    record = pd.read_csv(OUT/"h51-results.csv").set_index("period").loc["full"]
    parity = pd.read_csv(OUT/"h51-parity.csv")
    if not (record.n>=300 and record["mean"]>=.15 and record.lo>0 and record.dd<=.25
            and record.stress_mean>0 and record.mc25<.01 and list(parity.double)==[False,True]
            and parity.symbols.eq(861).all() and parity.settled.iloc[0]==record.n
            and np.isclose(parity.net.iloc[0],record["mean"]) and np.isclose(parity.net.iloc[1],record.stress_mean)):
        raise ValueError("historical screen or parity failed")


def confirmation(sym,stamp,reference,entry,bar):
    folder = CACHE/"h51-minutes"
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f"{sym}-{stamp:%Y%m%d%H}.json"
    if path.exists():
        data = path.read_bytes()
    else:
        rows = public("klines",symbol=sym,interval="1m",startTime=stamp.value//10**6,
                      endTime=(stamp+FOUR).value//10**6-1,limit=240)
        data = json.dumps(rows,separators=(",",":")).encode()
    rows = json.loads(data)
    status = check(rows,stamp,bar,reference)
    i = int((entry-stamp)/MIN)-2
    if not 0<=i<=237 or status["first_cross"]!=str(entry-2*MIN):
        raise ValueError("inconsistent trigger minute")
    close,sell = float(rows[i][4]),float(rows[i][5])-float(rows[i][9])
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    return close,sell,sha256(data).hexdigest()


def collect(job):
    record,cutoff,previous = job
    sym = record.symbol
    seed = pd.read_parquet(INPUTS/f"{sym}.parquet")
    if inspect_frame(seed,SEED_AT)["sha256"]!=record.sha256:
        raise ValueError("changed seed "+sym)
    fresh = pd.read_parquet(PAPER/f"{sym}.parquet")
    bars = pd.concat([seed,fresh.loc[(fresh.index>=SEED_AT)&(fresh.index<cutoff),COLS]])
    now = inspect_frame(bars,cutoff)
    if now["gaps"]!=record.gaps or now["zero"]!=record.zero:
        raise ValueError("incomplete paper data "+sym)
    old = inspect_frame(bars[bars.index<previous],previous)
    early,late = EarlyLoader(sym),Loader(sym,cutoff)
    data,prefix = sha256(),sha256()
    def load(stamp):
        if stamp>=cutoff:
            raise ValueError("unclosed minute input")
        values,rates = (early if stamp<CUT else late)(stamp)
        fee = np.array([rates.get(i,0.) for i in range(240)],dtype="<f8")
        if not np.isfinite(fee).all():
            raise ValueError("invalid funding")
        chunk = str(stamp).encode()+values.astype("<f8").tobytes()+fee.tobytes()
        data.update(chunk)
        if stamp<previous:
            prefix.update(chunk)
        return values,rates
    plans,fills = generate(sym,bars,load,delay=1,fixed=True,start=BEGIN,paper_end=cutoff)
    placed = {o[1]:o[2] for o in plans}
    inputs = {}
    for t in fills:
        stamp = t["placed"]
        if stamp not in placed:
            continue
        bar = bars.loc[stamp,COLS].to_numpy(dtype=float)
        close,sell,source = confirmation(sym,stamp,placed[stamp],t["entry"],bar)
        inputs[sym,t["entry"]-2*MIN] = close,sell
        data.update(source.encode())
        if stamp<previous:
            prefix.update(source.encode())
    return ((sym,now["sha256"],data.hexdigest()),(sym,old["sha256"],prefix.hexdigest()),
            plans,fills,inputs)


def replay(cutoff,previous):
    current,old,plans,fills,inputs = [],[],[],[],{}
    seeds = pd.read_csv(BASE/"seed.csv")
    if len(seeds)!=521 or not seeds.symbol.is_unique:
        raise ValueError("roster changed")
    with ThreadPoolExecutor(4) as pool:
        for a,b,p,f,x in pool.map(collect,[(r,cutoff,previous) for r in seeds.itertuples()]):
            current.append(a)
            old.append(b)
            plans.extend(p)
            fills.extend(f)
            inputs.update(x)
    d = combine(plans,fills)
    confirmed = d[d.entry.notna()] if len(d) else d
    ready = signals(confirmed,inputs)
    table,quarters = exclusions(cutoff)
    books = {key:portfolio(ready,table,key=="double") for key in ("normal","double")}
    return dict(inputs=root(current),plans=len(plans),confirmed=len(confirmed),quarters=quarters,
                books=books),root(old)


def chain(paths):
    previous,latest = None,None
    for path in paths:
        row = json.loads(path.read_text())
        cutoff = pd.Timestamp(row["cutoff"])
        if (row["previous"]!=previous or row["lock"]!=digest(LOCK)
                or row["parent"]!=digest(RECORDS/path.name)
                or row["live_orders"] is not False or row["arm"]!="H51"
                or path.name!=f"{cutoff:%Y%m%d%H}.json" or cutoff.floor("4h")!=cutoff
                or (latest and cutoff<=pd.Timestamp(latest["cutoff"]))
                or (not latest and cutoff!=SEED)):
            raise ValueError("broken H51 audit chain")
        previous,latest = digest(path),row
    return previous,latest


def write_once(path,payload):
    data = json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n"
    with path.open("x",encoding="utf8",newline="") as f:
        f.write(data)


def run(freeze=False):
    cutoff = pd.Timestamp.now(tz="UTC").floor("4h")
    if freeze and (cutoff!=SEED or LOCK.exists()):
        raise ValueError("late or duplicate H51 freeze")
    verify_history()
    parent = validate_chain(sorted(RECORDS.glob("*.json")),verify_rules())
    if pd.Timestamp(parent["cutoff"])!=cutoff:
        raise ValueError("run parent checkpoints first")
    filename = f"{cutoff:%Y%m%d%H}.json"
    verify_previous(OUT/"checkpoints"/filename)
    FILES.mkdir(exist_ok=True,parents=True)
    rules = spec()
    if not freeze:
        saved = json.loads(LOCK.read_text())
        if saved["rules"]!=rules or pd.Timestamp(saved["created_at"])>=BEGIN:
            raise ValueError("H51 frozen inputs changed")
    paths = sorted(FILES.glob("*.json"))
    prev,prior = chain(paths)
    previous = pd.Timestamp(prior["cutoff"]) if prior else SEED
    if cutoff<previous or (not prior and cutoff!=SEED):
        raise ValueError("invalid initial checkpoint")
    info,prefix = replay(cutoff,previous)
    now = pd.Timestamp.now(tz="UTC")
    if now.floor("4h")!=cutoff or spec()!=rules:
        raise ValueError("cutoff or code changed during replay")
    if prior:
        if prefix!=prior["inputs"] or any(info["quarters"].get(k)!=v for k,v in prior["quarters"].items()):
            raise ValueError("paper input revision")
        verify_prefix(prior,info["books"])
    elif prefix!=info["inputs"] or info["plans"] or info["confirmed"]:
        raise ValueError("nonempty warmup")
    if freeze:
        write_once(LOCK,dict(rules=rules,warmup=prefix,created_at=str(now),execution_audit_passed=False))
    saved = json.loads(LOCK.read_text())
    if (json.loads(paths[0].read_text())["inputs"] if paths else prefix)!=saved["warmup"]:
        raise ValueError("initial market prefix changed")
    book = info["books"]["normal"]
    result = dict(**info,arm="H51",begin=str(BEGIN),cutoff=str(cutoff),symbols=521,live_orders=False,
                  parent=digest(RECORDS/filename),lock=digest(LOCK),closed=len(book["settled"]),
                  entries=len(book["entries"]),blocks=max(0,int((cutoff-BEGIN)/FOUR)))
    if previous==cutoff and prior:
        if any(prior[k]!=v for k,v in result.items()):
            raise ValueError("replay changed the sealed ledger")
    else:
        write_once(FILES/filename,dict(**result,observed_at=str(now),previous=prev))
    print({k:result[k] for k in ("begin","cutoff","symbols","blocks","confirmed","entries","closed")})


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--freeze-h51"]):
        raise SystemExit("usage: python -m scripts.v41_h51_paper [--freeze-h51]")
    run(bool(sys.argv[1:]))
