"""Paper-only V4.1. Preserve the parent signal stream, including its cooldown."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import pandas as pd
from scripts.v4_forward import extend, tradable, Loader, Market, PLANS, LOCK, CACHE, ROOT, digest, FOUR
from scripts.v4_failure_audit import allocate

BEGIN=pd.Timestamp("2026-12-12 16:00",tz="UTC")
DEST=ROOT/"out/v41-paper"
RULES=ROOT/"runs/v41/paper.json"


def shrink(bars,stamp):
    previous=bars.loc[:stamp.floor("4h")-FOUR,"quote_volume"].tail(7)
    return len(previous)==7 and previous.iloc[-1]<=previous.iloc[:-1].mean()


def fingerprint():
    files=["scripts/v41_forward.py","scripts/v4_failure_audit.py","scripts/version_audit.py"]
    return sha256(digest().encode()+LOCK.read_bytes().replace(b"\r\n",b"\n")+
                  b"".join((ROOT/f).read_bytes().replace(b"\r\n",b"\n") for f in files)).hexdigest()


def run():
    lock=json.loads(RULES.read_text())
    if lock["digest"]!=fingerprint():
        raise ValueError("paper code changed, preserve original version")
    end=pd.Timestamp.now(tz="UTC").floor("4h")
    dest=DEST/end.strftime("%Y%m%d%H")
    dest.mkdir(exist_ok=True,parents=True)
    def collect(sym):
        try:
            bars=extend(sym,CACHE/"snapshot-2026121204",end)
            loader=Loader(sym,end)
            events=[]
            for part in tradable([bars]):
                if len(part)<86:
                    continue
                for r in Market(part,loader).run(PLANS["primary"]):
                    if r.get("entry",BEGIN-FOUR)<BEGIN or not shrink(part,r["entry"]):
                        continue
                    if r["reason"]=="open":
                        # Reserve a slot until cutoff, report separately, never use as a realized return.
                        i=part.index.get_loc(r["entry"].floor("4h"))
                        r.update(exit=end,r=0.,priority=part.close.iloc[i-1]/part.close.iloc[i-7]-1)
                    r.pop("path",None)
                    events.append(dict(r,symbol=sym))
            return events,None
        except Exception as exc:
            return [],[sym,str(exc)]
    rows,errors=[],[]
    if end>BEGIN:
        with ThreadPoolExecutor(3) as pool:
            for events,error in pool.map(collect,json.loads(LOCK.read_text())["symbols"]):
                rows.extend(events)
                if error:
                    errors.append(error)
    ledger=allocate(pd.DataFrame(rows),10) if rows else pd.DataFrame()
    ledger.to_csv(dest/"paper.csv",index=False)
    status=dict(begin=str(BEGIN),cutoff=str(end),errors=errors,closed=sum(ledger.get("reason",pd.Series(dtype=str))!="open"),
                executed=len(ledger),live_orders=False)
    (dest/"status.json").write_text(json.dumps(status,indent=2))
    print(status)


if __name__=="__main__":
    run()
