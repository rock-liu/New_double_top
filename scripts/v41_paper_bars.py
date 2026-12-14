"""H49. Cross-check H20 plans against raw public minute bars, outside both frozen ledgers."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import time
import numpy as np
import pandas as pd
from scripts.v41_h20_paper import RECORDS,verify_rules,validate_chain,digest,OUT
from scripts.v41_coverage import PAPER,COLS,FOUR
from scripts.v41_cross import MIN,crosses
from scripts.v41_metrics import CACHE
from scripts.v4_data import public,store

RAW = CACHE/"h49-minutes"
REPORT = OUT/"h49"


def check(rows,stamp,bar,limit):
    d = pd.DataFrame(rows,columns=store.KLINE_COLS)
    expected = pd.date_range(stamp,periods=240,freq=MIN).as_unit("ms").asi8
    if (not np.array_equal(d.open_time.to_numpy(),expected) or
            not np.array_equal(d.close_time.to_numpy(),expected+59999)):
        raise ValueError("missing, duplicated or reordered minute")
    values = d[COLS].to_numpy(dtype=float)
    o,h,l,c,v,q = values.T
    if (not np.isfinite(values).all() or (l<=0).any() or (l>np.minimum(o,c)).any()
            or (h<np.maximum(o,c)).any() or (v<0).any() or (q<0).any() or ((v==0)!=(q==0)).any()):
        raise ValueError("invalid minute")
    combined = [o[0],h.max(),l.min(),c[-1],v.sum(),q.sum()]
    np.testing.assert_allclose(combined[:4],bar[:4],rtol=1e-12,atol=0)
    np.testing.assert_allclose(combined[4:],bar[4:],rtol=1e-9,atol=1e-6)
    hit = np.flatnonzero(crosses(h,limit))
    at = stamp+int(hit[0])*MIN if len(hit) else None
    return dict(first_cross=str(at) if at is not None else "",inactive=int((v==0).sum()),
                high=float(h.max()),ratio=float(h.max()/limit))


def one(plan):
    s,stamp,price,entry = plan
    path = RAW/f"{s}-{stamp:%Y%m%d%H}.json"
    if not path.exists():
        time.sleep(.35)
        rows = public("klines",symbol=s,interval="1m",startTime=stamp.value//10**6,
                      endTime=(stamp+FOUR).value//10**6-1,limit=240)
        data = json.dumps(rows,separators=(",",":")).encode()
    else:
        data = path.read_bytes()
        rows = json.loads(data)
    bar = pd.read_parquet(PAPER/f"{s}.parquet").loc[stamp,COLS].to_numpy(dtype=float)
    result = check(rows,stamp,bar,price)
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    return dict(symbol=s,at=str(stamp),limit=price,entry=entry,**result,
                matched=entry==result["first_cross"],sha256=sha256(data).hexdigest())


def main():
    RAW.mkdir(exist_ok=True,parents=True)
    REPORT.mkdir(exist_ok=True)
    paths = sorted(RECORDS.glob("*.json"))
    record = validate_chain(paths,verify_rules())
    cutoff = pd.Timestamp(record["cutoff"])
    if cutoff>pd.Timestamp.now(tz="UTC").floor("4h"):
        raise ValueError("future paper record")
    book = record["books"]["normal"]
    realized = {(x["symbol"],pd.Timestamp(x["at"]).floor("4h")):x["at"] for x in book["entries"]}
    plans = {(x["symbol"],pd.Timestamp(x["at"])):x["limit"] for x in book["plans"]
             if pd.Timestamp(x["at"])+FOUR<=cutoff}
    if len(realized)!=len(book["entries"]) or not set(realized)<=set(plans):
        raise ValueError("unmatched ledger entry")
    jobs = [(s,t,p,realized.get((s,t),"")) for (s,t),p in sorted(plans.items())]
    if not jobs:
        raise ValueError("no closed plans")
    with ThreadPoolExecutor(3) as pool:
        result = pd.DataFrame(pool.map(one,jobs))
    result["record"] = digest(paths[-1])
    output = REPORT/paths[-1].with_suffix(".csv").name
    content = result.to_csv(index=False,lineterminator="\n")
    if output.exists():
        if output.read_text()!=content:
            raise ValueError("existing minute evidence changed")
    else:
        with output.open("x",encoding="utf8",newline="") as f:
            f.write(content)
    print(cutoff,len(result),result.matched.sum(),len(realized),result.inactive.sum(),result.ratio.max())
    if not result.matched.all():
        raise ValueError("paper minute mismatch")


if __name__=="__main__":
    main()
