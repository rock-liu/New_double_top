"""H02. Populate a separate early historical cache from verified UM monthly files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.parse import quote
import json
import pandas as pd
from scripts.v41_inventory import LISTS, OUT, CACHE, store

EARLY = CACHE/"early"


def keys():
    table = pd.read_csv(OUT/"early-inventory.csv")
    pairs = []
    for r in table.itertuples():
        data = json.loads((LISTS/f"{r.symbol}.json").read_text())
        months = sorted(set(data["months"]))
        if data["symbol"]!=r.symbol or len(months)!=r.months or not all("2020-01"<=m<"2022-11" for m in months):
            raise ValueError(r.symbol)
        pairs.extend((r.symbol,m) for m in months)
    if len(set(pairs))!=3319 or len(pairs)!=3319:
        raise ValueError("early inventory changed")
    return pairs


def fetch(pair):
    sym,month = pair
    url = quote(store.month_url(sym,month),safe=":/")
    path = EARLY/f"{sym}-{month}.zip"
    checksum = path.with_suffix(".sha")
    try:
        if path.exists() and checksum.exists():
            if sha256(path.read_bytes()).hexdigest()==checksum.read_text():
                return None
        expected = store._get(url+".CHECKSUM",retries=2,timeout=12).decode().split()[0]
        data = store._get(url,retries=2,timeout=15)
        if sha256(data).hexdigest()!=expected:
            return "checksum"
        path.write_bytes(data)
        checksum.write_text(expected)
    except Exception as exc:
        return str(exc)[:160]


def main():
    EARLY.mkdir(parents=True,exist_ok=True)
    todo = keys()
    for workers in (12,8,4,2,1):
        print("pending",len(todo),flush=True)
        if not todo:
            return
        with ThreadPoolExecutor(workers) as pool:
            failed = {}
            for i,(pair,error) in enumerate(zip(todo,pool.map(fetch,todo)),1):
                if error:
                    failed[pair]=error
                if i%500==0:
                    print(i,len(failed),flush=True)
        todo = list(failed)
    if todo:
        raise RuntimeError(list(failed.items())[:10])


if __name__=="__main__":
    main()
