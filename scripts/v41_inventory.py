"""Enumerate pre-window 4h UM months without changing frozen data caches."""
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.parse import quote
import pandas as pd
from dtbacktest import store, universe
from scripts.v41_metrics import OUT, CACHE

LISTS = CACHE/"early-lists"


def inventory(sym):
    path = LISTS/f"{sym}.json"
    if path.exists():
        return json.loads(path.read_text())
    prefix = f"{store.S3_PREFIX}/{sym}/4h/"
    url = f"{store.S3_HOST}/{store.S3_BUCKET}?prefix={quote(prefix)}"
    try:
        root = store.ET.fromstring(store._get(url,retries=2,timeout=15))
        if root.findtext("{*}IsTruncated")!="false" or root.findtext("{*}Prefix")!=prefix:
            raise ValueError("incomplete listing")
        files = {el.text for el in root.findall("{*}Contents/{*}Key")}
        archives = sorted(k for k in files if k.endswith(".zip"))
        if not archives:
            raise ValueError("no 4h files")
        months = [k[-11:-4] for k in archives if "2020-01"<=k[-11:-4]<"2022-11"]
        row = dict(symbol=sym,months=months,first=archives[0][-11:-4],
                   missing_checksums=sum(k+".CHECKSUM" not in files for k in archives if k[-11:-4] in months))
        path.write_text(json.dumps(row))
        return row
    except Exception as exc:
        return dict(symbol=sym,error=str(exc)[:180])


def main():
    LISTS.mkdir(exist_ok=True,parents=True)
    prefixes,_ = store._list_all(store.S3_PREFIX+"/",delimiter="/")
    symbols = universe.select_universe([s.rstrip("/").split("/")[-1] for s in prefixes])
    assert len(symbols)>=len(pd.read_csv(OUT/"early-coverage.csv"))
    results = {}
    for workers in [8,4,2]:
        todo = [s for s in symbols if "months" not in results.get(s,{})]
        print("pending",len(todo),flush=True)
        if not todo:
            break
        with ThreadPoolExecutor(workers) as pool:
            results.update(zip(todo,pool.map(inventory,todo)))
    failed = [v for v in results.values() if "error" in v]
    if failed:
        raise RuntimeError(failed[:5])
    rows = []
    for sym,row in sorted(results.items()):
        if not row["months"]:
            continue
        local = store.CACHE_DIR/sym/"4h.parquet"
        present = set(pd.read_parquet(local,columns=["ts"]).ts.dt.strftime("%Y-%m")) if local.exists() else set()
        missing = sorted(set(row["months"])-present)
        rows.append(dict(symbol=sym,first=row["first"],months=len(row["months"]),
                         missing=len(missing),missing_checksums=row["missing_checksums"]))
    table = pd.DataFrame(rows)
    print("symbols",len(symbols),"early",len(rows),table.sum(numeric_only=True))
    table.to_csv(OUT/"early-inventory.csv",index=False)


if __name__=="__main__":
    main()
