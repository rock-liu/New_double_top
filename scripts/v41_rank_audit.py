"""H19. Alternate past-quarter universe, using the same H17 orders."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from scripts.v41_quarters import snapshot
from scripts.v41_execution_sensitivity import score,OUT,CACHE,calendar
from scripts.v41_reserve import nearest


def ranks():
    anchor = pd.date_range("2023-01-01","2026-10-01",freq="QS")
    with ThreadPoolExecutor(3) as pool:
        rows = [r for group in pool.map(snapshot,anchor) for r in group]
    table = pd.concat([pd.read_csv(OUT/"early-top20.csv"),pd.DataFrame(rows)],ignore_index=True)
    table["date"] = pd.to_datetime(table.date,utc=True)
    table["snapshot"] = pd.to_datetime(table.snapshot,utc=True)
    if (len(table)!=560 or not (table.date-table.snapshot==pd.Timedelta(days=1)).all()
            or table.duplicated(["date","rank"]).any() or table.duplicated(["date","base"]).any()):
        raise ValueError("rank audit failed")
    table.to_csv(OUT/"historical-ranks.csv",index=False,date_format="%Y-%m-%d")
    return {k:set(g.base) for k,g in table.groupby("date")}


def orders():
    old = pd.read_parquet(CACHE/"standing.parquet")
    ref = pd.read_parquet(CACHE/"continuous.parquet")
    ref["placed"] = ref.entry.dt.floor("4h")
    d = old.merge(ref.drop(columns="priority"),how="left",on=["symbol","placed"],validate="1:1")
    if not d.entry.notna().equals(d.hit) or d.hit.sum()!=512:
        raise ValueError("H17 references changed")
    return nearest(d)


if __name__=="__main__":
    table = ranks()
    print("changed per quarter",[(str(k.date()),len(v-table[k])) for k,v in calendar().items() if k in table])
    score(orders(),table,"snapshot-standing")
