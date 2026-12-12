"""D06: check fixed simulated size against historical directional volume."""
import numpy as np
import pandas as pd
from scripts.v41_prints import inputs, OUT, CACHE
from scripts.v41_reserve import reserve, allocate

KEY = ["symbol","entry"]


def books(d):
    offers = pd.read_csv(CACHE/"offers.csv",parse_dates=["entry","placed"],
                         float_precision="round_trip")
    full = offers.merge(d[KEY+["exit","r"]], on=KEY,how="left",validate="m:1")
    assert full.entry.notna().sum()==len(d) and (full.entry.notna()==full.exit.notna()).all()
    committed,_ = reserve(full)
    expected = pd.read_csv(OUT/"reserve-full.csv",parse_dates=["entry"])
    for label,book in [("original",allocate(d,10)),("reserved",committed)]:
        ref = expected.loc[expected[label],KEY]
        assert len(book)==len(ref)==len(book.merge(ref,on=KEY,validate="1:1"))
        yield label,book[KEY+["risk"]]


def capacity(a):
    if not a.consistent.all() or a.status.isin(["empty","missing","unreached"]).any():
        raise ValueError("resolve invalid execution minutes before checking capacity")
    a = a.copy()
    entry = a.kind.isin(["first","second"])
    a["side"] = np.select([entry,a.kind=="tp"],["sell_limit","buy_limit"],default="market")
    a["quantity"] = a.risk/(.035*a.peak)*np.where(entry | a.second.isna(),.5,1.)
    a["available"] = np.select([entry,a.kind=="tp"],[a.taker_buy,a.volume-a.taker_buy],
                               default=a.volume)
    if not np.isfinite(a[["quantity","available"]]).all().all() or (a.available<0).any():
        raise ValueError("invalid quantities")
    grouped = a.groupby(KEY+["stamp","side"])
    if grouped.available.nunique().gt(1).any():
        raise ValueError("inconsistent prints")
    result = grouped.agg(quantity=("quantity","sum"),available=("available","first"),
                         legs=("kind","size")).reset_index()
    result["shortfall"] = result.quantity>result.available
    result["participation"] = result.quantity/result.available
    return result


def main():
    d = inputs()
    a = pd.read_csv(OUT/"print-audit.csv",parse_dates=["entry","stamp"])
    a = a.merge(d[KEY+["peak","second"]],on=KEY,how="left",validate="m:1")
    rows = []
    for label,book in books(d):
        leg = a.merge(book,on=KEY,validate="m:1")
        assert len(leg)==a[label].sum() and leg[label].all()
        rows.append(capacity(leg).assign(cohort=label))
    result = pd.concat(rows,ignore_index=True)
    result.to_csv(OUT/"capacity.csv",index=False)
    summary = result.groupby(["cohort","side"]).agg(
        batches=("legs","size"),legs=("legs","sum"),shortfalls=("shortfall","sum"),
        median=("participation","median"),maximum=("participation","max"))
    summary.to_csv(OUT/"capacity-study.csv")
    print(summary.to_string())
    print(result[result.shortfall].head().to_string(index=False))


if __name__=="__main__":
    main()
