"""D02: independently reconcile funding events against cached primary fills."""
import json
import numpy as np
import pandas as pd
from scripts.v4_data import CACHE
from scripts.v41_metrics import OUT


def events(symbol, start):
    month = start.strftime("%Y-%m")
    file = CACHE/f"{symbol}-{month}-rates.csv"
    if file.exists():
        d = pd.read_csv(file)
        ts = pd.to_datetime(d.calc_time, unit="ms", utc=True).dt.floor("min")
        return pd.Series(d.last_funding_rate.to_numpy(), index=ts), "archive"
    stop = start + pd.offsets.MonthBegin(1)
    fallback = CACHE/f"{symbol}-{int(stop.timestamp())}-fund.json"
    if fallback.exists():
        data = json.loads(fallback.read_text())
        return pd.Series(list(data.values()),index=pd.to_datetime(list(data),utc=True)), "fallback"
    return pd.Series(dtype=float,index=pd.DatetimeIndex([],tz="UTC")), "missing"


def reconcile(t, rates, opens):
    rates = rates.sort_index()
    held = rates[(rates.index>t.entry) & (rates.index<t.exit)]
    if held.index.has_duplicates or not np.isfinite(held.values).all():
        raise ValueError("invalid or duplicate funding event")
    points = pd.DatetimeIndex([t.entry,*held.index,t.exit])
    gap = points.to_series().diff().max() / pd.Timedelta(hours=1)
    prices = opens.reindex(held.index)
    if not np.isfinite(prices.values).all() or (prices<=0).any():
        raise ValueError("missing funding price")
    # Settlement precedes the second fill if both occur in the same minute.
    qty = np.where(held.index>t.second,1.,.5) if pd.notna(t.second) else .5
    carry = (prices*held*qty).sum()/(.035*t.peak)
    return dict(events=len(held), off_hour=int((held.index.minute!=0).sum()),
                max_gap_hours=gap, long_gap=gap>8, recorded=t.funding,
                reconstructed=carry, mismatch=abs(carry-t.funding)>1e-8)


def main():
    d = pd.read_csv(OUT/"features-joined.csv",parse_dates=["entry","exit","second"])
    assert d.part.isna().all() and np.allclose(d.dist,.035)
    rows = []
    for t in d.itertuples():
        months = pd.date_range(t.entry.normalize().replace(day=1),
                               t.exit-pd.Timedelta(minutes=1),freq="MS")
        rates, prices, sources = [], [], []
        for month in months:
            rate, source = events(t.symbol,month)
            rates.append(rate)
            sources.append(source)
            prices.append(pd.read_parquet(CACHE/f"{t.symbol}-{month:%Y-%m}.parquet",
                                          columns=["open"]).open)
        rows.append(dict(symbol=t.symbol,entry=t.entry,source="|".join(sources),
                         **reconcile(t,pd.concat(rates),pd.concat(prices))))
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT/"carry-audit.csv",index=False)
    print(audit.source.value_counts())
    print(audit[["events","off_hour","long_gap","recorded","reconstructed","mismatch"]].sum())
    print(audit.loc[audit.mismatch | audit.long_gap].head().to_string(index=False))


if __name__=="__main__":
    main()
