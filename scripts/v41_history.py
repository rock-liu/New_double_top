"""H02. Validate monthly data before computing pre-window opportunity bounds."""
from hashlib import sha256
import numpy as np
import pandas as pd
from scripts.v41_archives import EARLY, OUT, keys, store
from scripts.v41_early import ceiling, FOUR, Market, tradable


def decode(raw, month):
    if raw.empty:
        raise ValueError("empty archive")
    ts = pd.DatetimeIndex(pd.to_datetime(raw.open_time,unit="ms",utc=True),name="ts")
    if (not ts.is_unique or not ts.is_monotonic_increasing or
            not ts.floor("4h").equals(ts) or not (ts.strftime("%Y-%m")==month).all()
            or not (raw.close_time-raw.open_time==14399999).all()):
        raise ValueError("bad timestamps")
    values = raw[store.OUT_COLS].to_numpy(dtype=float)
    o,h,l,c,v,q = values.T
    if (not np.isfinite(values).all() or (l<=0).any() or (h<np.maximum(o,c)).any()
            or (l>np.minimum(o,c)).any() or (v<0).any() or (q<0).any()
            or ((v==0)!=(q==0)).any()):
        raise ValueError("bad OHLCV")
    return pd.DataFrame(values,index=ts,columns=store.OUT_COLS)


def symbol_bars(symbol,months):
    frames, hashes = [], []
    for month in months:
        path = EARLY/f"{symbol}-{month}.zip"
        blob = path.read_bytes()
        digest = sha256(blob).hexdigest()
        if digest!=path.with_suffix(".sha").read_text():
            raise ValueError(f"{path.name} checksum")
        try:
            frames.append(decode(store._parse_zip(blob),month))
        except ValueError as e:
            raise ValueError(f"{path.name} {e}") from e
        hashes.append(f"{month} {digest}\n")
    full = pd.concat(frames)
    if not full.index.is_unique or not full.index.is_monotonic_increasing:
        raise ValueError(symbol)
    return full,sha256("".join(hashes).encode()).hexdigest()


def summarize(symbol,d,table):
    parts = [p for p in tradable([d]) if len(p)>=86]
    counts = [ceiling(Market(p,None),symbol,table) for p in parts]
    trig,possible,upper,filtered = np.sum(counts,axis=0) if counts else (0,0,0,0)
    local = store.CACHE_DIR/symbol/"4h.parquet"
    common = mismatch = 0
    if local.exists():
        old = pd.read_parquet(local).set_index("ts")[store.OUT_COLS]
        idx = d.index.intersection(old.index)
        common = len(idx)
        mismatch = int((~np.isclose(d.loc[idx],old.loc[idx],rtol=1e-10,atol=0).all(axis=1)).sum())
    return dict(symbol=symbol,first=d.index[0],last=d.index[-1],bars=len(d),
                gaps=int((d.index[-1]-d.index[0])/FOUR)+1-len(d),
                inactive=int(d.quote_volume.eq(0).sum()),segments=len(parts),
                compared=common,mismatches=mismatch,triggers=trig,possible=possible,
                upper=upper,filtered_upper=filtered)


def main():
    ranks = pd.read_csv(OUT/"early-top20.csv")
    table = {pd.Timestamp(k,tz="UTC"):set(g.base) for k,g in ranks.groupby("date")}
    assert len(table)==12 and all(len(v)==20 for v in table.values())
    groups = {}
    for sym,month in keys():
        groups.setdefault(sym,[]).append(month)
    rows,errors = [],[]
    for sym,months in groups.items():
        try:
            d,digest = symbol_bars(sym,months)
            rows.append(dict(**summarize(sym,d,table),months=len(months),archive_digest=digest))
            d.to_parquet(EARLY/f"{sym}.parquet")
        except (ValueError,FileNotFoundError) as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError((len(errors),errors[:10]))
    summary = pd.DataFrame(rows)
    print(summary.sum(numeric_only=True))
    summary.to_csv(OUT/"history-coverage.csv",index=False)


if __name__=="__main__":
    main()
