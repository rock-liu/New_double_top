"""D07: reconcile raw daily UM trades for limit sells at the minute high."""
from hashlib import sha256
import io
import numpy as np
import pandas as pd
from scripts.v41_prints import store, CACHE, OUT


def tape(symbol, day):
    folder = CACHE/"trades"
    folder.mkdir(exist_ok=True,parents=True)
    name = f"{symbol}-trades-{day}.zip"
    url = f"{store.S3_HOST}/{store.S3_BUCKET}/data/futures/um/daily/trades/{symbol}/{name}"
    path = folder/name
    checksum = path.with_suffix(".sha")
    if path.exists() and checksum.exists():
        blob,digest = path.read_bytes(),checksum.read_text()
    else:
        digest = store._get(url+".CHECKSUM",timeout=15).decode().split()[0]
        blob = store._get(url,timeout=30)
    if sha256(blob).hexdigest()!=digest:
        raise ValueError("checksum")
    path.write_bytes(blob)
    checksum.write_text(digest)
    return pd.read_csv(io.BytesIO(blob),compression="zip"),digest


def eligible(t, trades):
    start = t.stamp.value//1_000_000
    g = trades[(trades.time>=start)&(trades.time<start+60000)]
    assert g.id.is_unique and len(g)==t.trades
    assert g.is_buyer_maker.dtype==bool and g.qty.gt(0).all()
    buys = g[~g.is_buyer_maker]
    np.testing.assert_allclose([g.qty.sum(),buys.qty.sum(),g.price.max()],
                               [t.volume,t.taker_buy,t.price],rtol=1e-12,atol=0)
    return buys.loc[buys.price>=t.price*(1-1e-12),"qty"].sum()


def main():
    prints = pd.read_csv(OUT/"print-audit.csv",parse_dates=["entry","stamp"])
    sizes = pd.read_csv(OUT/"capacity.csv",parse_dates=["entry","stamp"])
    selected = prints[prints.original & prints.status.eq("touch") & prints.kind.isin(["first","second"])]
    sizes = sizes[sizes.cohort.eq("original") & sizes.side.eq("sell_limit")]
    pairs = selected.merge(sizes,on=["symbol","entry","stamp"],how="left",validate="1:1")
    assert pairs.legs.eq(1).all()
    rows = []
    for t in pairs.itertuples():
        trades, digest = tape(t.symbol,t.stamp.date())
        qty = eligible(t,trades)
        rows.append(dict(symbol=t.symbol,entry=t.entry,stamp=t.stamp,kind=t.kind,price=t.price,
                         demand=t.quantity,minute_buy=t.taker_buy,eligible=qty,
                         coverage=qty/t.quantity,shortfall=qty<t.quantity,sha256=digest))
        print(t.symbol,t.quantity,qty,flush=True)
    pd.DataFrame(rows).to_csv(OUT/"touch-study.csv",index=False)


if __name__=="__main__":
    main()
