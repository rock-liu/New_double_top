"""D04: distinguish empty-minute carry prices from actual trades in TURBO."""
from hashlib import sha256
import pandas as pd
import numpy as np
from dtbacktest import store
from scripts.v41_metrics import OUT


def inspect_minutes(d, start):
    expected = pd.date_range(start, periods=240, freq="min")
    if not d.index.equals(expected.as_unit(d.index.unit)):
        raise ValueError("incomplete minute block")
    if (d.volume<0).any() or not np.isfinite(d[store.OUT_COLS]).all().all():
        raise ValueError("bad minute values")
    active = d[d.volume>0]
    if active.empty:
        raise ValueError("no trades")
    return dict(empty_minutes=len(d)-len(active),first_trade_minute=active.index[0],
                raw_low=d.low.min(),open=active.open.iloc[0],high=active.high.max(),
                low=active.low.min(),close=active.close.iloc[-1],volume=active.volume.sum(),
                quote_volume=active.quote_volume.sum())


def main():
    sym = "TURBOUSDT"
    start = pd.Timestamp("2024-10-28 20:00",tz="UTC")
    rows = []
    for freq in ["monthly","daily"]:
        frames, hashes = {}, {}
        for interval in ("1m","4h"):
            url = store.month_url(sym,"2024-10",interval)
            if freq=="daily":
                url = url.replace("/monthly/","/daily/").replace("10.zip","10-28.zip")
            blob = store._get(url)
            digest = sha256(blob).hexdigest()
            if digest != store._get(url+".CHECKSUM").decode().split()[0]:
                raise ValueError("checksum")
            raw = store._parse_zip(blob)
            assert raw.open_time.is_unique
            frames[interval] = store._normalize(raw).set_index("ts")
            hashes[interval] = digest
        bars = frames["1m"].loc[start:start+pd.Timedelta(minutes=239)]
        assert bars.volume.eq(0).equals(bars.quote_volume.eq(0))
        observed = inspect_minutes(bars,start)
        target = frames["4h"].loc[start]
        match = all(np.isclose(observed[c],target[c],rtol=1e-9,atol=1e-12) for c in store.OUT_COLS)
        rows.append(dict(freq=freq,symbol=sym,start=start,**observed,low4h=target.low,
                         match=match,minute_sha=hashes["1m"],bar_sha=hashes["4h"]))
    result = pd.DataFrame(rows)
    print(result.iloc[:,:13].to_string(index=False))
    result.to_csv(OUT/"gap-audit.csv",index=False)


if __name__=="__main__":
    main()
