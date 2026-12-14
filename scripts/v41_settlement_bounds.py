"""H62. Bound the official one-hour index average using minute extrema."""
from decimal import Decimal
from hashlib import sha256
import json
import pandas as pd
from scripts.v4_data import public
from scripts.v41_h51_paper import OUT

D = Decimal


def bounds(rows, end_ms):
    if len(rows) != 60:
        raise ValueError("missing minutes")
    for i, row in enumerate(rows):
        stamp = end_ms - (60-i)*60000
        if row[0] != stamp or row[6] != stamp+59999 or row[8] != 60:
            raise ValueError("incomplete index sampling")
        o,h,l,c = map(D,row[1:5])
        if not 0 < l <= min(o,c) <= max(o,c) <= h:
            raise ValueError("invalid index extrema")
    return tuple(sum(D(row[i]) for row in rows)/60 for i in [3,2,4])


def main():
    report = []
    events = pd.read_csv(OUT/"h61-delisting.csv")
    for t in events.itertuples():
        end = int(pd.Timestamp(t.scheduled_settlement).timestamp()*1000)
        rows = public("indexPriceKlines",pair=t.symbol,interval="1m",
                      startTime=end-3600000,endTime=end-1,limit=60)
        lo,hi,close = bounds(rows,end)
        report.append(dict(symbol=t.symbol,settlement=t.scheduled_settlement,minutes=len(rows),
                           conditional_low=str(lo),conditional_high=str(hi),close_proxy=str(close),
                           width_bp=str((hi-lo)/close*10000),official_price_verified=False,
                           index_sha256=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()))
    result = pd.DataFrame(report)
    result.to_csv(OUT/"h62-settlement-bounds.csv",index=False)
    print(result.drop(columns="index_sha256").to_string(index=False))


if __name__ == "__main__":
    main()

