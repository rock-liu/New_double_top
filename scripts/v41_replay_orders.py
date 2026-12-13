"""H18. Rebuild paper offers and parent cooldowns with causal minute execution."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from dtbacktest.v4 import FOUR, CFG, Market
from scripts.v41_cross import trial
from scripts.v41_reserve import offers, nearest, tradable

KEY = ["symbol","placed"]
COLUMNS = ["symbol","placed","limit","previous_close","cap"]


def generate(sym,bars,load,start,strict,*,preview=False):
    """Allow one order decision at the right edge, without a price from that bar."""
    orders,fills = [],[]
    for part in tradable([bars]):
        end = part.index[-1]+FOUR
        extra = preview and part.index[-1]==bars.index[-1]
        if len(part)+int(extra)<86 or end<start:
            continue
        if extra:
            # Only t-1 and earlier are read for placement. The flat placeholder
            # cannot reach any valid new sell limit; never feed it to trial().
            marker = part.iloc[[-1]].copy()
            marker.index = pd.DatetimeIndex([end])
            marker[["open","high","low"]] = float(marker.close.iloc[0])
            part = pd.concat([part,marker])
        m = Market(part,load)
        volume = part.volume.rolling(6).sum().shift().to_numpy()
        def execute(m,symbol,t,anchor):
            stamp = m.bars.index[t]
            if stamp>=end:
                raise ValueError("attempted future execution")
            def block(ts):
                return m.block(m.bars.index.get_loc(ts))[:2]
            row = trial(stamp,m.c[anchor],CFG.slippage_rate(m.qv[t]),block,strict,end,
                        report_open=True)
            if row["reason"]=="unfilled":
                return None
            row.update(symbol=symbol,placed=stamp,anchor=m.bars.index[anchor])
            if stamp>=start:
                fills.append(row)
            # Only for the parent state machine; never settle an unfinished trade.
            return SimpleNamespace(first=row["first"],anchor=row["anchor"],exit=row.get("exit",end))

        for order in offers(m,sym,None,set(),execute):
            stamp = order["placed"]
            if stamp>=start:
                i = part.index.get_loc(stamp)
                cap = volume[i]/28800*.035*order["limit"]/.95
                orders.append((sym,stamp,order["limit"],order["previous_close"],cap))
    return orders,fills


def combine(orders,fills):
    d = pd.DataFrame(orders,columns=COLUMNS)
    if d.empty:
        return d
    if not np.isfinite(d.cap).all() or (d.cap<=0).any():
        raise ValueError("invalid cap")
    trades = pd.DataFrame(fills) if fills else pd.DataFrame(columns=KEY)
    # Parent fills that fail the shrink rule still determined cooldowns.
    d = d.merge(trades,how="left",on=KEY,validate="1:1")
    for col in ("entry","exit"):
        if col not in d:
            d[col] = pd.NaT
        d[col] = pd.to_datetime(d[col],utc=True)
    return nearest(d)
