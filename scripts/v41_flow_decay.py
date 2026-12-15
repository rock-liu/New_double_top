"""H70: diagnose turnover decay during the planned wait on H64 orders."""
from functools import lru_cache
import pandas as pd
import numpy as np
from scripts.v41_reallocated_execution import BASE, BEGIN, END, OUT, allocate, ranks, signals, load
from scripts.v41_confirmed_size import daily, MIN


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = signals()
    book,_ = allocate(g[g.symbol.isin(roster)],ranks(OUT/"historical-ranks.csv",BEGIN,END),"h51")
    caps = pd.read_csv(OUT/"h51-limits.csv",parse_dates=["entry","observed"])
    ref = pd.concat([load("h51-market-capacity.csv"),load("h65-market-capacity.csv")])
    book = book.merge(caps[["symbol","entry","observed","sell_volume","sha256"]],on=["symbol","entry"],validate="1:1")
    book = book.merge(ref[ref.side=="sell"][["symbol","entry","reference"]],on=["symbol","entry"],validate="1:1")
    if len(book)!=311 or not (book.entry-book.observed).eq(2*MIN).all():
        raise ValueError("missing input")
    archive = lru_cache(maxsize=32)(daily)
    rows = []
    for t in book.itertuples():
        minute = t.entry-MIN
        frame, digest = archive(t.symbol,minute.date())
        if digest!=t.sha256 or minute.date()!=t.observed.date():
            raise ValueError("unexpected archive boundary")
        bar = frame.loc[minute]
        flow = bar.volume-bar.taker_buy_volume
        if not np.isfinite(flow) or flow<0:
            raise ValueError("invalid flow")
        quantity = t.risk/t.unit
        sensitivity = min(quantity,flow*.05)
        rows.append(dict(symbol=t.symbol,entry=t.entry,trigger_sell=t.sell_volume,
                         wait_sell=flow,execution_sell=t.reference,quantity=quantity,
                         quantity_proxy=sensitivity,net_r=t.r))
    out = pd.DataFrame(rows)
    out.to_csv(OUT/"h70-flow-decay.csv",index=False)
    old = out.quantity>out.execution_sell
    new = out.quantity_proxy>out.execution_sell
    print("orders",len(out),"affected",int((out.quantity_proxy<out.quantity).sum()),
          "canceled",int((out.quantity_proxy==0).sum()),"short_before",int(old.sum()),"short_after",int(new.sum()))
    print(out[old].to_string(index=False))


if __name__ == "__main__":
    main()

