"""H22. Precommitted one-minute activation delay. Standalone historical replay."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import pandas as pd
from scripts.v41_replay_orders import Market, CFG, FOUR, offers, tradable, trial, combine
from scripts.v41_continuous import inventory, history, EarlyLoader, Loader, CUT, BEGIN, END, OUT, CACHE
from scripts.v41_h20 import ranks, score


def delayed(stamp,peak,slip,loader,end):
    # Verify OHLC against the full 4h block first. The first minute cannot fill.
    data,rates = loader(stamp)
    if data[1,0]>=.95*peak:
        return dict(reason="rejected")
    def active(ts):
        if ts!=stamp:
            return loader(ts)
        block = data.copy()
        block[0] = data[1,0]
        return block,rates
    return trial(stamp,peak,slip,active,True,end,report_open=True)


def run_symbol(job):
    sym = job[0]
    early,late = EarlyLoader(sym),Loader(sym,None)
    def load(ts):
        return (early if ts<CUT else late)(ts)
    plans,events,missed = [],[],[]
    for part in tradable([history(job)]):
        if len(part)<86:
            continue
        m = Market(part,load)
        end = part.index[-1]+FOUR
        volume = part.volume.rolling(6).sum().shift().to_numpy()
        def execute(m,symbol,t,anchor):
            stamp = m.bars.index[t]
            def block(ts):
                return m.block(m.bars.index.get_loc(ts))[:2]
            row = delayed(stamp,m.c[anchor],CFG.slippage_rate(m.qv[t]),block,end)
            if row["reason"] in ("unfilled","rejected"):
                missed.append((symbol,stamp,row["reason"]))
                return None
            if row["reason"]=="open":
                raise ValueError(f"unresolved: {symbol} {stamp}")
            if row["entry"]<=stamp:
                raise ValueError("premature execution")
            row.update(symbol=symbol,placed=stamp,anchor=m.bars.index[anchor])
            events.append(row)
            return SimpleNamespace(first=row["first"],anchor=row["anchor"],exit=row["exit"])
        for order in offers(m,sym,None,set(),execute):
            stamp = order["placed"]
            cap = volume[part.index.get_loc(stamp)]/28800*.035*order["limit"]/.95
            plans.append((sym,stamp,order["limit"],order["previous_close"],cap))
    return plans,events,missed


def replay():
    orders,fills,missed = [],[],[]
    with ThreadPoolExecutor(4) as pool:
        for i,(o,f,m) in enumerate(pool.map(run_symbol,inventory()),1):
            orders.extend(o)
            fills.extend(f)
            missed.extend(m)
            if i%150==0:
                print(i,len(orders),len(fills),len(missed),flush=True)
    d = combine(orders,fills)
    d.to_parquet(CACHE/"delay-standing.parquet",index=False)
    pd.DataFrame(missed,columns=["symbol","placed","status"]).to_csv(CACHE/"delay-misses.csv",index=False)
    return d


def compare(d):
    book = score(d,ranks(OUT/"historical-ranks.csv",BEGIN,END),"h22")
    old = pd.read_csv(OUT/"h20-book.csv",parse_dates=["placed","entry"])
    key = ["symbol","placed"]
    diff = old[key+["entry","r"]].merge(book[key+["entry","r"]],on=key,how="outer",validate="1:1",
                                        suffixes=("_h20","_delay"),indicator=True)
    missed = pd.read_csv(CACHE/"delay-misses.csv",parse_dates=["placed"])
    diff = diff[diff.entry_h20.ne(diff.entry_delay) | (diff.r_h20-diff.r_delay).abs().gt(1e-10)]
    diff = diff.merge(missed,on=key,how="left",validate="1:1")
    diff.to_csv(OUT/"h22-changes.csv",index=False)
    print(diff._merge.value_counts(),flush=True)


if __name__=="__main__":
    compare(replay())
