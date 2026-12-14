"""H27. Single market order after a complete minute, no passive fill assumptions."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import pandas as pd
from dtbacktest.v4 import MIN,FOUR,Position,Plan,Market,CFG
from scripts.v41_cross import crosses
from scripts.v41_replay_orders import offers,tradable,combine
from scripts.v41_continuous import inventory, history, EarlyLoader, Loader, CUT, BEGIN, END, OUT, CACHE
from scripts.v41_h20 import ranks, score


class Active(Position):
    def __init__(self,peak,stamp,entry,slip):
        super().__init__(Plan(mode="market"),peak,stamp,entry,slip)
        # Price is unknown at placement. One planned R is fixed before activation.
        self.risk = .06*peak
        self.exit_next = False

    def close(self,ts,price,reason,size=None):
        if reason=="tp":
            self.exit_next = True
            self.path.append((self.pnl(self.mark)+self.carry-self.cost-self.drag)/self.risk)
            return None
        return super().close(ts,price,reason,size)

    def step(self,ts,bar,rate=0.,timeout=False):
        if self.exit_next:
            self.carry += rate*self.qty*bar[0]
            return self.close(ts,bar[0],"tp_market")
        self.mark = bar[3]
        return super().step(ts,bar,rate,timeout)


def active_trial(stamp,peak,slip,load,end,*,delay=0):
    if delay not in (0,1):
        raise ValueError("unsupported minute delay")
    pos = None
    ts = stamp
    while ts+FOUR<=end:
        block,rates = load(ts)
        offset = 0
        if pos is None:
            hit = next((i for i,row in enumerate(block) if crosses(row[1],.95*peak)),None)
            if hit is None or hit+1+delay>=240 or block[hit,3]>=1.01*peak:
                return None
            offset = hit+1+delay
            pos = Active(peak,ts+offset*MIN,block[offset,0],slip)
        for i in range(offset,240):
            now = ts+i*MIN
            closed = pos.step(now,block[i],rates.get(i,0.),now>=pos.expires)
            if closed is not None:
                return closed
        ts += FOUR
    if pos is None or end!=END:
        raise ValueError(f"unresolved before sample end at {end} after {stamp}")
    return dict(entry=pos.stamp,first=pos.first,reason="open",unrealized=pos.path[-1])


def one(job,source=offers,*,delay=0):
    sym = job[0]
    early,late = EarlyLoader(sym),Loader(sym,None)
    def load(ts):
        return (early if ts<CUT else late)(ts)
    plans,events = [],[]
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
            peak = m.c[anchor]
            row = active_trial(stamp,peak,CFG.slippage_rate(m.qv[t]),block,end,delay=delay)
            if row is None:
                return None
            row.update(symbol=symbol,placed=stamp,anchor=m.bars.index[anchor])
            events.append(row)
            # offers() expects the watched level; only the ledger stores the execution price.
            return SimpleNamespace(first=.95*peak,anchor=row["anchor"],exit=row.get("exit",end))
        for order in source(m,sym,None,set(),execute):
            stamp = order["placed"]
            cap = volume[part.index.get_loc(stamp)]/28800*.06*order["limit"]/.95
            plans.append((sym,stamp,order["limit"],order["previous_close"],cap))
    return plans,events


def replay(*,delay=0):
    jobs = inventory()
    records = {}
    for n in (4,2,1):
        pending = []
        with ThreadPoolExecutor(n) as pool:
            queue = [(job,pool.submit(one,job,delay=delay)) for job in jobs]
            for i,(job,future) in enumerate(queue,1):
                try:
                    records[job[0]] = future.result()
                except Exception as exc:
                    print(job[0],str(exc)[:140],flush=True)
                    pending.append(job)
                if i%150==0:
                    print(i,"of",len(jobs),"failed",len(pending),flush=True)
        jobs = pending
        if not jobs:
            break
    if jobs:
        raise RuntimeError([job[0] for job in jobs])
    plans,events = [],[]
    for sym in sorted(records):
        a,b = records[sym]
        plans.extend(a)
        events.extend(b)
    d = combine(plans,events)
    for row in events:
        if row["reason"]=="open":
            print("unresolved parent",row["symbol"],row["placed"],flush=True)
    if not delay and d.entry.notna().ne(d.exit.notna()).any():
        raise ValueError("unresolved eligible position requires an open ledger")
    d.to_parquet(CACHE/("h44-market.parquet" if delay else "h27-market.parquet"),index=False)
    return d


if __name__=="__main__":
    score(replay(),ranks(OUT/"historical-ranks.csv",BEGIN,END),"h27")
