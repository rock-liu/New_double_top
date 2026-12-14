"""Rebuild H51 from all historical symbols with the same generator and allocator as paper."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts.v41_h51_ledger import signals,portfolio
from scripts.v41_trigger import (inventory,history,generate,combine,CACHE,OUT,BEGIN,CUT,END,
                                EarlyLoader,Loader,ranks,MIN)
from scripts.v41_confirmed import activate
from scripts.v41_reserve import reserve
from scripts.v41_budget import scale


def job(item):
    sym = item[0]
    early,late = EarlyLoader(sym),Loader(sym,None)
    def load(ts):
        return (early if ts<CUT else late)(ts)
    return generate(sym,history(item),load,delay=1,fixed=True,start=BEGIN,paper_end=END)


def main():
    plans,events = [],[]
    items = inventory()
    with ThreadPoolExecutor(4) as pool:
        for i,(p,f) in enumerate(pool.map(job,items),1):
            plans.extend(p)
            events.extend(f)
            if i%150==0:
                print(i,len(items),flush=True)
    d = combine(plans,events)
    ref = pd.read_parquet(CACHE/"h48-market.parquet")
    fields = ["symbol","placed","previous_close","priority","limit","cap","entry","exit","reason","r","stress"]
    pd.testing.assert_frame_equal(d[fields],ref[fields],check_exact=True)
    x = pd.read_csv(OUT/"h51-limits.csv",parse_dates=["entry","observed"],float_precision="round_trip")
    inputs = {(r.symbol,r.observed):(r.confirm_close,r.sell_volume) for r in x.itertuples()}
    cand = d.dropna(subset=["entry"]).reset_index(drop=True)
    stream = signals(cand,inputs)
    indexed = x.set_index(["symbol","entry"]).loc[list(zip(cand.symbol,cand.entry))].reset_index()
    expected = scale(activate(cand,1),indexed)
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    report = []
    for double in (False,True):
        log = portfolio(stream,table,double)
        if log["opened"]:
            raise ValueError("unexpected open")
        book = pd.DataFrame(log["settled"])
        base,_ = reserve(expected,double,table,size_cap=True)
        if not double:
            base = pd.read_csv(OUT/"h51-book.csv",parse_dates=["entry","exit"],float_precision="round_trip")
            base["net"] = base.r
        if list(zip(book.symbol,pd.to_datetime(book.entry,utc=True),pd.to_datetime(book.exit,utc=True)))!=list(
                zip(base.symbol,base.entry,base.exit)):
            raise ValueError("changed portfolio")
        for lhs,rhs in [("risk","risk"),("net_r","net"),("balance","balance")]:
            np.testing.assert_allclose(book[lhs],base[rhs],rtol=1e-12,atol=1e-12)
        report.append(dict(double=double,symbols=len(items),plans=len(d),confirmed=len(stream),
            settled=len(book),net=book.net_r.mean(),final=book.balance.iloc[-1]))
    pd.DataFrame(report).to_csv(OUT/"h51-parity.csv",index=False)
    print(report)


if __name__=="__main__":
    main()
