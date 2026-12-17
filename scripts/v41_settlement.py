"""H118. Price paper exits in event order, bounded by the settlement minute."""
import numpy as np
import pandas as pd
from dtbacktest.v4 import CFG
from scripts.v41_joint_book import portfolio, MIN
from scripts.v41_hour_capacity import inputs, scenario, OUT
from scripts.v41_wait_size_feedback import tape, flow


def stop_price(prints, stamp, stop, qty, price):
    start = stamp.value//1_000_000
    current = prints[prints.time.between(start,start+59999)]
    estimate = flow(current,start,qty,False,stop)
    short = not np.isfinite(estimate["vwap"])
    proxy = current.price.max() if short else estimate["vwap"]
    return max(price,proxy),short


def settle_trade(t, qty, double, references, load):
    if set(references)!={"sell","buy"} or not all(np.isfinite(q) and q>=0 for q in references.values()):
        raise ValueError("invalid capacity")
    last, short = t.price, False
    if t.reason=="stop":
        stamp = t.exit-MIN
        last, short = stop_price(load(t.symbol,stamp),stamp,t.stop,qty,last)
    slip = t.slip*t.unit/(t.first+t.price)
    net = (t.first-last-(t.first+last)*(CFG.taker_fee+(1+int(double))*slip))/t.unit+t.funding
    insufficient = min(references.values())<qty
    if short or insufficient:
        net = min(net,-1.10)
    return net,short,insufficient


def main():
    g,table,caps,joint = inputs()
    result, details = [], []
    for double in (False,True):
        ref,_,_ = scenario(g,table,caps,double,**joint)
        issues = []
        def settle(t,qty,stress):
            legs = caps.loc[(t.symbol,t.entry)]
            if len(legs)!=2 or dict(zip(legs.side,legs.stamp))!={"sell":t.entry,"buy":t.exit-MIN}:
                raise ValueError("misaligned capacity")
            net,short,insufficient = settle_trade(t,qty,stress,dict(zip(legs.side,legs.reference)),
                                                  lambda s,m:tape(s,m)[0])
            if short or insufficient:
                issues.append((t.symbol,t.entry,short,insufficient))
            return net
        book = portfolio(g.itertuples(),table,g.exit.max().ceil("4h"),double,settle=settle)
        a = pd.DataFrame(book["settled"])
        a.entry = pd.to_datetime(a.entry)
        d = a.set_index(["symbol","entry"])
        b = ref.set_index(["symbol","entry"])
        common = b.index.intersection(d.index)
        if len(common)!=len(b) or len(common)!=len(d):
            raise ValueError("selection differs, cannot attribute on a shared ledger")
        fixed = []
        for t in ref.itertuples():
            key = (t.symbol,t.entry)
            original = g.loc[t.Index]
            qty = t.risk/t.unit
            legs = caps.loc[key]
            references = dict(zip(legs.side,legs.reference))
            net,short,thin = settle_trade(original,qty,double,references,lambda s,m:tape(s,m)[0])
            fixed.append(net)
            if short or thin:
                detail = dict(double=double,symbol=t.symbol,entry=t.entry,exit=t.exit,
                              quantity=qty,sell=references["sell"],buy=references["buy"],
                              short_after_trigger=short,short_full_minute=thin,
                              old_net=t.net,fixed_net=net)
                if short:
                    stamp = t.exit-MIN
                    raw = flow(tape(t.symbol,stamp)[0],stamp.value//1000000,qty,False,t.stop)
                    detail.update(remaining=raw["remaining"],trigger_offset_ms=raw["offset_ms"],
                                  prior_fill_offset_ms=raw["offset_ms"]+raw["wait_ms"])
                details.append(detail)
        direct = (np.array(fixed)-ref.net.to_numpy())*ref.risk.to_numpy()
        delta = book["balance"]-ref.balance.iloc[-1]
        result.append(dict(double=double,n=len(a),mean=a.net.mean(),balance=book["balance"],
                           fixed_changes=int((np.abs(np.array(fixed)-ref.net.to_numpy())>1e-10).sum()),
                           direct_usdt=direct.sum(),feedback_usdt=delta-direct.sum(),
                           added=len(d)-len(common),removed=len(b)-len(common),
                           changed_net=int(((b.loc[common,"net"]-d.loc[common,"net"]).abs()>1e-10).sum()),
                           delta_usdt=book["balance"]-ref.balance.iloc[-1],
                           short_after_trigger=sum(int(x[2]) for x in issues),
                           short_full_minute=sum(int(x[3]) for x in issues)))
        print(issues)
    pd.DataFrame(details).to_csv(OUT/"h118-exceptions.csv",index=False)
    out = pd.DataFrame(result)
    print(out.to_string(index=False))
    out.to_csv(OUT/"h118-settlement.csv",index=False)


if __name__=="__main__":
    main()
