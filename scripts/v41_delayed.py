"""H119. Carry full risk through a delayed stop until the next minute closes."""
import numpy as np
import pandas as pd
from scripts.v41_settlement import settle_trade, flow, tape, portfolio, MIN, CFG, inputs, scenario, OUT


def deferred(t, qty, double, now, refs, load):
    if now==t.exit:
        net,short,_ = settle_trade(t,qty,double,refs,load)
        return None if short else net
    if now!=t.exit+MIN or t.reason!="stop" or t.exit.minute==0:
        raise ValueError("unsupported deferral or funding boundary")
    stamp = t.exit-MIN
    prints = load(t.symbol,stamp)
    result = flow(prints[prints.time<now.value//1000000],stamp.value//1000000,qty,False,t.stop)
    if not np.isfinite(result["vwap"]) or result["offset_ms"]+result["wait_ms"]<60000:
        raise ValueError("unverified delayed buy")
    last = max(t.price,result["vwap"])
    slip = t.slip*t.unit/(t.first+t.price)
    net = (t.first-last-(t.first+last)*(CFG.taker_fee+(1+int(double))*slip))/t.unit+t.funding
    return min(net,-1.10) if refs["sell"]<qty else net


def main():
    g,table,caps,joint = inputs()
    output = []
    for double in (False,True):
        ref,_,_ = scenario(g,table,caps,double,**joint)
        delays,thin = [],[]
        def settle(t,qty,stress,now):
            legs = caps.loc[(t.symbol,t.entry)]
            if len(legs)!=2 or dict(zip(legs.side,legs.stamp))!={"sell":t.entry,"buy":t.exit-MIN}:
                raise ValueError("invalid legs")
            refs = dict(zip(legs.side,legs.reference))
            net = deferred(t,qty,stress,now,refs,lambda s,m:tape(s,m)[0])
            if net is None:
                delays.append((t.symbol,t.exit,qty*t.unit,int(g.placed.eq(now).sum())))
            elif refs["sell"]<qty or (t.reason!="stop" and refs["buy"]<qty):
                thin.append(t.symbol)
            return net
        book = portfolio(g.itertuples(),table,(g.exit.max()+MIN).ceil("4h"),double,settle_at=settle)
        if book["opened"]:
            raise ValueError("unclosed positions")
        a = pd.DataFrame(book["settled"])
        a.entry = pd.to_datetime(a.entry)
        a.exit = pd.to_datetime(a.exit)
        d = a.set_index(["symbol","entry"])
        b = ref.set_index(["symbol","entry"])
        common = b.index.intersection(d.index)
        print(delays,thin)
        output.append(dict(double=double,n=len(a),mean=a.net.mean(),balance=book["balance"],
                           added=len(d)-len(common),removed=len(b)-len(common),
                           resized=int(((d.loc[common,"risk"]-b.loc[common,"risk"]).abs()>1e-10).sum()),
                           delayed=len(delays),risk_usdt_minutes=sum(r[2] for r in delays),
                           concurrent_decisions=sum(r[3] for r in delays),thin=len(thin),
                           delta_usdt=book["balance"]-ref.balance.iloc[-1]))
    result = pd.DataFrame(output)
    print(result.to_string(index=False))
    result.to_csv(OUT/"h119-delayed.csv",index=False)


if __name__=="__main__":
    main()
