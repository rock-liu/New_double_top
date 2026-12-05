"""V3.7 independent three-symbol case study. All timestamps in UTC."""
import json
from functools import lru_cache
import pandas as pd

from dtbacktest import indicators,store
from dtbacktest.strategy_v3 import detect_v3,validation_config
from scripts.v37_data import SYMBOLS,START,END,cached

STEP=pd.Timedelta(minutes=15)
DAY=pd.Timedelta(days=1)
OUT=store.ROOT/"runs"/"v3.7"
SINCE=pd.Timestamp("2026-10-01",tz="UTC")


def four(frame):
    return frame.resample("4h").agg(dict(open="first",high="max",low="min",close="last",
                                         quote_volume="sum",volume="sum"))


@lru_cache(maxsize=48)
def minutes(symbol,kind,day):
    return cached(symbol,kind,"1m",day,day+DAY)


def finer(symbol,kind,ts):
    return minutes(symbol,kind,ts.floor("D")).loc[ts:ts+STEP-pd.Timedelta(minutes=1)]


def funding(symbol):
    path=store.CACHE_DIR/"v37"/(symbol+"_funding.parquet")
    if not path.exists():
        url=f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&startTime={START.value//10**6}&endTime={END.value//10**6-1}&limit=1000"
        rates=pd.DataFrame(json.loads(store._get(url)))
        if len(rates)>=1000:
            raise ValueError("funding pagination required")
        rates.index=pd.to_datetime(rates.fundingTime,unit="ms",utc=True)
        rates["payment"]=rates.fundingRate.astype(float)*rates.markPrice.astype(float)
        rates[["payment"]].to_parquet(path)
    return pd.read_parquet(path).payment


def study(symbol, *, closed_pump=False):
    m=cached(symbol,"markPriceKlines","15m",START,END)
    t=cached(symbol,"klines","15m",START,END)
    rates=funding(symbol)
    h=four(m)
    prev=h.close.ewm(span=20,adjust=False).mean().shift()
    low50=h.low.shift().rolling(50).min()
    dif,dea,_=indicators.macd(h.close.to_numpy(),12,26,9)
    h["dif"],h["dea"]=dif,dea
    q=t.quote_volume.rolling(96).sum()
    log=[]; deals=[]
    state="idle"
    def event(ts,kind,**details):
        log.append(dict(symbol=symbol,time=ts,event=kind,**details))
    def finish(ts,price,weight,reason):
        nonlocal pnl,remaining
        cost=.0005*(entry+price)+.001*(entry+(price if reason in ("stop","timeout") else 0))
        fund=rates[(rates.index>entered)&(rates.index<=ts)].sum()
        pnl+=weight*(entry-price-cost+fund)/risk
        remaining-=weight
        event(ts,reason,price=price,quantity=weight)
        if remaining==0:
            deals.append(dict(symbol=symbol,entry_time=entered,exit_time=ts,net_r=pnl,**meta))
    for ts,b in m.iterrows():
        base=ts.floor("4h"); end=ts+STEP
        if pd.isna(low50[base]): continue
        tick=t.loc[ts]
        if state=="pending":
            entry=tick.open
            if not target<n<entry<stop:
                event(ts,"skip_levels",entry=entry,N=n,T2=target,stop=stop)
                state="idle"
            else:
                risk=stop-entry; entered=ts; pnl=0.; remaining=1.
                meta=dict(entry=entry,P=peak,H=top,N=n,T2=target,stop=stop,L50=anchor,
                          rr1=(entry-n)/risk,rr_blended=(entry-(n+target)/2)/risk,
                          qv24=q.loc[ts-STEP],dif=signal_dif,dea=signal_dea)
                event(ts,"entry",**meta)
                state="position"
        if state=="position":
            if ts-entered>=7*DAY:
                finish(ts,tick.open,remaining,"timeout");state="idle"
            elif b.high>=stop or tick.low<=(n if remaining==1 else target):
                marks=finer(symbol,"markPriceKlines",ts)
                prints=finer(symbol,"klines",ts)
                for stamp,minute in marks.iterrows():
                    price=prints.loc[stamp]
                    limit=n if remaining==1 else target
                    if minute.high>=stop:
                        if price.low<=limit: event(stamp,"ambiguous_stop_first")
                        finish(stamp,max(price.open,stop),remaining,"stop")
                    elif price.low<=limit:
                        if remaining==1:
                            finish(stamp,n,.5,"tp1")
                            stop=entry
                            if minute.high>=stop:
                                event(stamp,"ambiguous_breakeven")
                                finish(stamp,max(price.open,stop),remaining,"stop")
                        if remaining and price.low<=target: finish(stamp,target,remaining,"tp2")
                    if not remaining:
                        state="idle";break
            continue
        upper=1.1*19*prev[base]/(21-2*1.1)
        lower=.9*19*prev[base]/(21-2*.9)
        if state=="idle":
            if closed_pump:
                if end != base+16*STEP:
                    continue
                candle=h.loc[base]
                ema_close=(19*prev[base]+2*candle.close)/21
                if candle.high < max(1.9*low50[base],1.4*ema_close):
                    continue
                anchor=low50[base];target=1.05*anchor;peak=candle.high
                state="rise";event(end,"pump",L50=anchor,high=peak)
                continue
            if b.high<max(1.9*low50[base],1.4*19*prev[base]/(21-2*1.4)):continue
            anchor=low50[base];target=1.05*anchor;peak=b.high
            state="rise";event(end,"pump",L50=anchor,high=b.high)
            # Trigger bar order uncertain; allow a return on later minutes.
            seq=finer(symbol,"markPriceKlines",ts)
            trigger=max(1.9*anchor,1.4*19*prev[base]/(21-2*1.4))
            first=seq[seq.high>=trigger].index[0]
            peak=seq.loc[first,"high"]
            seq=seq.loc[seq.index>first]
        elif state=="rise":
            if b.low>upper or b.high<lower:
                peak=max(peak,b.high);continue
            seq=finer(symbol,"markPriceKlines",ts)
        else:
            seq=None
        if state=="rise":
            for stamp,minute in seq.iterrows():
                if minute.low<=upper and minute.high>=lower:
                    if minute.high>peak: event(stamp,"ambiguous_peak_order")
                    peak=max(peak,minute.open)
                    n=minute.low
                    eligible=base+pd.Timedelta(hours=4)
                    state="pullback"
                    event(eligible,"pullback_confirm",P=peak,L50=anchor,T2=target)
                    break
                peak=max(peak,minute.high)
            if state=="pullback":
                n=min(n,seq.loc[stamp:,"low"].min())
            continue
        if state=="pullback":
            if ts<eligible or b.high<.98*peak:
                n=min(n,b.low);continue
            top=b.high;deadline=ts+DAY;state="zone"
            event(end,"zone",P=peak,N=n,H=top)
        if state=="zone":
            top=max(top,b.high)
            if b.close>1.03*peak or (end>=deadline and b.close>=.98*peak):
                event(end,"breakout" if b.close>1.03*peak else "expired",close=b.close,P=peak)
                state="idle"
            elif b.close<.98*peak:
                stop=1.03*top;state="pending"
                last=end.floor("4h")-pd.Timedelta(hours=4)
                signal_dif,signal_dea=h.at[last,"dif"],h.at[last,"dea"]
                event(end,"reversal",H=top,E_reference=b.close,N=n,T2=target)
    baseline,_=detect_v3(four(t),symbol,validation_config(),rates*0)
    baseline_rows=[]
    for d in baseline:
        if d.ts_entry<SINCE:continue
        D=d.stop-d.entry
        f=rates[(rates.index>d.ts_entry)&(rates.index<=d.exit_ts)].sum()
        baseline_rows.append(dict(symbol=symbol,entry_time=d.ts_entry,exit_time=d.exit_ts,
                                  net_r=d.net_r+(f-.001*(d.entry+d.exit_price))/D))
    return log,[d for d in deals if d["entry_time"]>=SINCE],baseline_rows,state


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    logs=[];new=[];old=[]
    for symbol in SYMBOLS:
        l,a,b,state=study(symbol);logs+=l;new+=a;old+=b
        print(symbol,len(a),len(b),state,flush=True)
    for name,rows in (("events",logs),("v37",new),("v34",old)):
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
