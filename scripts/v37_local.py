"""Offline comparison on contiguous local futures trade-price candles."""
from pathlib import Path
import numpy as np
import pandas as pd
from dtbacktest.strategy_v3 import detect_v3, validation_config
from dtbacktest.universe import select_universe

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache"
OUT = ROOT / "runs/v37-local"
STEP = pd.Timedelta(minutes=15)
CFG = validation_config()


def simulate_exit(o,h,l,stamps,funding,i,stop,neckline,target):
    entry = o[i]
    initial_stop = stop
    remaining = 1.
    net = 0.
    first = None
    for s in range(i,min(i+673,len(o))):
        legs = []
        if s==i+672:
            legs.append(("timeout",o[s],remaining))
        elif h[s]>=stop:
            legs.append(("stop",max(o[s],stop),remaining))
        elif remaining==1 and l[s]<=neckline:
            legs.append(("tp1",neckline,.5))
            first = stamps[s]
            stop = entry
            if h[s]>=entry:
                legs.append(("stop",max(o[s],entry),.5))
            elif l[s]<=target:
                legs.append(("tp2",target,.5))
        elif remaining==.5 and l[s]<=target:
            legs.append(("tp2",target,.5))
        for reason,price,size in legs:
            rates = funding.loc[(funding.index>stamps[i]) & (funding.index<=stamps[s])].sum()
            cost = .0005*(entry+price)+.001*(entry+(price if reason in ("timeout","stop") else 0))
            net += size*(entry-price-cost+entry*rates)/(initial_stop-entry)
            remaining -= size
        if remaining==0:
            return s,first,price,reason,net
    return None


def replay(symbol, tape, funding, *, max_peak_gap=None, include_baseline=True):
    bars = tape.resample("4h").agg(dict(open="first", high="max", low="min", close="last",
                                        quote_volume="sum", volume="count"))
    bars = bars[bars.volume == 16]
    if len(bars) < 51:
        return [], [], 0
    ema = bars.close.ewm(span=20, adjust=False).mean()
    low50 = bars.low.shift().rolling(50).min()
    triggers = np.flatnonzero((bars.high >= 1.9*low50) & (bars.high >= 1.4*ema))
    tape = tape.loc[bars.index[0]:bars.index[-1]+15*STEP]
    o,h,l,c = (tape[k].to_numpy() for k in ("open","high","low","close"))
    stamps = tape.index
    rows = []
    cursor = 0
    censored = 0
    for k in triggers:
        if 16*k < cursor:
            continue
        anchor = low50.iloc[k]
        target = 1.05*anchor
        peak = bars.high.iloc[k]
        peak_bar = k
        pump = bars.index[k]
        # A subsequent completed 4H candle must overlap the EMA band.
        j = k+1
        while j<len(bars) and not (bars.low.iloc[j]<=1.1*ema.iloc[j] and bars.high.iloc[j]>=.9*ema.iloc[j]):
            if bars.high.iloc[j] > peak:
                peak = bars.high.iloc[j]
                peak_bar = j
            j += 1
        if j == len(bars):
            break
        # Order of the pullback bar's extremes is unknown. Freeze P before it.
        neckline = bars.low.iloc[j]
        i = (j+1)*16
        while i<len(o) and h[i]<.98*peak:
            neckline = min(neckline,l[i])
            i += 1
        if i==len(o):
            break
        top = h[i]
        top_index = i
        limit = min(i+96,len(o))
        while i<limit:
            if h[i] > top:
                top = h[i]
                top_index = i
            if c[i]>1.03*peak or c[i]<.98*peak:
                break
            i += 1
        if i==len(o):
            break
        if i==limit or c[i]>1.03*peak:
            cursor = i if i==limit else i+1
            continue
        i += 1
        cursor = i+1
        if i==len(o):
            break
        peak_index = 16*peak_bar + int(np.argmax(h[16*peak_bar:16*(peak_bar+1)]))
        peak_gap = stamps[top_index] - stamps[peak_index]
        if max_peak_gap is not None and peak_gap > max_peak_gap:
            continue
        entry,stop = o[i],1.03*top
        if not target<neckline<entry<stop:
            continue
        result = simulate_exit(o,h,l,stamps,funding,i,stop,neckline,target)
        if result is None:
            censored+=1
            break
        s,first,price,reason,net = result
        rows.append(dict(symbol=symbol,pump=pump,pullback=bars.index[j],entry_time=stamps[i],
                         exit_time=stamps[s],entry=entry,stop=stop,peak=peak,tp1=neckline,
                         tp2=target,peak_time=stamps[peak_index],second_peak_time=stamps[top_index],
                         peak_gap_hours=peak_gap / pd.Timedelta(hours=1),tp1_time=first,exit_price=price,reason=reason,net_r=net))
        cursor=s+1
    if not include_baseline:
        return rows, [], censored
    baseline,_ = detect_v3(bars,symbol,CFG,funding)
    old = [dict(symbol=symbol,entry_time=t.ts_entry,exit_time=t.exit_ts,
                net_r=t.net_r-.001*(t.entry+t.exit_price)/(t.stop-t.entry)) for t in baseline]
    return rows,old,censored


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    new,old,coverage=[],[],[]
    symbols = select_universe([p.parent.name for p in CACHE.glob("*/15m.parquet")])
    for symbol in symbols:
        folder = CACHE/symbol
        tape = pd.read_parquet(folder/"15m.parquet").set_index("ts").sort_index()
        tape = tape.loc[(tape.index>=pd.Timestamp(CFG.start,tz="UTC")) &
                        (tape.index<pd.Timestamp(CFG.end,tz="UTC"))]
        if tape.index.has_duplicates:
            raise ValueError(symbol)
        file=folder/"funding.parquet"
        rates=pd.read_parquet(file).rate if file.exists() else pd.Series(dtype=float,index=pd.DatetimeIndex([],tz="UTC"))
        for _,part in tape.groupby((tape.index.to_series().diff()!=STEP).cumsum()):
            if len(part)<51*16:
                continue
            a,b,n=replay(symbol,part,rates)
            new.extend(a)
            old.extend(b)
            coverage.append(dict(symbol=symbol,start=part.index[0],end=part.index[-1],bars=len(part),
                                 funding_file=file.exists(),unfinished=n))
    for name,rows in (("v37_proxy",new),("v34",old),("coverage",coverage)):
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    print(len(new),len(old),len(coverage))


if __name__=="__main__":
    main()
