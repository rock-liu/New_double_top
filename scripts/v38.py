"""Closed-bar double-top experiments. Run with python -m scripts.v38."""
from dataclasses import dataclass, asdict
import json
import numpy as np
import pandas as pd
from dtbacktest import universe
from scripts.v37_local import CACHE, ROOT, STEP, simulate_exit
from scripts.version_audit import account, segments, measure, START, END

OUT = ROOT / "runs/v38"
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))


@dataclass(frozen=True)
class Rule:
    floor: float = .90
    mode: str = "break"
    momentum: str = "bear"
    retry: bool = False


RULES = {"V3.7": Rule(.98, "legacy", "off"),
         "zone90": Rule(.90, "single", "off"),
         "two": Rule(.90, "two", "off"),
         "break": Rule(momentum="off"),
         "hour": Rule(mode="hour"),
         "dif4": Rule(momentum="dif4"),
         "hist4": Rule(momentum="hist4"),
         "floor95": Rule(.95), "floor93": Rule(.93), "floor92": Rule(.92),
         "retry": Rule(retry=True), "V3.8": Rule()}


def macd(close):
    dif = close.ewm(span=12, adjust=False).mean()-close.ewm(span=26, adjust=False).mean()
    return dif.to_numpy(), (dif-dif.ewm(span=9, adjust=False).mean()).to_numpy()


def confirm(rule, start, limit, peak, h, l, c, hist, weak):
    top = 0.
    count = 0
    for i in range(start, limit):
        top = max(top, h[i])
        if c[i] > 1.03*peak:
            return None, i+1
        if rule.mode == "legacy":
            if c[i] < .98*peak:
                return (i+1, top), i+1
            continue
        count = count+1 if c[i] < .98*min(peak, top) else 0
        if rule.mode == "hour":
            if (i+1)%4 or not count or i-start < 3:
                continue
        elif count < (1 if rule.mode == "single" else 2):
            continue
        if rule.mode == "break" and c[i] >= min(l[i-4:i]):
            continue
        if rule.momentum == "bear" and hist[i] >= 0:
            continue
        if rule.momentum in ("dif4", "hist4") and not weak((i+1)//16-1):
            continue
        return (i+1, top), i+1
    return None, limit


def replay(symbol, mark, rates, trade=None, rules=RULES):
    trade = mark if trade is None else trade
    if not mark.index.equals(trade.index) or not mark.index.to_series().diff().dropna().eq(STEP).all():
        raise ValueError(f"{symbol}: unsynchronized or discontinuous candles")
    bars = mark.resample("4h").agg(dict(high="max", low="min", close="last", open="count"))
    bars = bars[bars.open == 16]
    ema = bars.close.ewm(span=20, adjust=False).mean()
    low = bars.low.shift().rolling(50).min()
    triggers = np.flatnonzero((bars.high >= 1.9*low) & (bars.high >= 1.4*ema))
    if not len(triggers):
        return
    stamps = mark.loc[bars.index[0]:bars.index[-1]+15*STEP].index
    h,l,c = (mark[k].loc[stamps].to_numpy() for k in ("high","low","close"))
    o,tl = (trade[k].loc[stamps].to_numpy() for k in ("open","low"))
    _,hist = macd(pd.Series(c))
    dif4,hist4 = macd(bars.close)
    touches = np.flatnonzero((bars.low <= 1.1*ema) & (bars.high >= .9*ema))
    highs = bars.high.to_numpy()
    for label, rule in rules.items():
        cursor = 0
        for k in triggers:
            if 16*k < cursor:
                continue
            pos = touches.searchsorted(k, side="right")
            if pos == len(touches):
                break
            j = touches[pos]
            peak = max(highs[k:j])
            target = 1.05*low.iloc[k]
            start = (j+1)*16
            hits = np.flatnonzero(h[start:] >= rule.floor*peak)
            if not len(hits):
                break
            zone = start+hits[0]
            neck = min(l[j*16:zone])
            indicator = dif4 if rule.momentum == "dif4" else hist4
            def weak(last):
                return last > j and 0 < max(indicator[k:j]) and max(indicator[j+1:last+1]) < max(indicator[k:j])
            limit = min(zone+96, len(o))
            for attempt in range(1+int(rule.retry)):
                signal,cursor = confirm(rule, zone, limit, peak, h,l,c,hist,weak)
                if signal is None:
                    break
                i,top = signal
                cursor = i+1
                if i >= len(o):
                    break
                stop = 1.03*top
                if not target < neck < o[i] < stop:
                    break
                result = simulate_exit(o,h,tl,stamps,rates,i,stop,neck,target)
                row = dict(version=label,symbol=symbol,pump=bars.index[k],pull=bars.index[j],
                           zone=stamps[zone],peak=peak,top=top,entry_time=stamps[i],entry=o[i],
                           stop=stop,tp1=neck,tp2=target,attempt=attempt+1)
                if result is None:
                    yield dict(row, reason="unfinished")
                    cursor = len(o)
                    break
                s,first,price,reason,net = result
                yield dict(row,exit_time=stamps[s]+STEP,exit_price=price,reason=reason,net_r=net,tp1_time=first)
                cursor = s+1
                if not rule.retry or attempt or reason!="stop" or first is not None or cursor>=limit:
                    break
                # Only a new touch after a full stop can start a second confirmation.
                fresh = np.flatnonzero(h[cursor:limit]>=rule.floor*peak)
                if not len(fresh) or np.any(c[i:cursor]>1.03*peak):
                    break
                zone = cursor+fresh[0]


def stats(ledger, begin, end):
    equity = np.r_[10000.,ledger.balance]
    r = ledger.r
    # Cluster by entry month, allowing dependence between trades in a month.
    sums = (r-r.mean()).groupby(ledger.entry.dt.strftime("%Y-%m")).sum()
    n = len(sums)
    half = 1.96*np.sqrt((sums**2).sum()*n/(n-1))/len(r) if n>1 else np.nan
    months = pd.period_range(begin.strftime("%Y-%m"), (end-STEP).strftime("%Y-%m"),freq="M").astype(str)
    return dict(n=len(r),win=(r>0).mean(),mean_r=r.mean(),lo=r.mean()-half,hi=r.mean()+half,
                ret=equity[-1]/10000-1,dd=(1-equity/np.maximum.accumulate(equity)).max(),
                hit25=int(equity.min()<=2500),
                ruin_mc=measure(ledger,months)["touch_25pct"] if len(r)>=100 and r.mean()>0 else np.nan)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    symbols = universe.select_universe([p.parent.name for p in CACHE.glob("*/15m.parquet")])
    table = universe.top_mcap_by_quarter(universe.load_mcap_table())
    rows, coverage = [], []
    for sym in symbols:
        folder = CACHE/sym
        path = folder/"funding.parquet"
        rates = pd.read_parquet(path).rate if path.exists() else EMPTY
        for tape in segments(folder/"15m.parquet", STEP):
            if len(tape)<816:
                continue
            coverage.append([sym,tape.index[0],tape.index[-1],len(tape),path.exists()])
            rows.extend(replay(sym,tape,rates))
    pd.DataFrame(coverage,columns=["symbol","start","end","bars","funding"]).to_csv(OUT/"coverage.csv",index=False)
    signals = pd.DataFrame(rows)
    signals.to_csv(OUT/"signals.csv",index=False)
    split = pd.Timestamp("2025-11-01",tz="UTC")
    ledgers, summary = [], []
    for label,group in signals.groupby("version"):
        inputs = [(t.entry_time,t.exit_time,t.symbol,t.net_r,(t.stop-t.entry)/t.entry,0.)
                  for t in group.itertuples() if t.reason!="unfinished"]
        for period, subset in [("all",inputs),("early",[t for t in inputs if t[1]<=split]),
                               ("late",[t for t in inputs if t[0]>=split])]:
            ledger = account(subset,label,table)
            ledgers.append(ledger.assign(version=label,period=period))
            metrics = stats(ledger, split if period=="late" else START, split if period=="early" else END)
            summary.append(dict(version=label,period=period,signals=len(subset),**metrics))
    pd.concat(ledgers).to_csv(OUT/"ledger.csv",index=False)
    report = pd.DataFrame(summary)
    report.to_csv(OUT/"summary.csv",index=False)
    config = dict(version=(ROOT/"VERSION").read_text().strip(),start=str(START),end=str(END),
                  split=str(split),rules={k:asdict(v) for k,v in RULES.items()})
    (OUT/"rules.json").write_text(json.dumps(config,indent=2))
    print(report[report.period=="all"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
