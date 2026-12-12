"""Offline version audit. Reads only local market data; monthly block Monte Carlo."""
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace
import heapq
import numpy as np
import pandas as pd
from dtbacktest import universe
from dtbacktest.config import Config
from dtbacktest.signals import detect_trades
from dtbacktest.strategy_v2 import detect_v2
from dtbacktest.strategy_v3 import detect_v3, validation_config
from scripts import v36_experiments as v36
from scripts import v37_local as proxy
from scripts.v37_entry_pairs import compare
from scripts.audit_box_v3 import detect_v3 as detect_box
from scripts.validate_v34_15m import replay as replay_execution, VARIANTS

OUT = proxy.ROOT/"runs/version-audit"
BASE = replace(Config(), double_mult=2.)
V34 = validation_config()
STEP = proxy.STEP
FOUR = 16*STEP
START,END = (pd.Timestamp(x,tz="UTC") for x in (BASE.start,BASE.end))
MONTHS = pd.period_range(START.strftime("%Y-%m"),(END-STEP).strftime("%Y-%m"),freq="M").astype(str)
RULES = {"V3.0":replace(BASE,v3_stop_mult=1.2,v3_min_qv24=0),
         "V3.1":replace(BASE,double_mult=1.5,v3_stop_mult=1.2,v3_min_rr=5,v3_min_qv24=1e7),
         "V3.2":replace(BASE,double_mult=1.5,v3_stop_mult=1.2),
         "V3.3":replace(V34,maker_fee=BASE.maker_fee),"V3.4":V34}
RISKS = {"A0":(0,0,0,False),"A1":(.5,0,0,False),"A2":(0,.05,0,False),
         "A3":(.5,.05,0,False),"B1":(0,0,1.25,False),"B2":(0,0,1.5,False),
         "B3":(0,0,2,False),"C1":(.5,.05,1.5,False),"D1":(0,0,0,True),"D2":(.5,.05,1.5,True)}


def segments(path,step):
    d=pd.read_parquet(path).set_index("ts").sort_index()
    assert d.index.is_unique
    d=d.loc[(d.index>=START)&(d.index<END)]
    for _,g in d.groupby(d.index.to_series().diff().ne(step).cumsum()):
        yield g


def scan(symbol,bars,tape,f,groups):
    def add(version,ts,end,r,dist,priority=0.):
        groups[version].append((ts,end,symbol,float(r),float(dist),float(priority)))
    gain=bars.close.pct_change(BASE.gainers_lookback_bars).shift()
    for label,cfg in (("V1",BASE),("V1-momentum030",replace(BASE,momentum_ratio=.3)),
                      ("V1-cond1-extra",replace(BASE,cond1_extra=True)),
                      ("V1-breakeven1R",replace(BASE,breakeven_at_r=1)),
                      ("V1-volume20m",replace(BASE,min_qv24=2e7))):
        for t in detect_trades(bars,symbol,cfg)[0]:
            if t.qv24<cfg.min_qv24:
                continue
            dist=t.stop-.975*t.p_high
            qty=sum(x.weight for x in t.entries)
            filled=sum(x.weight*x.price for x in t.entries)
            market=t.exit_reason in {"stop","cond","time"}
            price=t.exit_price*(1+BASE.slippage_rate(t.qv24)*market)
            fund=f.loc[(f.index>t.ts_entry)&(f.index<=t.ts_exit)].sum()
            fee=filled*BASE.maker_fee+qty*price*(BASE.taker_fee if market else BASE.maker_fee)
            r=(filled-qty*price-fee+filled*fund)/dist
            add(label,t.ts_entry,t.ts_exit+FOUR,r,dist/filled,gain.at[t.ts_entry])
    box_cfg=replace(BASE,v3_stop_mult=1.1)
    for t in detect_box(bars,symbol,box_cfg,f)[0]:
        d=t.stop-t.entry
        add("V3-box",t.ts_entry,t.exit_ts+FOUR,t.net_r-.001*(t.entry+t.exit_price)/d,d/t.entry)
    configs=dict(RULES)
    configs["V3.1-stop110"]=replace(RULES["V3.1"],v3_stop_mult=1.1)
    if tape is not None:
        for fraction in (.92,.95):
            configs[f"V3.6-4H-{fraction}"]=replace(V34,v3_touch_frac=fraction)
    for name,cfg in configs.items():
        for t in detect_v3(bars,symbol,cfg,f,ema_pullback=name.startswith("V3.1"))[0]:
            dist=t.stop-t.entry
            net=t.net_r-.001*(t.entry+t.exit_price)/dist
            end=t.exit_ts+FOUR
            add(name,t.ts_entry,end,net,dist/t.entry)
            if name!="V3.4" or tape is None:
                continue
            if t.ts_entry-STEP in tape.index and end in tape.index:
                window=tape.loc[t.ts_entry-STEP:end]
                for label,(delayed,fast_stop) in VARIANTS.items():
                    details,_=replay_execution(t,window,f,delayed,fast_stop,V34,details=True)
                    if details:
                        at,closed,r,relative_stop=details
                        add("V3.4-"+label,at,closed,r,relative_stop)
            path=tape.loc[t.ts_entry:end-STEP]
            hit=path.index[path.low<=t.target]
            if len(hit):
                path=path.loc[:hit[0]]
            for key,(cap,minimum,th,compound) in RISKS.items():
                if dist/t.entry<minimum:
                    continue
                r,exit_at=net,end
                if th:
                    stop=t.entry+th*dist
                    crossed=path[path.high>=stop]
                    if len(crossed):
                        exit_at=crossed.index[0]+STEP
                        price=max(stop,crossed.open.iloc[0])
                        rate=f.loc[(f.index>t.ts_entry)&(f.index<=exit_at)].sum()
                        r=(t.entry-price-.0015*(t.entry+price)+rate*t.entry)/dist
                add("V3.5-"+key,t.ts_entry,exit_at,r,dist/t.entry)
    if tape is None:
        return
    # The V2 simulator looks up completed 15m closes by timestamp.
    for version,cfg in (("V2",BASE),("V2-refresh",BASE),("V2-single-v1",replace(BASE,v2_exit_mode="v1")),
                        ("V2-two-v1",replace(BASE,v2_exit_mode="v1",v2_entry_style="two_lot"))):
        for t in detect_v2(bars,symbol,cfg,tape,f,freeze_p2_anchor=version=="V2")[0]:
            if t.exit_reason=="time" and t.exit_ts<bars.index[t.i_entry]+BASE.max_hold_bars*FOUR:
                continue
            if cfg.v2_exit_mode=="dea":
                d=(BASE.v2_stop_mult-1)*t.p_high
                exit_at=t.exit_ts
            else:
                ref=.975 if cfg.v2_entry_style=="two_lot" else 1.
                d=t.stop-ref*t.p_high
                exit_at=t.exit_ts+FOUR
            add(version,t.ts_entry,exit_at,t.net_r-.001*(t.entry+t.exit_price)/d,d/t.entry)
    trades,_,_=v36.replay(symbol,tape,list(v36.background(bars,V34)),V34,f)
    for (fraction,mode),group in trades.items():
        for t in group:
            add(f"V3.6-{fraction}-{mode}",t.ts_entry,t.exit_ts,t.net_r,(t.stop-t.entry)/t.entry)
    for row in proxy.replay(symbol,tape,f)[0]:
        t=SimpleNamespace(**row)
        add("V3.7-A",t.entry_time,t.exit_time+STEP,t.net_r,(t.stop-t.entry)/t.entry)
        b=compare(t,tape,f)
        if b["status"]=="filled":
            add("V3.7-B",b["b_entry"],b["b_exit"]+STEP,b["b_r"],(t.stop-b["b_price"])/b["b_price"])


def account(rows,version,table):
    cap,_,_,compound=RISKS.get(version.removeprefix("V3.5-"),(0,0,0,False))
    balance=10000.
    active=set()
    queue=[]
    ledger=[]
    day=None
    losses=0
    halted=False
    def rollover(ts):
        nonlocal day,opening,losses,halted
        date=ts.tz_convert("Asia/Shanghai").date()
        if date!=day:
            day,opening,losses,halted=date,balance,0,False
    opening=balance
    def close():
        nonlocal balance,losses,halted
        end,sym,ts,r,risk=heapq.heappop(queue)
        rollover(end)
        before=balance
        balance+=risk*r
        losses=losses+1 if r<0 else 0
        halted |= losses>=5 or balance<=.9*opening
        active.remove(sym)
        ledger.append((ts,end,sym,r,risk,balance,balance/before))
    for ts,end,sym,r,dist,_ in sorted(rows,key=lambda row:(row[0],-row[5],row[2])):
        while queue and queue[0][0]<=ts:
            close()
        rollover(ts)
        if halted or len(queue)>=5 or sym in active or balance<=2500:
            continue
        if universe.base_asset(sym) in universe.excluded_bases(ts,table):
            continue
        risk=balance*.02 if compound else BASE.risk_amount(balance)
        risk=min(risk,(cap or BASE.leverage)*balance*dist)
        heapq.heappush(queue,(end,sym,ts,r,risk))
        active.add(sym)
    while queue:
        close()
    return pd.DataFrame(ledger,columns=["entry","exit","symbol","r","risk","balance","factor"])


def measure(d, months=MONTHS):
    # Store each month's close, high, low and internal drawdown in log equity.
    blocks=[]
    month=d.exit.dt.strftime("%Y-%m")
    for m in months:
        path=np.r_[0.,np.log(d.loc[month==m,"factor"]).cumsum()]
        blocks.append((path[-1],path.max(),path.min(),(np.maximum.accumulate(path)-path).max()))
    sample=np.random.default_rng(42).integers(0,len(blocks),(10000,len(blocks)))
    a=np.asarray(blocks)
    level=np.zeros(len(sample))
    peak=level.copy()
    dd=level.copy()
    floor=level.copy()
    for ids in sample.T:
        end,hi,lo,inside=a[ids].T
        dd=np.maximum.reduce([dd,peak-level-lo,inside])
        floor=np.minimum(floor,level+lo)
        peak=np.maximum(peak,level+hi)
        level+=end
    equity=np.r_[10000.,d.balance]
    assert np.isclose(a[:,0].sum(),np.log(equity[-1]/10000))
    mult=np.exp(level)
    return dict(n=len(d),win=(d.r>0).mean(),mean_r=d.r.mean(),actual=equity[-1]/10000,
                dd=(1-equity/np.maximum.accumulate(equity)).max(),mc_mean=mult.mean(),
                mc_p05=np.quantile(mult,.05),mc_median=np.median(mult),mc_p95=np.quantile(mult,.95),
                prob_profit=(level>0).mean(),dd_p95=np.quantile(1-np.exp(-dd),.95),
                touch_25pct=(floor<=np.log(.25)).mean())


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    table=universe.top_mcap_by_quarter(universe.load_mcap_table())
    ledger=[]
    summary=[]
    coverage=[]
    for panel,interval in (("4H","4h"),("paired","15m")):
        groups=defaultdict(list)
        step=FOUR if interval=="4h" else STEP
        for sym in universe.select_universe([p.parent.name for p in proxy.CACHE.glob("*/"+interval+".parquet")]):
            folder=proxy.CACHE/sym
            file=folder/"funding.parquet"
            f=pd.read_parquet(file).rate if file.exists() else pd.Series(dtype=float,index=pd.DatetimeIndex([],tz="UTC"))
            for part in segments(folder/(interval+".parquet"),step):
                tape=None
                bars=part
                if interval=="15m":
                    bars=part.resample("4h").agg(dict(open="first",high="max",low="min",close="last",volume="sum",quote_volume="sum"))
                    bars=bars[part.close.resample("4h").count()==16]
                    if len(bars):
                        tape=part.loc[bars.index[0]:bars.index[-1]+15*STEP]
                if len(bars)<51:
                    continue
                coverage.append((panel,sym,bars.index[0],bars.index[-1],len(bars),file.exists()))
                scan(sym,bars,tape,f,groups)
        for name,rows in sorted(groups.items()):
            d=account(rows,name,table)
            if d.empty:
                raise ValueError((panel,name))
            summary.append(dict(panel=panel,version=name,candidates=len(rows),**measure(d)))
            ledger.append(d.assign(panel=panel,version=name))
        print(panel,len(groups),flush=True)
    pd.DataFrame(coverage,columns=["panel","symbol","start","end","bars4h","funding_file"]).to_csv(OUT/"coverage.csv",index=False)
    from scripts import v37_cases as cases
    def offline(*args,**kwargs):
        raise FileNotFoundError("Missing local mark-price data; audit is offline")
    from unittest.mock import patch
    case_rows=[]
    with patch.object(cases.store,"_get",offline):
        for confirmed in (False,True):
            for symbol in cases.SYMBOLS:
                rows=cases.study(symbol,closed_pump=confirmed)[1]
                case_rows.extend(dict(**r,closed_pump=confirmed) for r in rows)
    pd.DataFrame(case_rows).to_csv(OUT/"mark_cases.csv",index=False)
    pd.concat(ledger).to_csv(OUT/"executions.csv",index=False)
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)


if __name__=="__main__":
    main()
