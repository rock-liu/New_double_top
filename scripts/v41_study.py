"""Exploratory filters on V4.1, never passed into the frozen paper strategy."""
import pandas as pd
import numpy as np
from scripts.v41_metrics import OUT
from scripts.v4_failure_audit import DEST,allocate,read_run,describe,minute_dd,START,END,measure
from scripts.v4_data import CACHE


def last_rate(sym,start):
    # Skip the entire current four-hour bar including its funding boundary.
    for day in [start,start-pd.Timedelta(days=1)]:
        file=CACHE/f"{sym}-{day:%Y-%m}-rates.csv"
        if file.exists():
            x=pd.read_csv(file)
            ts=pd.to_datetime(x.calc_time,unit="ms",utc=True)
            past=x[(ts<start)&(ts>=start-pd.Timedelta(hours=12))]
            if len(past):
                r=past.sort_values("calc_time").iloc[-1]
                return r.last_funding_rate*8/r.funding_interval_hours
    api=CACHE/(sym+"-dec-sample.csv")
    if api.exists() and start.strftime("%Y-%m")=="2026-12":
        x=pd.read_csv(api).sort_values("fundingTime")
        ts=pd.to_datetime(x.fundingTime,unit="ms",utc=True)
        past=x[(ts<start)&(ts>=start-pd.Timedelta(hours=12))]
        if len(past)>=2:
            hours=round((past.fundingTime.iloc[-1]-past.fundingTime.iloc[-2])/3600000)
            if hours>0:
                return past.fundingRate.iloc[-1]*8/hours
    return np.nan


def masks(d):
    return {"matched":d.oi.notna(),"oi_up":d.oi>0,"oi_flat_down":d.oi<=0,
            "taker_le1":d.taker<=1,"taker_gt1":d.taker>1,
            "fund_nonneg":d.rate>=0,"fund_neg":d.rate<0,
            "avoid_crowded":~((d.oi>0)&(d.rate<0))}


def study():
    x=pd.read_csv(OUT/"metrics.csv",parse_dates=["entry","asof"])
    assert (x["asof"]<x.entry.dt.floor("4h")).all()
    results=[]
    for key,name in [("history","features"),("2026121204","recent")]:
        d=pd.read_csv(DEST/(name+".csv"),parse_dates=["entry","exit"])
        d=d[d.vol<=1].merge(x,on=["symbol","entry"],validate="1:1")
        d["rate"]=[last_rate(t.symbol,t.entry.floor("4h")) for t in d.itertuples()]
        d.to_csv(OUT/f"{name}-joined.csv",index=False)
        paths=read_run(key)
        paths=paths[(paths.version=="primary") & paths.entry.notna()]
        d=d.merge(paths[["symbol","entry","path"]],on=["symbol","entry"],validate="1:1")
        full=d.dropna(subset=["oi","taker","rate"])
        print(key,len(d),len(full))
        for label,keep in masks(full).items():
            for exclude in ([False,True] if key=="history" else [False]):
                g=full[keep & (~full.month.eq("2025-10") if exclude else True)]
                if g.empty:
                    continue
                a=allocate(g,10)
                if a.empty:
                    continue
                if label in ("matched","avoid_crowded","taker_gt1") and not exclude:
                    a.drop(columns="path").to_csv(OUT/f"{key}-{label}.csv",index=False)
                stress=allocate(g,10,True)
                start,end=(START,END) if key=="history" else (pd.Timestamp("2026-11-01",tz="UTC"),pd.Timestamp("2026-12-12 04:00",tz="UTC"))
                dd,floor=minute_dd(a,start,end)
                a["factor"]=a.balance/a.balance.shift(fill_value=10000.)
                mc=measure(a)["touch_25pct"] if len(a)>=100 and a.r.mean()>0 else np.nan
                results.append(dict(key=key,exclude_oct=exclude,label=label,**describe(a),
                                    ret=a.balance.iloc[-1]/10000-1,dd=dd,mc25=mc,hit25=floor<=2500,
                                    stress=stress.balance.iloc[-1]/10000-1,fast=a.fast.mean()))
    report=pd.DataFrame(results)
    report.to_csv(OUT/"oi-study.csv",index=False)
    print(report[["label","n","mean","lo","hi","ret","dd","stress","mc25"]].round(3).to_string(index=False))


if __name__=="__main__":
    study()
