"""Build auditable portfolio, risk and excursion reports from cached minute replays."""
import argparse
import heapq
import numpy as np
import pandas as pd
from dtbacktest import universe,store
from dtbacktest.v4 import CFG,MIN,FOUR
from scripts.v4_data import CACHE,OUT
from scripts.version_audit import START,END,measure

TABLE = universe.top_mcap_by_quarter(universe.load_mcap_table())


def read_run(key):
    coverage = pd.read_csv(OUT/f"coverage-{key}.csv")
    frames = [pd.read_parquet(CACHE/f"audit-{key}"/(r.symbol+".parquet"))
              for r in coverage.itertuples() if r.rows and pd.isna(r.error)]
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames,ignore_index=True)
    assert len(data)==coverage.rows.sum()
    return data


def account(group,stress=False,fraction=None):
    queue, ledger, active = [],[],set()
    balance = opening = CFG.initial_capital
    day, losses, halt = None,0,False
    def rollover(t):
        nonlocal day,losses,opening,halt
        date = t.tz_convert("Asia/Shanghai").date()
        if date!=day:
            day,losses,opening,halt = date,0,balance,False
    def close():
        nonlocal balance,losses,halt
        end,sym,idx,risk,nominal = heapq.heappop(queue)
        rollover(end)
        active.remove(sym)
        r = group.at[idx,"stress" if stress else "r"]
        before = balance
        balance += risk*r
        losses = losses+1 if r<0 else 0
        halt |= losses>=5 or balance<=opening*.90
        ledger.append((idx,risk,balance,balance/before,r))
    for t in group.sort_values(["entry","priority","symbol"],ascending=[True,False,True]).itertuples():
        while queue and queue[0][0]<=t.entry:
            close()
        rollover(t.entry)
        if halt or balance<=2500 or len(queue)>=5 or t.symbol in active:
            continue
        if universe.base_asset(t.symbol) in universe.excluded_bases(t.entry,TABLE):
            continue
        capacity = max(0.,5*balance-sum(x[4] for x in queue))
        risk = min(CFG.risk_amount(balance) if fraction is None else fraction*balance,capacity*t.dist)
        if risk<=0:
            continue
        heapq.heappush(queue,(t.exit,t.symbol,t.Index,risk,risk/t.dist))
        active.add(t.symbol)
    while queue:
        close()
    df = pd.DataFrame(ledger,columns=["idx","risk","balance","factor","net"]).set_index("idx")
    return df.join(group,how="left").sort_values(["exit","symbol"])


def drawdown(equity):
    return (1-equity/np.maximum.accumulate(equity)).max()


def minute_dd(d,begin,end):
    # Changes to equity are recognized at each minute close; final cash includes costs.
    changes = np.zeros(int((end-begin)/MIN)+1)
    for t in d.itertuples():
        i = int((t.entry-begin)/MIN)+1
        path = np.r_[0.,t.path.astype(float),t.r]
        assert len(path)-2==int((t.exit-t.entry)/MIN)-1
        changes[i:i+len(path)-1] += np.diff(path)*t.risk
    eq = 10000+changes.cumsum()
    assert np.isclose(eq[-1],d.balance.iloc[-1])
    return drawdown(eq),eq.min()


def describe(d):
    r = d.net
    if not len(r):
        return dict(n=0)
    clusters = (r-r.mean()).groupby(d.entry.dt.strftime("%Y-%m")).sum()
    half = 1.96*clusters.std()*np.sqrt(len(clusters))/len(r)
    return dict(n=len(d),win=(r>0).mean(),mean=r.mean(),lo=r.mean()-half,hi=r.mean()+half,
                total_r=r.sum(),won=r[r>0].mean(),lost=r[r<=0].mean(),mfe=d.mfe.mean(),mae=d.mae.mean(),
                hit1=(d.mfe>=1).sum(),loss_after1=(r[d.mfe>=1]<0).mean(),
                hit2=(d.mfe>=2).sum(),hit5_after2=(d.mfe[d.mfe>=2]>=5-1e-8).mean(),
                winner_mae90=d.mae[r>0].quantile(.90))


def summarize(g,begin,end,fraction=None):
    d = account(g,fraction=fraction)
    stress = account(g,True,fraction)
    row = describe(d)
    if d.empty:
        return row,d
    mtm,floor = minute_dd(d,begin,end)
    mc = np.nan
    if len(d)>=100 and d.r.mean()>0:
        months = pd.period_range(begin.strftime("%Y-%m"),(end-MIN).strftime("%Y-%m"),freq="M").astype(str)
        mc = measure(d,months)["touch_25pct"]
    row.update(roi=d.balance.iloc[-1]/10000-1,dd=drawdown(np.r_[10000,d.balance]),
               dd_minute=mtm,hit25=int(floor<=2500),mc25=mc,
               stress_n=len(stress),stress_mean=stress.net.mean(),same_trades_stress=d.stress.mean(),
               stress_roi=stress.balance.iloc[-1]/10000-1)
    return row,d


def report(key):
    if key=="history":
        begin,end = START,END
        btc = pd.read_parquet(store.CACHE_DIR/"BTCUSDT/4h.parquet").set_index("ts")
    else:
        begin = pd.Timestamp("2026-11-01",tz="UTC")
        end = pd.to_datetime(key,format="%Y%m%d%H",utc=True)
        btc = pd.read_parquet(CACHE/f"snapshot-{key}/BTCUSDT.parquet")
    data = read_run(key)
    data = data[data.entry>=begin].copy()
    btc = btc.close.sort_index()
    # Most recent fully closed BTC bar and the close exactly 30 days earlier.
    prior = data.entry.dt.floor("4h")-FOUR
    move = prior.map(btc)/((prior-pd.Timedelta(days=30)).map(btc))-1
    data["regime"] = np.select([move.isna(),move>.10,move<-.10],["na","up","down"],default="flat")
    data.drop(columns="path").to_csv(OUT/f"signals-{key}.csv",index=False)
    summary,ledger,panels,diagnosis,small,monthly = [],[],[],[],[],[]
    for label,g in data[data.exit.notna()].groupby("version"):
        extra,lower = summarize(g,begin,end,.005)
        diagnosis.append(dict(version=label,raw_n=len(g),raw_mean=g.r.mean(),**extra))
        if len(lower):
            small.append(lower.drop(columns="path"))
        row,d = summarize(g,begin,end)
        for source,frame in [("signals",g),("account",d),("risk005",lower)]:
            for month,part in frame.groupby(frame.entry.dt.strftime("%Y-%m")):
                monthly.append(dict(version=label,source=source,month=month,n=len(part),
                                    total_r=part.r.sum(),mean_r=part.r.mean()))
        summary.append(dict(version=label,**row))
        if d.empty:
            continue
        ledger.append(d.drop(columns="path"))
        for panel,values in [("year",d.entry.dt.year),("regime",d.regime),("symbol",d.symbol)]:
            for value,part in d.groupby(values):
                panels.append(dict(version=label,panel=panel,value=value,**describe(part)))
    pd.DataFrame(monthly).to_csv(OUT/f"monthly-{key}.csv",index=False)
    pd.concat(small).to_csv(OUT/f"risk005-ledger-{key}.csv",index=False)
    pd.DataFrame(diagnosis).to_csv(OUT/f"risk005-{key}.csv",index=False)
    pd.concat(ledger).to_csv(OUT/f"ledger-{key}.csv",index=False)
    pd.DataFrame(panels).to_csv(OUT/f"groups-{key}.csv",index=False)
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT/f"summary-{key}.csv",index=False)
    print(frame[["version","n","win","mean","lo","hi","roi","dd_minute","mc25","stress_mean"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key",nargs="?",default="history")
    report(parser.parse_args().key)
