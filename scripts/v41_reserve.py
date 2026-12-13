"""E01: audit standing order reservations against cached primary minute fills."""
import heapq
import numpy as np
import pandas as pd
from dtbacktest.v4 import Market, PLANS, FOUR, MIN, _decay_ok
from scripts.v4_replay import tradable, segments
from scripts.v4_report import OUT as HISTORY, TABLE, universe, store
from scripts.v41_metrics import OUT, CACHE
from scripts.v4_failure_audit import allocate, read_run, describe, minute_dd, START, END, measure


def offers(m, symbol, fills, seen, execute=None):
    """Follow the frozen state machine. Use cached exits only for signal cooldown."""
    state, t, deadline = "idle", 85, 0
    q = m.bars.quote_volume.to_numpy()
    while t < len(m.c):
        if state == "idle":
            i = m.triggers.searchsorted(t)
            if i == len(m.triggers):
                return
            anchor = m.triggers[i]
            state, t = "watch", anchor+1
            continue
        peak = m.c[anchor]
        def decay(i):
            return _decay_ok(m.dif[i], m.dea[i], m.dif[anchor], m.dea[anchor], PLANS["primary"].ratio)
        if state=="ready" and t<=deadline and m.c[t-1]<.95*peak and decay(t-1):
            ts = m.bars.index[t]
            key = (symbol,ts)
            if q[t-1] <= q[t-7:t-1].mean():
                yield dict(symbol=symbol, placed=ts, priority=m.c[t-1]/m.c[t-7]-1,
                           limit=.95*peak, previous_close=m.c[t-1])
            if m.h[t] >= .95*peak:
                fill = fills[key] if execute is None else execute(m,symbol,t,anchor)
                if fill is not None:
                    assert key not in seen and fill.anchor==m.bars.index[anchor]
                    assert np.isclose(fill.first, .95*peak, atol=0, rtol=1e-10)
                    seen.add(key)
                    t = m.bars.index.get_loc((fill.exit-MIN).floor("4h"))+21
                    state = "idle"
                    continue
        if m.h[t] > m.h[anchor]:
            anchor, state = t, "watch"
        elif state=="watch" and m.l[t]<=1.1*m.ema[t]:
            state = "pull"
        elif state=="pull":
            if m.c[t]<.9*m.ema[t]:
                state = "watch"
            elif decay(t):
                state, deadline = "ready", t+20
        elif state=="ready" and t>deadline:
            state = "pull"
        t += 1


def rebuild():
    raw = read_run("history")
    raw = raw[(raw.version=="primary") & raw.entry.notna()].copy()
    raw["placed"] = raw.entry.dt.floor("4h")
    fills = {(t.symbol,t.placed):t for t in raw.itertuples()}
    assert len(fills)==len(raw) and raw.exit.notna().all()
    coverage = pd.read_csv(HISTORY/"coverage-history.csv")
    orders, seen = [], set()
    for r in coverage[coverage.error.isna()].itertuples():
        n = 0
        for part in tradable(segments(store.CACHE_DIR/r.symbol/"4h.parquet", FOUR)):
            if len(part)>=86:
                n += len(part)
                orders.extend(offers(Market(part,None), r.symbol, fills, seen))
        assert n==r.bars, r.symbol
    assert seen==fills.keys()
    d = pd.DataFrame(orders).merge(raw.drop(columns="priority"),how="left",
                                    on=["symbol","placed"],validate="1:1")
    reference = pd.read_csv(OUT/"features-joined.csv",parse_dates=["entry"])
    touched = d.dropna(subset=["entry"])
    assert set(zip(touched.symbol,touched.entry))==set(zip(reference.symbol,reference.entry))
    print("reconciled",len(seen),len(touched),len(d),flush=True)
    d[["symbol","placed","priority","limit","entry"]].to_csv(CACHE/"offers.csv",index=False)
    return d


def nearest(g):
    distance = g.limit/g.previous_close-1
    if not np.isfinite(distance).all() or (distance<=0).any():
        raise ValueError("expected resting sell limits above the prior close")
    return g.assign(priority=-distance)


def reserve(g, stress=False, table=TABLE, size_cap=False, *, commitments=None):
    balance = opening = 10000.
    date, losses, halted = None, 0, False
    queue, ledger, submitted = [], [], []
    def roll(ts):
        nonlocal date, opening, losses, halted
        day = ts.tz_convert("Asia/Shanghai").date()
        if date!=day:
            date, opening, losses, halted = day, balance, 0, False

    def close():
        nonlocal balance, losses, halted
        ts, sym, idx, risk = heapq.heappop(queue)
        if pd.isna(g.at[idx,"entry"]) or pd.isna(g.at[idx,"exit"]):
            return
        roll(ts)
        r = g.at[idx,"stress" if stress else "r"]
        balance += risk*r
        losses = losses+1 if r<0 else 0
        halted |= losses>=5 or balance<=opening*.9
        ledger.append((idx,risk,balance,r))

    ordered = g[["placed","priority","symbol"]].sort_values(
        ["placed","priority","symbol"],ascending=[True,False,True])
    last = None
    for t in ordered.itertuples():
        if last!=t.placed:
            last = t.placed
            while queue and queue[0][0]<=last:
                close()
            roll(last)
            excluded = universe.excluded_bases(last,table)
        if halted or balance<=2500 or len(queue)>=10 or universe.base_asset(t.symbol) in excluded:
            continue
        if any(q[1]==t.symbol for q in queue):
            continue
        risk = min(.0025*balance,.025*balance-sum(q[3] for q in queue))
        if size_cap:
            cap = g.at[t.Index,"cap"]
            if not np.isfinite(cap) or cap<=0:
                raise ValueError("bad prior volume cap")
            risk = min(risk,cap)
        if risk<=0:
            continue
        submitted.append(t.Index)
        if commitments is not None:
            commitments[t.Index] = risk
        # Expiry or realized exit affects later batches only. No intrabar replacement.
        release = g.at[t.Index,"exit"]
        if pd.isna(release):
            release = last+FOUR if pd.isna(g.at[t.Index,"entry"]) else pd.Timestamp.max.tz_localize("UTC")
        heapq.heappush(queue,(release,t.symbol,t.Index,risk))
    while queue:
        close()
    return pd.DataFrame(ledger,columns=["idx","risk","balance","net"]).set_index("idx").join(g), submitted


def report(d, distance=False):
    name = "distance" if distance else "reserve"
    results = []
    for outside in (False, True):
        g = d[~d.placed.dt.strftime("%Y-%m").eq("2025-10")] if outside else d
        touched = g.dropna(subset=["entry"])
        if distance:
            base, submitted = reserve(g)
            baseline_stress, _ = reserve(g,True)
            ranked = nearest(g)
        else:
            base = allocate(touched,10)
            baseline_stress = allocate(touched,10,True)
            submitted = []
            ranked = g
        a, sent = reserve(ranked)
        stress, _ = reserve(ranked,True)
        assert set(a.index)==set(touched.index).intersection(sent)
        trace = touched[["symbol","placed","entry","priority","r"]].copy()
        if distance:
            trace["distance_pct"] = -100*ranked.loc[trace.index,"priority"]
        trace["momentum" if distance else "original"] = trace.index.isin(base.index)
        trace["nearest" if distance else "reserved"] = trace.index.isin(sent)
        trace.to_csv(OUT/(name+("-exoct.csv" if outside else "-full.csv")),index=False)
        for label, book, stressed, count in [
                ("momentum" if distance else "touch",base,baseline_stress,len(submitted) or None),
                (name,a,stress,len(sent))]:
            dd, floor = minute_dd(book,START,END)
            book["factor"] = book.balance/book.balance.shift(fill_value=10000.)
            mc = measure(book)["touch_25pct"] if len(book)>=100 and book.r.mean()>0 else np.nan
            results.append(dict(label=label, outside=outside, offers=len(g), sent=count,
                added=len(book.index.difference(base.index)), lost_fills=len(base.index.difference(book.index)),
                dd=dd, hit25=floor<=2500, mc25=mc, stress_mean=stressed.net.mean(),
                ret=book.balance.iloc[-1]/10000-1, **describe(book)))
    summary = pd.DataFrame(results)
    summary.to_csv(OUT/(name+"-study.csv"),index=False)
    print(summary.iloc[:,:16].round(5).to_string(index=False))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--distance",action="store_true")
    report(rebuild(),parser.parse_args().distance)
