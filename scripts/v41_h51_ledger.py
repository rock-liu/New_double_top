"""H51. Independent settlement accounting. No exchange account or order endpoints."""
import pandas as pd
from scripts.v41_budget import budget
from scripts.v41_reserve import reserve
from scripts.v41_trigger import MIN


def signals(confirmed,inputs):
    if confirmed.empty:
        if len(inputs):
            raise ValueError("unexpected flow data")
        return confirmed
    if len(inputs)!=len(confirmed):
        raise ValueError("missing confirmation data")
    d = confirmed.copy()
    d["window"] = d.placed
    d["placed"] = d.entry-MIN
    if (d.placed.le(d.window).any() or d.entry.dt.floor("4h").ne(d.window).any()
            or d.duplicated(["symbol","window"]).any()
            or d.exit.isna().ne(d.reason=="open").any()
            or d.exit.le(d.entry).any()):
        raise ValueError("invalid ledger clock")
    units,caps = [],[]
    for t in d.itertuples():
        close,sell = inputs[(t.symbol,t.placed-MIN)]
        unit,cap = budget(t.peak,t.cap,close,sell)
        units.append(unit)
        caps.append(cap)
    d["unit"],d["cap"] = units,caps
    factor = .06*d.peak/d.unit
    for field in ["r","stress","unrealized","open_drag"]:
        if field in d:
            d[field] = d[field]*factor
    return d


def portfolio(d,table,double):
    log = dict(entries=[],settled=[],opened=[])
    eligible = d[d.cap>0] if len(d) else d
    if eligible.empty:
        return log
    risk = {}
    closed,ids = reserve(eligible,double,table,size_cap=True,commitments=risk)
    for idx in ids:
        t = eligible.loc[idx]
        log["entries"].append(dict(symbol=t.symbol,decision=str(t.placed),entry=str(t.entry),
            anchor=str(t.anchor),peak=float(t.peak),first=float(t["first"]),
            unit=float(t.unit),cap=float(t.cap),risk=float(risk[idx]),quantity=float(risk[idx]/t.unit)))
        if pd.isna(t.exit):
            mark = t.unrealized-t.open_drag if double else t.unrealized
            log["opened"].append(dict(symbol=t.symbol,entry=str(t.entry),mark_r=float(mark),
                stop=float(t.stop),exit_next=bool(t.exit_next),risk=float(risk[idx])))
    for t in closed.itertuples():
        log["settled"].append(dict(symbol=t.symbol,entry=str(t.entry),exit=str(t.exit),reason=t.reason,
            price=float(t.price),risk=float(t.risk),net_r=float(t.net),balance=float(t.balance)))
    if len(log["entries"])!=len(log["settled"])+len(log["opened"]):
        raise ValueError("lost settlement")
    return log


def verify_prefix(previous,books):
    end = pd.Timestamp(previous["cutoff"])
    for mode,book in books.items():
        past = previous["books"][mode]
        if ([r for r in book["entries"] if pd.Timestamp(r["entry"])<end]!=past["entries"]
                or [r for r in book["settled"] if pd.Timestamp(r["exit"])<=end]!=past["settled"]):
            raise ValueError("prior entries or settlements changed")

