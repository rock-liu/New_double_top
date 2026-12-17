"""H117. Joint paper risk ledger. Only a settlement event can release risk."""
from math import fsum, isfinite
import pandas as pd
from scripts.v41_continuous import universe

MIN = pd.Timedelta(minutes=1)
FOUR = 240*MIN


def portfolio(signals, table, cutoff, double=False, *, settle=None, settle_at=None, fill_at=None, min_notional=0., size_at=None):
    if str(cutoff.tz)!="UTC" or cutoff.floor("4h")!=cutoff:
        raise ValueError("invalid cutoff")
    if not isfinite(min_notional) or min_notional<0:
        raise ValueError("invalid minimum")
    if settle is not None and settle_at is not None:
        raise ValueError('conflicting settlement methods')
    balance = opening = 10000.
    streak = 0
    day = None
    halted = False
    active, entries, settled = {}, [], []
    events = []
    seen = set()
    for t in signals:
        key = (t.symbol,t.entry)
        if (key in seen or t.entry!=t.placed+MIN or t.entry>=cutoff
                or not MIN<=t.placed-t.rate_time<=720*MIN
                or not all(map(isfinite,[t.priority,t.rate,t.cap,t.unit]))
                or t.unit<=0 or t.cap<0):
            raise ValueError("invalid decision")
        seen.add(key)
        events.append((t.placed,1,-t.priority,t.symbol,t))
        if fill_at is not None:
            if t.entry+MIN>cutoff or t.entry.floor("min")!=t.entry:
                raise ValueError("incomplete entry minute")
            events.append((t.entry+MIN,-1,0,t.symbol,t))
        if pd.notna(t.exit):
            if not t.entry<t.exit<=cutoff:
                raise ValueError("invalid close")
            events.append((t.exit,0,0,t.symbol,t))
            if settle_at is not None and t.exit+MIN<=cutoff:
                events.append((t.exit+MIN,0,0,t.symbol,t))
    for stamp,decision,_,symbol,t in sorted(events,key=lambda e:e[:4]):
        date = stamp.tz_convert("Asia/Shanghai").date()
        if date!=day:
            day, opening, streak, halted = date, balance, 0, False
        if decision==-1:
            row = active.get(symbol)
            if row is None or row["entry"]!=str(t.entry):
                continue
            qty = float(fill_at(t,row["quantity"],stamp))
            if not isfinite(qty) or not 0<=qty<=row["quantity"]:
                raise ValueError("invalid fill quantity")
            if not qty:
                active.pop(symbol)
            elif qty<row["quantity"]:
                active[symbol] = dict(row,quantity=qty,risk=qty*t.unit)
            continue
        if not decision:
            if symbol not in active or active[symbol]["entry"]!=str(t.entry):
                continue
            row = active[symbol]
            if settle_at is not None:
                net = settle_at(t,row["quantity"],double,stamp)
                if net is None:
                    if stamp!=t.exit:
                        raise ValueError("unresolved deferred settlement")
                    continue
            else:
                net = (t.stress if double else t.r) if settle is None else settle(t,row["quantity"],double)
            active.pop(symbol)
            net = float(net)
            if not isfinite(net):
                raise ValueError("missing settlement")
            balance += row["risk"]*net
            streak = streak+1 if net<0 else 0
            halted |= streak>=5 or balance<=.9*opening
            settled.append(dict(**row,exit=str(stamp),net=net,balance=balance))
            continue
        if (halted or balance<=2500 or len(active)>=10 or symbol in active or
                universe.base_asset(symbol) in universe.excluded_bases(stamp,table)):
            continue
        room = .0125*balance-fsum(o["risk"] for o in active.values())
        risk = float(min(room,t.cap,balance*(.00125 if t.rate<0 else .0025)))
        if risk<=0:
            continue
        quantity = risk/t.unit
        if size_at is not None:
            quantity = size_at(t,quantity)
            if not isfinite(quantity) or not 0<=quantity<=risk/t.unit:
                raise ValueError("invalid rounded order")
            if not quantity:
                continue
            risk = quantity*t.unit
        if min_notional:
            if not isfinite(t.confirm_close) or t.confirm_close<=0:
                raise ValueError("invalid decision price")
            if quantity*t.confirm_close<min_notional:
                continue
        row = dict(symbol=symbol,entry=str(t.entry),decision=str(stamp),
                   risk=risk,quantity=quantity)
        entries.append(row)
        active[symbol] = row
    return dict(entries=entries,settled=settled,opened=list(active.values()),balance=balance,
                reserved=fsum(r["risk"] for r in active.values()),live_orders=False)
