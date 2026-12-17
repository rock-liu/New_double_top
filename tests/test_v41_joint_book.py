from types import SimpleNamespace
import pandas as pd
import pytest
from scripts.v41_joint_book import portfolio, FOUR, MIN, universe

START = pd.Timestamp("2026-01-01T12Z")


@pytest.fixture(autouse=True)
def no_exclusions(monkeypatch):
    monkeypatch.setattr(universe,"excluded_bases",lambda t,table:set())


def signal(i, when=START, exit=pd.NaT, rate=0.):
    return SimpleNamespace(symbol=f"T{i}USDT",placed=when,entry=when+MIN,exit=exit,
                           cap=500.,unit=2.,rate_time=when-MIN,rate=rate,priority=-i,r=-1.,stress=-2.)


def test_reservations_and_reentry():
    x = [signal(i) for i in range(6)]
    b = portfolio(x,None,START+FOUR)
    assert len(b["opened"])==5 and b["reserved"]==125 and b["balance"]==10000
    x[0].exit = START+2*MIN
    x.append(signal(0,START+2*MIN,rate=-.01))
    b = portfolio(x,None,START+FOUR,True)
    assert b["balance"]==9950 and b["reserved"]==100+.00125*9950
    assert len(b["entries"])==6 and len(b["settled"])==1


def test_halt_resets_at_shanghai_midnight():
    x = [signal(i,exit=START+5*MIN) for i in range(5)]
    x.extend([signal(6,START+5*MIN),signal(7,START+FOUR)])
    b = portfolio(x,None,START+2*FOUR)
    assert [o["symbol"] for o in b["opened"]]==["T7USDT"]
    assert b["balance"]==9875


def test_no_late_funding_or_future_settlement():
    x = signal(0,exit=START+FOUR+MIN)
    with pytest.raises(ValueError):
        portfolio([x],None,START+FOUR)
    x.exit = pd.NaT
    x.rate_time = START
    with pytest.raises(ValueError):
        portfolio([x],None,START+FOUR)


def test_deferred_close_keeps_slot_and_balance():
    def defer(t,qty,double,now):
        return None if now==t.exit else -1.
    x = [signal(0,exit=START+FOUR)]
    first = portfolio(x,None,START+FOUR,settle_at=defer)
    assert first["reserved"]==25 and first["balance"]==10000 and not first["settled"]
    x.extend([signal(0,START+FOUR),signal(0,START+FOUR+MIN)])
    final = portfolio(x,None,START+2*FOUR,settle_at=defer)
    assert len(final["entries"])==2 and final["balance"]==9975
    assert final["opened"][0]["decision"]==str(START+FOUR+MIN)
    assert final["settled"][0]["exit"]==str(START+FOUR+MIN)
    with pytest.raises(ValueError,match="unresolved"):
        portfolio(x,None,START+2*FOUR,settle_at=lambda *args:None)


def test_partial_fill_releases_only_after_minute():
    x = [signal(i) for i in range(5)]
    x.extend([signal(5,START+MIN),signal(6,START+2*MIN)])
    def fill(t,q,now):
        assert now==t.entry+MIN
        return q/2 if t.symbol=="T0USDT" else q
    book = portfolio(x,None,START+FOUR,fill_at=fill)
    assert book["entries"][0]["risk"]==25
    assert book["opened"][0]["risk"]==12.5
    assert book["entries"][-1]["symbol"]=="T6USDT"
    assert book["entries"][-1]["risk"]==12.5
    assert book["reserved"]==125 and len(book["entries"])==6


def test_partial_before_same_minute_exit_and_zero():
    x = [signal(0,exit=START+2*MIN)]
    book = portfolio(x,None,START+FOUR,fill_at=lambda t,q,now:q/2)
    assert book["balance"]==9987.5 and book["reserved"]==0
    empty = portfolio(x,None,START+FOUR,fill_at=lambda t,q,now:0)
    assert not empty["settled"] and not empty["opened"]
    with pytest.raises(ValueError,match="invalid fill"):
        portfolio(x,None,START+FOUR,fill_at=lambda t,q,now:q+1)


def test_floor_applies_before_fill_not_after():
    x = signal(0,exit=START+2*MIN)
    x.confirm_close = .39
    assert not portfolio([x],None,START+FOUR,min_notional=5)["entries"]
    x.confirm_close = .4
    book = portfolio([x],None,START+FOUR,min_notional=5,fill_at=lambda t,q,now:q/10)
    assert book["settled"][0]["risk"]==2.5
    x.confirm_close = float("nan")
    with pytest.raises(ValueError,match="decision price"):
        portfolio([x],None,START+FOUR,min_notional=5)


def test_lot_size_precedes_reservation():
    x = [signal(i) for i in range(6)]
    b = portfolio(x,None,START+FOUR,size_at=lambda t,q:int(q))
    assert len(b["entries"])==6 and b["reserved"]==124
    assert b["entries"][-1]["quantity"]==2
    with pytest.raises(ValueError,match="rounded order"):
        portfolio(x,None,START+FOUR,size_at=lambda t,q:q+1)


def test_lot_alignment_and_minimum():
    from scripts.v41_lot_stress import align
    rule = dict(m_step="0.1",l_step="0.15",m_min="0.1",l_min="0.15",
                m_max="9",l_max="6",notional="5")
    assert align(rule,.59)==.3
    assert align(rule,.095)==0
    assert align(rule,10)==6
    assert align(rule,.59,10)==0
    assert align(rule,.6,10)==.6
    with pytest.raises(ValueError):
        align(rule,float("nan"))
