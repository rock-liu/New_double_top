import numpy as np
import pandas as pd
import pytest
from dtbacktest.v4 import MIN, Plan, Position, Market, entry_at
from scripts.v4_report import account, minute_dd

T = pd.Timestamp("2026-01-01",tz="UTC")


def test_no_credit_for_low_before_fill():
    p = Position(Plan(),100,T,95,.001)
    assert p.step(T,[50,96,40,94]) is None
    assert p.mfe==pytest.approx(.5/3.5)
    assert p.stop==101
    assert p.step(T+MIN,[94,94,89,90]) is None
    assert p.stop==95 and not p.pending
    r = p.step(T+2*MIN,[90,105,60,80])
    assert r["price"]==95 and r["second"] is None and r["r"]<0


def test_entry_minute_stop_and_gap():
    for o,price in [(94,101),(105,105)]:
        p = Position(Plan(),100,T,95,.001)
        r = p.step(T,[o,106,50,80])
        assert r["reason"]=="stop" and r["price"]==price
        assert r["avg"]==97.5 and r["stress"]<r["r"]<-1


def test_half_profit_then_trail_and_funding():
    p = Position(Plan(trail=True),100,T,95,.001)
    p.step(T,[94,100,90,98],.1)
    p.step(T+MIN,[98,98,85,86],.001)
    assert p.qty==.5 and p.stop==92
    r = p.step(T+2*MIN,[86,95,84,94])
    assert r["part"]==T+MIN and r["funding"]==pytest.approx(.098/3.5)
    assert r["r"]>0


def test_confirm_next_open():
    bars = np.tile([94.,94.,92.,93.],(240,1))
    bars[230,1] = 101
    assert entry_at(Plan(mode="failed"),100,bars)==(240,None)
    assert entry_at(Plan(mode="weak"),100,bars)==(240,None)


def test_ready_cannot_discard_later_breakout():
    index = pd.date_range(T,periods=90,freq="4h")
    bars = pd.DataFrame(dict(open=40.,high=41.,low=39.,close=40.,quote_volume=1e7),index=index)
    bars.iloc[85,:4] = [40,102,40,100]
    bars.iloc[86,:4] = [60,70,45,55]
    bars.iloc[87,:4] = [55,60,50,55]
    bars.iloc[88,:4] = [55,110,50,75]
    def loader(ts):
        block = np.tile([55.,60.,50.,55.],(240,1))
        block[0] = [55,96,50,95]
        block[1] = [95,110,90,95]
        block[-1,3] = 75
        return block,{}
    market = Market(bars,loader)
    market.dif = market.dea = np.zeros(90)
    r, = market.run(Plan())
    assert r["reason"]=="stop" and r["exit"]==index[88]+2*MIN
    market.c = market.c.copy()
    market.c[87]=96
    assert not list(market.run(Plan()))


def test_minute_drawdown_and_capacity():
    rows = [dict(entry=T,exit=T+2*MIN,symbol=f"FAKE{i}USDT",dist=.01,
                 priority=1,r=1,stress=.9,path=np.array([-1.])) for i in range(6)]
    d = account(pd.DataFrame(rows))
    assert d.risk.sum()==500 and len(d)==3
    assert minute_dd(d,T,T+3*MIN)[0]==pytest.approx(.05)


def test_no_approval_on_missing_evidence():
    from scripts.v4_forward import check
    d = dict(n=350,mean=.16,lo=.01,dd_minute=.24,stress_mean=.001,mc25=.009)
    assert all(check(d,d,True,True).values())
    assert not all(check(d,{},True,True).values())
    assert not all(check(d,dict(d,n=99),True,True).values())
    assert not all(check(d,d,False,True).values())
    assert not all(check(d,d,True,False).values())
    assert not all(check(d,dict(d,mc25=np.nan),True,True).values())
