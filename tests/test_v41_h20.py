import numpy as np
import pandas as pd
import pytest
from scripts.v41_cross import trial, FOUR
from scripts.v41_h20 import ranks, OUT
from scripts import v41_replay_orders as stream

T = pd.Timestamp("2026-12-13 12:00",tz="UTC")


def test_no_inherited_stale_ranks_and_delay():
    src = OUT/"historical-ranks.csv"
    table = ranks(src,T,pd.Timestamp("2027-01-01 20:00",tz="UTC"))
    assert max(table)==pd.Timestamp("2026-10-02",tz="UTC")
    for t in ["2027-01-02","2027-02-22"]:
        day = pd.Timestamp(t,tz="UTC")
        with pytest.raises(ValueError,match="missing quarterly"):
            ranks(src,day,day)


def test_unfinished_position_has_no_settlement():
    bars = np.tile([94.,95.,93.,94.],(240,1))
    def load(ts):
        assert ts==T
        return bars,{}
    assert trial(T,100,.001,load,True,T+FOUR)["reason"]=="unfilled"
    bars[1,1] = 96.
    bars[2,1] = 100.
    pos = trial(T,100,.001,load,True,T+FOUR,report_open=True)
    assert pos["reason"]=="open" and pos["second"] is None and pos["pending"]
    assert not {"exit","r","stress"}.intersection(pos)
    with pytest.raises(ValueError,match="unresolved"):
        trial(T,100,.001,load,True,T+FOUR)


def test_next_order_uses_closed_prefix_only(monkeypatch):
    original = stream.Market
    def neutral(bars,load):
        m = original(bars,load)
        m.dif = m.dea = np.zeros(len(bars))
        return m
    monkeypatch.setattr(stream,"Market",neutral)
    ts = pd.date_range(end=T,periods=89,freq=FOUR)
    d = pd.DataFrame(dict(open=40.,high=41.,low=39.,close=40.,volume=4800.,quote_volume=1e7),index=ts)
    d.iloc[85,:4] = [40,102,40,100]
    d.iloc[86,:4] = [60,70,45,55]
    d.iloc[87,:4] = [55,60,50,55]
    def fail(ts):
        pytest.fail("read future minute")
    oo,ff = stream.generate("TEST",d.iloc[:-1],fail,T,True,preview=True)
    assert oo==stream.generate("TEST",d,fail,T,True)[0]
    assert len(oo)==1 and oo[0][-1]==pytest.approx(3.5) and ff==[]
    book = stream.combine(oo,ff)
    assert book.entry.isna().all() and book.placed.iloc[0]==T
