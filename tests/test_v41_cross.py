import numpy as np
import pandas as pd
from scripts.v41_cross import CrossPosition, trial, FOUR, MIN, PLANS


def test_first_expires_or_waits_for_cross():
    ts = pd.Timestamp("2025-01-01",tz="UTC")
    data = np.tile([94.,95.,94.,94.],(240,1))
    def loader(_):
        return data, {}
    assert trial(ts,100.,0,loader,True,ts+FOUR)["reason"]=="unfilled"
    data[2] = [94.,102.,94.,99.]
    assert trial(ts,100.,0,loader,True,ts+FOUR)["entry"]==ts+2*MIN
    assert trial(ts,100.,0,loader,False,ts+FOUR)["entry"]==ts


def test_second_cancelled_by_breakeven_even_after_exact_touch():
    t = pd.Timestamp("2025-01-01",tz="UTC")
    p = CrossPosition(PLANS["primary"],100.,t,95.,0.)
    p.step(t,[94.,100.,93.,95.])
    assert p.pending and p.second is None
    p.step(t+MIN,[95.,100.,88.,89.])
    assert not p.pending and p.be_time==t+2*MIN
    assert p.step(t+2*MIN,[90.,101.,89.,96.])["second"] is None


def test_unfilled_does_not_trigger_20_bar_cooldown():
    from types import SimpleNamespace
    from scripts.v41_reserve import offers
    n = 100
    idx = pd.date_range("2025-01-01",periods=n,freq="4h",tz="UTC")
    m = SimpleNamespace(bars=pd.DataFrame({"quote_volume":np.ones(n)},index=idx),
                        c=np.full(n,94.),l=np.full(n,90.),h=np.full(n,95.),
                        dif=np.zeros(n),dea=np.zeros(n),ema=np.full(n,94.),
                        triggers=np.array([85]))
    m.c[85],m.h[85] = 100.,110.
    def simulate(m,symbol,t,anchor):
        if t==88:
            return None
        return SimpleNamespace(anchor=idx[anchor],first=95.,exit=idx[t]+MIN)
    seen = set()
    orders = list(offers(m,"X",None,seen,simulate))
    assert [x["placed"] for x in orders]==[idx[88],idx[89]]
    assert seen=={("X",idx[89])}
