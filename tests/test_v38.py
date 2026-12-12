import numpy as np
import pandas as pd
import pytest
from scripts.v38 import confirm, Rule, RULES, replay, EMPTY


def test_weak_top_and_delayed_confirmation():
    h = np.array([87.,88.,89.,88.,94.,92.,90.,89.])
    l = np.array([82.,83.,84.,84.,90.,85.,80.,79.])
    c = np.array([85.,86.,87.,87.,91.,86.,81.,80.])
    hist = np.full(8,-1.)
    assert confirm(Rule(),4,6,100,h,l,c,hist,None)[0] is None
    assert confirm(Rule(),4,8,100,h,l,c,hist,None)[0] == (7,94.)
    hist[6] = 0
    assert confirm(Rule(),4,8,100,h,l,c,hist,None)[0] is None
    c[7] = 79.5
    assert confirm(Rule(),4,8,100,h,l,c,hist,None)[0] == (8,94.)


def test_close_invalidates_but_wick_is_allowed():
    h,l,c = np.full(8,105.), np.full(8,96.), np.full(8,97.)
    assert confirm(RULES["V3.7"],4,8,100,h,l,c,None,None)[0] == (5,105.)
    c[4] = 104.
    assert confirm(Rule(),4,8,100,h,l,c,None,None) == (None,5)


def test_replay_next_open_and_future_independence():
    t = pd.date_range("2025-01-01",periods=16*56,freq="15min",tz="UTC")
    tape = pd.DataFrame(dict(open=50.,high=51.,low=49.,close=50.),index=t)
    tape.iloc[800:816] = [90,100,89,90]
    tape.iloc[816:832] = [60,65,55,60]
    tape.iloc[832:836] = [85,94,82,85]
    tape.iloc[836:848] = [75,76,70,75]
    tape.iloc[848:] = [57,58,50,51]
    def get(frame):
        return list(replay("X",frame,EMPTY,rules={"test":Rule(momentum="off")}))
    row, = get(tape)
    assert row["entry_time"] == t[837]
    assert row["entry"] == 75 and row["tp1"] == 55
    assert row["reason"] == "tp2"
    tape.iloc[850:] = [100,110,90,100]
    assert get(tape)[0] == row
    with pytest.raises(ValueError):
        get(tape.drop(t[810]))
