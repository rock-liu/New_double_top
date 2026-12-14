import pandas as pd
import pytest
from scripts.v41_confirmed import confirmed,activate,MIN,FOUR
from scripts.v41_reserve import reserve

T = pd.Timestamp("2026-01-02",tz="UTC")


def test_confirmation_uses_only_first_cross_and_requires_next_minute():
    d = pd.DataFrame(dict(high=95.,close=90.),index=pd.date_range(T,periods=240,freq=MIN))
    assert not confirmed(d.iloc[:3],T,100)
    d.iloc[2,0] = 102.
    assert confirmed(d.iloc[:3],T,100)
    d.iloc[2,1] = 101.
    assert not confirmed(d.iloc[:3],T,100)
    d.iloc[3,0] = 96.
    assert not confirmed(d.iloc[:4],T,100)
    with pytest.raises(ValueError):
        confirmed(d.iloc[1:4],T,100)
    with pytest.raises(ValueError):
        confirmed(d,T,100)


def test_trigger_allocation_no_foreknowledge_and_same_minute_ties():
    frame = pd.DataFrame([dict(symbol=f"S{i:02}USDT",placed=T,entry=T+MIN,exit=T+3*MIN,
        priority=-(95./90.-1),previous_close=90.,limit=95.,cap=25.,r=i,first=95.) for i in range(11)])
    frame.loc[11] = dict(frame.iloc[-1],symbol="EXTRAUSDT",entry=T+3*MIN,exit=T+6*MIN)
    table = {T:set()}
    for sign in (1,-1):
        d = activate(frame.assign(r=sign*frame.r,first=sign*frame.r+95).iloc[::-1])
        _,ids = reserve(d,table=table,size_cap=True)
        # A losing streak can halt later entries only after the first batch closes.
        assert ids==list(range(10))+([11] if sign==1 else [])
        assert (d.window==T).all()
    frame.loc[0,"entry"] = T+FOUR
    with pytest.raises(ValueError):
        activate(frame)


def test_confirmation_rejects_bad_prior_ranking():
    frame = pd.DataFrame([dict(symbol="TEST",placed=T,entry=T+MIN,exit=T+2*MIN,
                                priority=0.,previous_close=90.,limit=95.)])
    with pytest.raises(AssertionError):
        activate(frame)
