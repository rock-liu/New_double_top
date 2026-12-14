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


def test_carry_includes_exit_minute_but_excludes_entry_minute():
    import numpy as np
    from types import SimpleNamespace
    from scripts.v41_confirmed_carry import adjustment
    t = SimpleNamespace(entry=T,exit=T+121*MIN,path=np.zeros(120),symbol="TEST",peak=100.,funding=0.)
    frame = pd.DataFrame(dict(trade=100.,mark=[101.,102.,101.],rate=[.1,.01,-.01]),
                         index=pd.date_range(T,periods=3,freq="h"))
    details,path = adjustment(t,frame)
    assert details["events"]==2 and details["difference"]==0.
    assert details["delta"]==pytest.approx(.01/6)
    assert path[59]==0. and path[60]==path[-1]==pytest.approx(.02/6)
    frame.iloc[-1,1] = np.nan
    assert adjustment(t,frame)[1] is None


def test_delayed_entry_does_not_condition_on_intermediate_prices():
    import numpy as np
    from scripts.v41_trigger import active_trial
    def run(b):
        return active_trial(T,100.,.001,lambda ts:(b,{}),T+FOUR,delay=1)
    b = np.tile([90.,94.,88.,90.],(240,1))
    b[238,1] = 98.
    assert run(b) is None
    b[237,1] = 98.
    b[238] = [96.,130.,10.,105.]
    b[239] = [103.,104.,99.,102.]
    row = run(b)
    assert row["entry"]==T+239*MIN and row["reason"]=="stop" and row["first"]==103.
    signal = pd.DataFrame([dict(symbol="TEST",entry=row["entry"],placed=T,exit=T+FOUR,
                                limit=95.,previous_close=90.,priority=-(95./90.-1))])
    clock = activate(signal,delay=1)
    assert clock.placed.iloc[0]==T+238*MIN
    assert clock.entry.iloc[0]==T+239*MIN


def test_cap_only_uses_sell_flow_at_confirmation():
    from types import SimpleNamespace
    from scripts.v41_confirmed_size import cap_for
    bar = SimpleNamespace(volume=100.,taker_buy_volume=80.,high=96.,close=95.)
    assert cap_for(bar,100.,25.)==pytest.approx(6.)
    assert cap_for(bar,100.,2.)==2.
    bar.taker_buy_volume = 100.
    assert cap_for(bar,100.,25.)==0.
    bar.taker_buy_volume = 101.
    with pytest.raises(ValueError):
        cap_for(bar,100.,25.)
