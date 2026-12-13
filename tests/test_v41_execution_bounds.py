import numpy as np
import pandas as pd
import pytest
from scripts.v41_tape_bounds import bounds,reconcile
from scripts.v41_delay import delayed,FOUR

T = pd.Timestamp("2026-09-01",tz="UTC")


def test_two_sells_cannot_reuse_a_print():
    g = pd.DataFrame(dict(price=[101.,97.,108.],qty=[5.,1.,200.],is_buyer_maker=[False,False,True]))
    a = bounds(g,[95,100],10,True)
    assert a["strict"]==pytest.approx(.6) and a["shortfall"]
    g.loc[1,"qty"] = 100
    g.loc[0,"price"] = 100
    a = bounds(g,[100,95],10,True)
    assert not a["shortfall"] and a["strict_short"] and a["strict"]==0
    assert bounds(g,[105],100,False)["inclusive"]==0


def test_buy_limit_and_tape_checks():
    g = pd.DataFrame(dict(id=[1,2,3],time=[1,2,2],price=[90.,89.,88.],qty=[2.,3.,100.],
                          is_buyer_maker=[True,True,False]))
    b = pd.Series(dict(open=90,high=90,low=88,close=88,count=3,volume=105,taker_buy_volume=100))
    reconcile(g,b)
    r = bounds(g,[90],4,False)
    assert not r["shortfall"] and r["strict_short"] and r["strict"]==.75
    with pytest.raises(ValueError,match="bad trade tape"):
        reconcile(g.iloc[1:],b)


def test_activation_checks_second_minute_and_never_changes_source():
    data = np.tile([93.,94.,92.,93.],(240,1))
    data[0,1] = 102.
    def run():
        return delayed(T,100,.001,lambda t:(data,{}),T+FOUR)
    assert run()["reason"]=="unfilled" and data[0,1]==102
    data[1] = [95.,103.,92.,94.]
    assert run()["reason"]=="rejected"
    data[1,0] = 94.
    result = run()
    assert result["entry"]==T+pd.Timedelta(minutes=1)
    assert result["reason"]=="stop" and result["second"]==result["entry"]
