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


def test_tape_archive_formats_and_minute_partition():
    from io import BytesIO
    from zipfile import ZipFile
    from scripts.v41_tape_panel import extract,COLS
    for head in ("",",".join(COLS)+"\n"):
        stream = BytesIO()
        with ZipFile(stream,"w") as z:
            z.writestr("tape.csv",head+"1,99,1,99,59999,true\n2,101,2,202,60000,false\n")
        g = extract(stream,{1})
        assert list(g.id)==[2] and not g.is_buyer_maker.iloc[0]


def test_fixed_loss_only_replaces_requested_closes():
    from scripts.v41_liquidity_stress import shock
    g = pd.DataFrame(dict(symbol=["A","B","C"],entry=[T,T,T],r=[2.,-1.3,3.],stress=[1.,-1.4,2.99]))
    x = shock(g,g.iloc[[0,1,0]])
    assert list(x.r)==[-1.1,-1.3,3.] and list(x.stress)==[-1.1,-1.4,2.99]
    assert x.affected.notna().sum()==2 and g.r.iloc[0]==2.


def test_incomplete_quarter_and_late_close_censoring():
    from scripts.v41_windows import windows
    begin = pd.Timestamp("2022-01-01",tz="UTC")
    stop = pd.Timestamp("2022-05-01",tz="UTC")
    g = pd.DataFrame(dict(entry=[begin]*100,exit=[begin+FOUR]*99+[stop],r=1.))
    x = windows(g,begin,stop)
    assert len(x)==4 and x.n_3m.iloc[0]==99 and x.n_3m.isna().sum()==2
    assert x.days_100.iloc[0]==120 and x.right_censored.sum()==3


def test_moment_bounds_cover_exact_prints_even_at_limits():
    from scripts.v41_moment_bounds import eligible_range
    p = np.array([95.,98.,100.,101.,102.])
    q = np.array([2.,5.,12.,1.,4.])
    for price in [94.,95.,99.,100.,102.,103.]:
        for sell in (False,True):
            lo,hi = eligible_range(p.min(),p.max(),q.sum(),p@q,price,sell,1e-7)
            actual = q[(p>=price) if sell else (p<=price)].sum()
            assert 0<=lo<=actual<=hi<=q.sum()
    with pytest.raises(ValueError,match="VWAP"):
        eligible_range(90.,99.,1.,101.,95.,True,1e-8)
