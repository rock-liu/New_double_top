import numpy as np
import pandas as pd
import pytest
from scripts.v41_trigger import active_trial,MIN,FOUR,CFG

T = pd.Timestamp("2021-05-17",tz="UTC")


def tape():
    return np.tile([90.,94.,88.,90.],(240,1))


def run(b):
    return active_trial(T,100.,.001,lambda ts:(b,{}),T+FOUR)


def test_no_cross_or_no_minute_left():
    b = tape()
    b[1,1] = 95.
    assert run(b) is None
    b[-1,1] = 96.
    assert run(b) is None
    b[2] = [94.,104.,80.,101.]
    assert run(b) is None


def test_trigger_minute_cannot_fill_and_gap_stop_charged_twice():
    b = tape()
    b[0] = [93.,103.,10.,93.]
    b[1] = [104.,105.,90.,94.]
    pos = run(b)
    assert pos["entry"]==T+MIN and pos["first"]==104. and pos["price"]==104.
    assert pos["exit"]==T+2*MIN and pos["reason"]=="stop"
    assert pos["r"]==pytest.approx(-208*(CFG.taker_fee+.001)/6)
    assert pos["stress"]==pytest.approx(-208*(CFG.taker_fee+.002)/6)


def test_take_profit_exits_on_next_open():
    b = tape()
    b[5,1] = 96.
    b[6] = [95.,99.,61.,93.]
    b[7] = [81.,94.,80.,90.]
    pos = run(b)
    assert pos["entry"]==T+6*MIN and pos["first"]==95.
    assert pos["exit"]==T+8*MIN and pos["price"]==81. and pos["reason"]=="tp_market"
    assert pos["second"] is None and len(pos["path"])==1
    assert pos["fee"]==pytest.approx(176*CFG.taker_fee/6)
    b[6,1] = 101.
    assert run(b)["reason"]=="stop"


def test_cross_block_target_carries_funding_to_market_exit():
    a,b = tape(),tape()
    a[238,1] = 96.
    a[239] = [95.,99.,61.,93.]
    pos = active_trial(T,100.,.001,lambda ts:(a,{}) if ts==T else (b,{0:-.001}),T+2*FOUR)
    assert pos["exit"]==T+FOUR+MIN and pos["price"]==90.
    assert pos["funding"]==pytest.approx(-.09/6)


def test_ineligible_parent_at_history_end_gets_no_fake_exit():
    from scripts.v41_trigger import END
    b = tape()
    b[0,1] = 96.
    result = active_trial(END-FOUR,100.,.001,lambda ts:(b,{}),END)
    assert result["reason"]=="open" and "exit" not in result and "r" not in result
    with pytest.raises(ValueError,match="before sample end"):
        active_trial(T,100.,.001,lambda ts:(b,{}),T+FOUR)


def test_market_stress_charges_entry_drag_in_minute_path():
    from scripts.v41_market_capacity import stress
    g = pd.DataFrame(dict(first=[95.],price=[105.],slip=[.10],r=[-1.],
                          path=[np.array([.01,.02])]))
    d = stress(g,4)
    assert d.net.iloc[0]==pytest.approx(-1.3)
    np.testing.assert_allclose(d.path.iloc[0],g.path.iloc[0]-.3*95/200)


def test_exact_contract_grids_cannot_round_up_to_minimum():
    from scripts.v41_contract_grid import grid,BUDGET
    lot = dict(minQty="1",maxQty="100000",stepSize="1")
    row = dict(symbol="TESTUSDT",quoteAsset="USDT",status="TRADING",contractType="PERPETUAL",
               orderTypes=["LIMIT","MARKET"],filters=[
                   dict(filterType="PRICE_FILTER",minPrice=".01",maxPrice="250",tickSize=".01"),
                   dict(filterType="LOT_SIZE",**lot),dict(filterType="MARKET_LOT_SIZE",**lot),
                   dict(filterType="MIN_NOTIONAL",notional="5"),
                   dict(filterType="PERCENT_PRICE",multiplierDown=".90"),
                   dict(filterType="POSITION_RISK_CONTROL",positionControlSide="NONE")])
    mark = dict(markPrice="1.001",time=1000000)
    result = grid(row,mark,8*28800)
    assert result["two_status"]=="notional" and result["two_qty"]==4
    assert result["one_status"]=="pass" and result["one_qty"]==8
    row["filters"][-1]["positionControlSide"]="SHORT"
    result = grid(row,mark,1e10)
    assert result["one_status"]==result["two_status"]=="status"
    assert result["two_risk"]<=BUDGET and result["one_risk"]<=BUDGET


def test_directional_quote_and_stop_pressure():
    from scripts.v41_price_stress import prices
    bar = pd.Series(dict(low=90.,high=105.,volume=6.,quote_volume=590.,
                         taker_buy_volume=4.,taker_buy_quote_volume=400.))
    assert prices(bar,True,100.,3.)==dict(average=95.,thin=90.,adverse=90.,zero=0)
    assert prices(bar,False,102.,3.,True)["average"]==102.
    assert prices(bar,False,102.,3.)["average"]==100.
    bar.volume = 4.
    bar.quote_volume = 400.
    assert prices(bar,True,99.,3.)["zero"]==1


def test_regime_never_uses_the_signal_bar():
    from scripts.v41_regime_risk import regime
    ts = [T-FOUR-pd.Timedelta(days=30),T-FOUR,T]
    btc = pd.Series([100.,89.,140.],index=ts)
    assert regime(T,btc)=="down"
    btc.iloc[1] = 105.
    assert regime(T,btc)=="range"
    btc.iloc[1] = 115.
    assert regime(T,btc)=="up"


def test_paired_draws_preserve_same_calendar_differences():
    from scripts.v41_paired import resample
    n = np.array([2,5,8,1])[:,None]
    scores = np.array([0.,-4.,4.5,1.2])[:,None]
    avg,paths,radius = resample(np.hstack([scores,scores+n*.25]),np.hstack([n,n]),
                                np.random.default_rng(42),511)
    assert radius>0 and avg[1]-avg[0]==pytest.approx(.25)
    np.testing.assert_allclose(paths[:,1]-paths[:,0],.25)


def test_btc_overlay_carry_sign_and_exit_clock():
    from types import SimpleNamespace
    from scripts.v41_market_factor import overlay
    bars = pd.DataFrame(dict(open=[100.,105.],close=[102.,101.],carry=[2.,1.]),
                        index=[T,T+MIN])
    t = SimpleNamespace(entry=T,exit=T+2*MIN,reason="stop",path=np.array([.5]),r=0.,stress=0.)
    result = overlay(t,bars)
    assert result["btc_net"]==pytest.approx(-201*.001*.95/6)
    assert result["btc_funding"]==pytest.approx(-.95/6)
    assert result["path"][0]==pytest.approx(.5+(2-.1)*.95/6)
    t.reason = "tp_market"
    assert overlay(t,bars)["btc_gross"]==pytest.approx(5*.95/6)


def test_mtm_at_month_boundary():
    from scripts.v41_mtm_blocks import equity,block,simulate
    t = pd.Timestamp("2026-01-31 23:59",tz="UTC")
    book = pd.DataFrame([dict(entry=t,exit=t+MIN*2,path=np.array([-1.]),
                              r=2.,risk=10.,balance=10020.)])
    eq = equity(book,t,t+MIN*2)
    np.testing.assert_allclose(eq,[10000.,9990.,10020.])
    records = np.array([block(eq[:2]),block(eq[1:])])
    assert np.exp(records[:,0].sum())==pytest.approx(1.002)
    assert simulate(records,1)["mc25"]==0.


def test_contraction_assignment_ignores_current_volume():
    from scripts.v41_contraction import raw
    from scripts.v41_trigger import Market
    ts = pd.date_range(end=T,periods=89,freq=FOUR)
    d = pd.DataFrame(dict(open=40.,high=41.,low=39.,close=40.,volume=4800.,quote_volume=1e7),index=ts)
    d.iloc[85,:4] = [40,102,40,100]
    d.iloc[86,:4] = [60,70,45,55]
    d.iloc[87,:4] = [55,60,50,55]
    for prior,current,shrink in [(1e7,1e9,True),(1e8,1.,False)]:
        d.loc[ts[-2:],"quote_volume"] = [prior,current]
        m = Market(d,None)
        m.dif = m.dea = np.zeros(len(d))
        rows = list(raw(m,"TEST",None))
        assert len(rows)==1 and rows[0]["placed"]==T and rows[0]["shrink"]==shrink
