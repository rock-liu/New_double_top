import pandas as pd
import pytest
from scripts.v41_history import decode


def test_monthly_integrity_before_normalization():
    ts = pd.Timestamp("2021-02-01",tz="UTC").value//10**6
    d = pd.DataFrame([dict(open_time=ts,close_time=ts+14399999,open=1.,high=2.,
                           low=.5,close=1.5,volume=1.,quote_volume=1.)])
    assert len(decode(d,"2021-02"))==1
    for bad in [pd.concat([d,d]),d.assign(open_time=ts+1),d.assign(high=1.1),
                d.assign(low=0.),d.assign(quote_volume=0.),d.assign(open=float("nan"))]:
        with pytest.raises(ValueError):
            decode(bad,"2021-02")
    with pytest.raises(ValueError):
        decode(d,"2021-03")


def test_recover_only_internal_slots():
    from scripts.v41_daily_gaps import recover
    day = pd.Timestamp("2022-04-01",tz="UTC")
    full = pd.DataFrame({"x":range(6)},index=pd.date_range(day,periods=6,freq="4h"))
    original = full.iloc[[1,3,4]]
    pd.testing.assert_frame_equal(recover(original,full,day),full.iloc[[2]],check_freq=False)
    with pytest.raises(ValueError,match="conflict"):
        recover(original+1,full,day)
    with pytest.raises(ValueError,match="wrong daily"):
        recover(original,full,day+pd.Timedelta(days=1))


def test_warning_has_no_current_bar_volume():
    from scripts.v41_liquidity_warning import fraction
    ts = pd.Timestamp("2021-04-02",tz="UTC")
    v = pd.Series([1000.]*7,index=pd.date_range(end=ts,periods=7,freq="4h"))
    expected = fraction(v,ts,2.)
    v.loc[ts] = 1e12
    assert fraction(v,ts+pd.Timedelta(hours=3),2.)==expected
    with pytest.raises(ValueError):
        fraction(v.iloc[1:],ts,2.)


def test_calendar_switches_only_at_cut():
    from scripts.v41_continuous import calendar, CUT, TABLE, OUT, universe
    ranks = calendar()
    early = universe.top_mcap_by_quarter(universe.load_mcap_table(OUT/"early-top20.csv"))
    before = CUT-pd.Timedelta(minutes=1)
    assert universe.excluded_bases(before,ranks)==universe.excluded_bases(before,early)
    assert universe.excluded_bases(CUT,ranks)==universe.excluded_bases(CUT,TABLE)
    for stamp in TABLE:
        if stamp>CUT:
            assert ranks[stamp]==TABLE[stamp]


def test_probe_uses_no_post_cutoff_prices(monkeypatch):
    import numpy as np
    from scripts import v41_eligibility as probe
    original = probe.Market
    def neutral(bars,load):
        m = original(bars,load)
        m.dif = m.dea = np.zeros(len(bars))
        return m
    monkeypatch.setattr(probe,"Market",neutral)
    index = pd.date_range(end=probe.STOP-probe.FOUR,periods=88,freq="4h")
    bars = pd.DataFrame(dict(open=40.,high=41.,low=39.,close=40.,quote_volume=1e7),index=index)
    bars.iloc[85,:4] = [40,102,40,100]
    bars.iloc[86,:4] = [60,70,45,55]
    bars.iloc[87,:4] = [55,60,50,55]
    def fail(ts):
        pytest.fail(f"unexpected loader call {ts}")
    assert probe.eligible(bars,fail,100)
    bars.iloc[87,4] *= 2
    assert not probe.eligible(bars,fail,100)


def test_annual_window_has_499_complete_prior_bars():
    from scripts.v41_annual import windows, FOUR
    start = pd.Timestamp("2021-01-01",tz="UTC")
    d = pd.DataFrame({"x":1.},index=pd.date_range(start-600*FOUR,start+2600*FOUR,freq=FOUR))
    spans = list(windows(d))
    year,end,part = next(item for item in spans if item[0]==start)
    assert part.index.get_loc(year)==499
    assert part.index[-1]>=end+180*FOUR
    assert spans[0][1]==year


def test_size_cap_never_reallocates_saved_budget():
    from scripts.v41_size import resize
    ts = pd.Timestamp("2021-01-01",tz="UTC")
    orders = pd.DataFrame([dict(symbol=s,entry=ts,exit=ts+pd.Timedelta(minutes=5),
                                priority=i,cap=c,original=25.,r=1.,stress=.5)
                           for i,(s,c) in enumerate([("A",2.),("B",100.)])])
    a = resize(orders)
    assert a.risk.tolist()==[2.,25.]
    assert a.balance.iloc[-1]==10027.
    assert resize(orders,True).balance.iloc[-1]==10013.5
