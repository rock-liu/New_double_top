import pandas as pd
import pytest
from scripts.v41_capacity import capacity


def test_capacity_sums_simultaneous_sells_and_checks_opposite_side():
    t = pd.Timestamp("2026-01-01",tz="UTC")
    a = pd.DataFrame([dict(symbol="TESTUSDT",entry=t,stamp=t,kind=k,peak=100.,
                           second=t,risk=35.,status="cross",consistent=True,
                           taker_buy=8.,volume=20.) for k in ("first","second","tp")])
    g = capacity(a).set_index("side")
    assert g.loc["sell_limit","legs"]==2
    assert g.loc["sell_limit","participation"]==pytest.approx(10/8)
    assert g.loc["sell_limit","shortfall"]
    assert g.loc["buy_limit","participation"]==pytest.approx(10/12)
    assert not g.loc["buy_limit","shortfall"]
    with pytest.raises(ValueError):
        capacity(a.assign(status="missing"))


def test_half_position_market_exit():
    t = pd.Timestamp("2026-01-01",tz="UTC")
    a = pd.DataFrame([dict(symbol="TESTUSDT",entry=t,stamp=t,kind="stop",peak=100.,
                           second=pd.NaT,risk=35.,status="market",consistent=True,
                           taker_buy=8.,volume=20.)])
    assert capacity(a).participation.iloc[0]==pytest.approx(.25)
