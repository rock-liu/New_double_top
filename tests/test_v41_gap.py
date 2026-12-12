import pandas as pd
import pytest
from scripts.v41_gap import inspect_minutes


def test_no_print_minutes_do_not_define_traded_range():
    idx = pd.date_range("2024-10-28 20:00",periods=240,freq="min",tz="UTC")
    d = pd.DataFrame(dict(open=2.,high=3.,low=1.,close=2.,volume=1.,quote_volume=2.),index=idx)
    d.iloc[0] = [.5,.5,.5,.5,0.,0.]
    d.iloc[-1] = [5.,5.,5.,5.,0.,0.]
    r = inspect_minutes(d,idx[0])
    assert r["empty_minutes"]==2 and r["raw_low"]==.5
    assert r["low"]==1 and r["high"]==3 and r["close"]==2
    assert r["first_trade_minute"]==idx[1]
    with pytest.raises(ValueError):
        inspect_minutes(d.iloc[1:],idx[0])
    with pytest.raises(ValueError):
        inspect_minutes(d.assign(volume=0.),idx[0])
