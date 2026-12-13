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
