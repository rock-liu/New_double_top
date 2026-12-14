import pandas as pd
from scripts.v41_sample_clock import counts,simulate


def test_preserves_local_zero_month_and_drops_partial_edges():
    ts = pd.Series(pd.to_datetime(["2020-01-18 00:00","2020-01-31 16:00","2020-04-30 15:59",
                                   "2020-04-30 16:00"],utc=True))
    d = counts(ts,pd.Timestamp("2020-01-01",tz="UTC"),pd.Timestamp("2020-05-30",tz="UTC"))
    assert list(d)==[1,0,1]


def test_gate_requires_both_elapsed_months_and_closures():
    assert simulate([100],50)["p50"]==3
    assert simulate([4],50)["p50"]==25
    assert simulate([1],50)["p50"]==">60"
    assert simulate([0],50)["censored_60"]==50
