import pandas as pd
from scripts.v41_flow import votes


def test_votes_use_only_complete_windows():
    t = pd.date_range("2025-10-01", periods=14, freq="5min", tz="UTC")
    series = pd.Series([1.]*6+[2.]*7+[50.], index=t)
    assert votes(series, t[12]) == (2.,7,6,2.)
    assert votes(series.drop(t[4]), t[12]) is None
    assert votes(series, t[11]) is None
    series.iloc[11] = 0.5
    assert votes(series, t[12]) == (2., 6, 5, 0.5)
