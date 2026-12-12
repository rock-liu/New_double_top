import pandas as pd
import pytest
from scripts.v41_priority import previous_volume


def test_priority_uses_closed_bar_across_midnight():
    idx = pd.date_range("2025-09-30 20:00", periods=2, freq="4h", tz="UTC")
    frame = pd.DataFrame({"quote_volume":[2.,900.]}, index=idx)
    for entry in (idx[1], idx[1]+pd.Timedelta("3h59min")):
        assert previous_volume(frame, entry) == 2.
    with pytest.raises(KeyError):
        previous_volume(frame.iloc[1:],idx[1])
    frame.iloc[0,0] = float("nan")
    with pytest.raises(ValueError):
        previous_volume(frame,idx[1])
