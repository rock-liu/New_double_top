import pandas as pd
import pytest
from scripts.v41_coverage import FOUR, inspect_frame


def test_coverage_detects_gap_zero_and_revisions():
    idx = pd.date_range("2026-12-01", periods=6, freq="4h", tz="UTC")
    frame = pd.DataFrame(dict(open=2.,high=3.,low=1.,close=2.,volume=1.,quote_volume=2.),index=idx)
    end = idx[-1]+FOUR
    initial = inspect_frame(frame, end)
    assert initial["warm"] == 6
    assert inspect_frame(frame.drop(idx[1]), end)["warm"] == 4
    assert inspect_frame(frame.drop(idx[1]), end)["gaps"] == 1
    frame.loc[idx[3],["volume","quote_volume"]] = 0
    assert inspect_frame(frame, end)["warm"] == 2
    assert inspect_frame(frame, end)["zero"] == 1
    frame.loc[idx[3],["volume","quote_volume"]] = [1,2]
    frame.loc[idx[3],"close"] = 2.1
    assert inspect_frame(frame, end)["sha256"] != initial["sha256"]
    for bad in (frame.iloc[:-1], pd.concat([frame,frame.tail(1)]),
                frame.assign(high=1.5), frame.assign(volume=float("nan"))):
        with pytest.raises(ValueError):
            inspect_frame(bad,end)
