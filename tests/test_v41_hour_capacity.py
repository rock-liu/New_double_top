import pandas as pd
import pytest
from scripts.v41_hour_capacity import floor_qty


def test_completed_hour_only():
    at = pd.Timestamp("2026-01-01T00:15Z")
    idx = pd.date_range(end=at, periods=61, freq="min").as_unit("ms")
    bars = pd.DataFrame(dict(volume=100., taker_buy_volume=20.), index=idx)
    bars.iloc[-1,1] = 100
    assert floor_qty(bars,at)==4
    bars.iloc[0,1] = 100
    assert floor_qty(bars,at)==0
    with pytest.raises(KeyError):
        floor_qty(bars.iloc[1:],at)
    bars.iloc[0,1] = 101
    with pytest.raises(ValueError):
        floor_qty(bars,at)
    with pytest.raises(ValueError):
        floor_qty(pd.concat([bars,bars.iloc[:1]]),at)
