import pandas as pd
import pytest
from scripts.v41_after_trigger import flow
from scripts.v41_snapshot import snapshot


def prints():
    return pd.DataFrame({
        "time": [0, 100, 100, 101, 102, 1101, 60100, 60101],
        "price": [10, 12, 14, 13, 10, 15, 16, 19],
        "qty": [100, 4, 2, 1, 3, 2, 1, 5],
        "is_buyer_maker": [False, False, False, False, True, False, False, False]
    })


def test_trigger_and_millisecond_excluded_and_last_print_partial():
    a = flow(prints(), 0, 2, False, 12)
    assert a["offset_ms"] == 101 and a["hit_price"] == 12
    assert a["q1"] == 1 and a["q10"] == a["remaining"] == 3 and a["q60"] == 4
    assert a["vwap"] == 14 and a["wait_ms"] == 1000 and a["peak60"] == 16
    assert pd.isna(flow(prints(), 0, 5, False, 12)["vwap"])


def test_market_sells_and_bad_trigger():
    a = flow(prints(), 0, 3, True)
    assert a["wait_ms"] == 102 and a["vwap"] == 10 and a["q60"] == 3
    with pytest.raises(ValueError):
        flow(prints(), 0, 2, False, 16)
    with pytest.raises(ValueError):
        flow(prints(), 0, 2, True, 11)


def test_snapshot_age_direction_and_rejection():
    now = pd.Timestamp("2025-01-01 12:00", tz="UTC")
    prev = now - pd.Timedelta(minutes=1)
    d = pd.DataFrame({"timestamp": [prev, prev, now], "percentage": [-1, 1, 1],
                      "depth": [5, 10, 1], "notional": [50, 101, 9]})
    assert not snapshot(d, now, "sell", 6)["covered"]
    assert snapshot(d, now, "buy", 6)["covered"]
    assert snapshot(d.iloc[:2], now + pd.Timedelta(seconds=1), "sell", 1)["status"] == "unavailable"
    d.at[0, "notional"] = 51
    assert snapshot(d, now, "sell", 1)["status"] == "crossed_means"
    assert snapshot(d.iloc[1:], now, "sell", 1)["status"] == "missing_or_duplicate_level"
