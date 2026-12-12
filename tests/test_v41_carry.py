from types import SimpleNamespace
import pandas as pd
import pytest
from scripts.v41_carry import reconcile


def test_funding_boundaries_and_second_fill():
    idx = pd.date_range("2025-01-31 22:00", periods=5, freq="h", tz="UTC")
    trade = SimpleNamespace(entry=idx[0],exit=idx[4],second=idx[2],peak=100.,
                            funding=(.5+.5+1)/3.5)
    rates = pd.Series(.01,index=idx)
    opens = pd.Series(100.,index=idx)
    row = reconcile(trade,rates,opens)
    assert row["events"] == 3 and not row["mismatch"]
    with pytest.raises(ValueError):
        reconcile(trade,pd.concat([rates,rates.iloc[1:2]]),opens)
    with pytest.raises(ValueError):
        reconcile(trade,rates,opens.drop(idx[1]))
    trade.exit += pd.Timedelta(hours=9)
    assert reconcile(trade,rates,opens)["long_gap"]
