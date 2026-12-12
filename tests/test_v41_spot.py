from types import SimpleNamespace
from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import pytest
from scripts.v41_spot import decode, paired


@pytest.mark.parametrize("month,scale", [("2024-12",1000),("2025-01",1000000)])
def test_time_units_and_incomplete_close(month, scale):
    t = pd.Timestamp(month+"-01", tz="UTC")
    start = int(t.timestamp()) * scale
    for delta in (0,1):
        end = start+14400*scale-1+delta
        buf = BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr("sample.csv", f"{start},10,11,9,10,1,{end},10,1,1,1,0")
        result = decode(buf.getvalue(), month)
        if delta:
            assert result == "invalid_times"
        else:
            assert result.index[0] == t


def test_relative_return_and_identity():
    s = SimpleNamespace(open=10, close=11, quote_volume=1)
    f = SimpleNamespace(open=11, close=12, quote_volume=1)
    assert paired(f,s)[1] < 0
    f.open = 11000
    assert paired(f,s)[0] == "check_identity"
    f.quote_volume = 0
    assert paired(f,s)[0] == "invalid_prices"
