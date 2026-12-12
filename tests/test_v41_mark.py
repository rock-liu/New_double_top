from types import SimpleNamespace
from io import BytesIO
from zipfile import ZipFile
import pandas as pd
import pytest
from scripts.v41_mark import decode, effect


def archive(records):
    b = BytesIO()
    with ZipFile(b,"w") as z:
        z.writestr("sample.csv",records)
    return b.getvalue()


def test_mark_minute_integrity():
    header = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
    row = "1769904000000,1,2,1,2,0,1769904059999,0,60,0,0,0\n"
    for text in [row,header+row]:
        assert decode(archive(text),"2026-02").iloc[0]==1
    for text in [row*2,row.replace("59999","59998")]:
        with pytest.raises(ValueError):
            decode(archive(text),"2026-02")


def test_missing_settlement_is_not_imputed():
    idx = pd.date_range("2025-01-01",periods=4,freq="h",tz="UTC")
    trade = SimpleNamespace(entry=idx[0],exit=idx[3],second=idx[1],peak=100.,
                            funding=-1.,events=2,r=.01)
    rates = pd.Series([-.01,-.03],index=idx[1:3])
    marks = pd.Series([100.,105.],index=idx[1:3])
    assert effect(trade,rates,marks)["mark_r"]==pytest.approx(.01-.15/3.5)
    partial = effect(trade,rates,marks.iloc[1:])
    assert partial["missing"]==1 and pd.isna(partial["delta"])
    with pytest.raises(ValueError):
        effect(trade,rates.iloc[1:],marks)
