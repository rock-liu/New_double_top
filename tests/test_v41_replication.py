import pandas as pd
import pytest
from scripts import v41_early_minutes as inputs
from scripts.v41_reserve import reserve, allocate, MIN


def test_required_funding_and_exact_minutes(monkeypatch,tmp_path):
    stamp = pd.Timestamp("2021-01-01",tz="UTC")
    bars = pd.DataFrame([[1.,2.,.5,1.,3.,3.]]*240,columns=inputs.store.OUT_COLS,
                        index=pd.date_range(stamp,periods=240,freq=MIN))
    monkeypatch.setattr(inputs,"minutes",lambda *args:bars)
    monkeypatch.setattr(inputs,"rates",lambda *args:{})
    monkeypatch.setattr(inputs,"RAW",tmp_path)
    for component in ["1m","fundingRate"]:
        (tmp_path/f"TEST-{component}-2021-01.zip").write_bytes(b"test")
    loader = inputs.EarlyLoader("TEST")
    with pytest.raises(ValueError,match="funding"):
        loader(stamp)
    loader.rates[stamp] = -.001
    bars.iloc[0,4:] = 0.
    block,rates = loader(stamp)
    assert rates=={0:-.001} and block.shape==(240,4) and loader.inactive==1
    loader.data = bars.iloc[1:]
    with pytest.raises(ValueError,match="minute gap"):
        loader(stamp)


def test_touch_allocation_parity_and_rank_override():
    t = pd.Timestamp("2025-01-01",tz="UTC")
    g = pd.DataFrame([dict(symbol=f"TEST{i}USDT",priority=i%3,entry=t+i//14*MIN,
                           exit=t+(i//14+1)*MIN,r=1. if i%2 else -1.,stress=-1.1)
                      for i in range(28)])
    g["placed"] = g.entry
    for stress in [True,False]:
        pd.testing.assert_frame_equal(reserve(g,stress)[0],allocate(g,10,stress))
    book,_ = reserve(g,table={t:{"TEST2"}})
    assert "TEST2USDT" not in set(book.symbol)
    assert "TEST2USDT" in set(allocate(g,10).symbol)


def test_api_fallback_only_for_missing_archive(monkeypatch,tmp_path):
    monkeypatch.setattr(inputs,"RAW",tmp_path)
    def missing(url):
        raise inputs.HTTPError(url,404,"absent",{},None)
    monkeypatch.setattr(inputs,"verified",missing)
    t = pd.Timestamp("2021-01-01",tz="UTC")
    row = dict(symbol="TEST",fundingTime=t.value//10**6,fundingRate="0.0002")
    monkeypatch.setattr(inputs,"public",lambda *args,**kw:[row])
    assert inputs.rates("TEST","2021-01")=={t:.0002}
    monkeypatch.setattr(inputs,"public",None)
    assert inputs.rates("TEST","2021-01")=={t:.0002}
    (tmp_path/"TEST-2021-01-api.json").write_text("[]")
    with pytest.raises(ValueError,match="invalid rate history"):
        inputs.rates("TEST","2021-01")
