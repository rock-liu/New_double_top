from types import SimpleNamespace
import pandas as pd
import pytest
from scripts.v41_settlement import stop_price, settle_trade, MIN

T = pd.Timestamp("2026-01-01T00Z")


def prints():
    return pd.DataFrame(dict(time=T.value//1000000+pd.Series([0,50000,50000,59999,60000]),
                             price=[99.,101.,102.,101.,500.],qty=[50.,20.,50.,2.,100.],
                             is_buyer_maker=[False]*5))


def test_no_fill_on_trigger_tick_or_next_minute():
    bars = prints()
    assert stop_price(bars,T,101.,2.,101.)==(101.,False)
    assert stop_price(bars,T,101.,3.,101.)==(102.,True)
    assert stop_price(bars.iloc[:-1],T,101.,3.,101.)==(102.,True)


def test_unverified_stop_and_entry_are_penalized():
    row = SimpleNamespace(symbol="A",exit=T+MIN,reason="stop",price=101.,first=101.,
                          stop=101.,slip=.001,unit=6.,funding=0.)
    def run(qty, **refs):
        return settle_trade(row,qty,False,refs,lambda s,t:prints())
    assert run(3,sell=10,buy=10)==(-1.10,True,False)
    assert run(2,sell=1,buy=10)==(-1.10,False,True)
    with pytest.raises(ValueError):
        run(2,sell=1,buy=float("nan"))


def test_late_print_waits_for_next_close():
    from scripts.v41_delayed import deferred
    row = SimpleNamespace(symbol="A",exit=T+MIN,reason="stop",price=101.,first=101.,
                          stop=101.,slip=.001,unit=6.,funding=0.)
    def run(at, data):
        return deferred(row,3.,False,at,dict(sell=10,buy=10),lambda s,t:data)
    assert run(T+MIN,prints()) is None
    assert run(T+2*MIN,prints())<0
    with pytest.raises(ValueError,match="unverified"):
        run(T+2*MIN,prints().iloc[:-1])
    row.exit = T
    with pytest.raises(ValueError,match="funding"):
        run(T+MIN,prints())
