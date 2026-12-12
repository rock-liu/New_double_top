import pandas as pd
from scripts.v41_reserve import reserve, FOUR, MIN


def test_untouched_orders_block_later_fills_without_changing_priority():
    t = pd.Timestamp("2025-01-01",tz="UTC")
    orders = pd.DataFrame([dict(symbol=f"TEST{i}USDT", placed=t, priority=20-i,
                                entry=pd.NaT, exit=pd.NaT, r=0., stress=0.) for i in range(12)])
    for col in ("entry","exit"):
        orders[col] = pd.to_datetime(orders[col],utc=True)
    orders.loc[10,["entry","exit"]] = [t+MIN,t+2*MIN]
    orders.loc[11,["placed","entry","exit"]] = [t+FOUR,t+FOUR,t+FOUR+MIN]
    a, sent = reserve(orders)
    assert sent == list(range(10))+[11]
    assert a.index.tolist()==[11] and a.risk.iloc[0]==25.
    orders.loc[0,["entry","exit","r","stress"]] = [t,t+MIN,-1.,-2.]
    b, after = reserve(orders,True)
    assert after == sent
    assert b.index.tolist()==[0,11] and b.balance.iloc[-1]==9950.
    assert b.risk.iloc[-1]==24.875


def test_open_position_reserves_same_symbol_between_batches():
    t = pd.Timestamp("2025-01-01",tz="UTC")
    d = pd.DataFrame([dict(symbol="TESTUSDT", placed=t+i*FOUR, priority=0.,
                           entry=t+i*FOUR, exit=t+(i+2)*FOUR, r=1.) for i in range(3)])
    book, sent = reserve(d)
    assert sent == [0,2] and book.risk.iloc[1] == 25.0625
