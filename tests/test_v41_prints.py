import pandas as pd
import pytest
from scripts.v41_prints import classify, legs


@pytest.mark.parametrize("kind,price,status",[
    ("first",11.,"touch"),("second",11.+1e-14,"touch"),("first",10.8,"cross"),
    ("second",11.01,"unreached"),("tp",9.,"touch"),("tp",9.1,"cross"),
    ("tp",8.9,"unreached"),("second",9.5,"opened_beyond"),("tp",10.2,"opened_beyond"),
    ("stop",10.1,"market"),("time",10.,"market"),("time",10.2,"unreached")])
def test_print_status(kind,price,status):
    bar = dict(open=10.,high=11.,low=9.,close=10.,volume=10.,quote_volume=100.,count=5)
    assert classify(kind,price,bar)==status
    for field in ["volume","count","quote_volume"]:
        assert classify(kind,price,{**bar,field:0})=="empty"


def test_exit_offset_and_simultaneous_legs():
    t = pd.Timestamp("2025-09-30 23:59",tz="UTC")
    d = pd.DataFrame([dict(symbol="X",entry=t,second=t,exit=t+pd.Timedelta(minutes=1),
                           reason="stop",first=95.,peak=100.,price=101.)])
    assert [(kind,stamp) for _,_,kind,stamp,_ in legs(d)] == [
        ("first",t),("second",t),("stop",t)]
