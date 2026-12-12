from types import SimpleNamespace
import pandas as pd
import pytest
from scripts.v41_touch import eligible


def test_touch_excludes_passive_buy_and_next_minute():
    t = SimpleNamespace(stamp=pd.Timestamp(0,tz="UTC"),trades=3,volume=15.,taker_buy=11.,price=2.)
    d = pd.DataFrame(dict(id=[1,2,3,4],time=[0,1,59999,60000],qty=[4,5,6,100],
                          price=[2.,1.,2.,2.],is_buyer_maker=[True,False,False,False]))
    assert eligible(t,d)==6.
    with pytest.raises(AssertionError):
        eligible(t,d.iloc[1:])
