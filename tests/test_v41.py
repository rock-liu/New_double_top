import pandas as pd
from scripts.v41_metrics import times
from scripts.v41_forward import shrink
from scripts.v41_study import masks


def test_closed_only():
    idx=pd.date_range("2026-11-01",periods=8,freq="4h",tz="UTC")
    bars=pd.DataFrame({"quote_volume":[10]*7+[10000]},index=idx)
    t=idx[-1]+pd.Timedelta(minutes=12)
    assert shrink(bars,t)
    bars.iloc[6,0]=11
    assert not shrink(bars,t)
    a,b=times(t)
    assert b==idx[-1]-pd.Timedelta(minutes=10)
    assert b-a==pd.Timedelta(hours=4)


def test_joint_filter():
    frame=pd.DataFrame(dict(oi=[1,1,-1,0],rate=[-1,1,-1,-1],taker=[2,1,.9,1]))
    assert masks(frame)["avoid_crowded"].tolist()==[False,True,True,True]
