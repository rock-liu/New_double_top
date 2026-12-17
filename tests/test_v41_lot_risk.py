from types import SimpleNamespace
import numpy as np
import pandas as pd
from scripts import v41_lot_risk as model


def test_repriced_mark_and_delayed_minute(monkeypatch):
    at = pd.Timestamp("2026-01-01T00Z")
    fee, slip = model.CFG.taker_fee,.001
    t = SimpleNamespace(symbol="A",first=100.,price=105.,entry_delta=-1.,unit=5.,
                        slip=205*slip/5,reason="stop",funding=.01,
                        original_exit=at+2*model.MIN,exit=at+3*model.MIN,
                        path=np.array([(100-102-100*(fee+slip))/5]))
    bars = pd.DataFrame({"close":[106.]},index=[at+model.MIN])
    monkeypatch.setattr(model,"daily",lambda s,d:(bars,None))
    for double in (False,True):
        drag = 99*(fee+(1+double)*slip)
        np.testing.assert_allclose(model.marked(t,double),[(99-102-drag)/5,(99-106-drag)/5+.01])
