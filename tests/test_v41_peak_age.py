from types import SimpleNamespace
import numpy as np
import pandas as pd
from scripts.v41_peak_age import raw,HORIZON,FOUR


def sample():
    n = 283
    ts = pd.date_range("2023-01-01",periods=n,freq=FOUR,tz="UTC")
    m = SimpleNamespace(bars=pd.DataFrame(dict(quote_volume=100.),index=ts),
                        h=np.full(n,52.),l=np.full(n,48.),c=np.full(n,50.),
                        dif=np.zeros(n),dea=np.zeros(n),ema=np.full(n,50.),
                        triggers=np.array([85,266]))
    m.h[85],m.c[85] = 110.,100.
    m.h[266],m.c[266] = 91.,89.
    return m


def test_expiry_preserves_day_30_then_rescans_that_bar():
    m = sample()
    ts = m.bars.index
    def trace(age):
        return {x["placed"]:x["anchor_time"] for x in raw(m,"TEST",None,max_age=age)}
    unchanged = trace(None)
    capped = trace(HORIZON)
    assert capped[ts[265]]==ts[85]
    assert ts[266] not in capped
    assert capped[ts[269]]==ts[266]
    assert unchanged[ts[269]]==ts[85]


def test_updated_high_restarts_anchor_clock_and_filled_cooldown_wins():
    m = sample()
    ts = m.bars.index
    m.h[261],m.c[261] = 130.,110.
    rows = list(raw(m,"TEST",lambda *a:None,max_age=HORIZON))
    assert rows[-1]["anchor_time"]==ts[261]
    rows = list(raw(m,"TEST",lambda *a:SimpleNamespace(exit=ts[270]),max_age=HORIZON))
    assert rows[-1]["placed"]==ts[261]
