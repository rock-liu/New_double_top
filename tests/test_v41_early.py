import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from scripts.v41_early import ceiling
from scripts.v41_quarters import parse


def test_ceiling_cooldown_and_exclusion():
    n = 140
    idx = pd.date_range("2021-01-01",periods=n,freq="4h",tz="UTC")
    m = SimpleNamespace(bars=pd.DataFrame({"quote_volume":np.ones(n)},index=idx),
                        c=np.full(n,94.),l=np.full(n,90.),h=np.full(n,95.),
                        dif=np.zeros(n),dea=np.zeros(n),ema=np.full(n,94.),
                        triggers=np.array([85,95,112]))
    m.c[m.triggers],m.h[m.triggers] = 100.,110.
    assert ceiling(m,"BTCUSDT",{idx[0]:{"BTC"}})==(3,3,2,0)
    assert ceiling(m,"XXXUSDT",{idx[0]:{"BTC"}})==(3,3,2,2)


def test_rank_snapshot_rejects_partial_or_wrong_date():
    day = pd.Timestamp("2021-12-31")
    html = "<title>Historical Snapshot - 31 December 2021 | CoinMarketCap</title>"
    html += "".join(f'<tr><td>{i}</td><td><a class="cmc-table__column-name--symbol">C{i}</a></td><td>$100</td></tr>' for i in range(1,21))
    assert parse(html,day)[-1]=="C20"
    with pytest.raises(ValueError):
        parse(html,day-pd.Timedelta(days=1))
    with pytest.raises(ValueError):
        parse(html[:-10],day)
