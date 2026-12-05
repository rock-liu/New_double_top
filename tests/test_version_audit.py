import numpy as np
import pandas as pd
from scripts.version_audit import START, account, measure


def test_simultaneous_entries_have_no_future_exit_priority():
    # Five slots. The last symbol exits first but cannot jump the entry queue.
    rows = [(START, START+pd.Timedelta(hours=6-i), s, .5, .2, 0.)
            for i,s in enumerate("ABCDEF")]
    trades = account(rows,"V3.4",{})
    assert set(trades.symbol) == set("ABCDE")
    assert trades.exit.is_monotonic_increasing
    assert trades.balance.iloc[-1] == 10500


def test_month_sampler_reproduces_constant_months():
    dates = pd.date_range(START, periods=48, freq="MS")
    equity = 10000*np.cumprod(np.full(48,1.01))
    data = pd.DataFrame(dict(exit=dates,r=1.,balance=equity,factor=1.01))
    result = measure(data)
    assert np.isclose(result["mc_p05"],equity[-1]/10000)
    assert np.isclose(result["mc_p95"],result["mc_p05"])
    assert result["dd_p95"] == 0
