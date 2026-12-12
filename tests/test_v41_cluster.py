import pandas as pd
from scripts.v41_cluster import summarize


def test_daily_tails_beijing_midnight():
    d = pd.DataFrame(dict(entry=pd.to_datetime(["2025-01-01 15:59","2025-01-01 16:00",
        "2025-01-02 00:00","2025-01-03 00:00","2025-01-04 00:00"],utc=True),
        r=[-1, 1, 3, 2, 1]))
    z = summarize(d)
    assert z["days"] == 4 and z["peak_count"] == 2
    assert z["remaining_r"] == -1 and z["remaining_n"] == 1
    assert z["top_days"].startswith("2025-01-02|")
