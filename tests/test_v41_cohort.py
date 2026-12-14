import pandas as pd
from scripts.v41_cohort import allocate


def inputs():
    window = pd.Timestamp("2025-01-01 00:00", tz="UTC")
    rows = []
    for i, sym in enumerate(["BBB", "AAA", "CCC", "DDD"]):
        at = window + pd.Timedelta(minutes=[1, 1, 8, 242][i])
        rows.append(dict(symbol=sym+"USDT", placed=at, window=at.floor("4h"),
                         priority=-.1, unit=1., confirm_close=10., cap=[.5,.49,1.,2.][i],
                         exit=at+pd.Timedelta(minutes=2), r=1., stress=.9))
    return pd.DataFrame(rows), {window: set()}


def test_minimum_inclusive_and_cap_not_rounded_up():
    book, skipped = allocate(*inputs(), "h57")
    assert skipped == 1 and list(book.index) == [0, 2, 3]
    assert book.risk.tolist() == [.5, 1., 2.]


def test_first_accepted_no_slot_reuse_and_fixed_tie_order():
    data, table = inputs()
    book, skipped = allocate(data, table, "h58", True)
    assert skipped == 2 and list(book.index) == [1, 3]
    assert book.net.eq(.9).all()
    table[data.window.iloc[0]] = {"AAA"}
    book, skipped = allocate(data, table, "h58")
    assert skipped == 1 and list(book.index) == [0, 3]
