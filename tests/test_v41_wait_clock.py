import numpy as np
import pandas as pd
from scripts.v41_wait_clock import trial, MIN, FOUR

START = pd.Timestamp("2026-01-01T00Z")


def test_wait_end_boundary_and_pending_exit():
    block = np.tile([94.,95.,93.,94.],(240,1))
    def load(t):
        assert t==START
        return block,{}
    def run():
        return trial(START,START+FOUR,100.,0.,load)
    assert run() is None
    block[237,1] = 96.
    assert run() is None
    block[236,1] = 96.
    block[239,2] = 64.
    row = run()
    assert row["entry"]==START+239*MIN and row["reason"]=="open"
    assert row["exit_next"] and "r" not in row
    block[236] = [94.,102.,94.,101.]
    assert run() is None


def test_same_bar_stop_first():
    block = np.tile([94.,96.,93.,94.],(240,1))
    block[3] = [94.,102.,64.,90.]
    row = trial(START,START+FOUR,100.,0.,lambda t:(block,{}))
    assert row["reason"]=="stop" and row["entry"]==START+3*MIN
    assert row["exit"]==START+4*MIN
