import numpy as np
import pandas as pd
import pytest
from scripts.v41_budget import budget
from scripts.v41_trigger import active_trial,MIN,FOUR,combine
from scripts.v41_h51_ledger import signals,portfolio,verify_prefix
from scripts.v41_h51_paper import write_once

T = pd.Timestamp("2026-12-15",tz="UTC")


def example(sell=20.,close=False):
    b = np.tile([94.,94.,92.,93.],(240,1))
    b[1] = [94.,96.,90.,90.]
    if close:
        b[5,1] = 102.
    trade = active_trial(T,100.,.001,lambda ts:(b,{}),T+FOUR,
                         delay=1,fixed=True,paper_end=T+FOUR)
    trade.update(symbol="TESTUSDT",placed=T,anchor=T-FOUR)
    d = combine([("TESTUSDT",T,95.,92.,60.)],[trade])
    return signals(d,{("TESTUSDT",T+MIN):(90.,sell)})


def test_budget_cap_and_distance():
    assert budget(100,60,96,1000)==(6.,60.)
    assert budget(100,60,90,20)==(11.,11.)
    assert budget(100,60,90,0)==(11.,0.)
    with pytest.raises(ValueError):
        budget(100,60,101,30)


def test_open_and_double_books_are_separate():
    d = example()
    normal = portfolio(d,{T:set()},False)
    double = portfolio(d,{T:set()},True)
    assert normal["entries"]==double["entries"]
    entry = normal["entries"][0]
    assert pd.Timestamp(entry["decision"])==T+2*MIN and pd.Timestamp(entry["entry"])==T+3*MIN
    assert entry["quantity"]==1. and entry["risk"]==11.
    assert normal["settled"]==double["settled"]==[]
    assert normal["opened"][0]["mark_r"]-double["opened"][0]["mark_r"]==pytest.approx(94*.001/11)
    assert portfolio(example(0.),{T:set()},False)["entries"]==[]


def test_replay_detects_revision_and_does_not_replace_existing_files(tmp_path):
    settled = portfolio(example(close=True),{T:set()},False)
    assert len(settled["settled"])==1 and not settled["opened"]
    prev = dict(cutoff=str(T+FOUR),books={"normal":settled})
    verify_prefix(prev,{"normal":settled})
    with pytest.raises(ValueError):
        verify_prefix(prev,{"normal":portfolio(example(),{T:set()},False)})
    with pytest.raises(ValueError):
        signals(example(),{})
    target = tmp_path/"record.json"
    write_once(target,prev)
    original = target.read_bytes()
    with pytest.raises(FileExistsError):
        write_once(target,{})
    assert original==target.read_bytes()
