import numpy as np
import pandas as pd
import pytest
from scripts.v41_cross import trial, FOUR
from scripts.v41_h20 import ranks, OUT
from scripts import v41_replay_orders as stream

T = pd.Timestamp("2026-12-13 12:00",tz="UTC")


def test_no_inherited_stale_ranks_and_delay():
    src = OUT/"historical-ranks.csv"
    table = ranks(src,T,pd.Timestamp("2027-01-01 20:00",tz="UTC"))
    assert max(table)==pd.Timestamp("2026-10-02",tz="UTC")
    for t in ["2027-01-02","2027-02-22"]:
        day = pd.Timestamp(t,tz="UTC")
        with pytest.raises(ValueError,match="missing quarterly"):
            ranks(src,day,day)


def test_unfinished_position_has_no_settlement():
    bars = np.tile([94.,95.,93.,94.],(240,1))
    def load(ts):
        assert ts==T
        return bars,{}
    assert trial(T,100,.001,load,True,T+FOUR)["reason"]=="unfilled"
    bars[1,1] = 96.
    bars[2,1] = 100.
    pos = trial(T,100,.001,load,True,T+FOUR,report_open=True)
    assert pos["reason"]=="open" and pos["second"] is None and pos["pending"]
    assert not {"exit","r","stress"}.intersection(pos)
    with pytest.raises(ValueError,match="unresolved"):
        trial(T,100,.001,load,True,T+FOUR)


def test_next_order_uses_closed_prefix_only(monkeypatch):
    original = stream.Market
    def neutral(bars,load):
        m = original(bars,load)
        m.dif = m.dea = np.zeros(len(bars))
        return m
    monkeypatch.setattr(stream,"Market",neutral)
    ts = pd.date_range(end=T,periods=89,freq=FOUR)
    d = pd.DataFrame(dict(open=40.,high=41.,low=39.,close=40.,volume=4800.,quote_volume=1e7),index=ts)
    d.iloc[85,:4] = [40,102,40,100]
    d.iloc[86,:4] = [60,70,45,55]
    d.iloc[87,:4] = [55,60,50,55]
    def fail(ts):
        pytest.fail("read future minute")
    oo,ff = stream.generate("TEST",d.iloc[:-1],fail,T,True,preview=True)
    assert oo==stream.generate("TEST",d,fail,T,True)[0]
    assert len(oo)==1 and oo[0][-1]==pytest.approx(3.5) and ff==[]
    book = stream.combine(oo,ff)
    assert book.entry.isna().all() and book.placed.iloc[0]==T


def test_paper_orders_expire_open_position_keeps_one_slot():
    from scripts.v41_h20_paper import ledgers, exclusions
    table,ext = exclusions(T)
    assert not ext and max(table)==pd.Timestamp("2026-10-02",tz="UTC")
    orders = [(f"TEST{k}USDT",t,95.,91.,20.) for t in (T,T+FOUR) for k in range(11)]
    blank = ledgers(stream.combine(orders,[]),table)["normal"]
    assert len(blank["plans"])==20 and not blank["settled"] and not blank["entries"]
    event = dict(symbol="TEST0USDT",placed=T,entry=T,first=95.,avg=95.,qty=.5,
                 reason="open",stop=101.,pending=True,unrealized=.32)
    for book in ledgers(stream.combine(orders,[event]),table).values():
        assert len(book["plans"])==19
        assert len(book["entries"])==len(book["opened"])==1
        assert book["opened"][0]["risk"]==20 and not book["settled"]
        assert sum(p["symbol"]=="TEST0USDT" for p in book["plans"])==1
    event.update(exit=T+FOUR,reason="stop",r=-1.,stress=-1.1)
    books = ledgers(stream.combine(orders,[event]),table)
    assert len(books["normal"]["plans"])==20 and not books["normal"]["opened"]
    assert books["normal"]["settled"][0]["balance"]==9980
    assert books["double"]["settled"][0]["balance"]==9978


def test_paper_causal_prefix_and_changed_lock(monkeypatch,tmp_path):
    from scripts import v41_h20_paper as pp
    lock = tmp_path/"lock"
    monkeypatch.setattr(pp,"LOCKFILE",lock)
    lock.write_text("a")
    orders = [("TESTUSDT",T,95.,91.,20.)]
    plans = pp.ledgers(stream.combine(orders,[]),{})
    prev = dict(inputs="d",lock=pp.digest(lock),quarters={},cutoff=str(T),books=plans)
    event = dict(symbol="TESTUSDT",placed=T,entry=T,first=95.,exit=T+FOUR,reason="tp",r=2.,stress=1.9)
    now = pp.ledgers(stream.combine(orders,[event]),{})
    pp.verify_prefix(prev,now,"d",{})
    with pytest.raises(ValueError,match="drift"):
        pp.verify_prefix(prev,now,"e",{})
    now["normal"]["plans"][0]["limit"] = 94.
    with pytest.raises(ValueError,match="prefix changed"):
        pp.verify_prefix(prev,now,"d",{})
    lock.write_text("b")
    with pytest.raises(ValueError,match="drift"):
        pp.verify_prefix(prev,plans,"d",{})


def test_checkpoint_chain_detects_rewrite(monkeypatch,tmp_path):
    import json
    from scripts import v41_h20_paper as pp
    lock = tmp_path/"lock"
    monkeypatch.setattr(pp,"LOCKFILE",lock)
    monkeypatch.setattr(pp,"OUT",tmp_path)
    lock.write_text("a")
    (tmp_path/"checkpoints").mkdir()
    paths = []
    for t in (T,T+FOUR):
        name = f"{t:%Y%m%d%H}.json"
        parent = tmp_path/"checkpoints"/name
        parent.write_text("parent")
        file = tmp_path/name
        file.write_text(json.dumps(dict(arm="H20",live_orders=False,cutoff=str(t),blocks=0,
                                        lock=pp.digest(lock),inputs="warmup",parent=pp.digest(parent),
                                        previous=pp.digest(paths[-1]) if paths else None)))
        paths.append(file)
    assert pp.validate_chain(paths,"warmup")["cutoff"]==str(T+FOUR)
    paths[0].write_text(paths[0].read_text()+" ")
    with pytest.raises(ValueError,match="audit chain"):
        pp.validate_chain(paths,"warmup")
