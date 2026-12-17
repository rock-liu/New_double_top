import json
import pandas as pd
import pytest
from scripts.v41_prospective_coverage import audit, reconcile, FOUR, COLS

SEED = pd.Timestamp("2026-12-17T12Z")
LAUNCH = SEED+FOUR
END = LAUNCH+FOUR


def sample():
    idx = pd.date_range(SEED-86*FOUR,END,freq=FOUR)
    return pd.DataFrame([[1.,2.,1.,2.,5.,8.]]*len(idx),index=idx,columns=COLS)


def test_chain_replay_and_revision(tmp_path):
    d = sample()
    prefix,cold,blocks = audit({"A":d},SEED,END)
    assert not cold and list(blocks)==[SEED,LAUNCH]
    reconcile(tmp_path,blocks,LAUNCH,prefix)
    files = sorted(tmp_path.glob("*.json"))
    assert [json.loads(f.read_text())["kind"] for f in files]==["warmup","data"]
    d.loc[END,"close"] = 10
    assert audit({"A":d},SEED,END)==(prefix,cold,blocks)
    reconcile(tmp_path,blocks,LAUNCH,prefix)
    d.loc[LAUNCH,"close"] = 1
    with pytest.raises(ValueError,match="changed"):
        reconcile(tmp_path,audit({"A":d},SEED,END)[2],LAUNCH,prefix)
    files[0].unlink()
    with pytest.raises(ValueError,match="broken"):
        reconcile(tmp_path,blocks,LAUNCH,prefix)


def test_coverage_gaps_and_zero(tmp_path):
    d = sample()
    for bad in (d.drop(SEED), pd.concat([d,d.loc[[LAUNCH]]])):
        with pytest.raises(ValueError,match="missing or duplicate"):
            audit({"A":bad},SEED,END)
    d.loc[LAUNCH,["volume","quote_volume"]] = 0
    prefix,_,blocks = audit({"A":d.iloc[1:]},SEED,END)
    assert audit({"A":d.iloc[1:]},SEED,END)[1]=={"A":85}
    for _ in range(2):
        with pytest.raises(ValueError,match="zero volume"):
            reconcile(tmp_path,blocks,LAUNCH,prefix)
    assert json.loads(sorted(tmp_path.glob("*.json"))[-1].read_text())["zero"]==["A"]
