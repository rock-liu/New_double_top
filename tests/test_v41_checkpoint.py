import pandas as pd
import pytest
from scripts.v41_checkpoint import root


def test_coverage_digest_binds_each_symbol():
    d = pd.DataFrame(dict(symbol=["A","B"],sha256=["aaa","bbb"]))
    assert root(d)==root(d.iloc[::-1])
    assert root(d)!=root(d.assign(sha256=["bbb","aaa"]))
    with pytest.raises(ValueError):
        root(d.assign(symbol="A"))
