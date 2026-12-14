import pandas as pd
import pytest
from scripts.v41_joint_stress import components


def test_transitive_overlap_and_exact_release():
    times = pd.to_datetime(["2025-01-01"], utc=True)[0] + pd.to_timedelta(range(10), unit="min")
    intervals = [(8, 9), (4, 8), (0, 3), (2, 6), (1, 2)]
    b = pd.DataFrame([(times[i], times[j]) for i, j in intervals],
                     columns=["placed", "exit"], index=[9, 7, 3, 2, 6])
    assert components(b).to_dict() == {9: 2, 7: 1, 3: 1, 2: 1, 6: 1}


@pytest.mark.parametrize("rows", [[], [(1, 1)], [(2, 1)], [(1, None), (2, 4)]])
def test_invalid_intervals(rows):
    with pytest.raises(ValueError):
        components(pd.DataFrame(rows, columns=["placed", "exit"]))


def test_ambiguous_indices():
    with pytest.raises(ValueError):
        components(pd.DataFrame({"placed": [1, 2], "exit": [2, 3]}, index=[0, 0]))
