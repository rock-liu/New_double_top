import json
import pytest
from scripts import v41_candidate as candidate


def test_candidate_integrity(tmp_path,monkeypatch):
    original = candidate.verify()
    assert original["activation_required"] and not original["live_orders"]
    copy = tmp_path/"candidate.json"
    monkeypatch.setattr(candidate,"SPEC",copy)
    copy.write_text(json.dumps(dict(original,adverse=False)))
    with pytest.raises(ValueError,match="changed"):
        candidate.verify()
    with pytest.raises(FileExistsError):
        candidate.write_once(copy,original)
