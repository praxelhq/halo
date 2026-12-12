"""Check the paired evidence transformation without network access."""

import hashlib
from collections import Counter

import pytest
from data import ordered
from decide_external import INDICES, cases, source


def _fixture():
    return {
        row: {"question": f"is entry {row} active", "passage": f"record {row}", "answer": i % 2 == 0}
        for i, row in enumerate(INDICES)
    }


def test_matching_sources_and_menus():
    data = _fixture()
    pairs = list(cases(data))
    assert len(pairs) == len({row["id"] for row in pairs}) == 200
    assert len({row["group"] for row in pairs}) == 100
    assert Counter(row["gold"] for row in pairs) == {"yes": 50, "no": 50, "desk": 100}
    assert {row["passage_row"] for row in pairs if row["view"] == "unrelated"} == set(INDICES)
    for original, swapped in zip(pairs[::2], pairs[1::2], strict=True):
        row = original["question_row"]
        assert original["view"] == "full" and swapped["view"] == "unrelated"
        assert original["passage_row"] == row == swapped["question_row"] != swapped["passage_row"]
        assert original["state"] == data[row]["passage"]
        assert swapped["state"] == data[swapped["passage_row"]]["passage"]
        assert original["question"] == swapped["question"]
        assert data[row]["question"] in original["question"]
        assert original["gold"] == ("yes" if data[row]["answer"] else "no")
        assert swapped["gold"] == "desk"
        assert original["group"] == swapped["group"]
        assert ordered(original, 0) == ordered(swapped, 0)
        assert original["criteria"] == swapped["criteria"]
        assert set(original["criteria"]) == {"yes", "no", "desk"}


def test_frozen_row_selection():
    digest = hashlib.sha256(",".join(map(str, INDICES)).encode()).hexdigest()
    assert digest == "ac56d3e37ee31e6025bd49c328b1f5e801c4eec3e57f8dc6117e2917234d11be"
    rows = list(cases(_fixture()))
    assert [r["passage_row"] for r in rows[1::2]] == list(INDICES[39:] + INDICES[:39])


def test_invalid_cache_and_source_rejected(tmp_path):
    path = tmp_path / "boolq.parquet"
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Unexpected cached"):
        source(path)
    data = _fixture()
    data[INDICES[0]]["answer"] = False
    with pytest.raises(ValueError, match="Unbalanced"):
        list(cases(data))
    for field in ("question", "passage"):
        data = _fixture()
        data[INDICES[0]][field] = data[INDICES[1]][field]
        with pytest.raises(ValueError, match="Repeated BoolQ"):
            list(cases(data))
