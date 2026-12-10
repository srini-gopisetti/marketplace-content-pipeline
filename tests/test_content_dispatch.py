"""copy_sheet routes content-review decisions to the datastore when
USE_DATASTORE is on, while the generated candidates stay in the llm_cache
file. Proves load_copy merges the file candidates with the DB decision.
Skips without a database so the offline gate stays green.
"""
import json
import os
import uuid

import pytest

pytest.importorskip("datastore")

pytestmark = pytest.mark.skipif(not os.environ.get("DATABASE_URL"),
                                reason="no DATABASE_URL (Postgres) configured")


@pytest.fixture(autouse=True)
def _db_on(monkeypatch):
    from pipeline.data import datastore
    monkeypatch.setenv("USE_DATASTORE", "true")
    datastore.init_db()
    assert datastore.enabled()


@pytest.fixture
def cache_file(tmp_path, monkeypatch):
    """A temp llm_cache file standing in for one SKU's generated candidates."""
    sku = "t" + uuid.uuid4().hex[:10]
    path = tmp_path / f"{sku}.json"
    path.write_text(json.dumps({
        "candidates": [{"title": "Cand A"}, {"title": "Cand B"}, {"title": "Cand C"}],
        "long_candidates": [{"title": "A 200-char title"}],
        "bullets": ["gen b1", "gen b2"],
    }))
    from pipeline.copy import copy_sheet
    monkeypatch.setattr(copy_sheet, "_cache_path", lambda s: path)
    return sku


def test_pick_is_stored_in_db_not_the_file(cache_file, monkeypatch):
    from pipeline.copy import copy_sheet
    monkeypatch.setenv("REVIEW_USER", "rev@x.com")
    copy_sheet.save_selection(cache_file, 1, "looks good", "approved", "rev@x.com")

    # the file still holds only the candidates -- no decision leaked into it
    raw = json.loads(copy_sheet._cache_path(cache_file).read_text())
    assert "selected_candidate_index" not in raw and "approval_status" not in raw

    # load_copy merges the DB decision back onto the file candidates
    merged = copy_sheet.load_copy(cache_file)
    assert len(merged["candidates"]) == 3           # from the file
    assert merged["selected_candidate_index"] == 1  # from the DB
    assert merged["approval_status"] == "approved"
    assert merged["reviewed_by"] == "rev@x.com"


def test_edit_round_trips_through_db(cache_file):
    from pipeline.copy import copy_sheet
    copy_sheet.save_edit(cache_file, {"title": "My Edit", "item_highlights": "H",
                                      "bullets": ["e1"], "by": "ed@x.com", "from_candidate": 0})
    merged = copy_sheet.load_copy(cache_file)
    assert merged["edited"]["title"] == "My Edit" and merged["edited"]["bullets"] == ["e1"]
    # final_copy prefers the edit over the candidate
    assert copy_sheet.final_copy(merged)["title"] == "My Edit"

    copy_sheet.save_edit(cache_file, None)
    assert "edited" not in copy_sheet.load_copy(cache_file)
