"""stamp_edit routes the move log to the datastore when USE_DATASTORE is
on; the redrawn image/sidecars are untouched by this path. Skips without a
database so the offline gate stays green.
"""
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


def test_log_round_trips_through_db(monkeypatch, tmp_path):
    from pipeline.images import stamp_edit
    # Point the file log at an empty temp dir to prove nothing lands there.
    monkeypatch.setenv("REVIEW_DATA_DIR", str(tmp_path))
    sku = "t" + uuid.uuid4().hex[:10]
    entry = {"at": "2026-12-01T09:30:00+00:00", "sku": sku, "image_type": "multipack_2pack",
             "file": f"output/{sku}/x.png", "quantity": 2,
             "auto": {"cx": 0.5, "cy": 0.5, "diam": 0.1},
             "manual": {"cx": 0.55, "cy": 0.5, "diam": 0.1},
             "off_product": 0.0, "reviewer": "r@x.com", "source": "app"}
    stamp_edit._append_log(entry, "r@x.com")

    assert not stamp_edit.log_path().exists()  # flag on -> no JSONL written
    rows = [r for r in stamp_edit.read_log() if r["sku"] == sku]
    assert len(rows) == 1 and rows[0]["manual"]["cx"] == 0.55
