"""discrepancy_report routes decisions to the datastore when USE_DATASTORE
is on. The findings are recomputed either way; only the reviewer's decision
switches backends. Skips without a database so the offline gate stays green.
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


def test_save_and_reload_through_the_datastore(monkeypatch):
    from pipeline.alerts import discrepancy_report as dr
    monkeypatch.setenv("REVIEW_USER", "rev@x.com")
    rid = "d" + uuid.uuid4().hex[:12]
    row = {"sku": "t" + uuid.uuid4().hex[:10], "attribute": "Handedness",
           "found_by": "rule", "priority": "high",
           "values": {"Title": "left", "Field": "right"}, "note": "disagree"}
    dr.save_decision(rid, "Fix our data", "left", "checked", "rev@x.com", row)

    got = dr.load_decisions()
    assert rid in got
    assert got[rid]["decision"] == "Fix our data" and got[rid]["correct_value"] == "left"
    assert got[rid]["notes"] == "checked" and got[rid]["reviewer"] == "rev@x.com"
    assert got[rid]["sku"] == row["sku"] and got[rid]["attribute"] == "Handedness"
