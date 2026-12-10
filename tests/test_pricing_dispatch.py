"""price_benchmark.load_calls reads the datastore when USE_DATASTORE is on.
Skips without a database so the offline gate stays green.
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


def test_load_calls_reads_the_db(monkeypatch, tmp_path):
    from pipeline.data import datastore
    from pipeline.pricing import price_benchmark as pb
    # Point the JSON file at an empty temp path to prove load_calls ignores it.
    monkeypatch.setattr(pb, "CALLS", tmp_path / "reviewer_calls.json")
    sku = "t" + uuid.uuid4().hex[:10]
    asin = "B0" + uuid.uuid4().hex[:8].upper()
    datastore.set_pricing_call(sku, asin, {"use": "Yes", "class": "Pens",
                                           "from": "wk.xlsx", "date": "2026-12-01"})
    calls = pb.load_calls()
    assert calls[sku][asin]["use"] == "Yes" and calls[sku][asin]["class"] == "Pens"
