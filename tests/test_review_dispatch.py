"""review.py routes to the datastore when USE_DATASTORE is on.

Proves the boundary dispatch: the same public API (record_generation,
set_feedback, load_records) reads/writes Postgres with the flag on. Skips
without a database so the offline gate stays green.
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


def test_record_and_review_through_the_datastore(monkeypatch):
    from pipeline.review import review
    monkeypatch.setenv("REVIEW_USER", "reviewer@x.com")
    sku = "t" + uuid.uuid4().hex[:10]
    key = "out/" + uuid.uuid4().hex + ".png"

    review.record_generation(sku, "hero", "openai", "a prompt", key,
                             product_title="Widget", batch_id="b1")
    recs = review.load_records(sku)
    assert len(recs) == 1 and recs[0].status == "pending"
    assert recs[0].product_title == "Widget" and recs[0].file_path == key

    review.set_feedback(sku, key, status="approved", feedback="ok")
    assert review.load_records(sku)[0].status == "approved"

    from pipeline.data import datastore
    hist = datastore.review_history(key)
    assert hist[0]["reviewer"] == "reviewer@x.com" and hist[0]["status"] == "approved"


def test_imported_decision_is_stamped_with_the_offline_reviewer(monkeypatch):
    # The importer is signed in via SSO, but an imported decision must carry
    # the reviewer who actually made it (trusted), not the importer.
    from pipeline.data import datastore
    from pipeline.review import review, review_package
    monkeypatch.setattr(datastore, "sso_user", lambda: "importer@corp.com")
    sku = "t" + uuid.uuid4().hex[:10]
    key = "out/" + uuid.uuid4().hex + ".png"
    review.record_generation(sku, "hero", "openai", "p", key)

    res = [{"key": key, "status": "approved", "note": "looks right", "reviewer": "Priya K"}]
    out = review_package.apply_results(res, review_mod=review)
    assert key in out["applied"]
    hist = datastore.review_history(key)
    assert hist[0]["status"] == "approved"
    assert hist[0]["reviewer"] == "Priya K"  # the offline reviewer, not importer@corp.com
