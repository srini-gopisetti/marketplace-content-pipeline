"""Datastore: relational review records + audit trail against Postgres.

Skips when DATABASE_URL is unset (a bare machine / CI without a database),
so the offline gate stays green; runs for real when a Postgres is present.
Each test uses unique SKUs/keys so repeated runs against the shared dev DB
don't collide.
"""
import os
import uuid

import pytest

ds = pytest.importorskip("datastore")
from sqlalchemy import select  # noqa: E402

from pipeline.data import db_schema  # noqa: E402

pytestmark = pytest.mark.skipif(not os.environ.get("DATABASE_URL"),
                                reason="no DATABASE_URL (Postgres) configured")


@pytest.fixture(scope="module", autouse=True)
def _schema():
    ds.init_db()


@pytest.fixture
def sku():
    return "t" + uuid.uuid4().hex[:10]


@pytest.fixture
def key():
    return "k/" + uuid.uuid4().hex


def test_generation_starts_pending_and_caches_product(sku, key):
    ds.record_generation(sku, "hero", key, source="openai",
                         product_fields={"brand": "LUX", "own_brand": False})
    assert ds.generation_status(key) == "pending"
    with ds.engine().connect() as c:
        brand = c.execute(select(db_schema.product.c.brand)
                          .where(db_schema.product.c.sku == sku)).scalar_one()
    assert brand == "LUX"


def test_decision_history_records_actor_and_old_to_new(sku, key, monkeypatch):
    monkeypatch.setenv("REVIEW_USER", "first@x.com")
    ds.record_generation(sku, "hero", key)
    ds.record_review_decision(sku, key, "approved")
    ds.record_review_decision(sku, key, "rejected", feedback="too dark", actor="second@x.com")
    h = ds.review_history(key)
    assert [r["status"] for r in h] == ["rejected", "approved"]
    assert h[0]["reviewer"] == "second@x.com" and h[0]["feedback"] == "too dark"
    assert h[1]["reviewer"] == "first@x.com"


def test_current_status_equals_newest_decision(sku, key):
    ds.record_generation(sku, "hero", key)
    for status in ("approved", "rejected", "approved"):
        ds.record_review_decision(sku, key, status)
    with ds.engine().connect() as c:
        gid, cur = c.execute(
            select(db_schema.generation.c.id, db_schema.generation.c.current_status)
            .where(db_schema.generation.c.storage_key == key)).first()
        newest = c.execute(
            select(db_schema.review_decision.c.status)
            .where(db_schema.review_decision.c.generation_id == gid)
            .order_by(db_schema.review_decision.c.created_at.desc(),
                      db_schema.review_decision.c.id.desc()).limit(1)).scalar_one()
    assert cur == newest == "approved"


def test_decision_before_generation_creates_it(sku, key):
    # review arriving for an image we have no generation row for yet
    ds.record_review_decision(sku, key, "approved")
    assert ds.generation_status(key) == "approved"


def test_content_selection_and_overlay(sku, monkeypatch):
    monkeypatch.setenv("REVIEW_USER", "rev@x.com")
    ds.save_content_selection(sku, 2, "nice", "approved",
                              copy_fields={"title_75": "A Good Title", "title_200": "A Longer One"},
                              bullets=["one", "two"])
    ov = ds.content_overlay(sku)
    assert ov["selected_candidate_index"] == 2
    assert ov["approval_status"] == "approved"
    assert ov["reviewed_by"] == "rev@x.com"
    assert ov["review_feedback"] == "nice"
    assert "edited" not in ov  # a pick is not an edit


def test_content_save_undecided_has_no_approval(sku):
    ds.save_content_selection(sku, 0, "", None, copy_fields={"title_75": "T"})
    ov = ds.content_overlay(sku)
    assert ov["selected_candidate_index"] == 0
    assert "approval_status" not in ov  # saved a pick, made no decision


def test_content_edit_round_trips_then_discards(sku):
    ds.save_content_edit(sku, {"title": "Edited", "item_highlights": "H",
                               "bullets": ["b1", "b2"], "by": "ed@x.com", "from_candidate": 1})
    ov = ds.content_overlay(sku)
    assert ov["edited"]["title"] == "Edited" and ov["edited"]["bullets"] == ["b1", "b2"]
    assert ov["edited"]["by"] == "ed@x.com"
    ds.save_content_edit(sku, None, bullets=["cand"])
    assert "edited" not in ds.content_overlay(sku)  # discarded


def test_content_current_status_tracks_newest_decision(sku):
    ds.save_content_selection(sku, 0, "", "rejected")
    ds.save_content_selection(sku, 0, "", "approved")
    with ds.engine().connect() as c:
        cur = c.execute(
            select(db_schema.content.c.current_status)
            .select_from(db_schema.content.join(
                db_schema.product, db_schema.content.c.product_id == db_schema.product.c.id))
            .where(db_schema.product.c.sku == sku)).scalar_one()
    assert cur == "approved" and ds.content_overlay(sku)["approval_status"] == "approved"


def test_discrepancy_decision_records_and_reloads(monkeypatch):
    monkeypatch.setenv("REVIEW_USER", "qa@x.com")
    rid = "d" + uuid.uuid4().hex[:12]
    sku = "t" + uuid.uuid4().hex[:10]
    finding = {"sku": sku, "attribute": "Color", "found_by": "rule",
               "priority": "high", "values": {"Our title": "red", "Amazon": "blue"},
               "note": "titles disagree on color"}
    ds.record_discrepancy_decision(rid, "Fix Amazon listing", "red", "see photo",
                                   finding=finding)
    alld = ds.all_discrepancy_decisions()
    assert rid in alld
    r = alld[rid]
    assert r["decision"] == "Fix Amazon listing" and r["correct_value"] == "red"
    assert r["notes"] == "see photo" and r["sku"] == sku
    assert r["attribute"] == "Color" and r["reviewer"] == "qa@x.com"


def test_discrepancy_second_decision_is_history_not_overwrite(monkeypatch):
    monkeypatch.setenv("REVIEW_USER", "a@x.com")
    rid = "d" + uuid.uuid4().hex[:12]
    f = {"sku": "t" + uuid.uuid4().hex[:10], "attribute": "Pack count"}
    ds.record_discrepancy_decision(rid, "Needs product check", "", "", finding=f)
    ds.record_discrepancy_decision(rid, "Both fine", "", "resolved",
                                   actor="b@x.com", finding=f)
    assert ds.all_discrepancy_decisions()[rid]["decision"] == "Both fine"
    with ds.engine().connect() as c:
        did = c.execute(select(db_schema.discrepancy.c.id)
                        .where(db_schema.discrepancy.c.row_id == rid)).scalar_one()
        n = c.execute(select(db_schema.func.count())
                      .select_from(db_schema.discrepancy_decision)
                      .where(db_schema.discrepancy_decision.c.discrepancy_id == did)).scalar()
    assert n == 2  # both decisions kept


def test_stamp_move_logs_and_reloads(monkeypatch):
    monkeypatch.setenv("REVIEW_USER", "mover@x.com")
    sku = "t" + uuid.uuid4().hex[:10]
    f = "output/" + sku + "/multipack_3pack_batchX.png"
    entry = {"at": "2026-12-01T10:00:00+00:00", "sku": sku,
             "image_type": "multipack_3pack", "file": f, "quantity": 3,
             "auto": {"cx": 0.5, "cy": 0.5, "diam": 0.1},
             "manual": {"cx": 0.6, "cy": 0.4, "diam": 0.12},
             "off_product": 0.0, "reviewer": "mover@x.com", "source": "app"}
    ds.record_stamp_move(entry)
    moves = [m for m in ds.all_stamp_moves() if m["sku"] == sku]
    assert len(moves) == 1
    m = moves[0]
    assert m["manual"]["cx"] == 0.6 and m["auto"]["diam"] == 0.1
    assert m["reviewer"] == "mover@x.com" and m["image_type"] == "multipack_3pack"
    assert m["at"] == "2026-12-01T10:00:00+00:00"  # the real move time is kept


def test_pricing_call_upsert_and_clear(monkeypatch):
    monkeypatch.setenv("REVIEW_USER", "importer@x.com")
    sku = "t" + uuid.uuid4().hex[:10]
    asin = "B0" + uuid.uuid4().hex[:8].upper()
    ds.set_pricing_call(sku, asin, {"use": "No", "why": "wrong size", "notes": "",
                                    "class": "Paper", "northwind_title": "S", "c_title": "C",
                                    "from": "wk1.xlsx", "date": "2026-12-01"})
    call = ds.all_pricing_calls()[sku][asin]
    assert call["use"] == "No" and call["why"] == "wrong size" and call["class"] == "Paper"
    assert call["from"] == "wk1.xlsx"
    # a later workbook flips it (upsert, not a duplicate)
    ds.set_pricing_call(sku, asin, {"use": "Yes", "from": "wk2.xlsx", "date": "2026-12-02"})
    assert ds.all_pricing_calls()[sku][asin]["use"] == "Yes"
    # and a blank clears it
    assert ds.clear_pricing_call(sku, asin) is True
    assert sku not in ds.all_pricing_calls()
    assert ds.clear_pricing_call(sku, asin) is False  # already gone


def test_actor_resolution(monkeypatch):
    monkeypatch.setenv("REVIEW_USER", "env@x.com")
    monkeypatch.setattr(ds, "sso_user", lambda: None)  # no SSO in dev
    assert ds.current_actor("explicit@x.com") == "explicit@x.com"
    assert ds.current_actor() == "env@x.com"
    monkeypatch.delenv("REVIEW_USER", raising=False)
    monkeypatch.delenv("REVIEW_USER_HEADER", raising=False)
    assert ds.current_actor() == "system"


def test_sso_header_is_authoritative_over_typed_name(monkeypatch):
    # Behind corporate sign-in the signed-in user wins over any explicit
    # "Your name" value and over REVIEW_USER -- the governance requirement.
    monkeypatch.setenv("REVIEW_USER", "env@x.com")
    monkeypatch.setattr(ds, "sso_user", lambda: "sso@corp.com")
    assert ds.current_actor("typed name") == "sso@corp.com"
    assert ds.current_actor() == "sso@corp.com"
    # With no SSO (dev / offline), the explicit value is used as before.
    monkeypatch.setattr(ds, "sso_user", lambda: None)
    assert ds.current_actor("typed name") == "typed name"
