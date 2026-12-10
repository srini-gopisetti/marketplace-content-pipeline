"""One-time, re-runnable migration of the legacy JSON/JSONL review records
into the Postgres datastore.

Reads the files directly (the review._file_* loaders, never the dispatchers,
so it runs with the flag on or off) and writes through datastore. Idempotent
by natural key: a generation whose storage_key is already in the DB is
skipped, so re-running never duplicates. The files are left untouched as a
backup.

Decisions in the legacy files carry no reviewer (the old format had no
identity), so migrated decisions are attributed to actor "migration" with a
note -- honest about what we do and don't know.

    python migrate_to_datastore.py --dry-run     # counts only, no writes
    python migrate_to_datastore.py               # image review (today)

More stores are added here as they are cut over.
"""
from __future__ import annotations

import argparse
from datetime import datetime

from sqlalchemy import select


def _existing_storage_keys() -> set[str]:
    from pipeline.data import datastore
    from pipeline.data.db_schema import generation
    with datastore.engine().connect() as con:
        return {r[0] for r in con.execute(select(generation.c.storage_key))}


def _parse_dt(value: str):
    try:
        return datetime.fromisoformat(value) if value else None
    except (ValueError, TypeError):
        return None


def migrate_image_review(dry_run: bool = False) -> dict:
    """Load review_data/*.json into product/generation/review_decision."""
    from pipeline.data import datastore
    from pipeline.review import review

    datastore.init_db()
    existing = set() if dry_run else _existing_storage_keys()
    all_recs = review._file_load_all_records()  # from files, not the dispatcher

    gens = decisions = ai = skipped = 0
    for sku, recs in all_recs.items():
        for r in recs:
            if r.file_path in existing:
                skipped += 1
                continue
            if dry_run:
                gens += 1
                if r.status and r.status != "pending":
                    decisions += 1
                continue
            datastore.record_generation(
                sku, r.image_type, r.file_path, source=r.source, prompt_text=r.prompt_text,
                prompt_version=r.prompt_version, seed=r.seed, batch_id=r.batch_id,
                reference_key=r.reference_path, product_fields={"title": r.product_title},
                refinements=r.refinements, created_at=_parse_dt(r.created_at))
            gens += 1
            if r.ai_review:
                datastore.set_ai_review(sku, r.file_path, r.ai_review)
                ai += 1
            if r.status and r.status != "pending":
                datastore.record_review_decision(
                    sku, r.file_path, r.status, feedback=r.feedback, actor="migration")
                decisions += 1
    return {"products": len(all_recs), "generations": gens, "decisions": decisions,
            "ai_reviews": ai, "skipped_existing": skipped}


def _existing_content_skus() -> set[str]:
    from sqlalchemy import select

    from pipeline.data import datastore
    from pipeline.data.db_schema import content, product
    j = content.join(product, content.c.product_id == product.c.id)
    with datastore.engine().connect() as con:
        return set(con.execute(select(product.c.sku).select_from(j)).scalars())


_DECISION_KEYS = ("selected_candidate_index", "approval_status", "edited", "review_feedback")


def migrate_content(dry_run: bool = False) -> dict:
    """Load the content-review decisions embedded in the llm_cache files
    (pick, hand edit, approve/reject) into the content tables. The
    generated candidates are left in the files. Idempotent by product: a
    SKU that already has a content row is skipped."""
    import json
    from pathlib import Path

    from pipeline.copy import amazon_title_generator as atg
    from pipeline.copy import copy_sheet
    from pipeline.data import datastore

    datastore.init_db()
    existing = set() if dry_run else _existing_content_skus()
    cache_dir = Path(atg.CACHE_DIR)
    picks = edits = decisions = skipped = 0
    for path in sorted(cache_dir.glob("*.json")):
        sku = path.stem
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue
        if not any(k in d for k in _DECISION_KEYS):
            continue  # candidates only, nothing a reviewer decided
        if sku in existing:
            skipped += 1
            continue
        edited = d.get("edited")
        has_pick = "selected_candidate_index" in d or "approval_status" in d
        status = d.get("approval_status")  # approved | rejected | None
        if dry_run:
            edits += 1 if edited else 0
            picks += 1 if has_pick else 0
            decisions += 1 if status in ("approved", "rejected") else 0
            continue
        if edited:
            datastore.save_content_edit(sku, edited, actor=(edited.get("by") or "migration"))
        if has_pick or status:
            fin = copy_sheet.final_copy(d)
            longs = d.get("long_candidates") or []
            datastore.save_content_selection(
                sku, int(d.get("selected_candidate_index", 0)), d.get("review_feedback", ""),
                status, actor=(d.get("reviewed_by") or "migration"),
                copy_fields={"title_75": fin["title"], "highlights": fin["item_highlights"],
                             "title_200": longs[0].get("title", "") if longs else ""},
                bullets=fin["bullets"])
            picks += 1
            if status in ("approved", "rejected"):
                decisions += 1
        elif edited:
            edits += 1
    return {"picks": picks, "edits": edits, "decisions": decisions, "skipped_existing": skipped}


def _existing_discrepancy_ids() -> set[str]:
    from sqlalchemy import select

    from pipeline.data import datastore
    from pipeline.data.db_schema import discrepancy
    with datastore.engine().connect() as con:
        return set(con.execute(select(discrepancy.c.row_id)).scalars())


def migrate_discrepancies(dry_run: bool = False) -> dict:
    """Load the content-discrepancy decisions (discrepancy_decisions.json)
    into discrepancy/discrepancy_decision. Idempotent by row_id. The file
    carries only the decision + sku + attribute (the finding is recomputed
    each run), so that is what migrates; the original reviewer is kept, the
    decision time is not (the file's `at` is not an audit timestamp)."""
    from pipeline.alerts import discrepancy_report as dr
    from pipeline.data import datastore

    datastore.init_db()
    existing = set() if dry_run else _existing_discrepancy_ids()
    # Read the file directly, never the dispatcher (runs with the flag either way).
    p = dr.decisions_path()
    import json
    data = json.loads(p.read_text()) if p.exists() else {}
    moved = skipped = 0
    for row_id, d in data.items():
        if row_id in existing:
            skipped += 1
            continue
        if dry_run:
            moved += 1
            continue
        datastore.record_discrepancy_decision(
            row_id, d.get("decision", ""), d.get("correct_value", ""), d.get("notes", ""),
            actor=(d.get("reviewer") or "migration"),
            finding={"sku": d.get("sku") or "", "attribute": d.get("attribute") or ""})
        moved += 1
    return {"decisions": moved, "skipped_existing": skipped}


def _existing_stamp_keys() -> set[tuple]:
    from datetime import timezone

    from sqlalchemy import select

    from pipeline.data import datastore
    from pipeline.data.db_schema import stamp_placement
    # Key on the instant, not its string: Postgres hands back the time in
    # the server's tz, the JSONL carries it in UTC -- same moment either way.
    with datastore.engine().connect() as con:
        return {(f, c.astimezone(timezone.utc) if c else None)
                for f, c in con.execute(select(stamp_placement.c.file,
                                               stamp_placement.c.created_at))}


def _stamp_at(entry: dict):
    from datetime import datetime
    try:
        return datetime.fromisoformat(entry["at"]) if entry.get("at") else None
    except (ValueError, TypeError):
        return None


def migrate_stamps(dry_run: bool = False) -> dict:
    """Load the pack-sticker move log (stamp_placements.jsonl) into
    stamp_placement. Idempotent by (file, move time): a move already in the
    DB is skipped. The redrawn images and sidecars are left on disk."""
    from pipeline.data import datastore
    from pipeline.images import stamp_edit

    datastore.init_db()
    existing = set() if dry_run else _existing_stamp_keys()
    # Read the JSONL directly (never the dispatcher).
    import json
    from pathlib import Path
    p = Path(stamp_edit.log_path())
    moved = skipped = 0
    for line in (p.read_text().splitlines() if p.exists() else []):
        try:
            entry = json.loads(line)
        except Exception:
            continue
        from datetime import timezone
        at = _stamp_at(entry)
        key = (entry.get("file") or "", at.astimezone(timezone.utc) if at else None)
        if key in existing:
            skipped += 1
            continue
        if not dry_run:
            datastore.record_stamp_move(entry, actor=(entry.get("reviewer") or "migration"))
        moved += 1
    return {"moves": moved, "skipped_existing": skipped}


def _existing_pricing_keys() -> set[tuple]:
    from sqlalchemy import select

    from pipeline.data import datastore
    from pipeline.data.db_schema import pricing_call
    with datastore.engine().connect() as con:
        return set(con.execute(select(pricing_call.c.sku, pricing_call.c.asin)))


def migrate_pricing(dry_run: bool = False) -> dict:
    """Load the pricing team's calls (reviewer_calls.json) into pricing_call.
    Idempotent by (sku, asin). The file has no person on a call (the team
    uploads a workbook), so migrated calls are attributed to 'migration'."""
    import json

    from pipeline.data import datastore
    from pipeline.pricing import price_benchmark as pb

    datastore.init_db()
    existing = set() if dry_run else _existing_pricing_keys()
    try:
        data = json.loads(pb.CALLS.read_text())
    except Exception:
        data = {}
    moved = skipped = 0
    for sku, by_asin in data.items():
        for asin, call in (by_asin or {}).items():
            if (sku, asin) in existing:
                skipped += 1
                continue
            if not dry_run:
                datastore.set_pricing_call(sku, asin, call, actor="migration")
            moved += 1
    return {"calls": moved, "skipped_existing": skipped}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dry-run", action="store_true", help="count only; write nothing")
    ap.add_argument("--only", choices=("image", "content", "discrepancies", "stamps", "pricing"),
                    help="one store (default: all)")
    a = ap.parse_args(argv)
    tag = "DRY RUN " if a.dry_run else ""
    if a.only in (None, "image"):
        print(tag + "image review:", migrate_image_review(dry_run=a.dry_run))
    if a.only in (None, "content"):
        print(tag + "content review:", migrate_content(dry_run=a.dry_run))
    if a.only in (None, "discrepancies"):
        print(tag + "discrepancies:", migrate_discrepancies(dry_run=a.dry_run))
    if a.only in (None, "stamps"):
        print(tag + "stamp edits:", migrate_stamps(dry_run=a.dry_run))
    if a.only in (None, "pricing"):
        print(tag + "pricing calls:", migrate_pricing(dry_run=a.dry_run))


if __name__ == "__main__":
    main()
