"""The review datastore: products, generations, decisions, and an audit
trail, in Postgres. Relational schema in db_schema.py.

Why this exists
---------------
Review decisions used to live as status fields in per-SKU JSON files, with
no record of WHO decided or WHEN and a last-writer-wins overwrite. Behind
corporate sign-in a hosted instance must stamp every decision with the
signed-in user and keep history. This module is the one way in and out of
the database for all five decision stores (image review, content review,
discrepancies, stamp edits, pricing calls).

Backend
-------
Postgres only, by DATABASE_URL (SQLAlchemy Core + psycopg3). No SQLite
fallback: the offline reviewer package keeps its own file capture and
imports back in, so nothing else needs a second engine and tests hit the
real engine. Production swaps DATABASE_URL for the provisioned instance.

This file holds the engine, identity, audit, and the image-review
accessors. The other four stores add their accessors alongside these,
following record_review_decision: one function per decision, inserting the
history row, updating the denormalized current state, and appending the
audit row in a single transaction.
"""
from __future__ import annotations

import os

from sqlalchemy import create_engine, func, insert, select, update

from pipeline.data.db_schema import (
    audit_log,
    content,
    content_bullet,
    content_decision,
    discrepancy,
    discrepancy_decision,
    generation,
    metadata,
    pricing_call,
    product,
    refinement,
    review_decision,
    reviewer,
    stamp_placement,
)

# Load .env so DATABASE_URL and REVIEW_USER_* are seen when a script runs
# outside the Streamlit app (same best-effort pattern as sqp_snowflake).
try:
    from pipeline.images import batch_runner as _br

    _br._load_env()
except Exception:
    pass


class DatastoreNotConfigured(RuntimeError):
    """The datastore is enabled (USE_DATASTORE) but DATABASE_URL is unset.
    Raised loudly rather than silently writing to the legacy files, which
    would diverge from the database the operator meant to use."""


_engine = None

_TRUTHY = {"1", "true", "yes", "on"}


def enabled() -> bool:
    """Whether the app uses the database as its backend, from the explicit
    USE_DATASTORE flag -- deliberately NOT inferred from DATABASE_URL. That
    separation is the cutover switch: a migration run sets DATABASE_URL to
    load the DB while the app still serves from files (flag off), then the
    flag flips to serve from the DB, and flips back to roll back -- all
    without touching the URL. When the flag is on, a missing DATABASE_URL is
    a loud error (see engine()), never a silent fall back to files."""
    return str(os.environ.get("USE_DATASTORE", "")).strip().lower() in _TRUTHY


def engine():
    """The process-wide SQLAlchemy engine, built once from DATABASE_URL."""
    global _engine
    if _engine is None:
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise DatastoreNotConfigured("set DATABASE_URL to use the datastore")
        _engine = create_engine(url, pool_pre_ping=True, future=True)
    return _engine


def init_db() -> None:
    """Create the tables if they don't exist. Safe to call repeatedly."""
    metadata.create_all(engine())


# --------------------------------------------------------------- identity

def sso_user() -> str | None:
    """The signed-in user from the SSO header, or None. The header NAME is
    REVIEW_USER_HEADER (e.g. X-Forwarded-Email); its value is read from the
    live Streamlit request. Only meaningful in the hosted app behind SSO."""
    header = os.environ.get("REVIEW_USER_HEADER", "")
    if not header:
        return None
    try:
        import streamlit as st

        val = st.context.headers.get(header)  # type: ignore[attr-defined]
        return str(val)[:200] if val else None
    except Exception:
        return None


def current_actor(explicit: str | None = None, *, trusted: bool = False) -> str:
    """Who is acting, for the audit trail. The SSO header WINS when present,
    so a free-text "Your name" field can never override the signed-in user
    behind corporate sign-in -- that is the governance requirement. Then an
    explicit value (a deliberate actor: a migration tag, a test), then
    REVIEW_USER (local dev / batch), else "system". The header exists only
    in the hosted app, so dev, tests and the migration (which pass an
    explicit actor and set no header) are unaffected.

    `trusted` is the one exception: when the explicit actor is itself a
    recorded decision-maker -- the reviewer named in an offline package,
    which the importer is merely replaying -- it wins over the importer's
    own SSO header. So an imported decision is stamped with who actually
    made it, not with who ran the import. Never guesses a person: unknown
    is "system"."""
    if trusted and explicit:
        return explicit[:200]
    user = sso_user()
    if user:
        return user
    if explicit:
        return explicit[:200]
    return (os.environ.get("REVIEW_USER") or "system")[:200]


def _reviewer_id(con, actor: str) -> int:
    """Upsert the reviewer row for `actor` (an email or name) and return its
    id, touching last_seen. Every decision and audit row points at one."""
    rid = con.execute(select(reviewer.c.id).where(reviewer.c.email == actor)).scalar_one_or_none()
    if rid is None:
        rid = con.execute(insert(reviewer).values(email=actor).returning(reviewer.c.id)).scalar_one()
    else:
        con.execute(update(reviewer).where(reviewer.c.id == rid).values(last_seen=func.now()))
    return rid


def _audit(con, reviewer_id: int, entity_type: str, entity_key: str, action: str,
           *, old=None, new=None, note: str | None = None) -> None:
    con.execute(insert(audit_log).values(
        reviewer_id=reviewer_id, entity_type=entity_type, entity_key=entity_key,
        action=action, old_value=old, new_value=new, note=note))


# --------------------------------------------------------------- products

_PRODUCT_COLS = ("item_number", "asin", "upc", "brand", "own_brand", "product_type", "title")


def _upsert_product(con, sku: str, **fields) -> int:
    """Find-or-create the product by SKU; fill any columns provided and not
    already set. Returns product_id."""
    row = con.execute(select(product.c.id).where(product.c.sku == sku)).scalar_one_or_none()
    vals = {k: v for k, v in fields.items() if k in _PRODUCT_COLS and v is not None}
    if row is None:
        return con.execute(insert(product).values(sku=sku, **vals).returning(product.c.id)).scalar_one()
    if vals:
        con.execute(update(product).where(product.c.id == row).values(updated_at=func.now(), **vals))
    return row


def upsert_product(sku: str, **fields) -> int:
    with engine().begin() as con:
        return _upsert_product(con, sku, **fields)


# ------------------------------------------------------------ generations

_GEN_COLS = ("image_type", "source", "prompt_text", "prompt_version", "seed", "batch_id",
             "reference_key", "storage_backend", "content_hash", "width", "height", "bytes",
             "ai_review")


def record_generation(sku: str, image_type: str, storage_key: str, *,
                      product_fields: dict | None = None, actor: str | None = None,
                      refinements: list | None = None, created_at=None,
                      **fields) -> int:
    """Create (or update) the generation identified by storage_key, ensuring
    its product exists. New generations start pending. Returns generation_id.
    Mutable metadata (prompt, ai_review, dimensions...) is updated in place;
    current_status is never touched here -- that goes through
    record_review_decision. `refinements` (a list of note strings) replaces
    the generation's refinement rows when given."""
    vals = {k: v for k, v in fields.items() if k in _GEN_COLS and v is not None}
    vals["image_type"] = image_type
    if created_at is not None:
        vals["created_at"] = created_at
    with engine().begin() as con:
        pid = _upsert_product(con, sku, **(product_fields or {}))
        gid = con.execute(
            select(generation.c.id).where(generation.c.storage_key == storage_key)
        ).scalar_one_or_none()
        if gid is None:
            gid = con.execute(insert(generation).values(
                product_id=pid, storage_key=storage_key, **vals).returning(generation.c.id)).scalar_one()
        elif vals:
            con.execute(update(generation).where(generation.c.id == gid).values(**vals))
        if refinements is not None:
            con.execute(refinement.delete().where(refinement.c.generation_id == gid))
            for i, note in enumerate(refinements):
                con.execute(insert(refinement).values(generation_id=gid, position=i, note=str(note)))
        return gid


def set_ai_review(sku: str, storage_key: str, ai_review: dict, *, actor: str | None = None) -> None:
    """Store a vision-check result on a generation (creating the row if the
    image predates any record). Separate from the human decision."""
    with engine().begin() as con:
        pid = _upsert_product(con, sku)
        gid = con.execute(
            select(generation.c.id).where(generation.c.storage_key == storage_key)
        ).scalar_one_or_none()
        if gid is None:
            gid = con.execute(insert(generation).values(
                product_id=pid, storage_key=storage_key, image_type="unknown",
                ai_review=ai_review).returning(generation.c.id)).scalar_one()
        else:
            con.execute(update(generation).where(generation.c.id == gid).values(ai_review=ai_review))


def record_review_decision(sku: str, storage_key: str, status: str, *,
                           feedback: str | None = None, actor: str | None = None,
                           trusted: bool = False,
                           product_fields: dict | None = None) -> dict:
    """Record one image-review decision. In a single transaction: ensure the
    product and generation exist, append a review_decision row, update the
    generation's denormalized current_status, and append an audit row. The
    single write path is what keeps current_status equal to the newest
    decision. `trusted` stamps the given actor even behind SSO (an imported
    offline decision). Returns the decision as a dict."""
    who = current_actor(actor, trusted=trusted)
    with engine().begin() as con:
        pid = _upsert_product(con, sku, **(product_fields or {}))
        row = con.execute(
            select(generation.c.id, generation.c.current_status).where(
                generation.c.storage_key == storage_key)
        ).first()
        if row is None:
            gid = con.execute(insert(generation).values(
                product_id=pid, storage_key=storage_key, image_type="unknown",
                current_status="pending").returning(generation.c.id)).scalar_one()
            old_status = "pending"
        else:
            gid, old_status = row
        rid = _reviewer_id(con, who)
        con.execute(insert(review_decision).values(
            generation_id=gid, reviewer_id=rid, status=status, feedback=feedback))
        con.execute(update(generation).where(generation.c.id == gid).values(
            current_status=status, current_feedback=feedback))
        _audit(con, rid, "generation", storage_key, status,
               old={"status": old_status}, new={"status": status, "feedback": feedback})
    return {"generation_id": gid, "sku": sku, "storage_key": storage_key,
            "status": status, "feedback": feedback, "actor": who}


def generation_status(storage_key: str) -> str | None:
    """Current status of one generation, or None if unknown."""
    with engine().connect() as con:
        return con.execute(
            select(generation.c.current_status).where(generation.c.storage_key == storage_key)
        ).scalar_one_or_none()


# Columns returned as a review record (the shape review.GenerationRecord maps).
_REC = (
    generation.c.id, generation.c.image_type, generation.c.source, generation.c.prompt_text,
    generation.c.prompt_version, generation.c.storage_key, generation.c.created_at,
    generation.c.seed, generation.c.current_status, generation.c.current_feedback,
    generation.c.ai_review, generation.c.batch_id, generation.c.reference_key, product.c.sku,
    product.c.title,
)


def _rows_to_records(con, rows) -> list[dict]:
    """Attach each generation's ordered refinement notes and shape the rows
    as review records."""
    if not rows:
        return []
    gids = [r[0] for r in rows]
    refs: dict[int, list] = {g: [] for g in gids}
    for gid, note in con.execute(
        select(refinement.c.generation_id, refinement.c.note)
        .where(refinement.c.generation_id.in_(gids))
        .order_by(refinement.c.generation_id, refinement.c.position)
    ):
        refs[gid].append(note)
    out = []
    for (gid, image_type, source, prompt_text, prompt_version, storage_key, created_at,
         seed, status, feedback, ai_review, batch_id, reference_key, sku, title) in rows:
        out.append({
            "sku": sku, "image_type": image_type, "source": source or "",
            "prompt_text": prompt_text or "", "prompt_version": prompt_version or "",
            "file_path": storage_key, "created_at": created_at.isoformat() if created_at else "",
            "seed": seed, "status": status, "feedback": feedback, "product_title": title or "",
            "ai_review": ai_review, "refinements": refs.get(gid, []),
            "batch_id": batch_id or "", "reference_path": reference_key or "",
        })
    return out


def generations_for_product(sku: str) -> list[dict]:
    """Every generation for a SKU as review-record dicts, oldest first."""
    j = generation.join(product, generation.c.product_id == product.c.id)
    with engine().connect() as con:
        rows = con.execute(select(*_REC).select_from(j)
                           .where(product.c.sku == sku)
                           .order_by(generation.c.created_at, generation.c.id)).all()
        return _rows_to_records(con, rows)


def generation_record(storage_key: str) -> dict | None:
    """One generation as a review-record dict, or None."""
    j = generation.join(product, generation.c.product_id == product.c.id)
    with engine().connect() as con:
        rows = con.execute(select(*_REC).select_from(j)
                           .where(generation.c.storage_key == storage_key)).all()
        recs = _rows_to_records(con, rows)
    return recs[0] if recs else None


def all_generations() -> dict[str, list[dict]]:
    """{sku: [record, ...]} for every generation, for the review queue."""
    j = generation.join(product, generation.c.product_id == product.c.id)
    with engine().connect() as con:
        rows = con.execute(select(*_REC).select_from(j)
                           .order_by(product.c.sku, generation.c.created_at, generation.c.id)).all()
        recs = _rows_to_records(con, rows)
    out: dict[str, list[dict]] = {}
    for r in recs:
        out.setdefault(r["sku"], []).append(r)
    return out


def review_history(storage_key: str) -> list[dict]:
    """Every decision on a generation, newest first, with the reviewer email."""
    j = review_decision.join(generation, review_decision.c.generation_id == generation.c.id) \
                       .join(reviewer, review_decision.c.reviewer_id == reviewer.c.id)
    q = (select(review_decision.c.status, review_decision.c.feedback,
                review_decision.c.created_at, reviewer.c.email)
         .select_from(j).where(generation.c.storage_key == storage_key)
         .order_by(review_decision.c.created_at.desc(), review_decision.c.id.desc()))
    with engine().connect() as con:
        return [{"status": s, "feedback": f, "at": t, "reviewer": e}
                for s, f, t, e in con.execute(q)]


# ----------------------------------------------------------- content review
# The listing-copy equivalent of the image-review accessors above. The
# generated candidates stay in the llm_cache files; here we keep the
# reviewer's resolved result -- the pick, the hand edit, the decision --
# one content row per product, with the decision history beside it. The
# chosen/edited copy is stored in real columns (a durable snapshot of what
# was approved), so it survives the candidate cache being regenerated.

_CONTENT_COPY_COLS = ("title_75", "title_200", "highlights", "description", "search_terms")


def _content_row(con, sku: str):
    """(content_id, current_status) for a SKU's content row, or (None, None)."""
    row = con.execute(
        select(content.c.id, content.c.current_status)
        .select_from(content.join(product, content.c.product_id == product.c.id))
        .where(product.c.sku == sku)).first()
    return (row[0], row[1]) if row else (None, None)


def _set_content_bullets(con, content_id: int, bullets) -> None:
    con.execute(content_bullet.delete().where(content_bullet.c.content_id == content_id))
    for i, b in enumerate(bullets or []):
        if str(b).strip():
            con.execute(insert(content_bullet).values(content_id=content_id, position=i, text=str(b)))


def _upsert_content(con, pid: int, bullets=None, **vals) -> int:
    """Find-or-create the single content row for a product, set the given
    columns, and replace its bullets when `bullets` is provided."""
    cid = con.execute(select(content.c.id).where(content.c.product_id == pid)).scalar_one_or_none()
    if cid is None:
        cid = con.execute(insert(content).values(product_id=pid, **vals).returning(content.c.id)).scalar_one()
    elif vals:
        con.execute(update(content).where(content.c.id == cid).values(updated_at=func.now(), **vals))
    if bullets is not None:
        _set_content_bullets(con, cid, bullets)
    return cid


def save_content_selection(sku: str, index: int, feedback: str | None,
                           status: str | None = None, *, actor: str | None = None,
                           copy_fields: dict | None = None, bullets: list | None = None) -> dict:
    """Record the reviewer picking a candidate. status None is a 'save,
    undecided' (pick and note only, no decision row); 'approved'/'rejected'
    is a decision. One transaction: upsert the product and its content row
    (pick, feedback, and the resolved copy snapshot), append a
    content_decision when a status is given, keep current_status in step,
    and audit. The pick never changes the edited state (that is save_content_edit)."""
    who = current_actor(actor)
    status_eff = status or "pending"
    with engine().begin() as con:
        pid = _upsert_product(con, sku)
        _cid, old_status = _content_row(con, sku)
        vals = {"selected_index": index, "current_feedback": feedback,
                "current_status": status_eff}
        if copy_fields:
            vals.update({k: v for k, v in copy_fields.items() if k in _CONTENT_COPY_COLS})
        cid = _upsert_content(con, pid, bullets=bullets, **vals)
        rid = _reviewer_id(con, who)
        if status is not None:
            con.execute(insert(content_decision).values(
                content_id=cid, reviewer_id=rid, status=status, feedback=feedback))
        _audit(con, rid, "content", sku, status or "save",
               old={"status": old_status}, new={"status": status_eff, "index": index})
    return {"sku": sku, "index": index, "status": status_eff, "actor": who}


def save_content_edit(sku: str, edited: dict | None, *, actor: str | None = None,
                      bullets: list | None = None) -> None:
    """Store (edited given) or clear (edited None) the reviewer's hand edit
    on a SKU's copy. An edit never records a decision -- it is kept beside
    the pick until someone approves. When clearing, `bullets` (the picked
    candidate's) and copy_fields restore the snapshot to the candidate."""
    who = current_actor(actor)
    with engine().begin() as con:
        pid = _upsert_product(con, sku)
        if edited:
            vals = {"source": "edited", "edited_by": (edited.get("by") or who)[:200],
                    "edited_from": edited.get("from_candidate"),
                    "title_75": edited.get("title") or "",
                    "highlights": edited.get("item_highlights") or ""}
            cid = _upsert_content(con, pid, bullets=edited.get("bullets") or [], **vals)
            _audit(con, _reviewer_id(con, who), "content", sku, "edit",
                   new={"title": vals["title_75"]})
        else:
            cid = con.execute(select(content.c.id).where(content.c.product_id == pid)).scalar_one_or_none()
            if cid is not None:
                con.execute(update(content).where(content.c.id == cid).values(
                    source="candidate", edited_by=None, edited_from=None, updated_at=func.now()))
                _set_content_bullets(con, cid, bullets or [])
            _audit(con, _reviewer_id(con, who), "content", sku, "discard_edit")


def content_overlay(sku: str) -> dict:
    """The reviewer's decision fields for a SKU, shaped exactly like the
    fields the llm_cache file carries, so a caller merges it onto the file
    candidates and reads as before. {} when nothing has been saved."""
    j = content.join(product, content.c.product_id == product.c.id)
    with engine().connect() as con:
        row = con.execute(
            select(content.c.id, content.c.selected_index, content.c.current_feedback,
                   content.c.current_status, content.c.source, content.c.edited_by,
                   content.c.edited_from, content.c.title_75, content.c.highlights,
                   content.c.updated_at)
            .select_from(j).where(product.c.sku == sku)).first()
        if row is None:
            return {}
        (cid, sel, fb, status, source, edited_by, edited_from, title_75, highlights,
         updated_at) = row
        out: dict = {}
        if sel is not None:
            out["selected_candidate_index"] = sel
        out["review_feedback"] = fb or ""
        dec = con.execute(
            select(content_decision.c.status, content_decision.c.created_at, reviewer.c.email)
            .select_from(content_decision.join(reviewer,
                         content_decision.c.reviewer_id == reviewer.c.id))
            .where(content_decision.c.content_id == cid)
            .order_by(content_decision.c.created_at.desc(), content_decision.c.id.desc())
            .limit(1)).first()
        if dec and dec[0] in ("approved", "rejected"):
            out["approval_status"] = dec[0]
            out["reviewed_by"] = dec[2] if dec[2] != "system" else ""
            out["reviewed_at"] = dec[1].isoformat() if dec[1] else ""
        if source == "edited":
            bl = [b for (b,) in con.execute(
                select(content_bullet.c.text).where(content_bullet.c.content_id == cid)
                .order_by(content_bullet.c.position))]
            out["edited"] = {"title": title_75 or "", "item_highlights": highlights or "",
                             "bullets": bl, "by": edited_by or "",
                             "from_candidate": edited_from,
                             "at": updated_at.isoformat() if updated_at else ""}
    return out


def content_decisions_summary() -> dict[str, dict]:
    """{sku: overlay-ish dict} for every product with a content row -- the
    review list reads this once instead of a query per SKU."""
    j = content.join(product, content.c.product_id == product.c.id)
    out: dict[str, dict] = {}
    with engine().connect() as con:
        for sku in con.execute(select(product.c.sku).select_from(j)).scalars():
            out[sku] = content_overlay(sku)
    return out


# --------------------------------------------------------- discrepancies
# Content-accuracy findings (our record vs the live listing). The finding
# is recomputed each report run; the DB anchors the reviewer's decision to
# it by row_id and keeps the history + audit, like the stores above.


def record_discrepancy_decision(row_id: str, decision: str, correct_value: str,
                                note: str, *, actor: str | None = None,
                                finding: dict | None = None) -> dict:
    """Record one discrepancy decision. One transaction: upsert the finding
    (by row_id, ensuring its product), append a discrepancy_decision, update
    the denormalized current decision, and audit. `finding` is the report
    row (sku, attribute, found_by, priority, values, note)."""
    who = current_actor(actor)
    f = finding or {}
    sku = f.get("sku") or ""
    with engine().begin() as con:
        pid = _upsert_product(con, sku) if sku else None
        row = con.execute(select(discrepancy.c.id, discrepancy.c.current_decision)
                          .where(discrepancy.c.row_id == row_id)).first()
        meta = {"attribute": f.get("attribute"), "found_by": f.get("found_by"),
                "priority": f.get("priority"), "values": f.get("values"),
                "note": f.get("note")}
        meta = {k: v for k, v in meta.items() if v is not None}
        cur = {"current_decision": decision, "current_correct_value": correct_value,
               "current_note": note}
        if row is None:
            did = con.execute(insert(discrepancy).values(
                row_id=row_id, product_id=pid, attribute=f.get("attribute") or "",
                **{k: v for k, v in meta.items() if k != "attribute"}, **cur
            ).returning(discrepancy.c.id)).scalar_one()
            old_decision = None
        else:
            did, old_decision = row
            con.execute(update(discrepancy).where(discrepancy.c.id == did)
                        .values(updated_at=func.now(), **meta, **cur))
        rid = _reviewer_id(con, who)
        con.execute(insert(discrepancy_decision).values(
            discrepancy_id=did, reviewer_id=rid, decision=decision,
            correct_value=correct_value, note=note))
        _audit(con, rid, "discrepancy", row_id, decision or "save",
               old={"decision": old_decision}, new={"decision": decision})
    return {"row_id": row_id, "decision": decision, "actor": who}


def all_discrepancy_decisions() -> dict[str, dict]:
    """{row_id: {decision, correct_value, notes, reviewer, sku, attribute, at}}
    -- the shape discrepancy_report.load_decisions returns. Only the newest
    decision's reviewer/time; the denormalized current values otherwise."""
    j = discrepancy.join(product, discrepancy.c.product_id == product.c.id, isouter=True)
    out: dict[str, dict] = {}
    with engine().connect() as con:
        rows = con.execute(select(
            discrepancy.c.id, discrepancy.c.row_id, discrepancy.c.attribute,
            discrepancy.c.current_decision, discrepancy.c.current_correct_value,
            discrepancy.c.current_note, discrepancy.c.updated_at, product.c.sku
        ).select_from(j)).all()
        for (did, row_id, attribute, dec, correct, note, updated_at, sku) in rows:
            who = con.execute(
                select(reviewer.c.email, discrepancy_decision.c.created_at)
                .select_from(discrepancy_decision.join(
                    reviewer, discrepancy_decision.c.reviewer_id == reviewer.c.id))
                .where(discrepancy_decision.c.discrepancy_id == did)
                .order_by(discrepancy_decision.c.created_at.desc(),
                          discrepancy_decision.c.id.desc()).limit(1)).first()
            out[row_id] = {
                "decision": dec or "", "correct_value": correct or "", "notes": note or "",
                "reviewer": (who[0] if who and who[0] != "system" else ""),
                "sku": sku or "", "attribute": attribute or "",
                "at": (who[1].isoformat() if who and who[1] else
                       (updated_at.isoformat() if updated_at else "")),
            }
    return out


# ------------------------------------------------------------- stamp edits
# Append-only log of pack-sticker moves. The redrawn image stays on disk;
# this records who moved it, where, and how far from the automatic spot.


def record_stamp_move(entry: dict, *, actor: str | None = None, trusted: bool = False) -> None:
    """Append one sticker move. `entry` is the log row stamp_edit builds
    (at, sku, image_type, file, quantity, auto, manual, off_product,
    reviewer, source). Links to the product and the generation when they
    exist; kept regardless. `trusted` stamps the given mover even behind SSO
    (an imported offline move). Audited."""
    who = current_actor(actor or entry.get("reviewer"), trusted=trusted)
    sku = entry.get("sku") or ""
    geometry = {k: entry.get(k) for k in ("manual", "auto", "quantity", "off_product", "source")}
    vals = {}
    # Keep the real move time as the row's created_at (honest audit time,
    # and it lets the migration dedupe on file + time).
    from datetime import datetime as _dt
    try:
        if entry.get("at"):
            vals["created_at"] = _dt.fromisoformat(entry["at"])
    except (ValueError, TypeError):
        pass
    with engine().begin() as con:
        pid = _upsert_product(con, sku) if sku else None
        gid = None
        if entry.get("file"):
            gid = con.execute(select(generation.c.id)
                              .where(generation.c.storage_key == entry["file"])).scalar_one_or_none()
        rid = _reviewer_id(con, who)
        con.execute(insert(stamp_placement).values(
            generation_id=gid, product_id=pid, reviewer_id=rid,
            file=entry.get("file") or "", image_type=entry.get("image_type"),
            geometry=geometry, **vals))
        _audit(con, rid, "stamp_placement", entry.get("file") or sku, "move",
               new={"sku": sku, "manual": entry.get("manual")})


def all_stamp_moves() -> list[dict]:
    """Every sticker move, oldest first, in the shape stamp_edit.read_log
    returns (so summary() and the UI read it unchanged)."""
    from datetime import timezone
    j = stamp_placement.join(reviewer, stamp_placement.c.reviewer_id == reviewer.c.id, isouter=True) \
                       .join(product, stamp_placement.c.product_id == product.c.id, isouter=True)
    out = []
    with engine().connect() as con:
        rows = con.execute(select(
            stamp_placement.c.file, stamp_placement.c.image_type, stamp_placement.c.geometry,
            stamp_placement.c.created_at, reviewer.c.email, product.c.sku
        ).select_from(j).order_by(stamp_placement.c.created_at, stamp_placement.c.id)).all()
        for (file, image_type, geo, created_at, email, sku) in rows:
            geo = geo or {}
            out.append({
                # Normalize to UTC so the move time reads the same as the
                # JSONL log did, whatever tz Postgres hands back.
                "at": created_at.astimezone(timezone.utc).isoformat() if created_at else "",
                "sku": sku or "", "image_type": image_type or "", "file": file or "",
                "quantity": geo.get("quantity"), "auto": geo.get("auto"),
                "manual": geo.get("manual") or {}, "off_product": geo.get("off_product"),
                "reviewer": (email if email and email != "system" else ""),
                "source": geo.get("source") or "",
            })
    return out


# ----------------------------------------------------------- pricing calls
# The pricing team's Yes/No on competitor matches. One current call per
# (sku, asin), upserted (the latest re-uploaded workbook wins); the
# audit_log records each change.


def all_pricing_calls() -> dict[str, dict]:
    """{sku: {asin: {use, why, notes, class, northwind_title, c_title, from,
    date}}} -- exactly the shape price_benchmark.load_calls returns."""
    out: dict[str, dict] = {}
    with engine().connect() as con:
        for row in con.execute(select(
            pricing_call.c.sku, pricing_call.c.asin, pricing_call.c.verdict,
            pricing_call.c.why, pricing_call.c.notes, pricing_call.c["class"],
            pricing_call.c.northwind_title, pricing_call.c.c_title,
            pricing_call.c.source_file, pricing_call.c.call_date)):
            (sku, asin, verdict, why, notes, cls, st_t, c_t, src, date) = row
            out.setdefault(sku, {})[asin] = {
                "use": verdict, "why": why or "", "notes": notes or "",
                "class": cls or "", "northwind_title": st_t or "", "c_title": c_t or "",
                "from": src or "", "date": date or ""}
    return out


def set_pricing_call(sku: str, asin: str, call: dict, *, actor: str | None = None) -> None:
    """Upsert the team's call for one (sku, asin). `call` is the dict
    load_calls stores (use, why, notes, class, northwind_title, c_title,
    from, date)."""
    who = current_actor(actor)
    vals = {"verdict": call.get("use"), "why": call.get("why"), "notes": call.get("notes"),
            "class": call.get("class"), "northwind_title": call.get("northwind_title"),
            "c_title": call.get("c_title"), "source_file": call.get("from"),
            "call_date": call.get("date")}
    with engine().begin() as con:
        rid = _reviewer_id(con, who)
        existing = con.execute(select(pricing_call.c.id, pricing_call.c.verdict)
                               .where((pricing_call.c.sku == sku)
                                      & (pricing_call.c.asin == asin))).first()
        if existing is None:
            con.execute(insert(pricing_call).values(sku=sku, asin=asin, reviewer_id=rid, **vals))
            old = None
        else:
            con.execute(update(pricing_call).where(pricing_call.c.id == existing[0])
                        .values(reviewer_id=rid, updated_at=func.now(), **vals))
            old = existing[1]
        _audit(con, rid, "pricing_call", f"{sku}/{asin}", call.get("use") or "set",
               old={"verdict": old}, new={"verdict": call.get("use")})


def clear_pricing_call(sku: str, asin: str, *, actor: str | None = None) -> bool:
    """Remove the team's call for one (sku, asin). Returns whether one
    existed (so a reconcile can count what it cleared)."""
    who = current_actor(actor)
    with engine().begin() as con:
        existing = con.execute(select(pricing_call.c.id, pricing_call.c.verdict)
                               .where((pricing_call.c.sku == sku)
                                      & (pricing_call.c.asin == asin))).first()
        if existing is None:
            return False
        con.execute(pricing_call.delete().where(pricing_call.c.id == existing[0]))
        _audit(con, _reviewer_id(con, who), "pricing_call", f"{sku}/{asin}", "cleared",
               old={"verdict": existing[1]})
    return True


def audit_for(actor: str, limit: int = 200) -> list[dict]:
    """The audit trail for one reviewer (what they did), newest first."""
    j = audit_log.join(reviewer, audit_log.c.reviewer_id == reviewer.c.id)
    q = (select(audit_log.c.ts, audit_log.c.entity_type, audit_log.c.entity_key,
                audit_log.c.action, audit_log.c.note)
         .select_from(j).where(reviewer.c.email == actor)
         .order_by(audit_log.c.ts.desc(), audit_log.c.id.desc()).limit(limit))
    with engine().connect() as con:
        return [dict(r._mapping) for r in con.execute(q)]
