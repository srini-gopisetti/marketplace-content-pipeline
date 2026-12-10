"""Relational schema for the review datastore (SQLAlchemy Core, Postgres).

The data is relational and stable, so it's modeled as typed tables with
real foreign keys, not a document store. jsonb is used only for genuinely
open or third-party payloads: Claude's `ai_review` verdict, a stamp's
geometry, and the before/after snapshots in the audit log.

Entities
--------
  reviewer                the signed-in people (and "system" for automated writes)
  product                 one Northwind SKU under review
    product_attribute     its specifications (dimensions, material, ...)
    generation            a generated/uploaded image for it
      review_decision     append-only: each approve/reject, by whom, when
      refinement          "change this" instructions that led to a regenerate
      stamp_placement     a reviewer's pack-sticker move/resize
    content               its listing copy under review (one row: the pick +
                          hand edit; candidates stay in the llm_cache files)
      content_bullet      the chosen/edited bullets, ordered
      content_decision    append-only: each approve/reject of the content
    discrepancy           a conflict with the live listing
      discrepancy_decision  the reviewer's call + corrected value
  pricing_call            the pricing team's Yes/No on a competitor match
  audit_log               cross-cutting ledger: every write, old -> new

Storage decisions
-----------------
- Image pixels live in object storage, never in the DB: a generation keeps
  a reference (storage_backend + storage_key) and metadata (hash, size).
- Listing content is plain text columns; Postgres TOAST compresses large
  values transparently, so it stays queryable/diffable (no manual blobs).
- current_status is denormalized onto `generation` for fast queue filters;
  its history lives in review_decision. One write path keeps them in step
  (datastore.record_review_decision).
"""
from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()

# jsonb on Postgres, plain JSON elsewhere -- only for open/third-party blobs.
_JSON = JSON().with_variant(JSONB(), "postgresql")


def _pk():
    return Column("id", Integer, primary_key=True, autoincrement=True)


def _created():
    return Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now())


reviewer = Table(
    "reviewer", metadata,
    _pk(),
    Column("email", String(200), nullable=False, unique=True),
    Column("display_name", String(200)),
    _created(),
    Column("last_seen", DateTime(timezone=True)),
)

product = Table(
    "product", metadata,
    _pk(),
    Column("sku", String(64), nullable=False, unique=True),
    Column("item_number", String(32)),
    Column("asin", String(16)),
    Column("upc", String(20)),
    Column("brand", String(200)),
    Column("own_brand", Boolean),
    Column("product_type", String(120)),
    Column("title", Text),
    _created(),
    Column("updated_at", DateTime(timezone=True), server_default=func.now()),
)

product_attribute = Table(
    "product_attribute", metadata,
    _pk(),
    Column("product_id", ForeignKey("product.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("name", String(120), nullable=False),
    Column("value", Text),
    Column("unit", String(40)),
    Column("source", String(60)),
    _created(),
    UniqueConstraint("product_id", "name", "source", name="uq_attr_product_name_source"),
)

generation = Table(
    "generation", metadata,
    _pk(),
    Column("product_id", ForeignKey("product.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("image_type", String(80), nullable=False),
    Column("source", String(40)),               # replicate | openai | manual_upload | deterministic
    Column("prompt_text", Text),
    Column("prompt_version", String(40)),
    Column("seed", Integer),
    Column("batch_id", String(80), index=True),
    Column("reference_key", Text),              # the photo it was generated from (storage key)
    Column("storage_backend", String(20)),      # local | s3 | azure
    Column("storage_key", Text, nullable=False),  # path/key; pixels live in object storage
    Column("content_hash", String(64)),
    Column("width", Integer),
    Column("height", Integer),
    Column("bytes", Integer),
    Column("ai_review", _JSON),                 # Claude's verdict (open shape)
    # current_status/current_feedback are denormalized from the newest
    # review_decision for fast queue reads; record_review_decision is the
    # single writer that keeps them in step with the history.
    Column("current_status", String(20), nullable=False, server_default="pending"),  # pending|approved|rejected
    Column("current_feedback", Text),
    _created(),
    UniqueConstraint("storage_key", name="uq_generation_storage_key"),
)

review_decision = Table(
    "review_decision", metadata,
    _pk(),
    Column("generation_id", ForeignKey("generation.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("reviewer_id", ForeignKey("reviewer.id"), nullable=False),
    Column("status", String(20), nullable=False),   # approved | rejected | pending
    Column("feedback", Text),
    _created(),
)

refinement = Table(
    "refinement", metadata,
    _pk(),
    Column("generation_id", ForeignKey("generation.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("reviewer_id", ForeignKey("reviewer.id")),
    Column("position", Integer, nullable=False),
    Column("note", Text, nullable=False),
    _created(),
)

# Append-only log of pack-sticker moves (reviewer dragged/resized it). The
# redrawn image and its sidecars stay on disk; this is the audit trail of
# who moved what, where, and how far from the automatic spot. geometry is
# the move payload (manual cx/cy/diam, the auto spot, off_product, quantity,
# source) -- open numeric data, jsonb by design. Linked to a generation
# when the file matches one, but kept even when it doesn't.
stamp_placement = Table(
    "stamp_placement", metadata,
    _pk(),
    Column("generation_id", ForeignKey("generation.id", ondelete="SET NULL"), index=True),
    Column("product_id", ForeignKey("product.id", ondelete="CASCADE"), index=True),
    Column("reviewer_id", ForeignKey("reviewer.id")),
    Column("file", Text, nullable=False),        # the stamped image, project-relative
    Column("image_type", String(80)),
    Column("geometry", _JSON, nullable=False),   # the full move payload (manual/auto/...)
    _created(),
)

# One row per product: the listing copy under review. The generated
# CANDIDATES stay in the llm_cache files (generated artifacts, like image
# pixels in object storage); this row is the reviewer's resolved result --
# which candidate they picked, the hand-edited copy if they edited it, and
# the current decision. The chosen/edited text is kept in real columns (a
# durable, queryable snapshot of what was approved), not a JSON blob.
# current_status/current_feedback are denormalized from the newest
# content_decision; record_content_decision is the single writer.
content = Table(
    "content", metadata,
    _pk(),
    Column("product_id", ForeignKey("product.id", ondelete="CASCADE"), nullable=False),
    Column("selected_index", Integer),          # which candidate was picked (as numbered in the UI)
    Column("source", String(40), nullable=False, server_default="candidate"),  # candidate | edited
    Column("edited_by", String(200)),           # who hand-edited (source=edited), from the form
    Column("edited_from", Integer),             # candidate the edit started from
    Column("title_75", Text),
    Column("title_200", Text),
    Column("highlights", Text),
    Column("description", Text),
    Column("search_terms", Text),
    Column("current_status", String(20), nullable=False, server_default="pending"),  # pending|approved|rejected
    Column("current_feedback", Text),
    _created(),
    Column("updated_at", DateTime(timezone=True), server_default=func.now()),
    UniqueConstraint("product_id", name="uq_content_product"),
)

content_bullet = Table(
    "content_bullet", metadata,
    _pk(),
    Column("content_id", ForeignKey("content.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("position", Integer, nullable=False),
    Column("text", Text, nullable=False),
    UniqueConstraint("content_id", "position", name="uq_bullet_content_position"),
)

content_decision = Table(
    "content_decision", metadata,
    _pk(),
    Column("content_id", ForeignKey("content.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("reviewer_id", ForeignKey("reviewer.id"), nullable=False),
    Column("status", String(20), nullable=False),   # approved | rejected | pending (a save with no decision)
    Column("feedback", Text),
    _created(),
)

# One finding (our record vs the live listing), identified by its stable
# row_id (the hash discrepancy_report.row_id builds from what was found).
# The finding itself is recomputed from live data on each report run; this
# row exists to anchor the reviewer's decision to it across runs. The
# current decision is denormalized for the page; discrepancy_decision is
# the append-only history (record_discrepancy_decision is the writer).
discrepancy = Table(
    "discrepancy", metadata,
    _pk(),
    Column("row_id", String(32), nullable=False, unique=True),
    Column("product_id", ForeignKey("product.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("attribute", String(80), nullable=False),  # Handedness, Color, Pack count, ...
    Column("found_by", String(40)),                   # rule | image | family
    Column("priority", String(20)),
    Column("values", _JSON),                           # {source label: value} as found
    Column("note", Text),                              # why it was flagged
    Column("current_decision", String(40)),            # Fix our data | Fix Amazon listing | ...
    Column("current_correct_value", Text),
    Column("current_note", Text),
    _created(),
    Column("updated_at", DateTime(timezone=True), server_default=func.now()),
)

discrepancy_decision = Table(
    "discrepancy_decision", metadata,
    _pk(),
    Column("discrepancy_id", ForeignKey("discrepancy.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("reviewer_id", ForeignKey("reviewer.id"), nullable=False),
    Column("decision", String(40)),
    Column("correct_value", Text),
    Column("note", Text),
    _created(),
)

# The pricing team's Yes/No on whether a competitor ASIN is a valid match
# for a Northwind SKU, used as scorer examples. One current call per
# (sku, asin) -- the team re-uploads a workbook and the latest wins, so
# this upserts rather than keeping history (the audit_log records changes).
# "reviewer_id" is the person who imported the workbook; the team's own
# identity is the workbook (source_file), not a login.
pricing_call = Table(
    "pricing_call", metadata,
    _pk(),
    Column("sku", String(64), nullable=False, index=True),
    Column("asin", String(16), nullable=False),
    Column("reviewer_id", ForeignKey("reviewer.id"), nullable=False),
    Column("verdict", String(10), nullable=False),  # Yes | No ("use")
    Column("why", Text),                         # if No, why
    Column("notes", Text),
    Column("class", String(120)),                # the SKU's benchmark class
    Column("northwind_title", Text),
    Column("c_title", Text),                     # the competitor's title
    Column("source_file", String(255)),          # the reviewed workbook it came from
    Column("call_date", String(20)),             # date the workbook recorded it
    _created(),
    Column("updated_at", DateTime(timezone=True), server_default=func.now()),
    UniqueConstraint("sku", "asin", name="uq_pricing_call_sku_asin"),
)

audit_log = Table(
    "audit_log", metadata,
    _pk(),
    Column("ts", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("reviewer_id", ForeignKey("reviewer.id"), nullable=False),
    Column("entity_type", String(40), nullable=False, index=True),  # the table/kind acted on
    Column("entity_key", Text),                 # natural key of the row (sku, storage_key, ...)
    Column("action", String(40), nullable=False),
    Column("old_value", _JSON),
    Column("new_value", _JSON),
    Column("note", Text),
)
