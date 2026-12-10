"""
Structured feedback + prompt-versioning foundation for the batch
generation/review workflows (lifestyle images, multipack, curated
content). Built as the first piece of a larger system (see CLAUDE.md's
"UI workflow design" notes) because every other workflow -- batch
generation, an AI validator, the curated-content review page -- needs a
shared place to record what was generated, from which exact prompt, and
what a human said about it, rather than each workflow inventing its own
ad hoc bookkeeping.

Deliberately NOT a database -- one JSON file per SKU under
review_data/<sku>.json, a list of GenerationRecord dicts, matching the
lightweight per-SKU-file convention already used by product_data/ and
curated_listings/llm_cache/ elsewhere in this project.

Storage location is overridable via the REVIEW_DATA_DIR env var (e.g.
a folder inside a SharePoint document library synced locally via
OneDrive) -- see README.md's "Sharing feedback across installations"
section. Defaults to review_data/ next to this file if unset, so
nothing changes for anyone not using this.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

from pipeline.paths import REPO_ROOT

REVIEW_DIR = REPO_ROOT / "review_data"  # default, overridden by _review_dir() below


def _review_dir() -> Path:
    # Read the env var at CALL time, not import time -- app.py loads .env
    # after `import review` runs, so a module-level constant would miss it.
    override = os.environ.get("REVIEW_DATA_DIR")
    return Path(override).expanduser() if override else REVIEW_DIR


def prompt_version(prompt_text: str) -> str:
    """
    Short, stable identifier for a prompt's exact text -- so a later
    edit to a prompt template is visibly a DIFFERENT version, and every
    generation record can be traced to exactly what text produced it,
    not just which function/template name was used (a template can
    change out from under an old record's name otherwise).
    """
    return hashlib.sha256(prompt_text.encode()).hexdigest()[:10]


@dataclass
class GenerationRecord:
    sku: str
    image_type: str            # e.g. "background_setting", "in_use", "multipack_3pack_clean"
    source: str                 # "replicate" | "manual_upload" | "deterministic"
    prompt_text: str
    prompt_version: str
    file_path: str               # relative to project root
    created_at: str
    seed: int | None = None
    status: str = "pending"      # "pending" | "approved" | "rejected"
    feedback: str | None = None
    # The product's real name at the time it was generated. Stored
    # rather than looked up later because a batch records images for
    # products that were resolved live and never written to
    # product_data -- without this the queue shows a bare item number
    # for exactly the products a human is least likely to recognise.
    product_title: str = ""
    ai_review: dict | None = None  # reserved for a future automated-validator step
    # The reviewer's "change this" instructions that produced this
    # image, oldest first. Kept on the record rather than in a separate
    # session store so the history travels with the image lineage: a
    # regenerate copies this forward and appends the new note, so any
    # attempt can say exactly what was asked of it.
    #
    # This is deliberately OUR history, not the API's. The OpenAI
    # Images API is stateless -- `images.edit` holds no conversation --
    # so there is nothing on their side to resume. Keeping it here also
    # means it works identically for the Replicate path.
    refinements: list = field(default_factory=list)

    # Which run produced this. Without it a batch's output scatters into
    # a queue holding thousands of records and cannot be reviewed as the
    # set it actually is -- which is exactly what happened to this
    # session's work. Defaulted so every existing record still loads.
    batch_id: str = ""

    # The photo this image was actually generated FROM, relative to the
    # project root. Review screens used to guess it (the catalog's
    # first photo), which for a multipack is often a single item while
    # the pack was built from the case shot -- so the comparison shown
    # was against the wrong picture.
    reference_path: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> GenerationRecord:
        # Drop keys this version does not know about rather than raising:
        # records on disk outlive the code that wrote them, and a reader
        # from an older build must not crash on a newer file.
        known = {f.name for f in fields(GenerationRecord)}
        return GenerationRecord(**{k: v for k, v in d.items() if k in known})


def _sku_path(sku: str) -> Path:
    d = _review_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{sku}.json"


def _file_load_records(sku: str) -> list[GenerationRecord]:
    """One product's records.

    Retries once on a decode error: a batch running in its own process
    can be part-way through writing this file. Since writes are atomic
    (see `_write_records`) the retry lands on the complete old or new
    file. Returning [] on a bad read would be worse than waiting a
    moment -- it silently drops a product from the queue, which is what
    "it said nothing matched, then later showed everything" was.
    """
    path = _sku_path(sku)
    if not path.exists():
        return []
    for attempt in (0, 1):
        try:
            data = json.loads(path.read_text())
            return [GenerationRecord.from_dict(d) for d in data]
        except (json.JSONDecodeError, OSError):
            if attempt:
                raise
            time.sleep(0.15)
    return []


def _file_load_all_records() -> dict[str, list[GenerationRecord]]:
    d = _review_dir()
    d.mkdir(parents=True, exist_ok=True)
    result = {}
    for path in sorted(d.glob("*.json")):
        result[path.stem] = _file_load_records(path.stem)
    return result


# Read-modify-write on the same file from several batch workers at once
# loses appends: two threads read the same list, both append, both
# write, and one record vanishes. This serialises them within a process.
# Across processes (the app and a batch run are separate ones) the
# atomic replace below still guarantees a reader never sees a partial
# file; a lost append remains possible but the window is a few
# milliseconds, since the re-read happens inside the lock.
_write_lock = threading.RLock()


def _write_records(sku: str, records: list[GenerationRecord]) -> None:
    """Atomically. `write_text` truncates first, so a reader arriving
    mid-write saw an empty or half-written file -- which is how the
    review queue could show a few products, then all of them a moment
    later."""
    path = _sku_path(sku)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps([r.to_dict() for r in records], indent=2))
    os.replace(tmp, path)          # atomic on POSIX and Windows


def _file_record_generation(
    sku: str, image_type: str, source: str, prompt_text: str, file_path: str,
    *, seed: int | None = None, product_title: str = "",
    refinements: list | None = None, batch_id: str = "",
    reference_path: str = "",
) -> GenerationRecord:
    """
    Appends one record -- never overwrites/rewrites history, so the full
    generation history for a SKU stays a real audit trail (which prompt
    version produced which file, what was said about it) even as new
    attempts get added on top.
    """
    record = GenerationRecord(
        sku=sku, image_type=image_type, source=source,
        prompt_text=prompt_text, prompt_version=prompt_version(prompt_text),
        file_path=file_path, created_at=datetime.now(timezone.utc).isoformat(),
        seed=seed, product_title=product_title,
        refinements=list(refinements or []), batch_id=batch_id,
        reference_path=reference_path,
    )
    with _write_lock:
        records = _file_load_records(sku)
        records.append(record)
        _write_records(sku, records)
    return record


def _file_set_feedback(sku: str, file_path: str, *, status: str, feedback: str | None = None) -> GenerationRecord:
    """
    Updates the record matching file_path in place -- feedback attaches
    to a SPECIFIC generation attempt, not the sku in general, since a
    sku accumulates many attempts over time and feedback on one attempt
    shouldn't silently apply to every other attempt of that sku.
    """
    with _write_lock:
        records = _file_load_records(sku)
        updated = None
        for r in records:
            if r.file_path == file_path:
                r.status = status
                r.feedback = feedback
                updated = r
        if updated is None:
            raise ValueError(f"No generation record found for sku={sku!r} file_path={file_path!r}")
        _write_records(sku, records)
    return updated


def _file_set_ai_review(sku: str, file_path: str, ai_review: dict) -> GenerationRecord:
    """
    Stores an ai_validate.review_image() result on the matching record --
    kept separate from set_feedback's human status/feedback fields so an
    automated first-pass review and a human's actual decision are never
    conflated: the UI is expected to SHOW the AI review to help a human
    decide, not treat it as the decision itself.
    """
    with _write_lock:
        records = _file_load_records(sku)
        updated = None
        for r in records:
            if r.file_path == file_path:
                r.ai_review = ai_review
                updated = r
        if updated is None:
            raise ValueError(f"No generation record found for sku={sku!r} file_path={file_path!r}")
        _write_records(sku, records)
    return updated


# --------------------------------------------------------------- dispatch
# The public API below is unchanged; only the storage behind it switches.
# USE_DATASTORE on -> Postgres (hosted app); off -> the JSON files above
# (laptop / offline reviewer package). Routing here means no call site
# changes across the app. datastore is imported lazily to avoid an import
# cycle (datastore -> batch_runner -> review).

def _use_db() -> bool:
    try:
        from pipeline.data import datastore
        return datastore.enabled()
    except Exception:
        return False


def load_records(sku: str) -> list[GenerationRecord]:
    """One product's generation records."""
    if _use_db():
        from pipeline.data import datastore
        return [GenerationRecord.from_dict(d) for d in datastore.generations_for_product(sku)]
    return _file_load_records(sku)


def load_all_records() -> dict[str, list[GenerationRecord]]:
    """Every product's records, for the review queue."""
    if _use_db():
        from pipeline.data import datastore
        return {sku: [GenerationRecord.from_dict(d) for d in recs]
                for sku, recs in datastore.all_generations().items()}
    return _file_load_all_records()


def record_generation(sku: str, image_type: str, source: str, prompt_text: str, file_path: str,
                      *, seed: int | None = None, product_title: str = "",
                      refinements: list | None = None, batch_id: str = "",
                      reference_path: str = "") -> GenerationRecord:
    """Record one generated/uploaded image (append-only history)."""
    if not _use_db():
        return _file_record_generation(sku, image_type, source, prompt_text, file_path, seed=seed,
                                       product_title=product_title, refinements=refinements,
                                       batch_id=batch_id, reference_path=reference_path)
    from pipeline.data import datastore
    pv = prompt_version(prompt_text)
    datastore.record_generation(
        sku, image_type, file_path, source=source, prompt_text=prompt_text, prompt_version=pv,
        seed=seed, batch_id=batch_id, reference_key=reference_path,
        product_fields={"title": product_title}, refinements=list(refinements or []))
    return GenerationRecord(
        sku=sku, image_type=image_type, source=source, prompt_text=prompt_text, prompt_version=pv,
        file_path=file_path, created_at=datetime.now(timezone.utc).isoformat(), seed=seed,
        product_title=product_title, refinements=list(refinements or []), batch_id=batch_id,
        reference_path=reference_path)


def set_feedback(sku: str, file_path: str, *, status: str, feedback: str | None = None,
                 actor: str | None = None, trusted: bool = False) -> GenerationRecord:
    """Record a human approve/reject on one generation attempt. `actor`
    names who decided (default: the signed-in user); `trusted` keeps that
    actor even behind SSO, for an imported offline decision. Both are
    ignored by the file backend, which records no identity."""
    if not _use_db():
        return _file_set_feedback(sku, file_path, status=status, feedback=feedback)
    from pipeline.data import datastore
    datastore.record_review_decision(sku, file_path, status, feedback=feedback,
                                     actor=actor, trusted=trusted)
    rec = datastore.generation_record(file_path)
    if rec is None:
        raise ValueError(f"No generation record found for sku={sku!r} file_path={file_path!r}")
    return GenerationRecord.from_dict(rec)


def set_ai_review(sku: str, file_path: str, ai_review: dict) -> GenerationRecord:
    """Store a vision-check result on one generation (not a human decision)."""
    if not _use_db():
        return _file_set_ai_review(sku, file_path, ai_review)
    from pipeline.data import datastore
    datastore.set_ai_review(sku, file_path, ai_review)
    rec = datastore.generation_record(file_path)
    if rec is None:
        raise ValueError(f"No generation record found for sku={sku!r} file_path={file_path!r}")
    return GenerationRecord.from_dict(rec)


def feedback_as_prompt_addendum(sku: str, image_type: str) -> str:
    """
    Collects REJECTED-with-feedback records for this sku/image_type into
    a short addendum a caller can append to the NEXT prompt attempt -- a
    low-risk, reversible way to act on feedback without touching the
    permanent prompt template in brief.py/multipack.py. Deliberately does
    NOT touch the template itself: if the same feedback keeps recurring
    across many SKUs, that's the signal a human should promote it into
    the real template (the way this project has repeatedly done via
    CLAUDE.md-documented prompt fixes), not something this function
    decides on its own.
    """
    records = load_records(sku)
    notes = [
        r.feedback for r in records
        if r.image_type == image_type and r.status == "rejected" and r.feedback
    ]
    if not notes:
        return ""
    bullet_list = "; ".join(notes)
    return f" Additional guidance from prior review feedback on this product: {bullet_list}."
