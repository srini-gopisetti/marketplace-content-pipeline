"""
Image-run facts (measurements, cut-out). Was product_facts.py until
2026-10-26, when that name went to the copy-facts module and the Generate
page lost these; restored under this name 2026-11-04.

Which facts about a product are solid enough to put in a prompt, and
which need a human to confirm first.

Built after a run of real incidents that all share one shape -- the
pipeline held a value it was not entitled to trust, used it anyway, and
produced a confident false statement:

* An LLM read a letter-size expanding wallet's gusset depth (1.25in) as
  the product's size. Unchallenged, that renders it at 20% of frame and
  can print "1.25 in" as a measurement arrow on a listing image.
* The same parser returned 14.0 and 8.0 where the products' own titles
  say 13.12 and 7.25.
* The catalog brand was asserted as "printed on the product", so a
  Northwind-branded record book whose cover says only "Record / 3 column"
  was reported as MISSING its branding.
* A learned mask cut a binder into fragments, and no automatic check
  could tell that from a correct tight cut.

The common lesson is not "try harder to derive it". It is that some
facts cannot be derived reliably, and the honest move is to ask once
and record the answer -- the same conclusion this project already
reached for depth_side, has_depth_face and multipack_crop_height_frac.

A fact here is one of four confidences:

    confirmed  a human said so. Always usable.
    high       from a source that owns the fact (ProductHub's own structured
               fields, or the product's own title).
    low        derived or inferred -- an LLM read it out of prose, or it
               was magnitude-sorted from unlabeled numbers. Usable, but
               it should be shown and confirmed before it ends up in a
               prompt or printed on an image.
    missing    absent. Anything depending on it must be refused, not
               guessed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from dataclasses import field as _field
from typing import Any

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT

HIGH_SOURCES = {"producthub", "title", "confirmed"}
LOW_SOURCES = {"llm_from_text", "dims", "derived", "bullets"}


@dataclass
class Fact:
    field: str
    label: str
    value: Any
    confidence: str           # confirmed | high | low | missing
    source: str
    why: str                  # what it is used for, in plain words
    blocks: list[str] = _field(default_factory=list)   # image types to refuse without it

    @property
    def needs_confirming(self) -> bool:
        return self.confidence in ("low", "missing")


def _confirmed(details: dict, field: str) -> bool:
    return bool((details.get("confirmed_facts") or {}).get(field))


def real_dimensions_fact(details: dict) -> Fact:
    rd = details.get("real_dimensions") or {}
    vals = [float(v) for v in rd.values()
            if isinstance(v, (int, float)) and 0 < float(v) < 120]
    src = details.get("real_dimensions_source") or ("unverified" if vals else "missing")
    if _confirmed(details, "real_dimensions"):
        conf = "confirmed"
    elif not vals:
        conf = "missing"
    elif src in HIGH_SOURCES:
        conf = "high"
    else:
        # includes "unverified": present on file with no recorded provenance,
        # which is most of this catalog and genuinely unknown.
        conf = "low"
    return Fact(
        "real_dimensions", "Real measurements", rd, conf, src,
        why=("Sets how large the product is drawn in a scene, and is printed "
             "as the numbers on the dimensions and scale images."),
        blocks=["dimensions", "scale"],
    )


def brand_printed_fact(details: dict) -> Fact:
    brand = details.get("brand") or ""
    if _confirmed(details, "brand_printed"):
        conf, src = "confirmed", "confirmed"
    else:
        conf, src = "low", "catalog"
    return Fact(
        "brand_printed", "Is the brand printed on the product?", brand, conf, src,
        why=("The catalog brand is who SELLS it, which is not always what is "
             "printed on the item. Asserting it is printed makes the image check "
             "report correct images as missing their branding."),
        blocks=[],
    )


def cutout_fact(details: dict) -> Fact:
    val = details.get("cutout")
    if val is False:
        conf, src = "confirmed", "confirmed"
    elif _confirmed(details, "cutout"):
        conf, src = "confirmed", "confirmed"
    else:
        conf, src = "low", "assumed-ok"
    return Fact(
        "cutout", "Does the learned cut-out work for this photo?", val, conf, src,
        why=("A salient-object model sometimes keeps a printed graphic and "
             "discards the product carrying it. No automatic check separates "
             "that from a correct tight cut -- three were tried and all failed."),
        blocks=[],
    )


def blocking_facts(details: dict, image_types: list[str] | None = None) -> list[Fact]:
    """Facts that must be confirmed before the given images can be trusted.

    Deliberately narrow. Asking about everything uncertain produced 423
    questions across this catalog, which is a form nobody fills in --
    so the bar here is not "are we unsure?" but "would proceeding
    PRINT SOMETHING FALSE or silently skip the image?".

    Measurements qualify: they are rendered as numbers on the dimensions
    and scale images, and missing ones make those images refuse to draw
    at all.

    Two facts deliberately do NOT qualify, because each already has a
    safe default that fails in the harmless direction:
      * brand_printed -- the image check now judges branding against the
        reference PHOTO and never asserts the catalog brand is printed,
        so leaving it unconfirmed costs a possible check, not a false
        claim.
      * cutout -- best answered by looking at one rendered cut-out, which
        Review already shows. A pre-run form cannot show the evidence.
    Both stay confirmable through `confirm()`; they are just not
    questions asked up front.
    """
    wanted = set(image_types or ["dimensions", "scale"])
    out = []
    f = real_dimensions_fact(details)
    if f.needs_confirming and (set(f.blocks) & wanted):
        out.append(f)
    return out


def optional_facts(details: dict) -> list[Fact]:
    """Confirmable, but safe to leave alone -- see blocking_facts."""
    return [f for f in (brand_printed_fact(details), cutout_fact(details))
            if f.needs_confirming]


def uncertain_facts(details: dict) -> list[Fact]:
    """Everything a human could usefully confirm, blocking first."""
    return blocking_facts(details) + optional_facts(details)


def all_facts(details: dict) -> list[Fact]:
    return [real_dimensions_fact(details),
            brand_printed_fact(details),
            cutout_fact(details)]


def confirm(sku: str, field: str, value: Any = None) -> None:
    """Record a human's answer, with provenance, in product_data.

    Writes the value (when one is given) AND a durable marker that a
    person confirmed it, so a later run can tell "someone checked this"
    from "this happens to be on file".
    """
    f = ROOT / "product_data" / f"{sku}.json"
    doc = json.loads(f.read_text()) if f.exists() else {"title": sku, "details": {}}
    det = doc.setdefault("details", {})
    if value is not None:
        det[field] = value
        if field == "real_dimensions":
            det["real_dimensions_source"] = "confirmed"
    det.setdefault("confirmed_facts", {})[field] = True
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(doc, indent=2))
