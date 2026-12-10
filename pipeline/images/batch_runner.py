"""
Unattended batch generation + validation for tens to thousands of SKUs.

Deliberately a PLAIN PYTHON MODULE with a CLI, not Streamlit code. A run
over thousands of SKUs takes hours; Streamlit re-executes its whole
script on every interaction and a closed browser tab can take the run
with it, which is the wrong host for something that must survive a
lunch break. The app starts this as a separate OS process and reads its
progress file -- so the run continues whether or not anyone is watching,
and the app is a window onto it rather than the thing doing the work.

What one SKU means depends on its category:

  lifestyle  -> five images: dimensions, features, scale comparison,
                background scene, in-use.
  multipack  -> one hero image per pack size, carrying its own
                "{N}-Pack" badge when the pack is too big to show in
                full (see multipack_plan below, and multipack.badge_on_main).

Generation backends, chosen per run:

  openai         (default) real generation via openai_backend
  replicate      background/in-use via backend.generate_scene_then_
                 composite_product; multipack via multipack_composite
  builtin        no AI at all -- the deterministic overlays and the
                 exact multipack composite. Free, instant, and cannot
                 hallucinate. Background/in-use have no builtin
                 equivalent and are skipped with a stated reason rather
                 than silently omitted.

The three overlay types (dimensions / features / scale) default to the
builtin drawing code regardless of backend, because they are computed
from the product's own measured pixels and real spec data -- an AI
version of a measurement is a worse artifact at higher cost. Pass
--overlays ai to override.

Validation is the same two-pass check the app uses (ai_validate), so a
batch image is held to exactly the standard a hand-reviewed one is. An
image that fails is regenerated up to --attempts times; the last attempt
is kept either way, flagged, and listed in the report. Nothing is ever
auto-promoted to a real output/<sku>/N_*.png slot -- everything lands in
output/<sku>/candidates/ and the Review Queue, for a human to accept.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import re
import smtplib
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

from PIL import Image

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
BATCH_ROOT = ROOT / "batch_runs"

# Rough per-image API cost, used for the up-front estimate and the
# running total. Generation figures come from openai_backend's own
# table.
#
# The validation figure covers BOTH Claude vision calls per image and
# was raised from 0.02 to 0.04 after a real run exhausted the Anthropic
# balance far sooner than 0.02 predicted. Worked back from what is
# actually sent: the whole-image check carries two images (~1.6k tokens
# each once the API downscales them) plus the checklist, and the zoomed
# text check carries five (a reference crop and four tiles) -- roughly
# 12k input tokens per image validated, which at Sonnet input rates is
# nearer 4 cents than 2. Still an estimate, and labeled as one in the
# report; the provider dashboard is the billed figure.
#
# It also matters that this is a DIFFERENT account from image
# generation: OpenAI credit and Anthropic credit run out independently,
# and a run can be stopped dead by the validation balance while image
# generation still has plenty.
# Derived from ai_validate, which computes these from the real payloads
# (~6,500 and ~12,500 input tokens for the two calls) at the rates of
# whichever model is doing the checking. Derived rather than copied so
# that switching the validator to a cheaper model reprices every
# estimate automatically instead of leaving them quietly wrong -- an
# earlier hard-coded 0.02 understated the real figure by more than
# three times, which is how an Anthropic balance ran out mid-run.
def _validation_rates() -> tuple[float, float]:
    try:
        from pipeline.images import ai_validate
        return ai_validate.cost_per_image()
    except Exception:
        return 0.026, 0.044


VALIDATION_COST_CHECK, VALIDATION_COST_TEXT = _validation_rates()
# One small image and a short prompt -- a fraction of the full
# checklist, and it is what makes the unit count trustworthy.
VALIDATION_COST_COUNT = 0.008
VALIDATION_COST_PER_IMAGE = VALIDATION_COST_CHECK + VALIDATION_COST_TEXT

LIFESTYLE_TYPES = ["dimensions", "features", "scale", "background_setting", "in_use"]
OVERLAY_TYPES = {"dimensions", "features", "scale"}
_STEM = {
    "dimensions": "4_dimensions",
    "features": "5_features",
    "scale": "7_scale_comparison",
}


def _load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


# --------------------------------------------------------------- config

@dataclass
class BatchConfig:
    sheet: str
    category: str = "lifestyle"          # lifestyle | multipack
    backend: str = "openai"              # openai | replicate | builtin
    overlays: str = "builtin"            # builtin | ai
    quality: str = "medium"
    attempts: int = 3                    # total tries per image, including the first
    limit: int | None = None
    offset: int = 0                      # skip this many of what's left first
    skus: list[str] = field(default_factory=list)
    cost_cap: float = 250.0              # runaway guard, in dollars
    notify_email: str | None = None
    id_column: str | None = None
    sheet_name: str | None = None
    header_row: int | None = None
    pack_column: str | None = None
    pack_sizes: list[int] = field(default_factory=lambda: [2])
    max_pack_sizes: int = 0              # 0 = every size the sheet lists
    workers: int | str = "auto"
    # Accumulated "change this" instructions from a reviewer, oldest
    # first. Appended to every prompt in this run. Empty for a normal
    # batch; populated when one image is being iterated on.
    refinements: list[str] = field(default_factory=list)
    # Skip products whose images for this category are already APPROVED.
    # Makes a run resumable: point it at the same sheet again and it
    # picks up where the last one stopped instead of redoing work and
    # re-spending on it.
    skip_done: bool = True
    badge: str = "auto"          # auto | never | always -- see --badge
    cutout: bool = False                 # cut the product out with a learned mask
    # Clean a loose serving-suggestion sample out of the unit photo
    # before tiling it, proof-reading the result automatically. On by
    # default because the defect it removes is silent and widespread
    # (7 of 10 real products sampled), and the proof-read means the
    # worst case is the old behavior rather than a misspelt brand.
    unit_cleanup: bool = True
    stamp: str = "drawn"                   # who draws the pack-count sticker
                                         # instead of pasting its whole photo
                                         # rectangle + a white clear_zone


# ---------------------------------------------------------- sheet input

def load_sheet_skus(cfg: BatchConfig) -> list[dict]:
    """
    Reads the product list. Accepts .xlsx/.xls/.ods/.csv, and does the
    same auto-detection the app does -- pick the sheet whose name says
    "final" if there is one, find the header row rather than assuming
    row 1, and pick an identifier column preferring a Northwind SKU over
    an ASIN (a SKU resolves for free against ProductHub; an ASIN costs Keepa
    tokens).
    """
    import pandas as pd

    path = Path(cfg.sheet)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frames = {"csv": pd.read_csv(path, dtype=str)}
    else:
        engine = {"xls": "xlrd", "ods": "odf"}.get(suffix.lstrip("."), "openpyxl")
        book = pd.ExcelFile(path, engine=engine)
        names = book.sheet_names
        if cfg.sheet_name:
            names = [cfg.sheet_name]
        elif any("final" in n.lower() for n in names):
            names = [n for n in names if "final" in n.lower()]
        frames = {}
        for name in names:
            header = cfg.header_row - 1 if cfg.header_row else _detect_header_row(book, name)
            frames[name] = pd.read_excel(book, sheet_name=name, header=header, dtype=str)

    rows: list[dict] = []
    for name, df in frames.items():
        df.columns = [str(c).strip() for c in df.columns]
        id_col = cfg.id_column or _guess_id_column(list(df.columns))
        if not id_col or id_col not in df.columns:
            continue
        pack_col = cfg.pack_column or _guess_pack_column(list(df.columns))
        title_col = _guess_title_column(list(df.columns), id_col)
        # Excluded from the pack-size guess above, on purpose -- but it
        # answers a different question that also matters: what ONE unit
        # of this product already contains, which decides whether a
        # bundle means cases or loose items.
        current_col = next(
            (c for c in df.columns
             if "current" in c.lower() and ("pack" in c.lower() or "qty" in c.lower())),
            None)
        for _, r in df.iterrows():
            ident = str(r.get(id_col, "")).strip()
            if not ident or ident.lower() in ("nan", "none", "#n/a"):
                continue
            if ident.endswith(".0") and ident[:-2].isdigit():
                ident = ident[:-2]          # pandas read an integer column as float
            rows.append({
                "identifier": ident,
                "sheet": name,
                "title": _clean(str(r.get(title_col, ""))) if title_col else "",
                "pack_quantities": _pack_sizes(str(r.get(pack_col, ""))) if pack_col else [],
                "current_pack_size": str(r.get(current_col, "")).strip() if current_col else "",
            })
    # De-duplicate, keeping first occurrence order.
    seen, out = set(), []
    for r in rows:
        if r["identifier"] not in seen:
            seen.add(r["identifier"])
            out.append(r)
    return out


_ID_PRIORITY = ["northwind sku", "sku", "item number", "item #", "item", "model", "asin"]


def _guess_id_column(cols: list[str]) -> str | None:
    low = {c: c.lower() for c in cols}
    for want in _ID_PRIORITY:
        for c, l in low.items():
            if want in l:
                return c
    return cols[0] if cols else None


def _guess_pack_column(cols: list[str]) -> str | None:
    """
    Which column holds the pack size to CREATE.

    Priority matters more than it looks. The real sheet has both
    "Current pack size" (what the product already ships as -- 2000/Box
    for a carton of sugar packets) and "Final suggested pack size" (the
    bundle to build, e.g. "2, 3"). Taking the first column whose name
    merely contains "pack" and "size" picked the CURRENT one, because it
    appears first -- so a run generated 500-, 1000- and 2000-pack images
    and validation correctly failed every one of them for the wrong
    count. Anything describing what the product already is gets excluded
    outright; a suggestion is what's wanted.
    """
    low = {c: c.lower() for c in cols}
    banned = ("current", "existing", "today", "uom", "unit of measure")

    def ok(name: str) -> bool:
        return not any(b in low[name] for b in banned)

    for want in (
        lambda l: "final" in l and "suggested" in l,
        lambda l: "suggested" in l and ("pack" in l or "qty" in l or "quantity" in l),
        lambda l: "suggested" in l,
        lambda l: "recommend" in l and ("pack" in l or "qty" in l),
        lambda l: "highest qty" in l,
        lambda l: "pack" in l and ("size" in l or "qty" in l or "quantity" in l),
        lambda l: "qty" in l or "quantity" in l,
    ):
        for c in cols:
            if ok(c) and want(low[c]):
                return c
    return None


def _guess_title_column(cols: list[str], id_col: str) -> str | None:
    for c in cols:
        if c == id_col:
            continue
        l = c.lower()
        if "description" in l or "title" in l or "product name" in l or l == "name":
            return c
    return None


def _detect_header_row(book, sheet_name: str, scan: int = 15) -> int:
    """Real sheets in this catalog put their headers several rows down,
    under a title block. Score each of the first rows by how many
    identifier-ish words it contains and take the best."""
    import pandas as pd
    raw = pd.read_excel(book, sheet_name=sheet_name, header=None, nrows=scan, dtype=str)
    best, best_score = 0, 0
    for i in range(len(raw)):
        cells = [str(v).lower() for v in raw.iloc[i].tolist() if str(v) != "nan"]
        score = sum(any(w in c for w in _ID_PRIORITY + ["description", "title", "pack"])
                    for c in cells)
        if score > best_score:
            best, best_score = i, score
    return best if best_score >= 2 else 0


def _clean(text: str) -> str:
    """Repairs the UTF-8-read-as-Windows-1252 mojibake this catalog's
    real exports carry ("24â€‘Pack" -> "24‑Pack"). Safe on correct text:
    the round-trip simply fails and the original is returned."""
    if not text or text == "nan":
        return ""
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


MAX_SENSIBLE_PACK = 48


def _pack_sizes(text: str) -> list[int]:
    """EVERY pack size named in the cell, not just the first.

    The real sheet's "Final suggested pack size" column routinely lists
    several candidates ("2, 3", "Qty 2 / Qty 4"), and the whole point of
    a batch is not having to run it once per size. Anything below 2
    isn't a multipack, and duplicates collapse. Order is preserved so
    the sheet's own preference comes first.
    """
    seen, out = set(), []
    for m in re.finditer(r"\d+", text or ""):
        n = int(m.group(0))
        # A "pack size" in the hundreds is a case count that has leaked
        # in from the wrong column, not a bundle anyone would photograph
        # -- a second line of defense behind _guess_pack_column, since
        # the cost of acting on one is a whole run of unusable images.
        if 2 <= n <= MAX_SENSIBLE_PACK and n not in seen:
            seen.add(n)
            out.append(n)
    return out


# ------------------------------------------------------ product resolution

def _cutout_ok(product: dict) -> bool:
    """Whether the learned-mask cut-out is safe for THIS product.

    Defaults to yes. A product is opted out by recording
    `"cutout": false` in its product_data details, which is a human
    judgement rather than a derived one -- see the long note in
    backend.composite_product_onto_background for the two automatic
    detectors that were tried and both failed to separate a correct
    tight cut from a wrong one.
    """
    return product.get("details", {}).get("cutout") is not False


# Fields that exist ONLY because a human looked at this product's photo
# and decided something. ProductHub cannot supply them and never will, so
# they must survive a remote resolve.
_CURATED_KEYS = (
    "dimensions", "real_dimensions", "real_dimensions_source", "cutout",
    "cutout_note", "dimensions_note", "has_depth_face", "depth_side",
    "overlay_hero", "scale_keep_orientation", "precise_mask",
    "multipack_crop_height_frac", "features_secondary", "scale_reference",
    "category", "sticker_spot", "sticker_nudge", "count_word", "sticker_place",
    "show_all_up_to",
)


def _merge_local_curation(sku: str, details: dict) -> dict:
    """Overlay a product's locally curated details onto a remote lookup.

    resolve_product() returns local product_data only when a local hero
    PHOTO also exists. For this catalog that is 22 products; the other
    119 resolve from ProductHub -- and were silently dropping every curated
    field, 84 of them with real data on file (2026-09-28). That meant a
    hand-entered measurement, a feature anchor, or a `cutout: false`
    opt-out simply did nothing for most of the catalog.

    ProductHub stays authoritative for catalog facts it owns (title,
    brand, bullets). Only the human-decided keys are overlaid, plus any
    field the remote result left empty.
    """
    f = ROOT / "product_data" / f"{sku}.json"
    if not f.exists():
        return details
    try:
        local = json.loads(f.read_text()).get("details", {}) or {}
    except Exception:
        return details
    merged = dict(details)
    for k, v in local.items():
        if k in _CURATED_KEYS or not merged.get(k):
            if v not in (None, "", [], {}):
                merged[k] = v
    return merged


def _matched_local_sku(identifier: str) -> tuple[str | None, dict]:
    """The catalog sku this identifier is recorded against, if any.

    An ASIN is the case that matters.  B0FH5GCBKY is recorded under
    `amazon_asins` on sku 24616759, whose ProductHub record carries eight
    photos -- but the ASIN itself only reaches Keepa, and Keepa is a
    metered third party that can be down, out of tokens, or simply not
    carry a newly-listed ASIN.  When that happens the photo lookup
    returned nothing at all, silently, for a product we already hold a
    real Northwind photo of.  Knowing the sku lets both lookups fall back
    to the item number, which goes to ProductHub and needs no token.
    """
    for f in (ROOT / "product_data").glob("*.json"):
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        det = data.get("details", {})
        if identifier in (str(det.get("item_number", "")), str(det.get("model_number", ""))) \
                or identifier in [str(a) for a in det.get("amazon_asins", [])]:
            return f.stem, data
    return None, {}


def resolve_product(identifier: str) -> dict | None:
    """
    Local catalog first (free), then ProductHub by item number, then Keepa
    by ASIN. Returns title/details/hero_path, or None when nothing real
    can be found -- the caller records that as a skip with a reason
    rather than inventing a product.
    """

    local = ROOT / "product_data" / f"{identifier}.json"
    if local.exists():
        data = json.loads(local.read_text())
        hero = _local_hero(identifier)
        if hero:
            return {"sku": identifier, "title": data.get("title", identifier),
                    "details": data.get("details", {}), "hero_path": hero, "source": "local"}

    # Match on item_number/ASIN recorded against another local sku.
    matched_sku, matched = _matched_local_sku(identifier)
    if matched_sku:
        hero = _local_hero(matched_sku)
        if hero:
            return {"sku": matched_sku, "title": matched.get("title", matched_sku),
                    "details": matched.get("details", {}), "hero_path": hero,
                    "source": "local"}

    # Matched a real product that simply has no photo FILE yet.  Do not
    # throw the match away: we have just learned this identifier's real
    # item number, and resolving by that reaches ProductHub, which is where
    # the photo is.  Dropping it was a real failure -- B0FH5GCBKY is
    # recorded against sku 24616759, whose ProductHub record carries eight
    # images, but the ASIN resolved to None because Keepa has nothing
    # for it and the local match had been discarded for want of a file.
    if matched_sku and matched_sku != identifier:
        found = resolve_product(matched_sku)
        if found:
            return found

    override = _photo_override(identifier)
    if override:
        live = _fetch_live(identifier) or {"title": identifier, "details": {}}
        return {"sku": identifier, "title": live.get("title", identifier),
                "details": _merge_local_curation(identifier, live.get("details", {})),
                "hero_path": override, "source": "override"}

    live = _fetch_live(identifier)
    if not live:
        return None
    images = live.get("details", {}).get("images", [])
    if not images:
        return None
    hero = _best_preview(identifier, images, title_hint=live.get("title", ""))
    if not hero:
        return None
    return {"sku": identifier, "title": live.get("title", identifier),
            "details": _merge_local_curation(identifier, live.get("details", {})),
            "hero_path": hero, "source": "remote"}


def _local_hero(sku: str) -> Path | None:
    for stem in ("1_hero_unopened", "1_hero_opened"):
        for ext in (".png", ".jpg", ".jpeg"):
            p = ROOT / "output" / sku / f"{stem}{ext}"
            if p.exists():
                return p
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = ROOT / "images" / sku / f"hero_unopened{ext}"
        if p.exists():
            return p
    return None


def _fetch_live(identifier: str) -> dict | None:
    from pipeline.providers import product_api
    if identifier.isdigit():
        try:
            return product_api.NorthwindPIMBackend().get_product(identifier)
        except Exception:
            pass
    if re.fullmatch(r"[A-Z0-9]{10}", identifier.upper()):
        try:
            from pipeline.providers import fetch_keepa_competitors as keepa
            rows = keepa.fetch_products([identifier.upper()])
            if rows:
                r = rows[0]
                # keepa.image_urls, not r["images"] -- Keepa's own field
                # holds size RECORDS, and passing those through meant
                # every ASIN whose photos came from Keepa silently
                # resolved to "no photos found".
                return {"title": r.get("title", identifier),
                        "details": {"brand": r.get("brand", ""),
                                    "images": keepa.image_urls(r)}}
        except Exception:
            pass
    return None


PHOTO_OVERRIDES = BATCH_ROOT / "_photo_overrides.json"


def set_photo_override(identifier: str, path: str) -> None:
    """Remember that a human chose a specific photo for this product.

    The automatic ranking is good but cannot tell, say, a single-unit
    close-up from the case shot a multipack needs. Rather than make the
    override a parameter that has to be threaded through a CLI, a
    subprocess and a config, it is written once to a small file that
    `resolve_product` checks first -- so a choice made in the app is
    honored by a run started later, or by the CLI directly."""
    PHOTO_OVERRIDES.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if PHOTO_OVERRIDES.exists():
        try:
            data = json.loads(PHOTO_OVERRIDES.read_text())
        except Exception:
            data = {}
    data[str(identifier)] = str(path)
    PHOTO_OVERRIDES.write_text(json.dumps(data, indent=1))


UNIT_PHOTOS = BATCH_ROOT / "_unit_photos.json"


# One cheap vision call per product, same shape and price as the hero
# reference pick it replaces for multipacks.
PACK_PICK_COST = 0.01


def set_unit_photo(identifier: str, path: str) -> None:
    """Remember a cleaned single-unit photo to TILE for this product.

    Deliberately separate from `set_photo_override`, which applies to
    every image type. A loose bar beside the carton is fine -- often
    wanted -- on a hero, a dimensions overlay or a lifestyle scene; it is
    only wrong when the photo is copied twenty times. So this is read by
    the multipack compositor and by nothing else.
    """
    UNIT_PHOTOS.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if UNIT_PHOTOS.exists():
        try:
            data = json.loads(UNIT_PHOTOS.read_text())
        except Exception:
            data = {}
    data[str(identifier)] = str(path)
    UNIT_PHOTOS.write_text(json.dumps(data, indent=1))


def unit_photo(identifier: str) -> Path | None:
    """The cleaned unit photo for this product, if one has been made."""
    if not UNIT_PHOTOS.exists():
        return None
    try:
        chosen = json.loads(UNIT_PHOTOS.read_text()).get(str(identifier))
    except Exception:
        return None
    p = Path(chosen) if chosen else None
    return p if p and p.exists() else None


def clean_unit_photo(identifier: str, hero: Image.Image | None = None,
                     quality: str = "high", extras: str = "") -> tuple[Image.Image, Path]:
    """Generate a single-unit photo with the loose props removed.

    One paid edit per product, not per image. Saves beside the product's
    other inputs and registers it, but does NOT overwrite the source
    photo -- the original stays exactly where it was, which is this
    project's standing rule for real product photography.

    Registers unconditionally; `prepare_unit_photo` is the one that
    checks the result first and is what a batch should call.
    """
    from PIL import Image as _Image

    from pipeline.images import multipack, openai_backend
    prod = resolve_product(identifier)
    if not prod:
        raise ValueError(f"{identifier}: no product found")
    src = hero if hero is not None else _Image.open(prod["hero_path"])
    out = openai_backend.generate_image(
        multipack.build_unit_cleanup_prompt(prod["title"], extras), src, quality=quality)
    sku = (prod.get("details") or {}).get("item_number") or prod.get("sku") or identifier
    dest = ROOT / "images" / str(sku) / "unit_photo.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest)
    set_unit_photo(identifier, str(dest))
    if str(sku) != str(identifier):
        set_unit_photo(str(sku), str(dest))
    return out, dest


# What one product costs to prepare, measured per call.
UNIT_DETECT_COST = 0.004     # one thumbnail + a short prompt
UNIT_EDIT_COST = 0.069       # images.edit at high quality
UNIT_PROOF_COST = 0.030      # the zoomed text pass, reference vs cleaned
UNIT_KEPT_COST = 0.005       # two thumbnails: did it keep the pack or the sample


PACK_PHOTO_CHOICES = Path("output") / "_pack_photo_choice.json"


def pack_photo(identifier: str) -> Path | None:
    """The photo of this product's SELLABLE UNIT, if one has been chosen."""
    if not PACK_PHOTO_CHOICES.exists():
        return None
    try:
        rec = json.loads(PACK_PHOTO_CHOICES.read_text()).get(str(identifier)) or {}
    except Exception:
        return None
    p = Path(rec.get("path") or "")
    return p if p.name and p.exists() else None


PACKAGE_PRINT_CACHE = ROOT / "output" / "_package_print.json"


def _alnum(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def package_print(product: dict) -> dict:
    """The model number and address to reproduce on a multipack image --
    only what is genuinely printed on the package in the reference photo.

    Read once per product and reference photo (one tiled vision call,
    cached by path and modification time), because fine print is the
    first thing an image model garbles and naming the exact string is the
    only lever a prompt has on it.

    The model number must ALSO agree with the catalog's: same code, one
    may carry a suffix the other lacks (the box reads CW58505, the record
    CW58505-B). That stops a misread being printed onto every unit, and
    honors "only if it is on the box": no catalog number or nothing
    legible on the box means nothing is asked for.
    """
    # The photo the pack is built from: the print to copy is the print
    # on THAT package, not on whatever the catalog calls its hero.
    hero = multipack_source_photo(product) or product.get("hero_path")
    if not hero or not Path(hero).exists() or not os.environ.get("ANTHROPIC_API_KEY"):
        return {}
    key = f"{product.get('sku')}|{hero}|{int(Path(hero).stat().st_mtime)}"
    try:
        cache = json.loads(PACKAGE_PRINT_CACHE.read_text())
    except Exception:
        cache = {}
    if key not in cache:
        from pipeline.images import ai_validate
        catalog = (product.get("details") or {}).get("model_number")
        try:
            got = ai_validate.read_package_print(
                Image.open(hero).convert("RGB"), model_hint=catalog)
        except Exception:
            return {}
        cache[key] = got
        try:
            PACKAGE_PRINT_CACHE.parent.mkdir(parents=True, exist_ok=True)
            PACKAGE_PRINT_CACHE.write_text(json.dumps(cache, indent=1))
        except Exception:
            pass
    got = cache[key] or {}
    out = {}
    printed = (got.get("model_number") or "").strip()
    catalog = _alnum((product.get("details") or {}).get("model_number") or "")
    if printed and catalog and len(_alnum(printed)) >= 4 and (
            catalog.startswith(_alnum(printed)) or _alnum(printed).startswith(catalog)):
        out["model_number"] = printed
    if (got.get("address") or "").strip():
        out["address"] = got["address"].strip()
    return out


def _front_face_clause(group: bool) -> str:
    """Two ways a multipack image was technically on-count and still
    unusable (2612127, raised 2026-10-21): units turned to show a blank
    back or side panel, and the image reproducing the reference photo's
    own layout -- one carton with its cans laid out in front -- instead
    of N cartons."""
    return (
        "\n\nEVERY UNIT SHOWS ITS FRONT: each unit faces the camera with its printed "
        "front label fully visible -- the same face the reference photo shows. Never "
        "turn a unit to show a plain, unprinted, back or side panel. Do NOT copy the "
        "reference photo's own layout"
        + ("" if group else ": no loose contents, no opened unit, nothing laid out "
           "beside or in front of the units")
        + " -- show only the units themselves.")


def _package_print_clause(pp: dict) -> str:
    if not pp:
        return ""
    lines = []
    if pp.get("model_number"):
        lines.append(f'- the model number, which reads exactly "{pp["model_number"]}"')
    if pp.get("address"):
        lines.append(f'- the address block, which reads exactly "{pp["address"]}" '
                     f'(" / " marks a line break)')
    return ("\n\nSMALL PRINT ON THE PACKAGE: the reference photo's package carries "
            "the following, and every unit in this image must carry it in the same "
            "place, copied character for character -- do not change, drop or invent "
            "any letter or digit:\n" + "\n".join(lines))


def _rel_to_root(p) -> str:
    """A path relative to the project if it is inside it, else as given."""
    if not p:
        return ""
    try:
        return str(Path(p).resolve().relative_to(ROOT.resolve()))
    except Exception:
        return str(p)


def _items_per_unit(product: dict) -> int | None:
    """How many items ONE sellable unit of this product holds, or None
    for a plain single item.

    The title/sheet says so for a case ("6/Carton", "24-Pack"); failing
    that, the chosen pack photo records it. Used to tell the validator
    what a unit IS -- see `_unit_rule`.
    """
    try:
        from pipeline.images import multipack
        n = multipack.detect_unit_pack_size(product.get("title") or "",
                                            product.get("details") or {})
    except Exception:
        n = None
    if not n:
        n = _pack_units(product.get("sku") or "")
    return n if n and n > 1 else None


def _unit_is_group(product: dict) -> bool:
    """True when the photo a multipack is built from shows the unit's
    items standing loose with NO outer box -- the product is a case, but
    the case was never photographed (2611675: six cans, "6/Carton").

    Then one unit is the visible group, and both the prompt and the
    checker have to say so: the default case framing ("never the loose
    contents") drew a 2-pack as two cans when the customer gets twelve.
    """
    if not PACK_PHOTO_CHOICES.exists():
        return False
    try:
        data = json.loads(PACK_PHOTO_CHOICES.read_text())
    except Exception:
        return False
    for k in (product.get("sku") or "",
              (product.get("details") or {}).get("item_number") or ""):
        rec = data.get(str(k)) if k else None
        if rec:
            # No outer package in the photo, and the product is sold as
            # more than one item: one unit is a group of them, whether
            # the photo shows the whole group (2611675) or a single item
            # (375455, one bottle, "2/Carton").
            return (rec.get("shows_outer_package") is False
                    and ((rec.get("units") or 0) > 1
                         or (_items_per_unit(product) or 0) > 1))
    return False


def _unit_rule(per: int, shown: int, group: bool = False) -> str:
    """The checklist note for a product whose unit is itself a case.

    Without it the checker reads the reference photo -- which typically
    shows the carton WITH its contents laid out in front -- as saying
    the items are the product. Measured on 2612127 (a 6-can carton of
    air freshener), 6-pack, 2026-10-21: it FAILED a correct image of six
    cartons ("shows 6 cardboard shipping boxes instead of 6 individual
    aerosol cans") and then PASSED the retry, which showed six loose
    cans with an invented label -- one carton's contents, not a 6-pack.
    The retry drew cans BECAUSE the failure reasons were fed back as
    corrections, so a wrong verdict here also steers the next attempt.
    """
    if group:
        return (
            f"\n\nIMPORTANT -- WHAT ONE UNIT IS: one sellable unit of this product is "
            f"a set of {per} items. It has no outer box in its photography, so the "
            f"reference photo shows the {per} items standing together, and that "
            f"GROUP is the unit. This image must show {shown} such groups -- "
            f"{shown * per} items in total. Showing only {shown} single items (one "
            f"per unit) is the WRONG PRODUCT: say so in `fabrication_issues` and fail "
            f"the image. Do NOT expect or ask for a box or carton -- its absence is "
            f"correct here.")
    return (
        f"\n\nIMPORTANT -- WHAT ONE UNIT IS: one sellable unit of this product is a "
        f"whole sealed case/carton/pack holding {per} items. In the reference photo "
        f"the outer case is the unit; any loose items shown beside or in front of it "
        f"are only there to show what is inside. So this image must show {shown} "
        f"separate CASES (or packs), each one the outer packaging. Do NOT expect, "
        f"and do not report as missing, the individual items. If the image instead "
        f"shows loose individual items (cans, bottles, rolls ...) rather than the "
        f"cases -- even exactly {shown} of them -- that is the WRONG PRODUCT: say so "
        f"in `fabrication_issues` and fail the image.")


def _pack_units(identifier: str) -> int | None:
    """How many individual items the chosen pack photo shows, if known.

    Recorded by `pick_pack_photo` so the validator can be told that a
    2-pack of a 6-can carton legitimately shows 12 cans.
    """
    if not PACK_PHOTO_CHOICES.exists():
        return None
    try:
        rec = json.loads(PACK_PHOTO_CHOICES.read_text()).get(str(identifier)) or {}
    except Exception:
        return None
    n = rec.get("units")
    return n if isinstance(n, int) and n > 1 else None


def multipack_source_photo(product: dict) -> Path | None:
    """The photo a multipack should COPY, in order of preference.

    1. a cleaned unit photo -- already derived from (2), with any loose
       serving-suggestion prop or repeating caption edited out
    2. the chosen sellable-unit photo -- the carton of 6, not one can
    3. nothing, and the caller falls back to the catalog hero

    One function because the substitution is made in two places (the
    generative prompt's reference and the compositor's tile) and they
    must not disagree about which photo the pack is built from.
    """
    keys = [product.get("sku") or "",
            (product.get("details") or {}).get("item_number") or ""]
    for k in keys:
        if k and unit_photo(k):
            return unit_photo(k)
    for k in keys:
        if k and pack_photo(k):
            return pack_photo(k)
    return None


def pick_pack_photo(identifier: str, *, say=lambda m: None) -> dict:
    """Choose the catalog photo that shows ONE SELLABLE UNIT as shipped.

    A multipack copies its reference photo once per unit, so the right
    reference is the carton of 6 -- not one can, however good the
    photograph of the can is. `candidate_photos` optimises for a HERO
    shot ("the product largest and most completely visible"), which is
    the opposite objective and picks the wrong image for exactly the
    products that need this most.

    Measured on the three SKUs raised from the 2026-10-21 review, where
    the hero objective was wrong on two of three:

        2612127  hero idx 0 (carton + 6 cans)   pack idx 0  -- agreed
        370134   hero idx 0 (one bottle)        pack idx 1  (Case Pack = 3)
        2611675  hero idx 1 (one can)           pack idx 0  (group of 6)

    So a "2-pack" of 2611675 rendered as 2 cans when the customer
    receives 12. That is the "image is misleading" theme in the review,
    and it was never a missing photograph -- the right photo was on file
    in all three cases.

    Returns {"status", "index", "units", "shows_outer_package",
    "caption_text", "reason", "cost"}. `caption_text` matters: a photo
    captioned "Case Pack = 3" is the correct UNIT but that caption would
    repeat once per copy, so it is handed to the unit-cleanup step and
    reported either way.
    """
    from PIL import Image as _Image

    from pipeline.images import ai_validate
    have = pack_photo(identifier)
    if have:
        return {"status": "have", "index": None, "reason": "", "cost": 0.0}
    paths = candidate_photos(identifier)
    if not paths:
        return {"status": "failed", "reason": "no catalog photos", "cost": 0.0}
    prod = resolve_product(identifier) or {}
    if len(paths) == 1:
        # Still ASK what it shows (about a cent): with one photo there is
        # no choice to make, but whether it shows the carton or a single
        # item decides the framing. 375455 is sold "2/Carton" and its
        # only photo is one bottle; recorded blind, the run treated it
        # as a carton and the model invented a Brighton box for it.
        try:
            r1 = ai_validate.pick_reference_photo(
                [_Image.open(paths[0]).convert("RGB")],
                product_title=prod.get("title", ""), purpose="multipack")
        except Exception:
            r1 = {}
        _remember_pack_photo(identifier, paths[0], r1 or {})
        return {"status": "only", "index": 0, "reason": "one photo on file",
                "units": (r1 or {}).get("units_in_chosen_image"),
                "shows_outer_package": (r1 or {}).get("shows_outer_package"),
                "cost": PACK_PICK_COST}
    try:
        r = ai_validate.pick_reference_photo(
            [_Image.open(p).convert("RGB") for p in paths],
            product_title=prod.get("title", ""), purpose="multipack")
    except Exception as e:
        return {"status": "failed", "reason": f"{type(e).__name__}: {e}",
                "cost": PACK_PICK_COST}
    idx = r.get("best_index")
    if not (isinstance(idx, int) and 0 <= idx < len(paths) and r.get("any_usable")):
        # Said honestly rather than falling back to the least-bad photo:
        # nothing tiled from the wrong unit will be right, and a human
        # needs to know this product has no usable pack shot.
        say(f"  {identifier}: no catalog photo shows the sellable unit "
            f"({r.get('reason', '')})")
        return {"status": "none", "reason": r.get("reason", ""),
                "cost": PACK_PICK_COST}
    _remember_pack_photo(identifier, paths[idx], r)
    return {"status": "picked", "index": idx,
            "units": r.get("units_in_chosen_image"),
            "shows_outer_package": r.get("shows_outer_package"),
            "caption_text": r.get("caption_text") or "",
            "reason": r.get("reason", ""), "cost": PACK_PICK_COST}


def _remember_pack_photo(identifier: str, path: Path, r: dict) -> None:
    PACK_PHOTO_CHOICES.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if PACK_PHOTO_CHOICES.exists():
        try:
            data = json.loads(PACK_PHOTO_CHOICES.read_text())
        except Exception:
            data = {}
    data[str(identifier)] = {
        "path": str(path),
        "units": r.get("units_in_chosen_image"),
        "shows_outer_package": r.get("shows_outer_package"),
        "caption_text": r.get("caption_text") or "",
        "reason": r.get("reason", ""),
    }
    PACK_PHOTO_CHOICES.write_text(json.dumps(data, indent=1))


def prepare_unit_photo(identifier: str, *, quality: str = "high",
                       say=lambda m: None) -> dict:
    """Detect, clean and PROOF-READ a product's unit photo, unattended.

    Built for bulk, so the human look that made the generative edit safe
    had to be replaced rather than dropped. It is replaced by the one
    check that provably reads printed text: `review_branding_zoom`,
    given the ORIGINAL photo as the reference and the cleaned one as the
    thing to read. If a single word came back wrong, the cleaned photo is
    not registered and the product keeps its catalog photo -- so the
    worst case is the old behavior (a loose prop repeats), never a
    misspelt brand repeated twenty times.

    Detection runs first because most photos do not need an edit, and
    redrawing an already-clean one is spend plus a real risk to its text
    for no benefit. On a sample of ten real products it flagged seven,
    all genuine, and left the chair, the scissors and the letter holder
    alone.

    Returns {"status", "reason", "cost"} with status one of:
      have      already prepared, nothing spent
      clean     no loose items, nothing to do
      cleaned   edited, proof-read, now in use
      rejected  edited but the text came back wrong, so NOT used
      failed    the lookup or the edit itself errored
    """
    from PIL import Image as _Image

    from pipeline.images import ai_validate
    spent = 0.0
    if unit_photo(identifier):
        return {"status": "have", "reason": "", "cost": 0.0}
    prod = resolve_product(identifier)
    if not prod or not prod.get("hero_path"):
        return {"status": "failed", "reason": "no product or photo", "cost": 0.0}
    # Start from the SELLABLE-UNIT photo where one has been chosen, not
    # the hero: the cleanup's job is to make the thing that gets copied
    # safe to copy, and for a multipack that thing is the carton. This
    # is also what strips a "Case Pack = 3" caption that would otherwise
    # repeat once per unit.
    start = pack_photo(identifier) or prod["hero_path"]
    src = _Image.open(start)
    try:
        found = ai_validate.has_loose_extras(src, prod.get("title", ""))
        spent += UNIT_DETECT_COST
    except Exception as e:
        return {"status": "failed", "reason": f"{type(e).__name__}: {e}", "cost": spent}
    if not found.get("has_extras"):
        return {"status": "clean", "reason": found.get("what", ""), "cost": spent}

    say(f"{identifier}: {found.get('what', 'loose items')} — redrawing the unit photo")
    try:
        out, dest = clean_unit_photo(identifier, hero=src, quality=quality,
                                     extras=found.get("what", ""))
        spent += UNIT_EDIT_COST
    except Exception as e:
        return {"status": "failed", "reason": f"{type(e).__name__}: {e}", "cost": spent}

    def _reject(reason: str) -> dict:
        set_unit_photo(identifier, "")
        sku_ = (prod.get("details") or {}).get("item_number") or prod.get("sku") or identifier
        set_unit_photo(str(sku_), "")
        try:
            dest.unlink()
        except Exception:
            pass
        return {"status": "rejected", "reason": reason[:300], "cost": spent}

    # FIRST: did it keep the right object? A text check provably cannot
    # answer this -- on a water SKU the edit deleted the 24-pack case and
    # kept the loose bottle, and the text pass passed it, because the
    # bottle's own printing is real and correct. Wrong object, not wrong
    # text.
    try:
        kept = ai_validate.kept_the_right_object(src, out, prod.get("title", ""))
        spent += UNIT_KEPT_COST
    except Exception as e:
        return _reject(f"could not check what it kept: {e}")
    if not kept.get("kept_the_pack", True):
        return _reject("kept the wrong object — "
                       + str(kept.get("what_b") or kept.get("note") or "")) 

    # The human look, automated. An edit is a redraw, and a redraw can
    # misspell -- so read the cleaned photo's own printing back against
    # the original before anything is allowed to tile it.
    try:
        proof = ai_validate.review_branding_zoom(
            src, out, product_title=prod.get("title", ""),
            expected_brand=(prod.get("details") or {}).get("brand"))
        spent += UNIT_PROOF_COST
    except Exception as e:
        return _reject(f"could not proof-read: {e}")

    wrong = proof.get("incorrect_values") or []
    if wrong:
        # Unregister and delete: a photo that failed proof-reading must
        # not be sitting there for someone to adopt by accident later.
        return _reject("; ".join(str(w) for w in wrong))
    return {"status": "cleaned", "reason": found.get("what", ""), "cost": spent}


def _photo_override(identifier: str) -> Path | None:
    if not PHOTO_OVERRIDES.exists():
        return None
    try:
        chosen = json.loads(PHOTO_OVERRIDES.read_text()).get(str(identifier))
    except Exception:
        return None
    if chosen and Path(chosen).exists():
        return Path(chosen)
    return None


def candidate_photos(identifier: str, consider: int = 6) -> list[Path]:
    """Every real photo on offer for a product, downloaded so they can
    be shown and scored. Local products have exactly one (their hero),
    so they never need a choice."""
    local = _local_hero(identifier)
    if local:
        return [local]
    # If this identifier is already recorded against a catalog
    # product, ask by that product's ITEM NUMBER first: ProductHub, free (no
    # Keepa token), and the Northwind photography rather than whatever the
    # Amazon listing happens to show. `resolve_product` already prefers
    # the local match, so doing the same here keeps the title a reviewer
    # sees and the photo they are shown describing the same thing.
    alt, _ = _matched_local_sku(identifier)
    urls = []
    if alt and alt != identifier:
        urls = (_fetch_live(alt) or {}).get("details", {}).get("images", [])
        if urls:
            identifier = alt
    if not urls:
        urls = (_fetch_live(identifier) or {}).get("details", {}).get("images", [])
    out = []
    for i, url in enumerate(urls[:consider]):
        p = _download_preview(identifier, url, index=i)
        if p:
            out.append(p)
    return out


def _best_preview(identifier: str, urls: list[str], consider: int = 6,
                  title_hint: str = "") -> Path | None:
    """
    Downloads the first few real photos and keeps the one that scores
    best as a hero/reference.

    Matters most exactly here: in bulk nobody is looking, so taking
    whichever image the source happens to call "primary" silently
    decides every downstream image for that product. Scored with
    validate.score_hero_candidate -- the same measurements the app's own
    picker shows -- so the batch and the interactive path agree on which
    photo is best rather than each having its own idea.
    """
    from PIL import Image as _Image

    from pipeline.images import validate as _v

    paths = []
    for i, url in enumerate(urls[:consider]):
        p = _download_preview(identifier, url, index=i)
        if p:
            paths.append(p)
    if not paths:
        return None
    if len(paths) == 1:
        return paths[0]

    images = [_Image.open(p).convert("RGB") for p in paths]
    # Ask a vision model which of these is an actual product PHOTOGRAPH.
    # The deterministic scorer cannot tell -- on a real pen SKU whose
    # six catalog images are all marketing material, it chose a
    # headline graphic reading "36 / Retractable pens" over the photo of
    # the retail box, because the graphic has a cleaner white background.
    # Everything downstream is built from this choice, so getting it
    # wrong is not a small error: it is the cause of the whitespace,
    # visible edges and "fabricated text" flags seen on real composites.
    # ~1 cent per product, once, cached as a photo override.
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            from pipeline.images import ai_validate
            r = ai_validate.pick_reference_photo(images, product_title=title_hint)
            idx = r.get("best_index")
            if isinstance(idx, int) and 0 <= idx < len(paths) and r.get("any_usable"):
                set_photo_override(identifier, str(paths[idx]))
                return paths[idx]
            if r.get("any_usable") is False:
                # Worth saying out loud rather than silently using the
                # least-bad graphic: nothing made from it will be right.
                print(f"  {identifier}: no usable product photo among "
                      f"{len(paths)} catalog images (all graphics or lifestyle shots)",
                      flush=True)
        except Exception:
            pass
    try:
        best, _scored = _v.pick_best_hero(images)
        return paths[best]
    except Exception:
        return paths[0]


def _download_preview(identifier: str, url: str, index: int = 0) -> Path | None:
    from PIL import Image as _Image

    from pipeline.providers import product_api
    cache = ROOT / "output" / "_producthub_preview_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / (f"{identifier}.jpg" if index == 0 else f"{identifier}_{index}.jpg")
    # A cached file may be the proxy's small rendition, which it serves
    # for a while and then replaces (2612127: 300px at 08:40, the full
    # 1881px photo by 09:15 from the same URL). So a small cached photo is
    # fetched again on every use, about a second each, until the full one
    # comes back.
    if out.exists():
        try:
            small = product_api.product_span(_Image.open(out)) < product_api.SMALL_PRODUCT
        except Exception:
            small = False
        if not small:
            return out
    if not isinstance(url, str) or not url.startswith("http"):
        # Loudly, not as a None that reads as "this product has no
        # photos": a non-URL here means a caller handed over a raw API
        # record, which is a bug in that caller.
        raise TypeError(f"not a photo URL: {url!r}")
    try:
        out.write_bytes(product_api.fetch_photo(url, timeout=60))
        return out
    except Exception:
        return out if out.exists() else None


# ----------------------------------------------------- concurrency limits

def machine_limits() -> dict:
    """
    What THIS machine can sustain, measured rather than assumed.

    Two different ceilings, and they bind in different places:

    * CPU -- the drawn overlays are real local work (segmentation over a
      full-resolution photo, PCA, PIL compositing). Those saturate
      cores, unlike the API calls which are pure waiting.
    * RAM -- a hero photo here can be 4404x4404, which is ~58 MB decoded,
      and a worker holds several at once (original, crop, overlay,
      validation copies). ~600 MB per worker is a realistic allowance.

    So yes, the right number genuinely does differ per machine, which is
    why this is computed instead of hard-coded.
    """
    cpus = os.cpu_count() or 4
    total_ram = None
    try:                                    # macOS / BSD
        import subprocess as _sp
        total_ram = int(_sp.check_output(["sysctl", "-n", "hw.memsize"]).strip())
    except Exception:
        try:                                # Linux
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    total_ram = int(line.split()[1]) * 1024
                    break
        except Exception:
            pass
    ram_gb = (total_ram / 1e9) if total_ram else 8.0
    by_ram = max(1, int(ram_gb * 1000 / 600))
    return {"cpus": cpus, "ram_gb": round(ram_gb, 1),
            "by_cpu": cpus, "by_ram": by_ram}


# The image endpoints publish NO rate-limit headers -- checked directly
# against the real API (2026-09-21): a successful images.edit response
# carries x-request-id and openai-processing-ms and nothing else, while
# chat/completions on the same key returns the full
# x-ratelimit-limit-requests / -tokens set. So the image limit cannot be
# read; it has to be discovered by running into it. Anthropic DOES
# publish its limits and they are not the constraint here (measured on
# this account: 10,000 requests/min, 12M tokens/min).
#
# Hence: start at a reasonable number, back off hard on a 429, and creep
# back up while things stay clean.
DEFAULT_START_CONCURRENCY = 8
MIN_CONCURRENCY = 1


class AdaptiveLimiter:
    """
    Caps how many API calls are in flight, and changes that cap in
    response to what the provider actually does.

    A fixed number can't be right: the real ceiling depends on the
    account's tier, which model is being called, and what else is using
    the same key at the time -- none of which this process can see. So
    it halves on a rate-limit and steps back up after a run of clean
    calls, which converges on whatever the account actually allows
    without anyone having to know the number.
    """

    def __init__(self, start: int, ceiling: int):
        self.ceiling = max(1, ceiling)
        self.limit = max(MIN_CONCURRENCY, min(start, self.ceiling))
        self._sem = threading.Semaphore(self.limit)
        self._lock = threading.Lock()
        self._clean = 0
        self.rate_limit_hits = 0
        self.changes: list[str] = []

    def __enter__(self):
        self._sem.acquire()
        return self

    def __exit__(self, *exc):
        self._sem.release()
        return False

    def on_success(self) -> None:
        with self._lock:
            self._clean += 1
            # Step up only after a sustained clean run, and only by one
            # -- climbing fast just walks back into the limit.
            if self._clean >= 25 and self.limit < self.ceiling:
                self.limit += 1
                self._sem.release()
                self._clean = 0
                self.changes.append(f"up to {self.limit}")

    def on_rate_limit(self) -> None:
        with self._lock:
            self.rate_limit_hits += 1
            self._clean = 0
            new_limit = max(MIN_CONCURRENCY, self.limit // 2)
            # Semaphore permits can only be taken away by acquiring
            # them, and doing that here would deadlock against calls
            # already in flight. Take them non-blocking: whatever can't
            # be reclaimed right now simply gets reclaimed by the next
            # 429, which is the correct pace anyway.
            for _ in range(self.limit - new_limit):
                if not self._sem.acquire(blocking=False):
                    break
            if new_limit != self.limit:
                self.changes.append(f"down to {new_limit} after a rate limit")
            self.limit = new_limit


def call_with_backoff(fn, limiter: AdaptiveLimiter | None, say, what: str,
                      attempts: int = 5):
    """
    One API call, gated by the limiter, retrying on a rate limit with
    exponential backoff and jitter.

    A 429 is not a failure of the image -- it says "come back later" --
    so it must never be recorded as a failed generation or eat one of
    the image's own retries. That distinction is the whole reason this
    is separate from the generate/validate retry loop.
    """
    import random
    delay = 5.0
    for attempt in range(1, attempts + 1):
        try:
            if limiter:
                with limiter:
                    result = fn()
                limiter.on_success()
            else:
                result = fn()
            return result
        except Exception as e:
            if not _is_rate_limit(e) or attempt == attempts:
                raise
            if limiter:
                limiter.on_rate_limit()
            wait = delay * (2 ** (attempt - 1)) * (0.5 + random.random())
            say(f"rate limited on {what}; waiting {wait:.0f}s "
                f"(concurrency now {limiter.limit if limiter else '?'})")
            time.sleep(wait)
    raise RuntimeError("unreachable")


_OUT_OF_CREDIT_MARKERS = (
    "no credits remaining", "insufficient_quota", "credit balance is too low",
    "exceeded your current quota", "billing_hard_limit_reached",
)


def is_out_of_credit(exc: Exception) -> bool:
    """Out of money, not out of pace.

    Both providers report this as HTTP 429, the same status as a rate
    limit -- so it was being retried with exponential backoff, which is
    exactly the wrong response to an error that will never clear on its
    own. A single Redo spent about 90 seconds waiting (4s, 14s, 10s,
    60s) before showing anything at all, which reads as the button
    doing nothing.
    """
    return any(m in str(exc).lower() for m in _OUT_OF_CREDIT_MARKERS)


def _is_rate_limit(exc: Exception) -> bool:
    if is_out_of_credit(exc):
        return False              # waiting cannot fix this; fail now and say so
    if exc.__class__.__name__ in ("RateLimitError", "TooManyRequests"):
        return True
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None)
    if status == 429:
        return True
    text = str(exc).lower()
    return "rate limit" in text or "429" in text


def resolve_workers(cfg: BatchConfig, n_items: int, say=print) -> tuple[int, int]:
    """
    (pool size, starting API concurrency).

    The pool can be larger than the API concurrency on purpose: workers
    blocked on the limiter cost nothing, and it means the moment the
    limiter opens up there is already work ready to go.
    """
    limits = machine_limits()
    if isinstance(cfg.workers, int) and cfg.workers > 0:
        pool = cfg.workers
        say(f"workers: {pool} (set explicitly)")
    else:
        # Local drawing work is CPU-bound, so don't exceed the cores;
        # everything else is waiting, so don't go below a useful floor.
        pool = max(2, min(limits["by_cpu"], limits["by_ram"], 12))
        say(f"workers: {pool} chosen automatically "
            f"({limits['cpus']} CPUs, {limits['ram_gb']} GB RAM -> "
            f"CPU allows {limits['by_cpu']}, memory allows {limits['by_ram']})")
    pool = max(1, min(pool, n_items or 1))
    start = min(pool, DEFAULT_START_CONCURRENCY)
    return pool, start


# ------------------------------------------------------------ generation


# Below this, the product's real pixels are too few to draw a readable
# overlay on, whatever the file's nominal size. Measured from a real
# failure: SKU 24380404's hero is 2500x2500, but the tray within it is
# 420x227 actual pixels. Cropping to it leaves a 420px image, on which
# `draw_dimensions_overlay` sizes its font from the width -- so the
# labels came out larger than the product and the arrows shorter than
# the words. Nothing was wrong with the drawing code; there was simply
# not enough photograph to draw on.
MIN_PRODUCT_PIXELS = 700


def product_pixel_extent(hero: Image.Image) -> int:
    """Long side of the product's own real pixel extent in this photo."""
    try:
        from pipeline.images import multipack_composite as mc
        x0, y0, x1, y1 = mc._measure_bbox_by_whiteness(hero)
        return int(max(x1 - x0, y1 - y0))
    except Exception:
        return max(hero.size)


def _frame_product(hero: Image.Image, warnings: list[str] | None = None,
                   *, min_fill: float = 0.45, margin: float = 0.10) -> Image.Image:
    """
    Crops in when the product is marooned in a sea of white.

    Real case that prompted this: a catalog photo of a letter tray is
    2500x2500, but the tray occupies 14% of the width and 6% of the
    height -- under 1% of the area. Every overlay drawn on it inherited
    that, so the "image" was a postage stamp with measurement arrows
    beside it. The file was never small; the PRODUCT was, which is why
    nothing that looks at pixel dimensions noticed.

    Only acts when the product genuinely is small in frame, so a
    normally-composed photo is returned untouched.
    """
    try:
        from pipeline.images import multipack_composite as mc
        x0, y0, x1, y1 = mc._measure_bbox_by_whiteness(hero)
    except Exception:
        return hero
    w, h = hero.size
    fill = max((x1 - x0) / max(1, w), (y1 - y0) / max(1, h))
    if fill >= min_fill:
        return hero
    pad = int(max(x1 - x0, y1 - y0) * margin)
    box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
    if box[2] - box[0] < 40 or box[3] - box[1] < 40:
        return hero
    if warnings is not None:
        warnings.append(
            f"the product filled only {fill:.0%} of its photo, so the photo was cropped "
            f"in around it — the source is a wide shot, not a product shot")
    return hero.crop(box)


class CostCapReached(Exception):
    pass


def place_pack_sticker(img, qty: int, *, brand: str = "Northwind",
                       report: list | None = None, hint: str | None = None,
                       nudge=None, word: str = "PACK", prefer_plain: bool = False,
                       trace: list | None = None):
    """The "N PACK" sticker (the creative team 2026-10-23; user's rules 2026-10-24).

    1. Size: a tenth of the product group's measured width.
    2. One AI call at temperature 0 reads the top-right unit, its front
       face or body (never a lid, top face, neck or pump) and its folds,
       and PICKS the spot by the user's rules: top-right of the front,
       a little left, then smaller at the top-right, then left and down;
       off folds; a slight overlap with minor printing is acceptable.
    3. Code verifies that pick -- wholly on the product, inside the front,
       off every fold (AI-reported and measured), print check -- at the
       AI's size or smaller.
    4. If the pick fails, a backup search in the same order.
    5. Still nothing: the top-right of the front, off folds, flagged.

    `prefer_plain` (the water) first uses its measured plain strip.
    Returns the stamped image, or None when no spot can hold it at all.
    """
    import numpy as np

    from pipeline.images.multipack_composite import (
        MIN_STICKER_FRAC,
        _product_inset_distance,
        draw_quantity_sticker_on,
    )
    try:
        from pipeline.images import ai_validate
        target = _sticker_diam(img)
        geo = ai_validate.read_sticker_geometry(img, hint=hint,
                                                diam=target / img.width) or {}
    except Exception:
        geo = {}
    unit, front = geo.get("unit"), geo.get("front")
    w, h = img.size
    target = _sticker_diam(img)
    dist = _product_inset_distance(img)

    def _done(out, rep, where):
        if rep:
            rep[0]["corner"] = where
            rep[0]["geometry"] = {k: geo.get(k) for k in ("unit", "front", "folds_h", "folds_v")}
        if report is not None:
            report.extend(rep)
        return out

    if prefer_plain and (unit or front):
        plain = _sticker_on_plain(img, qty, brand=brand, word=word,
                                  within=unit or front, target=target,
                                  min_frac=PLAIN_MIN_FRAC, order="right")
        if plain is not None:
            # No print check here: the strip was chosen by MEASURING flat,
            # single-color packaging, which is itself the proof nothing is
            # printed there -- and the tight close-up check read the edge of
            # "WATER" beside the reviewer-approved strip as covered (2026-10-24).
            p_out, p_rep = plain
            p_rep[0]["covers_print"] = ""
            return _done(p_out, p_rep, "measured plain strip")

    region = front or unit
    if not region:
        ys, xs = np.nonzero(dist > 0)
        if not len(xs):
            return None
        region = [xs.min() / w, ys.min() / h, xs.max() / w, ys.max() / h]
    folds_h = [y * h for y in geo.get("folds_h") or []]
    # A rectangle cannot follow a face seen at an angle, so the AI's FRONT
    # box for a flat box can cover its top AND the viewer-facing side (user,
    # 2026-10-24, on 847247's trash-bag boxes). The AI reports where the
    # viewer-facing side begins (`front_starts_y`, null when no top face is
    # visible) and only the area above it is trimmed. Three runs each on 8
    # products: flat/top-visible boxes gave the same y every run (trash bags
    # within 0.05), upright ones gave null every run.
    # This replaced "trim below any horizontal fold in the upper 70%", which
    # also cut at the LID SEAM of an upright box and pushed 276266's stamp
    # onto the box in front. An earlier attempt at this looked like the AI
    # always answered null; it had answered, but read_sticker_geometry drops
    # any field it does not list, so the answers were thrown away.
    fsy = geo.get("front_starts_y")
    if isinstance(fsy, (int, float)) and region[1] < fsy < region[3] - 0.02:
        region = [region[0], float(fsy), region[2], region[3]]
    fx0, fy0, fx1, fy1 = region[0] * w, region[1] * h, region[2] * w, region[3] * h
    use_lines = True
    folds_v = [x * w for x in geo.get("folds_v") or []]

    # Folds measured from the pixels as well, because the vision model
    # missed or misplaced some (trail mix's right fold, sugar's top fold,
    # 2026-10-24). A fold is a straight, sharp brightness step running
    # across most of the window -- text and pictures make many edges but
    # not one continuous line.
    from scipy import ndimage
    g = ndimage.gaussian_filter(np.asarray(img.convert("L"), dtype=np.float32), 1.0)
    gy = np.abs(ndimage.sobel(g, 0)) > 25
    gx = np.abs(ndimage.sobel(g, 1)) > 25

    def crosses_line(cx, cy, r):
        x0, x1 = int(max(0, cx - r)), int(min(w, cx + r))
        y0, y1 = int(max(0, cy - r)), int(min(h, cy + r))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return False
        # a 3-pixel band, so a slightly tilted fold still counts as one line
        rows = ndimage.maximum_filter1d(gy[y0:y1, x0:x1], 3, axis=0).mean(axis=1)
        cols = ndimage.maximum_filter1d(gx[y0:y1, x0:x1], 3, axis=1).mean(axis=0)
        return bool(rows.max() > 0.8 or cols.max() > 0.8)

    def why_not(cx, cy, r, m) -> str:
        """'' when the spot passes the geometry checks, else the reason --
        kept so `trace` can say why a stamp did not land where expected."""
        # A clear band from the front face's own edges, not just a few
        # pixels: a stamp touching the edge of the face reads as sitting on
        # the fold (24622306 trail mix, 2026-10-24).
        e = max(m, 0.2 * 2 * r)
        if cx - r - e < fx0 or cx + r + e > fx1 or cy - r - e < fy0 or cy + r + e > fy1:
            return "outside the front face"
        iy, ix = int(cy), int(cx)
        if not (0 <= iy < h and 0 <= ix < w) or dist[iy, ix] < r + m:
            return "not wholly on the product"
        if not (all(abs(cy - y) > r + m for y in folds_h)
                and all(abs(cx - x) > r + m for x in folds_v)):
            return "on a fold the AI reported"
        if use_lines and crosses_line(cx, cy, r + m):
            return "crosses a measured line"
        return ""

    def usable(cx, cy, r, m):
        return not why_not(cx, cy, r, m)

    # Color clash, measured (2026-10-24). The sticker is the brand red, so
    # it disappears on red packaging (a red notebook, a red pen box) and
    # reads as one more of the product's own printed badges when a red
    # circle like "4 SETS" sits beside it. On 15 real images: clean
    # placements had <=2% matching red under the disc and <=8% around it;
    # the two red-on-red ones had 99-100%. Look-alike badges -- solid,
    # round-ish red shapes about the sticker's size -- were found next to
    # the dividers' sticker and nowhere else.
    try:
        from pipeline.shared import brand_rules
        _acc = np.array(brand_rules.accent_rgb(brand), dtype=np.float32)
    except Exception:
        _acc = np.array((200, 30, 30), dtype=np.float32)
    _arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    red = np.linalg.norm(_arr - _acc, axis=2) < 90
    _lab, _n = ndimage.label(red)
    _area = np.pi * (target / 2) ** 2
    badges = []
    for _i, _sl in enumerate(ndimage.find_objects(_lab), 1):
        if _sl is None:
            continue
        _ys, _xs = _sl
        _comp = (_lab[_sl] == _i)
        _a = _comp.sum()
        _bh, _bw = _ys.stop - _ys.start, _xs.stop - _xs.start
        if not (0.3 * _area <= _a <= 4 * _area):
            continue
        if max(_bh, _bw) / max(1, min(_bh, _bw)) > 1.6 or _comp.mean() < 0.6:
            continue        # a stripe, a word or an outline, not a badge
        badges.append(((_xs.start + _xs.stop) / 2, (_ys.start + _ys.stop) / 2))

    def color_clash(cx, cy, r) -> str:
        R = r * 1.9
        x0, x1 = int(max(0, cx - R)), int(min(w, cx + R))
        y0, y1 = int(max(0, cy - R)), int(min(h, cy + R))
        if x1 <= x0 or y1 <= y0:
            return ""
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dd = np.hypot(xx - cx, yy - cy)
        win = red[y0:y1, x0:x1]
        under = win[dd <= r]
        ring = win[(dd > r) & (dd <= R)]
        if (under.size and under.mean() > 0.3) or (ring.size and ring.mean() > 0.3):
            return "it sits on packaging the same red as the sticker, so it barely shows"
        if any(np.hypot(bx - cx, by - cy) < 3 * 2 * r for bx, by in badges):
            return ("a red badge printed on the packaging is right beside it, so it "
                    "reads as one more of the product's own badges")
        return ""

    clash_seen = [""]

    def stamp(rect, d):
        rep: list = []
        box = [rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h]
        out = draw_quantity_sticker_on(img, qty, box, brand=brand, diam_px=int(d),
                                       report=rep, word=word, on_product=False)
        return out, rep

    sizes = [s_ for s_ in (1.0, 0.85, 0.7) if target * s_ >= w * MIN_STICKER_FRAC] or [1.0]
    checks = 0

    def try_at(x, y, d):
        """Verify one spot: wholly on the product, inside the front, off
        every fold, and nothing important printed under it."""
        nonlocal checks
        r = d / 2
        m = max(2.0, 0.08 * d)
        bad = why_not(x, y, r, m)
        if bad:
            if trace is not None:
                trace.append((round(x / w, 3), round(y / h, 3), round(d / w, 3), bad))
            return None
        why = color_clash(x, y, r)
        if why:
            # Skipped before the print check, so a clash costs no AI call.
            clash_seen[0] = clash_seen[0] or why
            if trace is not None:
                trace.append((round(x / w, 3), round(y / h, 3), round(d / w, 3), "color: " + why))
            return None
        rect = (int(x - r), int(y - r), int(x + r), int(y + r))
        under = _print_under(img, rect)
        checks += 1
        if trace is not None:
            trace.append((round(x / w, 3), round(y / h, 3), round(d / w, 3),
                          ("print: " + under) if under else "OK"))
        if under:
            return None
        out, rep = stamp(rect, d)
        if out is not None and rep:
            rep[0]["covers_print"] = ""
            return out, rep
        return None

    # 1. The AI's own pick (user, 2026-10-24: "I want AI to pick the
    #    spot"), at its size or smaller -- verified, never trusted blindly.
    sp = geo.get("spot")
    if sp:
        ax, ay = sp[0] * w, sp[1] * h
        ad = min(target, (geo.get("diam") or 0) * w or target)
        for d in [ad] + [target * s_ for s_ in sizes if target * s_ < ad]:
            got = try_at(ax, ay, d)
            if got:
                return _done(got[0], got[1], f"AI pick, {round(d / target * 100)}% size")

    # 2. Backup search, the agreed order: top-right at full size plus one
    #    or two spots to its left; then the same top-right spots smaller
    #    (85%, 70%); only then the rest of the front, left then down.
    def row_spots(d, limit=None):
        """Usable spots NEAREST FIRST to the AI's pick (or, without one, to
        the front's top-right corner). Row-by-row from the top used to win
        on a tilted product: on 217695's tilted record book the top rows
        exist only near the spine, so the stamp went top-LEFT when "a little
        lower, near the corner" was free."""
        r = d / 2
        m = max(2.0, 0.08 * d)
        step = max(4, int(d * 0.3))
        if sp:
            ax_, ay_ = sp[0] * w, sp[1] * h
        else:
            ax_, ay_ = fx1 - r - m, fy0 + r + m
        cand = []
        y = fy0 + r + m
        while y <= fy1 - r - m:
            x = fx1 - r - m
            while x >= fx0 + r + m:
                if usable(x, y, r, m):
                    cand.append((np.hypot(x - ax_, y - ay_), x, y))
                x -= step
            y += step
        cand.sort()
        out_ = []
        for _, x, y in cand:
            if not any(np.hypot(x - tx, y - ty) < d * 0.5 for tx, ty in out_):
                out_.append((x, y))
                if limit and len(out_) >= limit:
                    break
        return out_

    first = None
    # Passes: the front, then the whole unit, then both again without the
    # pixel fold check -- a clear bottle is full of straight ridges and
    # label edges, and on one run every spot on the Brighton soap's front
    # was rejected, so no sticker was drawn at all (2026-10-24).
    passes = [(region, True)]
    if unit and unit != region:
        passes.append((unit, True))
    passes += [(rg, False) for rg, _ in list(passes)]
    for rg, use_lines in passes:
        fx0, fy0, fx1, fy1 = rg[0] * w, rg[1] * h, rg[2] * w, rg[3] * h
        for d in [target * s_ for s_ in sizes]:
            spots = row_spots(d, limit=3)
            if spots and first is None:
                x, y = spots[0]
                first = ((int(x - d / 2), int(y - d / 2), int(x + d / 2), int(y + d / 2)), d)
            for x, y in spots:
                got = try_at(x, y, d)
                if got:
                    return _done(got[0], got[1], f"top-right, {round(d / target * 100)}% size")
                if checks >= 15:
                    break
        for d in [target * s_ for s_ in sizes]:
            for x, y in row_spots(d)[3:]:
                if checks >= 15:
                    break
                got = try_at(x, y, d)
                if got:
                    return _done(got[0], got[1], f"search, {round(d / target * 100)}% size")
    if first is None:
        return None
    rect, d = first
    out, rep = stamp(rect, d)
    if rep:
        why = color_clash((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2, d / 2)
        if why:
            rep[0]["color_clash"] = why
        else:
            rep[0]["covers_print"] = f"no clear spot found ({checks} checked)"
    return _done(out, rep, "top-right of the front, flagged")


# Smallest a sticker may shrink to fit a plain area. Below the normal
# MIN_STICKER_FRAC because the reviewer asked for it ("reduce the size of
# the stamp to fit"), above the size at which "20 CASES" stops reading.
PLAIN_MIN_FRAC = 0.035


def _sticker_on_plain(img, qty, *, brand, word, within, target, min_frac=None,
                      order="top_right"):
    """Draw the sticker on the largest plain area of `within`, shrunk to
    fit if needed. (out, report) or None when no plain area can hold a
    readable sticker."""
    from pipeline.images.multipack_composite import draw_quantity_sticker_on, largest_plain_circle
    if not within:
        return None
    got = largest_plain_circle(img, within=within, target_diam=float(target),
                               # 60% of the target: at 75% the water's plain
                               # strip (~5.5%) stopped qualifying once the
                               # target grew to 7.5%, and it fell back onto text
                               min_diam=(img.width * min_frac if min_frac else
                                         max(img.width * PLAIN_MIN_FRAC, 0.6 * float(target))),
                               order=order)
    if not got:
        return None
    cx, cy, d = got
    d = min(float(target), d)
    if d < img.width * PLAIN_MIN_FRAC:
        return None
    w, h = img.size
    box = [(cx - d / 2) / w, (cy - d / 2) / h, (cx + d / 2) / w, (cy + d / 2) / h]
    rep: list = []
    # on_product=False: the circle is already wholly on plain packaging,
    # which is on the product by construction; the outline fit would
    # otherwise pull it away from the plain strip at a case's edge.
    out = draw_quantity_sticker_on(img, qty, box, brand=brand, diam_px=int(d),
                                   report=rep, word=word, on_product=False)
    if out is None or not rep:
        return None
    rep[0]["corner"] = "largest plain area on the face"
    return out, rep


def _print_under(img, rect) -> str:
    """'' when the area under the sticker is plain; otherwise what is
    printed there. One small vision call on a close-up of the UNSTAMPED
    frame with the sticker's outline marked. Any failure counts as plain --
    a check that cannot run must not cost the image its sticker."""
    try:
        from PIL import ImageDraw

        from pipeline.images import ai_validate
        x0, y0, x1, y1 = rect
        # Tight: the ring fills most of the close-up. With a 3x-wide crop
        # the check passed a sticker over the plates' small vertical
        # "COUNT" (2026-10-23).
        d = int((x1 - x0) * 0.3)
        box = (max(0, x0 - d), max(0, y0 - d), min(img.width, x1 + d),
               min(img.height, y1 + d))
        crop = img.crop(box).convert("RGB")
        ImageDraw.Draw(crop).ellipse(
            (x0 - box[0], y0 - box[1], x1 - box[0], y1 - box[1]),
            outline=(255, 0, 0), width=max(2, d // 30))
        crop = crop.resize((512, int(512 * crop.height / max(1, crop.width))))
        got = ai_validate.sticker_covers_print(crop)
        return (got["what"] or "printed content") if got["covers_print"] else ""
    except Exception:
        return ""


STICKER_MAX = 0.12    # of the frame width; the creative team's example was ~11%
LOOSE_ITEMS_MAX = 20  # items per unit at which a box-less photo is refused (user, 2026-10-24)
STICKER_GROUP_FRAC = 0.10   # of the product group's width (the creative team, 2026-10-23)


def _sticker_diam(img) -> int:
    """A tenth of the product group's measured width, clamped to
    [MIN_STICKER_FRAC, STICKER_MAX] of the frame."""
    import numpy as np

    from pipeline.images.multipack_composite import MIN_STICKER_FRAC, _product_inset_distance
    w = img.width
    try:
        xs = np.nonzero((_product_inset_distance(img) > 0).any(axis=0))[0]
        group = (xs.max() - xs.min()) if len(xs) else w
    except Exception:
        group = w
    return int(min(max(group * STICKER_GROUP_FRAC, w * MIN_STICKER_FRAC),
                   w * STICKER_MAX))


class Runner:
    def __init__(self, cfg: BatchConfig, run_dir: Path):
        self.cfg = cfg
        self.run_dir = run_dir
        self.rows: list[dict] = []
        self.cost = 0.0
        self.started = time.time()
        self.api_calls = 0
        self._lock = threading.Lock()
        self.limiter: AdaptiveLimiter | None = None
        self.say = print
        self.images_total = 0
        # Per-thread, not per-run. Products are processed in parallel by
        # a thread pool, and these three are written while making one
        # image and read just after it to build its review record. As
        # plain attributes on the shared Runner, whichever worker wrote
        # last won: a real run filed a paper-towel multipack with the
        # prompt for a peanut butter bar, and layout warnings landed on
        # whatever image happened to be recorded next. Thread-local
        # storage matches how the work is actually split -- one thread
        # owns one product from start to finish.
        self._tl = threading.local()

    @property
    def skip_reason(self) -> str:
        """Why this image could not be made, when the answer is specific
        rather than 'no implementation'. Cleared at the start of each."""
        return getattr(self._tl, "skip_reason", "")

    @skip_reason.setter
    def skip_reason(self, value: str) -> None:
        self._tl.skip_reason = value

    @property
    def force_representative(self) -> bool:
        """Stop trying to draw the exact count; show a group and badge it.

        Set after the image model has failed to hit the count, which it
        does often: asked for six on one real product it drew 6, 5, 3, 4
        and 3 across five runs. Retrying the same ask is what produced
        the worst possible result -- a 10-pack rendered as three units
        with NO badge, so the picture showed the wrong number and
        nothing stated the right one.

        A representative group is robust precisely because the exact
        count stops mattering: the picture is openly a sample and the
        drawn badge carries the real number, so the model's weakness is
        no longer on the critical path. Thread-local, because one worker
        owns one product.
        """
        return getattr(self._tl, "force_representative", False)

    @force_representative.setter
    def force_representative(self, value: bool) -> None:
        self._tl.force_representative = bool(value)

    def _plan_cap(self) -> int | None:
        """0 forces a representative group; otherwise the backend's own."""
        return 0 if self.force_representative else _show_all_cap(self.cfg.backend)

    @property
    def last_reference(self) -> str:
        """The photo the current image was actually built from."""
        return getattr(self._tl, "last_reference", "")

    @last_reference.setter
    def last_reference(self, value) -> None:
        self._tl.last_reference = str(value or "")

    @property
    def last_prompt(self) -> str:
        return getattr(self._tl, "last_prompt", "")

    @last_prompt.setter
    def last_prompt(self, value: str) -> None:
        self._tl.last_prompt = value

    @property
    def stamp_rect(self):
        """Where the stamp landed on THIS thread's current image.

        Thread-local for the same reason `last_prompt` is: the pool runs
        one product per worker and a plain attribute would let one
        image's stamp box blank a region of another's.
        """
        return getattr(self._tl, "stamp_rect", None)

    @stamp_rect.setter
    def stamp_rect(self, value) -> None:
        self._tl.stamp_rect = value

    @property
    def prestamp_frame(self):
        """The image as it was BEFORE the quantity stamp went on.

        Saved beside the candidate so changing the stamp never costs a
        regeneration again. The stamp was changed four times on
        2026-10-13 -- size, typography, who draws it, and how far it
        overhangs the edge -- and each change meant paying to remake
        every affected image, because only the stamped result was kept.
        Thread-local for the same reason `stamp_rect` is.
        """
        return getattr(self._tl, "prestamp_frame", None)

    @prestamp_frame.setter
    def prestamp_frame(self, value) -> None:
        self._tl.prestamp_frame = value

    @property
    def layout_warnings(self) -> list:
        """Real defects -- these fail the image. The same list object is
        returned all through one image, since callers append to it."""
        if not hasattr(self._tl, "layout_warnings"):
            self._tl.layout_warnings = []
        return self._tl.layout_warnings

    @layout_warnings.setter
    def layout_warnings(self, value: list) -> None:
        self._tl.layout_warnings = list(value)

    @property
    def layout_notes(self) -> list:
        """Worth saying, not defects."""
        if not hasattr(self._tl, "layout_notes"):
            self._tl.layout_notes = []
        return self._tl.layout_notes

    @layout_notes.setter
    def layout_notes(self, value: list) -> None:
        self._tl.layout_notes = list(value)

    # -- cost -------------------------------------------------------
    def _spend(self, amount: float, calls: int = 1) -> None:
        # Locked because products are processed in parallel -- an
        # unsynchronised read-modify-write here would let the cost cap
        # be overshot by however many workers are in flight.
        with self._lock:
            if self.cost + amount > self.cfg.cost_cap:
                raise CostCapReached(
                    f"cost cap ${self.cfg.cost_cap:.2f} would be exceeded "
                    f"(spent ${self.cost:.2f})"
                )
            self.cost += amount
            self.api_calls += calls

    # -- one image --------------------------------------------------
    def produce(self, product: dict, image_type: str, **kw) -> Image.Image | None:
        """Generates ONE image. Returns None when this combination has no
        real implementation, which the caller records as a skip."""
        from pipeline.images import openai_backend
        hero = Image.open(product["hero_path"]).convert("RGB")
        self.skip_reason = ""
        # Per IMAGE, on every path. Only the composite paths reset these,
        # so on the AI path a worker carried one image's warnings into
        # the next: 394140's 5-pack and 20-pack both failed on "bottom
        # 6.6% cropped" copied from its 3-pack, while measuring 0%
        # themselves (rerun of the creative team's rejections, 2026-10-21).
        self.layout_warnings, self.layout_notes = [], []
        self.stamp_rect = None
        self.last_reference = product.get("hero_path") or ""

        # A cleaned unit photo is a better REFERENCE too, not just a
        # better thing to tile: handing the model a photo that already
        # has a loose serving sample beside the pack invites it to draw
        # loose samples. Multipack only -- the sample is legitimate on a
        # hero, a dimensions overlay or a lifestyle scene.
        if image_type.startswith("multipack"):
            _u = multipack_source_photo(product)
            if _u:
                hero = Image.open(_u).convert("RGB")
                self.last_reference = _u

        # A dimensions or size-comparison image with no measurements is
        # a fabricated claim, whichever path draws it. The drawn version
        # fell back to a crude "the photo is about 12 inches tall" guess
        # and labeled the result "shown to scale"; the AI version, told
        # "no measurements on file", invented its own -- it drew a pen
        # nearly as tall as a sheet of letter paper. Refuse instead, and
        # say what's missing.
        if image_type in ("dimensions", "scale"):
            if not _effective_dimensions(product["sku"], product["details"]):
                self.skip_reason = (
                    "no real measurements are on file for this product — neither "
                    "ProductHub nor its own description gives a size, so a "
                    + ("dimensions image has nothing to label"
                       if image_type == "dimensions"
                       else "size comparison would be invented rather than true")
                    + ". Add measurements in Review and regenerate.")
                return None

        if image_type in OVERLAY_TYPES and self.cfg.overlays == "builtin":
            return self._builtin_overlay(product, image_type, hero)

        prompt = self._prompt_for(product, image_type, **kw)
        if prompt is None:
            return None

        if self.cfg.backend == "openai":
            self._spend(openai_backend.ESTIMATED_COST_PER_IMAGE.get(self.cfg.quality, 0.034))
            img = call_with_backoff(
                lambda: openai_backend.generate_image(prompt, hero, quality=self.cfg.quality),
                self.limiter, self.say, "image generation")
            out = self._add_quantity_badge(product, image_type, img, **kw)
            # White-background images only: a scene's edges are the room,
            # never white, so every scene read as "100% cropped" and failed
            # (2611667, 2026-11-13).
            if image_type not in ("background_setting", "in_use"):
                self._check_frame_cut(out)
            return out

        # "AI-generated" overlays mean exactly that, whatever else the
        # run is doing. Without this, `composite` + `overlays=ai` fell
        # through to the composite branch, which has no overlay
        # implementation, and returned None -- so the default
        # configuration silently SKIPPED dimensions, features and scale.
        # Three of the five images, gone, with only a "skipped" row to
        # show for it.
        if image_type in OVERLAY_TYPES and self.cfg.overlays == "ai" \
                and self.cfg.backend != "openai":
            if not os.environ.get("OPENAI_API_KEY"):
                return None
            self._spend(openai_backend.ESTIMATED_COST_PER_IMAGE.get(self.cfg.quality, 0.034))
            return call_with_backoff(
                lambda: openai_backend.generate_image(prompt, hero, quality=self.cfg.quality),
                self.limiter, self.say, "image generation")

        if self.cfg.backend in ("composite", "replicate"):
            if image_type in ("background_setting", "in_use"):
                self.layout_warnings, self.layout_notes = [], []
                from pipeline.images import backend as replicate_backend
                # Two source-photo defects that produce a visibly broken
                # cut-out no matter how good the mask and the scene are:
                # a silhouette amputated by the frame edge, and a product
                # too small to enlarge without softening. Both reached a
                # reviewer on 2026-09-30 (24581662, 24380404). Measured
                # across the 10-product cut-out sweep: zero false
                # positives on the 8 known-good, both failures caught.
                # These FAIL the image rather than noting it -- unlike
                # validate_composite_image's prop/shadow checks above,
                # which have documented false positives, these are plain
                # geometry with an unambiguous answer, and the defect is
                # not something a reviewer should have to spot by eye.
                if self.cfg.cutout and _cutout_ok(product):
                    try:
                        from pipeline.images import validate as _v
                        _tgt = 1024 * replicate_backend.suggest_product_frac(
                            product.get("details") or {}, default=0.55)
                        for _r in _v.check_cutout_source(hero, _tgt):
                            self.layout_warnings.append("unusable reference photo: " + _r)
                    except Exception:
                        pass        # a check that cannot run must not stop a run
                self._spend(0.055)
                scene = call_with_backoff(
                    lambda: replicate_backend.generate_scene_then_composite_product(
                        hero, prompt,
                        use_cutout=self.cfg.cutout and _cutout_ok(product),
                        details=product.get("details"),
                        warnings=self.layout_warnings),
                    self.limiter, self.say, "scene generation")
                # `validate_composite_image` knows this path's exact
                # placement geometry, and it does fail the reported
                # "hollow" image (on shadow_shape). Its verdict was being
                # printed inside the generator and thrown away, so it
                # reached nobody.
                #
                # Surfaced as NOTES rather than failures, on measurement:
                # run against four already-accepted images it failed
                # three of them (prop_clearance on two, shadow_shape on
                # one) -- both checks have documented false positives
                # from earlier in this project, where a legitimate prop
                # near the product or a dark prop under it trips them.
                # Failing on that would make a batch's verdict useless.
                # So a reviewer sees the finding without it deciding the
                # outcome; the AI check, which caught this defect on 7 of
                # 8 real attempts ("floating in mid-air with no visible
                # support"), remains what fails the image.
                # Skipped entirely on the cut-out path: every check in
                # validate_composite_image is about the pasted
                # RECTANGLE's own edge and shadow geometry
                # (prop_clearance, shadow_shape, shadow_edge_step).
                # There is no such rectangle in a cut-out composite, so
                # those checks are not merely noisy there, they are
                # measuring something that does not exist.
                try:
                    if self.cfg.cutout:
                        raise RuntimeError("n/a for cut-out composites")
                    from pipeline.images.validate import validate_composite_image
                    vr = validate_composite_image(scene, hero)
                    for name, (ok, detail) in vr.checks.items():
                        if not ok:
                            self.layout_notes.append(f"geometry check — {name}: {detail}")
                except Exception:
                    pass
                return scene
            if image_type.startswith("multipack"):
                out = self._builtin_multipack(product, image_type, hero, **kw)
                return self._add_quantity_badge(product, image_type, out, **kw)
            return None

        # builtin
        if image_type.startswith("multipack"):
            out = self._builtin_multipack(product, image_type, hero, **kw)
            return self._add_quantity_badge(product, image_type, out, **kw)
        if image_type in OVERLAY_TYPES:
            return self._builtin_overlay(product, image_type, hero)
        return None

    def _check_frame_cut(self, img) -> None:
        """Flag a product cropped by the frame -- measured, not judged.

        Neither AI pass can do this. The zoomed one sees only TILES, so a
        tile edge, the real frame edge and a unit standing in front are
        indistinguishable from inside one; and the whole-image one was
        handed a genuinely 20%-sliced frame on 2026-10-13 and passed it.
        A border scan separates them exactly, so it does the job and the
        zoomed prompt no longer asks about cropping at all.

        The quantity stamp is excluded: it is MEANT to run off the top
        edge, and without the exclusion every stamped image reads as a
        cropped product (14.9% of the top edge on a real one).
        """
        if img is None:
            return
        try:
            from pipeline.images.validate import frame_cut_warning
            # Fail only a real crop. 24531882 and 2612127 touched the
            # right edge at 2.1% and 2.3% and a reviewer saw nothing
            # wrong (2026-10-21); the crop this exists for was 40.4%.
            # Below 5% it is a note, not a failure.
            w = frame_cut_warning(img, exclude=self.stamp_rect, tolerate=0.05)
            if w:
                self.layout_warnings.append(w)
            else:
                n = frame_cut_warning(img, exclude=self.stamp_rect)
                if n:
                    self.layout_notes.append(n.replace(
                        "it is cropped, not just close to the edge",
                        "touches the edge only slightly"))
        except Exception:
            pass

    def _add_quantity_badge(self, product: dict, image_type: str, img, **kw):
        """Draw the "{N}-Pack" badge on, rather than asking for it.

        Only for a REPRESENTATIVE multipack -- a pack shown in full
        needs no badge, and nothing else has a count to state.

        `_prompt_for` asks for a clean image (`badge_on_main=False`), so
        the model is never told to write the number. Two real results on
        2026-10-07 for one product say why: told to attach it to the
        packaging it printed "10-Pack" onto EVERY box in the carton's
        own style -- a false claim about the physical product, since
        three such boxes would be thirty -- and told to lay it over the
        photo it bled off the frame edge on both tries. Drawn here the
        count cannot be garbled, duplicated, landed on the packaging or
        clipped.

        A round stamp at a top corner, in headroom made for it -- the
        format the creative team's team asked for on 2026-10-13, replacing the
        full-width strip they rejected as not a valid format. The
        picture is scaled and pasted down so the stamp has space of its
        own, and the emptier top corner is chosen by measurement; what
        it covers is measured and recorded in `layout_notes` rather
        than claimed to be nil. Measured 0.0% product on four real
        images.
        """
        self.stamp_rect = None          # per image, never carried over
        self.prestamp_frame = None
        self._tl.stamp_meta = None      # what was drawn, for a later manual move
        if img is None or not image_type.startswith("multipack"):
            return img
        qty = kw.get("pack_quantity") or 0
        if not qty:
            return img
        _shown, representative = multipack_plan(
            product.get("details") or {}, qty,
            stacked=True, photo_aspect=_photo_aspect(product),
            max_show_all=self._plan_cap())
        mode = getattr(self.cfg, "badge", "auto")
        if mode == "never":
            return img
        if mode == "auto" and not representative:
            return img
        brand = (product.get("details") or {}).get("brand") or "Northwind"
        # keep the unstamped frame BEFORE either path touches it
        self.prestamp_frame = img.copy()
        try:
            # WHERE is a semantic question, so it is asked of a vision
            # model; WHAT is drawn stays deterministic. The ink-based
            # chooser picked top-left on a real Perk forks 20-pack and
            # covered the box's own "100 COUNT" label -- a small dark
            # rectangle, so by ink it genuinely was the emptiest corner,
            # and stating "20 Pack" over a hidden count misrepresents
            # the product. One ~512px call, and any failure falls back
            # to the ink measure rather than blocking the image.
            # A composite exists to avoid model calls, so it always
            # draws. `--stamp llm` stays available on the openai path,
            # where a second edit call is already the shape of the work.
            if (getattr(self.cfg, "stamp", "drawn") == "llm"
                    and self.cfg.backend == "openai"):
                try:
                    from pipeline.images import openai_backend
                    from pipeline.images.multipack import stamp_edit_prompt
                    sp = stamp_edit_prompt(qty, brand)
                    out = openai_backend.generate_image(sp, img, quality="medium")
                    self.layout_notes.append(
                        "quantity sticker added by the image model (a second "
                        "edit call) -- check the number and that it covers no "
                        "printed count: its size and placement vary between runs")
                    return out
                except Exception as e:
                    self.layout_warnings.append(
                        f"the model could not add the sticker "
                        f"({type(e).__name__}); drew it instead")
            # Drawn: what `--stamp drawn` selects, and the fallback above.
            # The vision chooser was measured as unreliable for PLACEMENT
            # (see draw_quantity_stamp); this path stays free and repeatable.
            rep: list = []
            # ON the front unit first: the creative team rejected every sticker in
            # white space (17 of 72, 2026-10-21). One small vision call
            # finds the front box's empty packaging; the drawing stays
            # deterministic, and the circle is fitted to the product's real
            # outline so it never hangs off the item.
            self._spend(0.02)   # spot + print check (+ a retry when needed)
            out = place_pack_sticker(img, qty, brand=brand, report=rep,
                                     hint=(product.get("details") or {}).get("sticker_spot"),
                                     nudge=(product.get("details") or {}).get("sticker_nudge"),
                                     word=__import__("multipack").count_word(product.get("details") or {}),
                                     prefer_plain=(product.get("details") or {}).get("sticker_place") == "plain")
            if out is not None:
                self.stamp_rect = rep[0]["rect"] if rep else None
                if rep:
                    _w, _h = img.size
                    _l, _t, _r, _b = rep[0]["rect"]
                    self._tl.stamp_meta = {
                        "quantity": int(qty), "brand": brand,
                        "word": __import__("multipack").count_word(product.get("details") or {}),
                        "auto": {"cx": (_l + _r) / 2 / _w, "cy": (_t + _b) / 2 / _h,
                                 "diam": (_r - _l) / _w}}
                off = (rep[0].get("off_product_fraction") or 0) if rep else 0
                self.layout_notes.append("quantity sticker placed on the top-right "
                                         "unit's empty packaging")
                under = (rep[0].get("covers_print") or "") if rep else ""
                clash = (rep[0].get("color_clash") or "") if rep else ""
                if clash:
                    self.layout_warnings.append(
                        f"pack sticker color: {clash} -- use Move and resize stamp")
                if under:
                    self.layout_warnings.append(
                        f"pack sticker covers printed content ({under})")
                if off > 0.02:
                    # Measured, not assumed: the fit should make this 0.
                    self.layout_warnings.append(
                        f"pack sticker is {off * 100:.0f}% off the product")
                return out
            # Nowhere on the product can hold it. Draw NOTHING rather than
            # the top-edge stamp, which runs off the frame and the item --
            # the creative team's 2026-10-23 rule for every SKU. A layout warning
            # fails the image, so a human sees the missing count.
            self.layout_warnings.append(
                "no spot on the product could hold the pack sticker without it "
                "hanging off the box or item, so none was drawn -- the count is "
                "missing from this image")
            return img
        except Exception as e:
            # A badge that cannot be drawn must not lose the image; the
            # count is then missing, so say so rather than shipping a
            # representative image that silently claims nothing.
            self.layout_warnings.append(f"quantity badge could not be drawn: {e}")
            return img

    def _builtin_overlay(self, product: dict, image_type: str, hero: Image.Image):
        from pipeline.images.overlays import (
            draw_dimensions_overlay,
            draw_features_overlay,
            draw_scale_comparison_overlay,
        )
        details = product["details"]
        self.layout_warnings, self.layout_notes = [], []
        hero = _frame_product(hero, self.layout_notes)
        if image_type in OVERLAY_TYPES:
            extent = product_pixel_extent(hero)
            if extent < MIN_PRODUCT_PIXELS:
                why = (f"the product is only {extent}px across in this photo — too few "
                       f"real pixels to draw a readable overlay on, so none was drawn. "
                       f"This needs a hero image where the product is larger in frame.")
                self.layout_warnings.append(why)
                # Also as skip_reason: without it _do_one falls back to
                # "no <backend> implementation for this image type",
                # which points at a missing code path that exists and
                # works. A correct refusal must say why it refused.
                self.skip_reason = why
                return None
        dims = _effective_dimensions(product["sku"], details)
        kwargs = _overlay_kwargs(details)
        if image_type == "dimensions":
            if not dims:
                self.skip_reason = ("no real measurements are on file for this product, "
                                    "so a dimensions image would have to invent them")
                return None
            return draw_dimensions_overlay(hero, dims, **kwargs)
        if image_type == "features":
            feats = details.get("features") or []
            if not feats:
                self.skip_reason = "no feature bullets are on file for this product"
                return None
            return draw_features_overlay(hero, feats)
        if not dims:
            self.skip_reason = ("no real measurements are on file for this product, "
                                "so a size comparison would be invented rather than true")
            return None
        skw = {}
        if "scale_reference" in details:
            skw["reference"] = details["scale_reference"]
        if "precise_mask" in details:
            skw["precise_mask"] = details["precise_mask"]
        return draw_scale_comparison_overlay(hero, dims, **skw)

    def _builtin_multipack(self, product: dict, image_type: str, hero: Image.Image, **kw):
        from pipeline.images import multipack_composite
        qty = kw.get("pack_quantity") or 2
        # BOTH lists: `layout_notes` was left alone here while
        # `_builtin_overlay` resets both, so a multipack run carried the
        # previous product's notes into the next image's manifest row.
        # Visible as "quantity stamp drawn at tr" twice on the second
        # product of a two-product run, 2026-10-19.
        self.layout_warnings, self.layout_notes = [], []
        # A cleaned single-unit photo wins here, and ONLY here. A
        # catalog hero often shows the unit plus a serving-suggestion
        # prop; tiling that claims the bundle contains twenty of the
        # prop too. See clean_unit_photo.
        _u = multipack_source_photo(product)
        if _u:
            from PIL import Image as _I
            hero = _I.open(_u)
            self.layout_notes.append(f"tiling the unit photo {_u.name}")
        # The SAME per-product threshold the caller used to decide
        # whether a sticker variant is needed. Leaving compose_multipack
        # on its own default (6) while the caller used the per-product
        # figure produced a real, confusing mismatch: a 6-pack of a
        # product whose threshold is 8 was generated with no sticker
        # (caller: 6 < 8, show them all) but drawn as a representative
        # FIVE units (compositor: 6 >= 6, show a representative group),
        # which validation then correctly failed for the wrong count.
        _shown, _rep = multipack_plan(
            product["details"], qty, stacked=True,
            photo_aspect=_photo_aspect(product), max_show_all=self._plan_cap())
        return multipack_composite.compose_multipack(
            hero, qty,
            brand=product["details"].get("brand", "Northwind"),
            # stacked=True: this IS the stacking compositor, so it is
            # priced by the layout it will actually draw. Same inputs as
            # `multipack_plan` above, so the two cannot disagree.
            # From `multipack_plan`, the one place the count is decided:
            # computing the threshold here separately ignored the case
            # rule (`count_word`) and drew all 20 water cases next to a
            # "20 CASES" sticker (2026-10-23).
            small_pack_threshold=(qty if _rep else qty + 1),
            representative_count=_shown,
            # FALSE always: the badge is drawn afterwards by
            # `_add_quantity_badge`, so there is exactly ONE badge
            # implementation rather than three.
            #
            # compose_multipack has its own `_draw_sticker` -- a
            # brand-colored circle with "10-Pack" on ONE line, set
            # against the last unit. It ran only on the composite path
            # while openai got `draw_quantity_stamp`, so the two
            # backends produced visibly different badges and only one
            # matched what the checker was told to expect. Found
            # 2026-10-19: a composite 10-pack came out with a blue
            # circle at the BOTTOM RIGHT and failed its own check for
            # not being the square badge.
            with_sticker=False,
            crop_height_frac=product["details"].get("multipack_crop_height_frac", 1.0),
            warnings=self.layout_warnings,
        )

    def _prompt_for(self, product: dict, image_type: str, **kw) -> str | None:
        """The prompt, with the brand rules in front and any refinements
        the reviewer asked for on the end.

        The rules go on EVERY call because the Images API is stateless --
        `images.edit` holds no conversation, so there is nothing to
        initialise once and reuse. A few hundred tokens against an image
        generation is not worth optimising away.
        """
        base = self._base_prompt_for(product, image_type, **kw)
        if base is None:
            self.last_prompt = ""
            return None
        parts = []
        try:
            from pipeline.shared import brand_rules
            # scene_only when the product's pixels are NOT regenerated:
            # the model draws only the surroundings, so wordmark rules
            # cannot help and demonstrably hurt -- see prompt_prefix.
            parts.append(brand_rules.prompt_prefix(
                product["details"].get("brand"),
                compliance=image_type.startswith("multipack"),
                scene_only=(image_type in ("background_setting", "in_use")
                            and self._is_composited(image_type))))
        except Exception:
            pass                       # never let a rules file break generation
        parts.append(base)
        notes = kw.get("refinements") or self.cfg.refinements or []
        # Kept so the real prompt can be RECORDED. Until now the review
        # record stored "batch run, backend=openai, attempt 1", so the
        # queue's "view prompt" showed a stub and nobody could reuse the
        # prompt to regenerate an image by hand.
        if notes:
            numbered = "\n".join(f"{i}. {n}" for i, n in enumerate(notes, 1))
            parts.append(
                "\n\nCHANGES REQUESTED BY THE REVIEWER, in the order they were "
                "asked for. Apply all of them, and keep everything else the "
                f"same as described above:\n{numbered}")
        # Last, so it is the most recent thing said. A retry used to
        # resend the identical prompt; this tells it what was actually
        # wrong with the attempt before.
        fixes = kw.get("fix_notes") or []
        if fixes:
            numbered = "\n".join(f"{i}. {n}" for i, n in enumerate(fixes, 1))
            parts.append(
                "\n\nTHE PREVIOUS ATTEMPT WAS REJECTED. Fix exactly these and "
                f"change nothing else about the image:\n{numbered}")
        self.last_prompt = "".join(parts)
        return self.last_prompt

    def _base_prompt_for(self, product: dict, image_type: str, **kw) -> str | None:
        title, details = product["title"], product["details"]
        if image_type.startswith("multipack"):
            from pipeline.images import multipack
            qty = kw.get("pack_quantity") or 2
            common = dict(
                brand=details.get("brand", "Northwind"),
                # The SAME inputs multipack_plan uses. This line used to
                # be a bare suggest_small_pack_threshold(details) -- no
                # photo aspect, no stacked model, no cap -- so the
                # PROMPT and the PLAN disagreed about the whole job: a
                # real 10-pack asked the model for 3 units while
                # validation expected 10 and the badge was suppressed
                # because the plan said "not representative". The model
                # did exactly what it was told and everything
                # downstream called it wrong, which is precisely the
                # class of bug multipack_plan was created to stop. It
                # was bypassing it.
                small_pack_threshold=multipack.suggest_small_pack_threshold(
                    details, photo_aspect=_photo_aspect(product), stacked=True,
                    max_show_all=self._plan_cap()),
                representative_count=multipack.suggest_representative_count(
                    details, pack_quantity=qty),
                # Ask for a CLEAN image and draw the count on afterwards
                # (`_add_quantity_badge`). Writing "10-Pack" is writing
                # text, which is this project's most-measured failure --
                # and told to attach it to the packaging the model
                # printed it onto every box, which claims each box is a
                # 10-pack. Nothing is lost by drawing it: the content and
                # the position are both things we already know exactly.
                badge_on_main=False,
            )
            # Which prompt is right depends on what ONE unit of this
            # product already is. Most of the sprint sheet's rows are
            # cases -- a 6-roll carton, a 2000-packet box -- and asking
            # for "a 2-pack of <case>" through the single-item builder
            # produced two bare paper-towel rolls in a fabricated
            # wrapper, because nothing told the model a unit was the
            # carton. The bundle builder keeps the real pack phrase and
            # says outright not to show loose contents.
            unit_pack = multipack.detect_unit_pack_size(title, details)
            if unit_pack:
                p = multipack.build_bundle_multipack_prompt(
                    title, qty, unit_pack_size=unit_pack,
                    unit_is_group=_unit_is_group(product), **common)
            else:
                p = multipack.build_multipack_prompt(title, qty, **common)
            prompt = (p.sticker_rollover_prompt if image_type.endswith("sticker")
                      else p.clean_hero_prompt)
            # Only when the product is REDRAWN; a composite copies the
            # real pixels, so its small print is already right.
            if not self._is_composited(image_type):
                prompt = ((prompt or "") + _front_face_clause(_unit_is_group(product))
                          + _package_print_clause(package_print(product)))
            return prompt
        if image_type in ("background_setting", "in_use"):
            from pipeline.shared.brief import build_scene_brief
            brief = build_scene_brief(title, details, has_open_photo=False)
            scene = brief["background_prompt"] if image_type == "background_setting" \
                else brief["usage_prompt"]
            if self.cfg.backend in ("composite", "replicate"):
                return scene            # the compositor wants the bare scene description
            verb = ("Create a photorealistic e-commerce lifestyle photo of "
                    if image_type == "background_setting"
                    else "Create a photorealistic e-commerce photo showing in real use: ")
            return f"{verb}{title}, using the attached photo as the real product reference. {scene}"
        # AI versions of the overlays
        dims = _effective_dimensions(product["sku"], details)
        measured = ", ".join(f"{k}: {v}" for k, v in (dims or {}).items()) or "no measurements on file"
        # Some catalog photos are composed marketing images rather than
        # plain product shots -- a record book's only usable photo has an
        # oval inset of the ruled pages sitting over the cover. The model
        # reproduced it faithfully, which is not what an overlay wants:
        # the arrows then measure a montage, not the product.
        _MAIN_ONLY = (" Show ONLY the main product itself. If the attached photo has an inset, "
                      "cutaway bubble, detail circle, second view or any other secondary image "
                      "composed onto it, leave that out entirely and show the product alone.")
        if image_type == "dimensions":
            return (f"Create a clean e-commerce dimensions image of {title} using the attached "
                    f"photo. Add thin red measurement arrows and labels for exactly these, and "
                    f"nothing else: {measured}. Each arrow must run along the axis it measures; "
                    f"never stack two measurements end-to-end. Do not invent numbers." + _MAIN_ONLY)
        if image_type == "features":
            feats = [f.get("text") if isinstance(f, dict) else str(f)
                     for f in (details.get("features") or [])]
            if not feats:
                return None
            return (f"Create a clean e-commerce features callout image of {title} using the "
                    f"attached photo, with short red callout labels for these real features, "
                    f"and only these: {'; '.join(feats)}. Only point at a feature genuinely "
                    f"visible in the photo. Do not alter the product." + _MAIN_ONLY)
        return (f"Create a clean e-commerce size-comparison image for {title} using the attached "
                f"photo: the product beside a plain silhouette of a standard 8.5 x 11 inch "
                f"sheet of letter paper, both on the same baseline, scaled truthfully against "
                f"the product's real size ({measured}). Label the sheet in small red text."
                + _MAIN_ONLY)

    # -- validation -------------------------------------------------
    def validate(self, product: dict, image_type: str, img: Image.Image) -> dict | None:
        from pipeline.images import ai_validate
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return None
        facts = _expected_facts(product, image_type,
                                getattr(self.cfg, "badge", "auto"),
                                backend=self.cfg.backend,
                                max_show_all=self._plan_cap(),
                                stamp=getattr(self.cfg, "stamp", "drawn"))
        # The count the image should SHOW, which for a big pack is the
        # representative group, not the pack size. Feeding the pack size
        # here would fail every representative image on the checklist's
        # single most important item.
        expected_count = None
        qty_m = re.search(r"(\d+)pack", image_type)
        shown = representative = None
        if qty_m:
            qty = int(qty_m.group(1))
            shown, representative = multipack_plan(
                product["details"], qty,
                stacked=True, photo_aspect=_photo_aspect(product),
            max_show_all=self._plan_cap())
            expected_count = shown
        self._spend(VALIDATION_COST_CHECK)
        checks = ai_validate.checks_for_image_type(image_type)
        # A COMPOSITED multipack places exactly N copies of one photo,
        # so its count is right by construction and the checker should
        # not be asked to confirm it. Measured on 2611675, whose unit is
        # a carton of six: the composite correctly showed 2 units, the
        # checker reported "10" because it was counting CANS, and a
        # correct image failed. Telling it the count is settled -- and
        # what one unit actually is -- is honest, and it still judges
        # everything else.
        if image_type.startswith("multipack") and self._is_composited(image_type):
            per = (pack_photo(product.get("sku") or "") and
                   _pack_units(product.get("sku") or "")) or None
            expected_count = None
            checks = (checks or "") + (
                f"\n\nIMPORTANT -- THIS IMAGE WAS COMPOSITED, NOT DRAWN. Exactly "
                f"{shown} copies of one real product photograph were placed "
                f"programmatically, so the unit count is correct by construction. "
                f"Do NOT judge or report the number of units, and do not fail the "
                f"image over it."
                + (f" One unit here is a pack of {per} items, so you will see about "
                   f"{shown * per} individual items making up {shown} units -- that "
                   f"is correct, not a defect." if per else "")
                + " Every logo, printed word and color is the real photograph, so "
                  "judge only the arrangement, the background and anything ADDED.")
        per_unit = _items_per_unit(product) if qty_m else None
        unit_group = False
        if per_unit and image_type.startswith("multipack") \
                and not self._is_composited(image_type):
            unit_group = _unit_is_group(product)
            checks = (checks or "") + _unit_rule(per_unit, shown, group=unit_group)
        if image_type.startswith("multipack") and not self._is_composited(image_type):
            checks = (checks or "") + (
                "\n\nALSO FAIL (in `fabrication_issues`) if any unit shows its back or a "
                "plain unprinted side instead of the printed front the reference shows, "
                "or if the image just reproduces the reference photo's arrangement -- "
                "for example one case with its contents laid out beside it -- instead "
                "of the requested number of units. A unit partly covered by the one in "
                "front of it is fine; a unit turned away from the camera is not.")
        if representative:
            checks = (checks or "") + (
                f"\n\nIMPORTANT -- THIS IS A REPRESENTATIVE MULTIPACK IMAGE. The "
                f"product is sold as a {qty}-pack, but showing all {qty} units would "
                f"leave each too small to read, so the image is SUPPOSED to show only "
                f"{shown}. Judge the unit count against {shown}, not {qty} -- showing "
                f"{shown} is correct here and is NOT a defect. "
                + ("The pack count is deliberately NOT stated in this image: it is "
                   "built for a destination that renders its own, so there is no "
                   "stamp and its absence is CORRECT -- do not report a missing or "
                   "expected stamp.\n"
                   if getattr(self.cfg, "badge", "auto") == "never" else
                   "What carries the real "
                "count is a sticker ("
                + ("usually a scalloped badge on the top-right corner of the top-right unit, partly on the product and partly off it"
                   if getattr(self.cfg, "stamp", "drawn") == "llm" else
                   "a plain flat red circle sitting ON the top-right unit, near its right edge; it is meant to be on the product, so its sitting on the packaging is NOT a defect")
                + "; otherwise on the front unit), showing the number "
                f'"{qty}" above the word "Pack" (any capitalisation) on two lines: report it in '
                f"`incorrect_values` if it reads any other number, if it states the "
                f"number of units visible instead, or if it is missing altogether. "
                f'Read "{qty}" and "Pack" together as the pack count -- the two-line '
                f"layout is intended and is NOT a defect. One more thing to check: "
                f"the stamp exists only because fewer units are shown than the pack "
                f"holds, so if the image in fact shows all {qty} units the stamp is "
                f"REDUNDANT -- say so in `fabrication_issues`, because a count "
                f"stated twice is worse than not stated at all.\n"))
        if self._is_composited(image_type):
            # Every product pixel here is the real photograph, repeated
            # -- so printed text and logos CANNOT be fabricated or
            # misspelled, and telling the checker otherwise produces
            # confident false failures. Observed on real composites:
            # "fabricated text overlays ('NEW LOOK, SAME GREAT
            # PRODUCT')" flagged on wording that is printed on the
            # actual box in the source photo.
            checks = (checks or "") + (
                "\n\nIMPORTANT -- HOW THIS IMAGE WAS MADE: the product was not "
                "regenerated. Each unit is the SAME real photograph of the product, "
                "copied and arranged. Every logo, brand name and printed word on the "
                "product is therefore genuine photographed packaging, however unusual it "
                "looks -- do NOT report printed text or logos as fabricated, added, "
                "misspelled or altered, and do not compare wording against the product "
                "title. Judge only: the number of units, whether they are arranged "
                "sensibly without awkward overlap, whether the background is plain white, "
                "and whether anything OTHER than the product has been added.\n"
                "One thing about the text you SHOULD still report: whether any of it is "
                "CUT OFF BY THE FRAME -- sliced by the edge of the image. That is about "
                "position, not about what the words say, so it is a real defect here. "
                "Reporting a spelling or wording problem is not. Text on a unit that is "
                "simply covered by another unit standing in front of it is NOT cut off: "
                "these units are deliberately staggered and overlapping each other is "
                "the intended composition."
            )
        # Judge against the photo the pack was BUILT from. The catalog
        # hero can be one can while the pack is built from the group of
        # six, and comparing against the single can tells the checker
        # the product is one can.
        ref_path = (multipack_source_photo(product) if image_type.startswith("multipack")
                    else None) or product["hero_path"]
        result = call_with_backoff(
            lambda: ai_validate.review_image(
                Image.open(ref_path).convert("RGB"), img,
                product_title=product["title"], expected_count=expected_count,
                extra_checks=checks,
                expected_facts=facts,
            ), self.limiter, self.say, "validation")

        # COUNT IN ITS OWN CALL, and let it overrule the checklist.
        #
        # The checklist's own count is not trustworthy: asked to judge a
        # real image containing THREE cases against an expected six, it
        # answered "6 units, correct" and passed the image -- a false
        # pass on the single most important check a multipack has, which
        # is exactly the kind of miss that makes an automated gate worse
        # than no gate, because it is believed. The same model asked
        # only to count, and told to enumerate positions first, got 3, 6
        # and 9 right on three real images, twice each.
        #
        # A count is a counting task, and it stops being done properly
        # when it is the fourth item on a list of eight.
        # ...but NOT for a composited multipack. The compositor PLACES
        # exactly N copies -- the count is exact by construction, so
        # there is nothing an unreliable counter can confirm and
        # everything it can get wrong. Measured on 2611675, whose unit
        # is a carton of six: the composite correctly showed 2 units
        # (12 cans), the counter saw cans rather than packs, reported
        # 12 against an expected 2, failed a correct image and tripped
        # the representative-group fallback -- which puts back the
        # floating badge the 2026-10-21 review rejected. Same reasoning
        # as `_needs_text_check` skipping the zoomed pass on real pixels.
        if expected_count and image_type.startswith("multipack") \
                and not self._is_composited(image_type):
            try:
                self._spend(VALIDATION_COST_COUNT)
                hint = (f"Here one unit is a whole case/carton/pack of {per_unit} "
                        f"items. Count the CASES only. Loose individual items that "
                        f"are not inside a visible case count as zero units."
                        if per_unit and not unit_group else
                        f"This product has no box: one unit is a GROUP of {per_unit} "
                        f"items standing together. Count the GROUPS (clusters set "
                        f"apart from each other), not the individual items."
                        if unit_group else "")
                # Groups, not items. Measured on a correct 2-pack of
                # 2611675 (12 cans): counting cans gave 10, 10, 12, 10;
                # counting groups gave 2, 2, 2, 2. The checklist's
                # _unit_rule still asks for the 12-item total.
                want = expected_count
                # Show it what ONE unit looks like. Without the reference
                # it counted the tiers of a mesh letter holder as units
                # (9, 9, 10 for a correct 2-pack); with it, 18 of 18
                # counts were right across five products, including 0 for
                # an image of loose cans where cartons were expected.
                try:
                    _ref_img = Image.open(ref_path).convert("RGB")
                except Exception:
                    _ref_img = None
                # Always say WHAT the product is. Without it the counter
                # counted the compartments of a 4-slot mesh letter holder
                # as units (8 and 3 for a correct 2-pack) and the run
                # fell back to a representative group for no reason.
                hint = (f"The product is: {product['title']}. A unit is one whole "
                        f"product as sold -- its own parts, compartments, slots or "
                        f"panels are NOT separate units. " + hint)
                n = call_with_backoff(lambda: ai_validate.count_units(img, unit_hint=hint, reference=_ref_img),
                                      self.limiter, self.say, "unit count")
                # A wrong count is only believed if a second count agrees
                # it is wrong. Measured on correct mesh-letter-holder
                # 2-packs, single counts read 2, 4, 2, 2, 3, 2 and once 10:
                # a stray misread failed a right image and pushed the run
                # to a representative group. A model that really drew 3
                # instead of 2 is miscounted consistently, so this costs
                # ~$0.008 and only on disagreement.
                if n is not None and n != want:
                    self._spend(VALIDATION_COST_COUNT)
                    n2 = call_with_backoff(
                        lambda: ai_validate.count_units(img, unit_hint=hint, reference=_ref_img),
                        self.limiter, self.say, "unit recount")
                    if n2 == want:
                        n = n2
            except Exception:
                n = None
            if n is not None:
                result["unit_count_detected"] = n
                result["unit_count_correct"] = (n == want)
                if n != want:
                    result["overall_passed"] = False
                    notes = result.get("fabrication_issues") or []
                    result["fabrication_issues"] = list(notes) + [
                        f"wrong number of {'groups' if unit_group else 'units'}: "
                        f"{n} shown, {want} expected"]

        if not self._needs_text_check(image_type, result):
            return result
        try:
            brand = next((v for k, v in (facts or {}).items() if k.startswith("brand name")), None)
            self._spend(VALIDATION_COST_TEXT)
            result["branding_zoom"] = call_with_backoff(
                lambda: ai_validate.review_branding_zoom(
                    Image.open(ref_path).convert("RGB"), img,
                    product_title=product["title"], expected_brand=brand),
                self.limiter, self.say, "text check")
        except Exception as e:
            result["branding_zoom"] = {"error": str(e)}
        return result

    def _is_composited(self, image_type: str) -> bool:
        """True when the product's pixels come straight from the real
        photo rather than being regenerated.

        Decided per IMAGE, not per backend, because a backend can be
        both. `replicate` composites a multipack exactly as `builtin`
        does (same function, no API call) while genuinely regenerating
        a background scene -- so judging it by backend alone made
        replicate multipacks pay for the zoomed text check and, worse,
        be checked as if their printed text could have been invented,
        which is the false-failure mode already seen on builtin
        composites. Likewise `replicate`'s own lifestyle path PASTES the
        real product into a generated scene, so the product's text is
        real there too; only the surroundings are generated.
        """
        if image_type in OVERLAY_TYPES:
            return self.cfg.overlays == "builtin"
        if image_type.startswith("multipack"):
            return self.cfg.backend in ("builtin", "composite", "replicate")
        if image_type in ("background_setting", "in_use"):
            # the composite path keeps the real product pixels and
            # generates only the scene behind them; openai redraws the
            # product itself.
            return self.cfg.backend in ("builtin", "composite", "replicate")
        return self.cfg.backend == "builtin"

    def _needs_text_check(self, image_type: str, first_result: dict) -> bool:
        """
        Whether the zoomed text pass is worth its cost for this image.

        It is 66% of the validation bill (a reference crop plus four
        upscaled tiles -- about 11,700 image tokens against 4,700 for
        the whole-image check), so it should run where it can actually
        find something:

        * Only when the product's pixels were REGENERATED. The pass
          exists to catch a model mangling printed branding. A drawn
          overlay or a composite pastes the real photograph's pixels
          unchanged, so its branding is correct by construction -- there
          is nothing there to proof-read.
        * Not when the whole-image check has already failed. The image
          is being regenerated anyway, and proof-reading text on a
          picture with the wrong number of units in it buys nothing.
        """
        if self._is_composited(image_type):
            return False
        return passed(first_result) is not False


def passed(review_result: dict | None) -> bool | None:
    """None means "not checked".

    A zoomed-text finding is a FLAG, not a failure. It used to fail the
    image, which also triggered a retry -- so a false positive bought a
    paid regeneration of something already correct. Measured over
    2026-10-13/14: ~14 false failures and zero confirmed catches, all on
    clean but stylised text (the lowercase `perk` wordmark read as pork /
    nerk / berk / oerk, True Clear's droplet separator read as a missing
    space). Every one verified wrong by cropping the wordmark.

    The pass is NOT worthless and was checked before demoting it: on
    September's batch it caught real garbling -- "Perk" rendered "DOIHX",
    "250 COUNT" rendered "250 GHWNT" -- confirmed in the pixels. So it
    still runs and its findings still reach the reviewer through
    `_ai_verdict`; it just no longer spends money retrying.

    `branding_legible` is False in BOTH the real and the false cases, so
    no field separates them automatically. The trade is deliberate: a
    genuinely garbled image is no longer retried on its own, and is
    flagged for a human instead.
    """
    if review_result is None:
        return None
    return bool(review_result.get("overall_passed"))


def dimensions_are_derived(details: dict) -> bool:
    """True when the dimensions came from `real_dimensions` rather than
    from a human mapping them onto the photo's axes."""
    existing = details.get("dimensions") or {}
    return not (existing.get("length") or existing.get("height"))


def _overlay_kwargs(details: dict) -> dict:
    """The curated per-product overlay settings, plus one safety rule.

    A DERIVED dimensions dict knows the three real measurements but
    nothing about the photo -- in particular, nothing about whether the
    product is posed so a depth face is actually visible. `has_depth_
    face` defaults to True, so a derived dict with three numbers drew a
    long diagonal "Depth" line along an edge that does not exist. On the
    office chair (2554455) it ran from empty space at the lower left off
    the bottom-right corner, tracing nothing.

    So: unless a human has said otherwise for this product, a derived
    dict gets has_depth_face=False, which renders the measurement as a
    plain "Depth: 29 in" label with no line -- the same treatment the
    notebook and letter holder use, and already-proven behavior. Turning
    the line on stays a deliberate act in the curation form, where
    someone is looking at the actual photo.
    """
    kwargs = {k: details[k] for k in ("depth_side", "has_depth_face", "precise_mask")
              if k in details}
    if dimensions_are_derived(details) and "has_depth_face" not in details:
        kwargs["has_depth_face"] = False
    return kwargs


def _effective_dimensions(sku: str, details: dict) -> dict:
    """The photo-axis dimensions dict, falling back to one derived from
    the product's real spec measurements -- otherwise a product that has
    real numbers on file still renders a bare photo with no arrows.

    See `dimensions_are_derived` for why a derived dict must not draw a
    depth LINE.
    """
    existing = details.get("dimensions") or {}
    if existing.get("length") or existing.get("height"):
        return existing
    real = details.get("real_dimensions") or {}
    vals = sorted((float(v) for v in real.values()
                   if isinstance(v, (int, float)) or str(v).replace(".", "").isdigit()),
                  reverse=True)
    if not vals:
        return {}
    out = {"height": f"{vals[0]:g} in"}
    if len(vals) > 1:
        out["length"] = f"{vals[1]:g} in"
    if len(vals) > 2:
        out["width"] = f"{vals[2]:g} in"
    return out


def _show_all_cap(backend: str) -> int | None:
    """How many units may be shown in full, by who arranges them.

    The compositor PLACES each unit, so the only limit is legibility.
    An image model has to DRAW the right number and measurably cannot be
    relied on to -- see multipack.MAX_SHOW_ALL_AI for the real counts.
    """
    from pipeline.images import multipack
    return multipack.MAX_SHOW_ALL_AI if backend == "openai" else None


def multipack_plan(details: dict, qty: int, *, stacked: bool = False,
                   photo_aspect: float | None = None,
                   max_show_all: int | None = None) -> tuple[int, bool]:
    """(how many units the image should show, whether that is a
    representative group rather than the real count).

    The ONE place this is decided, deliberately: when the caller and the
    compositor each worked it out for themselves they disagreed, and a
    6-pack of a product whose threshold was 8 came out drawn as five
    units while validation was told to expect six. Everything that
    needs the number -- the prompt, the compositor, the expected count
    fed to validation, the review hint -- reads it from here.

    `stacked` says the DETERMINISTIC compositor will draw this, which
    since 2026-10-19 arranges a big count as receding rows. That holds
    the front unit far larger than one wide row can (0.30 of the frame
    vs 0.15 at 20 units, measured), so a composited pack can be shown in
    full at counts a prompted one cannot. It is off by default because
    the generative path cannot reliably build a stack -- it cannot
    reliably count.

    `photo_aspect` is the product's shape AS PHOTOGRAPHED and matters
    more here than it looks: `real_dimensions` is often a single value,
    which reads as square, and a stack of 24 SQUARE boxes is fine while
    a stack of 24 scissors is not. Measured on this catalog, the
    dims-only fallback disagrees with the photo on 3 of 6 products and
    is badly wrong on one (scissors: 24 vs 4).
    """
    from pipeline.images import multipack
    # A case product that names its unit shows every case up to
    # CASE_SHOW_ALL and needs no sticker (reviewer, 2026-10-23, on the TRUE
    # CLEAR water). max_show_all == 0 is the forced-representative retry,
    # which still wins: a wrong count is worse than a labeled group.
    # A product that already carries its own count on every unit (the
    # water's printed "24 pack") shows every unit up to `show_all_up_to` and
    # no sticker, so no second number can be misread (user, 2026-10-23).
    # Decoupled from the sticker's word, which the creative team asked to keep as PACK.
    cap = details.get("show_all_up_to")
    if cap and max_show_all != 0:
        if qty <= int(cap):
            return qty, False
        return multipack.suggest_representative_count(details, pack_quantity=qty), True
    # An image model shows every unit up to its cap, whatever the shape.
    # the creative team, 2026-10-21, on a 5-pack drawn as 2 plus a sticker: "this is
    # one where we should be able to put 5 products in the image". Every
    # other show-all image up to 10 in that review was judged on its
    # count, not on legibility.
    if max_show_all and qty <= max_show_all:
        return qty, False
    if qty < multipack.suggest_small_pack_threshold(
            details, photo_aspect=photo_aspect, stacked=stacked,
            max_show_all=max_show_all):
        return qty, False
    return multipack.suggest_representative_count(details, pack_quantity=qty), True


@functools.lru_cache(maxsize=256)
def _aspect_of(path: str) -> float | None:
    """height/width of the product's own crop, cached per file."""
    try:
        from PIL import Image

        from pipeline.images import multipack_composite
        w, h = multipack_composite.crop_unit(Image.open(path)).size
        return h / w if w else None
    except Exception:
        return None


def _photo_aspect(product: dict) -> float | None:
    p = product.get("hero_path")
    return _aspect_of(str(p)) if p else None


def _expected_facts(product: dict, image_type: str,
                    badge: str = "auto", backend: str = "openai",
                    max_show_all: int | None = -1,
                    stamp: str = "drawn") -> dict | None:
    details, t = product["details"], image_type.lower()
    facts: dict = {}
    if details.get("brand"):
        facts["brand name — ONLY if it is actually printed on the product in the reference photo; if the reference shows no brand anywhere on the product, that is correct and is NOT a defect. When it is shown, it must be spelled exactly like this"] = \
            details["brand"]
    if details.get("color"):
        facts["product color"] = details["color"]
    if details.get("category"):
        facts["product type"] = details["category"]
    facts["full product name"] = product["title"]

    qm = re.search(r"(\d+)pack", t)
    if qm:
        qty = int(qm.group(1))
        shown, representative = multipack_plan(
            details, qty, stacked=True, photo_aspect=_photo_aspect(product),
            max_show_all=(_show_all_cap(backend) if max_show_all == -1
                          else max_show_all))
        facts["units that should be visible in this image"] = str(shown)
        if representative:
            # Demanded only when one is actually drawn. `--badge never`
            # deliberately omits it -- for an Amazon MAIN image, where
            # Amazon renders its own and added text is prohibited -- and
            # the checker was still being told a badge MUST appear, so a
            # correctly badge-less image failed its own check. Caught by
            # running all three modes against the real pixels.
            if badge == "never":
                facts["quantity badge"] = (
                    "none, deliberately -- this image is built for a "
                    "destination that renders its own pack count, so a "
                    "drawn badge here would be a duplicate. Its ABSENCE "
                    "is correct and is not a defect.")
            else:
                from pipeline.images import multipack as _mp
                # Was `self.cfg` in a module function: a NameError, caught,
                # so the checker only ever got the generic fallback text.
                shape = ((_mp.STICKER_PLACEMENT_LLM if stamp == "llm"
                          else _mp.STICKER_PLACEMENT)
                         + " (or, failing that, a round sticker on the front "
                           "unit's empty packaging)")
                facts["quantity stamp that MUST appear"] = (
                    f'{shape}, reading "{qty}" above "{_mp.count_word(details)}"')
        else:
            facts["quantity badge"] = (
                "none -- every unit is shown, so no badge is expected or wanted")

    if "dimension" in t or "scale" in t:
        dims = _effective_dimensions(product["sku"], details)
        labeled = [f"{human}: {dims[key]}" for key, human in
                    (("height", "longest visible side"), ("length", "other visible side"),
                     ("width", "depth / thickness")) if dims.get(key)]
        if labeled:
            facts["measurements that must appear on the image"] = labeled
        if "scale" in t:
            facts["size reference object shown beside the product"] = \
                "Standard letter paper — 8.5 x 11.0 inches"
    if "feature" in t:
        feats = [f.get("text") if isinstance(f, dict) else str(f)
                 for f in (details.get("features") or [])]
        if feats:
            facts["features that must appear on the image"] = feats
    return facts or None


# ------------------------------------------------------------- the run

def run_batch(cfg: BatchConfig, progress_cb=None) -> Path:
    _load_env()
    from pipeline.review import review

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = BATCH_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    runner = Runner(cfg, run_dir)
    log = (run_dir / "log.txt").open("a", encoding="utf-8")

    def say(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"run {run_id} | category={cfg.category} backend={cfg.backend} "
        f"overlays={cfg.overlays} attempts={cfg.attempts} cap=${cfg.cost_cap:.2f}")

    if cfg.skus:
        items = [{"identifier": s, "sheet": "(given)", "title": "",
                  "pack_quantities": list(cfg.pack_sizes)} for s in cfg.skus]
    else:
        items = load_sheet_skus(cfg)
    total_in_list = len(items)
    finished: list = []
    if cfg.skip_done:
        items, finished = split_done(
            items, cfg.category,
            LIFESTYLE_TYPES if cfg.category == "lifestyle" else [])
        if finished:
            say(f"{len(finished)} product(s) already approved — skipping them")
    remaining_before_limit = len(items)
    # offset then limit, so "products 20-30 of what's left" is one slice
    # rather than two runs. Applied AFTER skip_done, so the numbers mean
    # positions in the list actually still to do.
    if cfg.offset:
        items = items[cfg.offset:]
    if cfg.limit:
        items = items[:cfg.limit]
    say(f"{len(items)} product(s) to process "
        f"({total_in_list} in the list, {len(finished)} already done, "
        f"{remaining_before_limit - len(items)} left for next time)")

    types = (LIFESTYLE_TYPES if cfg.category == "lifestyle" else ["multipack_clean"])
    stopped_early = None

    # Work out the image total BEFORE the first state write. It used to
    # be computed after it, so the opening state.json said
    # images_total=0 and the app showed "0 of 0 images" until the first
    # product finished -- about eight minutes on a lifestyle run, which
    # reads exactly like being stuck.
    try:
        runner.images_total = estimate(cfg, items)["images"]
    except Exception:
        runner.images_total = 0
    if not runner.images_total:
        per = len(types) if cfg.category == "lifestyle" else 2
        runner.images_total = max(1, len(items) * per)

    # Report in immediately. state.json used to appear only once the
    # first product finished, so for the opening minutes of a long run
    # there was nothing to poll and the app fell back to showing an
    # older run's "done" message.
    _write_state(run_dir, cfg, 0, len(items), runner, "running", None)

    # Products run in PARALLEL, images within a product sequentially.
    #
    # Measured: about 7.8 minutes per product, which is 130 hours for a
    # thousand SKUs run one at a time -- the work is almost entirely
    # waiting on API calls, so that is wall-clock time spent idle.
    # Parallelising by PRODUCT specifically (never by image within one)
    # keeps each product's review_data/<sku>.json touched by exactly one
    # worker, so the read-modify-write in review.py can't clobber
    # itself. Shared state is only the cost/call counters, which take a
    # lock.
    stop_flag = threading.Event()
    rows_lock = threading.Lock()
    done_count = [0]

    # Rough total so progress can be reported in IMAGES, not just
    # products. A multipack product can be one image or seven, so
    # "2 of 122 products" after twenty minutes looks stalled when it
    # isn't -- the per-product number barely moves while real work is
    # happening.

    def should_stop() -> bool:
        # A file, so the app (a different process) can ask a run to stop
        # without signals or pids -- and so a half-finished run still
        # writes its manifest and report instead of being killed.
        return stop_flag.is_set() or (run_dir / "STOP").exists()

    def handle(item: dict) -> None:
        nonlocal stopped_early
        if should_stop():
            return
        ident = item["identifier"]
        try:
            product = resolve_product(ident)
        except Exception as e:
            product = None
            say(f"{ident}: lookup error {e}")
        if not product:
            with rows_lock:
                runner.rows.append(_row(ident, item, "-", "skipped",
                                        "no product or photo found"))
            say(f"{ident}: SKIPPED -- no product or usable photo")
            return

        sku = product["sku"]
        # What one unit already contains, when the sheet said so. The
        # title usually carries it too, but not always, and this is the
        # more authoritative of the two.
        if item.get("current_pack_size"):
            product["details"].setdefault(
                "current_pack_size", item["current_pack_size"])
        item_types = list(types)
        if cfg.category == "multipack":
            # Fall back to what was actually ASKED for, not a silent 2.
            quantities = item.get("pack_quantities") or list(cfg.pack_sizes) or [2]
            if not item.get("pack_quantities"):
                say(f"{sku}: the sheet gave no pack size for this row, using "
                    f"{quantities} from the run's setting")
            if cfg.max_pack_sizes:
                quantities = quantities[:cfg.max_pack_sizes]
            # One image per pack size. A size too big to show in full
            # now carries its "{N}-Pack" badge on that same image
            # rather than in a second, separate rollover file -- see
            # multipack.build_multipack_prompt's `badge_on_main`.
            item_types = [f"multipack_{qty}pack_clean" for qty in quantities]
            # Unattended, before anything is drawn: a catalog hero
            # often shows the unit PLUS a loose serving-suggestion
            # sample, and tiling that claims the bundle contains the
            # samples too. Detect, redraw once, proof-read the result
            # against the original, and use it only if every printed
            # word still reads correctly -- see prepare_unit_photo. On
            # a sample of ten real products seven needed it.
            # FIRST, which photo shows one sellable unit. A multipack
            # copies this image once per unit, so a photo of ONE CAN for
            # a product sold as a carton of six renders a "2-pack" as 2
            # cans when the customer receives 12. The hero picker
            # optimises for the opposite ("the product largest and most
            # completely visible") and was measured wrong on two of the
            # three SKUs raised from the 2026-10-21 review. Runs before
            # the cleanup because the cleanup's job is to make whatever
            # gets copied safe to copy.
            pk = pick_pack_photo(ident, say=say)
            runner._spend(pk.get("cost", 0.0))
            if pk.get("status") == "picked":
                cap = pk.get("caption_text") or ""
                say(f"  {ident}: pack photo = image {pk['index']} "
                    f"({pk.get('units')} unit(s)"
                    + (", carton visible" if pk.get("shows_outer_package") else "")
                    + (f", caption {cap!r}" if cap else "") + ")")
            elif pk.get("status") == "none":
                say(f"  {ident}: NO photo of the sellable unit — the pack "
                    f"count in these images will not be trustworthy")
            # No photo of the box or carton, and one unit holds many items
            # (500 hot cups, 50 cups): a multipack would need an invented
            # box or thousands of loose items, so it is refused with a clear
            # error instead (user, 2026-10-24). Small loose groups (a pair of
            # scissors, 2-6 bottles or cans) still work as groups.
            per_unit = _items_per_unit(product) or 0
            try:
                rec = json.loads(PACK_PHOTO_CHOICES.read_text()).get(str(ident)) or {}
            except Exception:
                rec = {}
            if rec.get("shows_outer_package") is False and per_unit >= LOOSE_ITEMS_MAX:
                why = (f"can't create a multipack image: no photo of the packaged unit "
                       f"(one unit holds {per_unit} items, but the photos show them loose "
                       f"with no box or carton)")
                with rows_lock:
                    for image_type in item_types:
                        runner.rows.append(_row(sku, item, image_type, "skipped", why))
                say(f"{sku}: SKIPPED -- {why}")
                return
            if cfg.unit_cleanup:
                r = prepare_unit_photo(ident, say=say)
                if r["cost"]:
                    runner._spend(r["cost"])
                if r["status"] == "cleaned":
                    say(f"{sku}: unit photo cleaned and proof-read, tiling that")
                elif r["status"] == "rejected":
                    say(f"{sku}: the redrawn unit photo did not proof-read "
                        f"({r['reason']}) — keeping the catalog photo")
                elif r["status"] == "failed":
                    say(f"{sku}: could not prepare a unit photo ({r['reason']}) "
                        f"— keeping the catalog photo")
            plans = {qty: multipack_plan(
                product["details"], qty, stacked=True,
                photo_aspect=_photo_aspect(product),
                max_show_all=_show_all_cap(cfg.backend)) for qty in quantities}
            say(f"{sku}: pack sizes {quantities} -> {len(item_types)} image(s); "
                + ", ".join(f"{q}-pack shows {n}"
                             + (" + badge" if rep_ and
                                getattr(cfg, "badge", "auto") != "never" else "")
                            for q, (n, rep_) in plans.items()))

        # Skip the IMAGES already approved, not just wholly-finished
        # products. `split_done` drops a product only when every image
        # for it is approved, so a product with four of five signed off
        # came back through here and regenerated all five -- paying
        # again for four that were already accepted, and replacing them
        # with fresh attempts nobody asked for.
        if cfg.skip_done:
            already = approved_types(sku)
            keep = [x for x in item_types if x not in already]
            if len(keep) != len(item_types):
                say(f"{sku}: skipping {len(item_types) - len(keep)} already-approved "
                    f"image(s); {len(keep)} to make")
            item_types = keep
            if not item_types:
                return

        for image_type in item_types:
            if should_stop():
                if not stopped_early:
                    stopped_early = "stopped by request"
                return
            try:
                row = _do_one(runner, review, product, item, image_type, say)
            except CostCapReached as e:
                stopped_early = str(e)
                say(f"STOPPING: {e}")
                stop_flag.set()
                return
            except Exception as e:
                if is_out_of_credit(e):
                    # Out of credit is not a defect in this image, and
                    # every remaining one will fail the same way -- keep
                    # going and there are hundreds of identical errors
                    # and a report that hides the real reason.
                    stopped_early = (
                        "out of API credit — top up the provider and re-run. "
                        "Image generation (OpenAI) and image checking (Anthropic) bill "
                        "separately, so check which one: " + str(e)[:160]
                    )
                    say(f"STOPPING: {stopped_early}")
                    stop_flag.set()
                    return
                say(f"{sku}/{image_type}: ERROR {e}")
                say(traceback.format_exc(limit=3))
                row = _row(sku, item, image_type, "error", str(e)[:200])
            with rows_lock:
                runner.rows.append(row)

    workers, start_concurrency = resolve_workers(cfg, len(items), say)
    runner.limiter = AdaptiveLimiter(start_concurrency, ceiling=workers * 2)
    runner.say = say
    say(f"running {workers} product(s) at a time, "
        f"starting at {start_concurrency} API calls in flight "
        f"(adjusts itself if the provider pushes back)")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(handle, item): item for item in items}
        for fut in as_completed(futures):
            fut.result()
            done_count[0] += 1
            ident = futures[fut]["identifier"]
            _write_state(run_dir, cfg, done_count[0], len(items), runner, "running", ident)
            if progress_cb:
                progress_cb(done_count[0], len(items), ident)
            if should_stop() and not stopped_early:
                stopped_early = "stopped by request"

    elapsed = time.time() - runner.started
    _write_state(run_dir, cfg, len(items), len(items), runner, "done", None)
    manifest = _write_manifest(run_dir, runner)
    _write_report(run_dir, cfg, runner, elapsed, stopped_early)
    lim = runner.limiter
    say(f"done in {elapsed/60:.1f} min | {runner.api_calls} API calls | "
        f"~${runner.cost:.2f} | manifest {manifest}")
    if lim and lim.rate_limit_hits:
        say(f"hit the provider's rate limit {lim.rate_limit_hits} time(s); "
            f"settled at {lim.limit} calls in flight. "
            f"Changes: {'; '.join(lim.changes[-6:])}")
    log.close()

    if cfg.notify_email:
        sent, why = notify(cfg.notify_email, run_dir, cfg, runner, elapsed, stopped_early)
        print(f"notification: {'sent' if sent else 'not sent -- ' + why}", flush=True)
    return run_dir


def _failure_signature(result: dict | None) -> str:
    """Which checks failed, ignoring the wording. Two attempts with the
    same signature mean the same defect came back, not a bad roll."""
    if result is None:
        return ""
    bits = []
    if result.get("unit_count_correct") is False:
        bits.append("count")
    for key in ("missing_values", "incorrect_values", "fabrication_issues"):
        if result.get(key):
            bits.append(key)
    if result.get("arrows_correct") is False:
        bits.append("arrows")
    if result.get("label_text_legible") is False:
        bits.append("labels")
    bz = result.get("branding_zoom")
    if isinstance(bz, dict) and bz.get("incorrect_values"):
        bits.append("branding")
    if result.get("layout_issues"):
        bits.append("layout")
    return ",".join(sorted(bits))



def fix_instructions(result: dict | None) -> list[str]:
    """Turn a failed check into corrections to send with the next try.

    Until this existed a retry sent the byte-identical prompt again and
    hoped for a luckier roll -- the reasons the check gave were recorded
    for a human and then thrown away. Naming the actual defect costs
    nothing and is the difference between "try again" and "fix this".

    Deliberately concrete: the specific word that came out wrong, the
    count that was off, the thing that was invented. A vague "make it
    better" is worse than nothing.
    """
    if not result:
        return []
    out: list[str] = []
    for v in (result.get("layout_issues") or [])[:4]:
        # Measured on the pixels (e.g. a case cut off by the frame), so
        # stated as fact: "keep every unit wholly inside the frame".
        out.append(f"The last attempt had a layout problem — {v}. Keep every unit "
                   f"wholly inside the frame with a clear white margin on all sides.")
    if result.get("unit_count_correct") is False:
        n = result.get("unit_count_detected")
        out.append(f"The last attempt showed {n if n is not None else 'the wrong number of'} "
                   f"units. Show exactly the number asked for above — count them.")
    for v in (result.get("missing_values") or [])[:6]:
        out.append(f"The last attempt was missing this, and it must appear: {v}")
    for v in (result.get("incorrect_values") or [])[:6]:
        out.append(f"The last attempt got this wrong — {v}. Render it exactly as specified.")
    for v in (result.get("fabrication_issues") or [])[:6]:
        out.append(f"The last attempt invented something that is not on the real product "
                   f"— {v}. Leave it out entirely.")
    if result.get("arrows_correct") is False and result.get("arrow_notes"):
        out.append(f"The measurement arrows were wrong last time — "
                   f"{result['arrow_notes']}. Each arrow must run along the axis it "
                   f"measures, and none may be stacked end-to-end.")
    if result.get("label_text_legible") is False:
        note = result.get("label_text_notes") or "some of it could not be read"
        out.append(f"The text added by the last attempt was not legible — {note}. "
                   f"Render every label large, crisp and fully inside the frame.")
    if result.get("color_material_correct") is False:
        out.append("The last attempt got the product's color or material wrong. "
                   "Match the attached photo exactly.")
    bz = result.get("branding_zoom") or {}
    for v in (bz.get("incorrect_values") or [])[:4]:
        out.append(f"Printed text came out wrong last time — {v}. Reproduce the "
                   f"product's own printed wording exactly, letter for letter.")
    return out


def _remember_product(product: dict) -> None:
    """Write a minimal product_data entry for a live-resolved product.

    Only the facts the lookup actually returned -- title, brand, ASINs,
    item number, features, real measurements. Nothing curated is
    invented: the photo-axis dimensions dict, feature anchors and the
    per-product overlay switches still need a human, and their absence
    is what `_needs_curation` records.
    """
    sku = product.get("sku")
    if not sku:
        return
    path = ROOT / "product_data" / f"{sku}.json"
    if path.exists():
        return
    det = product.get("details", {}) or {}
    keep = {k: det[k] for k in
            ("brand", "amazon_asins", "item_number", "model_number", "category",
             "features", "real_dimensions", "description", "color", "weight_lbs")
            if det.get(k)}
    keep.setdefault("item_number", str(sku))
    keep["_needs_curation"] = ["dimensions", "feature anchors", "overlay_hero"]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"title": product.get("title", ""), "details": keep}, indent=2))
    except Exception:
        pass            # never let bookkeeping break a generation



def approved_types(sku: str) -> set:
    """Image types for this product that a human has already approved.

    Approved, not merely generated: a rejected or still-unreviewed
    attempt is exactly what a rerun should have another go at.
    """
    try:
        from pipeline.review import review
        return {r.image_type for r in review.load_records(sku)
                if r.status == "approved"}
    except Exception:
        return set()


def split_done(items: list, category: str, types: list) -> tuple[list, list]:
    """(still to do, already finished) for this category.

    A product counts as finished when every image type the run would
    make for it is already approved. A multipack product is judged on
    the pack sizes ITS row asks for, so adding a new size to the sheet
    correctly brings it back into scope.
    """
    todo, done = [], []
    for it in items:
        sku = resolve_sku_key(it.get("identifier", ""))
        if category == "multipack":
            sizes = it.get("pack_quantities") or []
            wanted = {f"multipack_{q}pack_clean" for q in sizes} or {"multipack"}
        else:
            wanted = set(types)
        have = approved_types(sku) if sku else set()
        (done if wanted and wanted <= have else todo).append(it)
    return todo, done


def resolve_sku_key(identifier: str) -> str:
    """The key review records are stored under for this identifier."""
    return str(identifier).strip()


def _do_one(runner: Runner, review, product: dict, item: dict, image_type: str, say) -> dict:
    sku = product["sku"]
    attempts_used, last_path, last_review = 0, None, None
    previous_signature = None
    # Per image, never carried into the next one.
    runner.force_representative = False

    for attempt in range(1, runner.cfg.attempts + 1):
        attempts_used = attempt
        qty_match = re.search(r"multipack_(\d+)pack", image_type)
        # What the check said was wrong with the attempt before, as
        # corrections. Empty on the first try, and on a drawn image,
        # which has no prompt to correct.
        img = runner.produce(
            product, image_type,
            pack_quantity=int(qty_match.group(1)) if qty_match else None,
            fix_notes=fix_instructions(last_review) if attempt > 1 else [],
        )
        if img is None:
            if runner.skip_reason:
                why = runner.skip_reason      # the specific answer beats the generic one
            elif image_type in OVERLAY_TYPES and runner.cfg.overlays == "ai" \
                    and not os.environ.get("OPENAI_API_KEY"):
                why = ("AI-generated overlays need an OPENAI_API_KEY — switch this image "
                       "type to 'Drawn here' to make it without one")
            else:
                why = f"no {runner.cfg.backend} implementation for this image type"
            return _row(sku, item, image_type, "skipped", why)

        out_dir = ROOT / "output" / sku / "candidates"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = out_dir / f"{image_type}_batch{attempt}_{stamp}.png"
        img.save(path)
        last_path = path
        # The same frame without the stamp, so the stamp can be changed
        # later for free. `restamp.py` reads these.
        if runner.prestamp_frame is not None:
            try:
                runner.prestamp_frame.save(
                    out_dir / f"{image_type}_batch{attempt}_{stamp}__prestamp.png")
                # What was drawn and where, so a reviewer's "move stamp"
                # (stamp_edit.py) can redraw it identically elsewhere.
                meta = getattr(runner._tl, "stamp_meta", None)
                if meta:
                    (out_dir / f"{image_type}_batch{attempt}_{stamp}__stamp.json"
                     ).write_text(json.dumps(meta, ensure_ascii=False))
            except Exception:
                pass            # a candidate must never be lost over this

        source = ("deterministic" if (image_type in OVERLAY_TYPES
                                      and runner.cfg.overlays == "builtin")
                  or (runner.cfg.backend == "builtin") else runner.cfg.backend)
        # Persist the product the first time we make anything for it.
        # Without this, a product resolved live from ProductHub leaves no
        # trace in product_data -- which is how 116 SKUs ended up with
        # generated images but no brand, no ASIN, and no row on the
        # dashboard at all.
        _remember_product(product)
        real_prompt = getattr(runner, "last_prompt", "") or ""
        review.record_generation(
            sku, image_type=image_type, source=source,
            prompt_text=(real_prompt or
                         f"drawn by this tool (no prompt) — backend="
                         f"{runner.cfg.backend}, attempt {attempt}"),
            file_path=str(path.relative_to(ROOT)),
            product_title=product.get("title", ""),
            # Carried onto the new record so the next regenerate can
            # build on it, and so any attempt can show what was asked.
            refinements=list(runner.cfg.refinements or []),
            batch_id=runner.run_dir.name,
            reference_path=_rel_to_root(runner.last_reference),
        )
        layout = list(getattr(runner, "layout_warnings", []) or [])
        notes = list(getattr(runner, "layout_notes", []) or [])
        for wmsg in layout + notes:
            say(f"{sku}/{image_type}: {wmsg}")
        last_review = runner.validate(product, image_type, img)
        if last_review is not None:
            review.set_ai_review(sku, str(path.relative_to(ROOT)), last_review)
        ok = passed(last_review)
        if layout and ok is not False:
            # A measured layout defect fails the image below whatever the
            # AI said, so it must also earn a retry. Before this the loop
            # broke on the AI's pass and a cropped image was never retried
            # (water 10-pack, 2026-10-23). The stored ai_review is left as
            # the AI wrote it; only the retry decision sees the layout.
            last_review = dict(last_review or {}, overall_passed=False,
                               layout_issues=layout)
            ok = False
        say(f"{sku}/{image_type} attempt {attempt}: "
            f"{'PASS' if ok else ('FAIL' if ok is False else 'not checked')}")
        if ok is not False:
            break

        # Retrying helps a defect that varies run to run (a prop landing
        # badly, an odd composition). It does nothing for one that's a
        # model capability limit -- a real run showed a regenerated
        # product's brand badge coming back wrong on every attempt, and
        # this project has repeatedly found that a defect appearing on
        # EVERY try is structural, not a bad roll.
        #
        # Since the next attempt now carries the specific corrections
        # (see fix_instructions), the same signature coming back twice
        # means it was TOLD what was wrong and did it anyway -- a much
        # stronger signal than two identical blind rolls were. A changed
        # signature still gets the full budget, because that means
        # something actually moved.
        # WRONG COUNT -> stop asking for the exact number, show a group
        # and badge it. Retrying the same ask is what produced the worst
        # possible result: a 10-pack rendered as three units with NO
        # badge, so the picture showed the wrong number and nothing
        # stated the right one. A representative group is robust because
        # the exact count stops mattering -- the picture is openly a
        # sample and the drawn badge carries the real number, so the
        # model's counting weakness leaves the critical path.
        #
        # Only for a real count failure, and only once. Anything else
        # keeps the normal retry, which is still the right answer for a
        # defect that varies run to run.
        if (image_type.startswith("multipack")
                and last_review and last_review.get("unit_count_correct") is False
                and not runner.force_representative
                # A composite cannot miscount, so a count failure on one
                # is the checker being wrong, not the image. Falling back
                # to a badge here would replace a correct picture with
                # the floating badge the reviewer rejected.
                and not runner._is_composited(image_type)
                # A product set to always show every unit (`show_all_up_to`,
                # e.g. loose scissors with no packaging) must never fall
                # back to a group plus sticker: the fallback replaced a
                # correct 15-pair grid with three pairs and a "15 PACK"
                # stamp, which the user ruled out (2026-10-24).
                and not (int((product.get("details") or {}).get("show_all_up_to") or 0)
                         >= int(qty_match.group(1)))
                # Nor a pack small enough to show in full (10 or fewer on
                # the AI path). a reviewer's review, 2026-11-04: the fallback put
                # a "5 PACK" sticker on 599037's picture of all 5 mats
                # (the counter read 3, twice, on five clear mats), and gave
                # 24588925 two laminators plus a sticker where she asked
                # for all 5. For these a failed count retries the full
                # picture, and a wrong one reaches the reviewer flagged.
                and int(qty_match.group(1)) > (_show_all_cap(runner.cfg.backend) or 0)
                and getattr(runner.cfg, "badge", "auto") != "never"):
            runner.force_representative = True
            say(f"{sku}/{image_type}: it keeps drawing the wrong number of units — "
                f"switching to a representative group with a '{qty_match.group(1)}-Pack' "
                f"badge, which does not depend on it counting")
            previous_signature = None
            continue

        signature = _failure_signature(last_review)
        if signature and signature == previous_signature:
            say(f"{sku}/{image_type}: same failure twice ({signature}) even after "
                f"being told what to fix — not retrying, this looks structural")
            break
        previous_signature = signature

    status = {True: "passed", False: "failed", None: "unchecked"}[passed(last_review)]
    note = (last_review or {}).get("summary", "")[:300]
    if layout:
        # A geometric finding is certain where the AI's is a judgement,
        # so it leads the note rather than being appended after it.
        note = "; ".join(layout) + (" | " + note if note else "")
        if status == "passed":
            status = "failed"
    if notes:
        # Worth telling someone, but not a defect -- an image that was
        # cropped in because the source was a wide shot is BETTER than
        # the uncropped one, not broken.
        note = (note + " | " if note else "") + "; ".join(notes)
    if status == "failed" and attempts_used < runner.cfg.attempts:
        note = "[same failure twice, stopped retrying] " + note
    return _row(sku, item, image_type, status, note,
                path=str(last_path.relative_to(ROOT)) if last_path else "",
                attempts=attempts_used)


def _row(sku, item, image_type, status, note, path="", attempts=0) -> dict:
    return {"sku": sku, "identifier": item.get("identifier", sku),
            "sheet": item.get("sheet", ""), "image_type": image_type,
            "status": status, "attempts": attempts, "path": path, "note": note}


# ------------------------------------------------------------- outputs

def _write_state(run_dir: Path, cfg: BatchConfig, done: int, total: int,
                 runner: Runner, phase: str, current: str | None) -> None:
    """Progress the app can poll without touching the run itself."""
    # Atomically, like the review records. `write_text` truncates first,
    # so the app polling this file every few seconds could catch it
    # empty or half-written -- which surfaces as the progress readout
    # blanking out or sticking, for no reason visible in the run itself.
    payload = json.dumps({
        "phase": phase, "done": done, "total": total, "current": current,
        "cost": round(runner.cost, 4), "api_calls": runner.api_calls,
        "images_done": len(runner.rows), "images_total": runner.images_total,
        "concurrency": getattr(runner.limiter, "limit", None),
        "rate_limit_hits": getattr(runner.limiter, "rate_limit_hits", 0),
        "elapsed_sec": round(time.time() - runner.started, 1),
        "config": asdict(cfg),
    }, indent=1)
    tmp = run_dir / f"state.json.{os.getpid()}.tmp"
    tmp.write_text(payload)
    os.replace(tmp, run_dir / "state.json")


def _write_manifest(run_dir: Path, runner: Runner) -> Path:
    """
    CSV, deliberately -- not a plain list of links in a .txt.

    A .txt of paths can only be read top to bottom. A CSV of
    sku / image_type / status / attempts / path / note opens in Excel,
    which is how this team already works, and can be sorted and filtered
    ("show me everything that failed", "show me this sheet's rows only")
    without anyone writing a script. The clickable version is report.html
    alongside it.
    """
    path = run_dir / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["sku", "identifier", "sheet", "image_type",
                                           "status", "attempts", "path", "note"])
        w.writeheader()
        w.writerows(runner.rows)
    return path


def _write_report(run_dir: Path, cfg: BatchConfig, runner: Runner,
                  elapsed: float, stopped_early: str | None) -> Path:
    rows = runner.rows
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    skus = len({r["sku"] for r in rows})

    def section(status, title, note):
        items = [r for r in rows if r["status"] == status]
        if not items:
            return ""
        def cell(r):
            if not r["path"]:
                return "&mdash;"
            return '<a href="../../{}">{}</a>'.format(r["path"], Path(r["path"]).name)

        li = "\n".join(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                r["sku"], r["image_type"], r["attempts"], cell(r), r["note"])
            for r in items)
        return (f"<h2>{title} ({len(items)})</h2><p class=note>{note}</p>"
                f"<table><tr><th>SKU<th>Image<th>Tries<th>File<th>Notes</tr>{li}</table>")

    html = f"""<!doctype html><meta charset=utf-8><title>Batch {run_dir.name}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%;margin:.5rem 0 2rem}}td,th{{border-bottom:1px solid #ddd;
padding:.4rem .6rem;text-align:left;font-size:13px;vertical-align:top}}
.k{{display:inline-block;margin-right:2rem}}.note{{color:#555;font-size:13px;margin:.2rem 0 .6rem}}
h2{{margin-top:2rem}}</style>
<h1>Batch run {run_dir.name}</h1>
<p><span class=k><b>{skus}</b> products</span><span class=k><b>{len(rows)}</b> images</span>
<span class=k><b>{elapsed/60:.1f}</b> min</span>
<span class=k><b>{runner.api_calls}</b> API calls</span>
<span class=k><b>~${runner.cost:.2f}</b> estimated</span></p>
<p class=note>Category {cfg.category} · backend {cfg.backend} · overlays {cfg.overlays} ·
up to {cfg.attempts} tries per image. Cost is an estimate from per-image rates, not a billed
figure — check the provider dashboard for the real number.</p>
{"<p><b>Run stopped early:</b> " + stopped_early + "</p>" if stopped_early else ""}
{section("failed", "Needs review — did not pass validation", "Kept deliberately. These are the ones worth a human eye first, and they are the raw material for working out what to fix.")}
{section("passed", "Passed validation", "Still candidates — nothing is promoted to a product's real image slot automatically.")}
{section("unchecked", "Generated but not validated", "Usually means no ANTHROPIC_API_KEY was set for the run.")}
{section("skipped", "Skipped", "No product found, no usable photo, or no implementation for that combination.")}
{section("error", "Errors", "")}
"""
    path = run_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


def notify(to: str, run_dir: Path, cfg: BatchConfig, runner: Runner,
           elapsed: float, stopped_early: str | None) -> tuple[bool, str]:
    """
    Email via SMTP when SMTP_HOST/SMTP_USER/SMTP_PASSWORD are configured.

    Always a best-effort extra, never the record of the run: the report
    and manifest are written to disk first and stand on their own, so a
    mail server that's down or unconfigured costs a notification, not
    the results.
    """
    host = os.environ.get("SMTP_HOST")
    if not host:
        return False, "SMTP_HOST not set (see .env.example)"
    msg = EmailMessage()
    msg["Subject"] = f"Image batch {run_dir.name} finished — {len(runner.rows)} images"
    msg["From"] = os.environ.get("SMTP_FROM", os.environ.get("SMTP_USER", "noreply@localhost"))
    msg["To"] = to
    counts: dict[str, int] = {}
    for r in runner.rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    msg.set_content(
        f"Batch {run_dir.name} finished.\n\n"
        f"{len({r['sku'] for r in runner.rows})} products, {len(runner.rows)} images, "
        f"{elapsed/60:.1f} minutes, {runner.api_calls} API calls, ~${runner.cost:.2f} estimated.\n"
        + "".join(f"  {k}: {v}\n" for k, v in sorted(counts.items()))
        + (f"\nStopped early: {stopped_early}\n" if stopped_early else "")
        + f"\nReport:   {run_dir / 'report.html'}\n"
        f"Manifest: {run_dir / 'manifest.csv'}\n\n"
        "Everything is also searchable in the Review Queue tab of the app.\n"
    )
    for attach in ("manifest.csv", "report.html"):
        p = run_dir / attach
        if p.exists():
            msg.add_attachment(p.read_bytes(), maintype="text",
                               subtype="csv" if attach.endswith("csv") else "html",
                               filename=attach)
    try:
        port = int(os.environ.get("SMTP_PORT", "587"))
        with smtplib.SMTP(host, port, timeout=30) as smtp:
            smtp.starttls()
            user, pw = os.environ.get("SMTP_USER"), os.environ.get("SMTP_PASSWORD")
            if user and pw:
                smtp.login(user, pw)
            smtp.send_message(msg)
        return True, ""
    except Exception as e:
        return False, str(e)


def estimate(cfg: BatchConfig, items: list[dict] | int) -> dict:
    """
    Up-front estimate of images, cost and time for a real run.

    Counts the images the run will ACTUALLY make, which for a multipack
    is not one per product: the sheet's pack column routinely lists
    several sizes, and a size at or above the product's own threshold
    gets a quantity-sticker variant too. An earlier version assumed one
    image per product and reported "122 products, 122 images" for a
    sheet that would really have produced several times that.

    Cost and time come back as a RANGE. The low end assumes every image
    passes first time; the high end assumes every one needs all its
    retries. Validation runs on each attempt, so it scales with retries
    too -- a failing image costs more than a passing one, which is
    exactly the case worth showing.
    """
    from pipeline.images import openai_backend
    n_products = items if isinstance(items, int) else len(items)

    if cfg.category == "lifestyle":
        images = n_products * len(LIFESTYLE_TYPES)
        scene_types = len(LIFESTYLE_TYPES) - len(OVERLAY_TYPES)
        ai_overlays = len(OVERLAY_TYPES) if cfg.overlays == "ai" else 0
        ai_scenes = 0 if cfg.backend == "builtin" else scene_types
        ai_images = n_products * (ai_overlays + ai_scenes)
    else:
        # One image per pack size. Without the real rows the best
        # available guess is one size per product, and it says so.
        if isinstance(items, int):
            per_product = 1
            images = n_products
        else:
            images = 0
            for it in items:
                sizes = it.get("pack_quantities") or list(cfg.pack_sizes) or [2]
                if cfg.max_pack_sizes:
                    sizes = sizes[:cfg.max_pack_sizes]
                # One image per pack size now: a size big enough to
                # need a quantity badge carries it on that same image
                # instead of in a second rollover file.
                images += len(sizes)
            per_product = images / n_products if n_products else 1
        # A multipack is composited whatever the backend says, so it
        # never costs a generation call -- only openai redraws it.
        ai_images = images if cfg.backend == "openai" else 0

    gen = {"openai": openai_backend.ESTIMATED_COST_PER_IMAGE.get(cfg.quality, 0.034),
           "composite": 0.055, "replicate": 0.055, "builtin": 0.0}[cfg.backend]
    validated = images if os.environ.get("ANTHROPIC_API_KEY") else 0

    # The zoomed text pass only runs on regenerated pixels, so a drawn
    # overlay is checked at a third of the price.
    cost_min = (ai_images * gen
                + validated * VALIDATION_COST_CHECK
                + ai_images * VALIDATION_COST_TEXT)
    cost_max = cost_min * max(1, cfg.attempts)
    # MEASURED 2026-10-06 by timing real calls: generation 24.8s, the
    # whole-image check 8.5s, the zoomed text pass 9.4s -- and confirmed
    # against real single-worker runs (2 images in 1.3 min = 39s each,
    # 1 image in 0.5 min).
    #
    # The previous figures (35 + 30 + 50 = 115s per fully-checked image)
    # came from a run predating the MAX_EDGE resize in ai_validate, which
    # cut a 4,404px hero from >10 MB to 0.09 MB per call. Validation got
    # roughly four times faster and nothing re-measured it, so every
    # estimate since then has overstated the time by about 2.6x.
    sec_min = ai_images * 25 + validated * 9 + ai_images * 10
    sec_max = sec_min * max(1, cfg.attempts)
    workers = (cfg.workers if isinstance(cfg.workers, int) and cfg.workers > 0
               else resolve_workers(cfg, n_products, lambda *_a: None)[0])
    return {
        "products": n_products, "images": images, "ai_images": ai_images,
        "images_per_product": images / n_products if n_products else 0,
        "cost_min": cost_min, "cost_max": cost_max,
        "hours_min": sec_min / 3600.0, "hours_max": sec_max / 3600.0,
        "hours_min_parallel": sec_min / 3600.0 / max(1, workers),
        "hours_max_parallel": sec_max / 3600.0 / max(1, workers),
        "workers": workers,
    }


def build_config(argv=None) -> BatchConfig:
    """Parse a command line into the config a run will actually use.

    Separated from `main` so the app can round-trip the command it is
    about to launch and check that every setting the form collected
    really survives -- three had been silently dropped from that
    command, and a setting the run is never told simply reverts to the
    default here with nothing said.
    """
    ap = _build_parser()
    a = ap.parse_args(argv)
    # "auto" -> openai for BOTH categories. Multipack briefly defaulted to
    # the composite after the creative team's 2026-10-21 review (it makes redrawn
    # iconography, wrong counts and uneven sizes impossible), and was
    # reverted the same day: the user judged the tiled identical boxes as
    # artificial and asked for the LLM again (re-confirmed 2026-10-23).
    # `--backend composite` stays available for a one-off.
    backend = a.backend
    if backend == "auto":
        # Reverted 2026-10-21: multipack defaults to AI again. The user
        # judged the composite's tiled identical boxes as artificial
        # and accepted AI's garbled fine print in exchange.
        backend = "openai"
    cfg = BatchConfig(sheet=a.sheet, category=a.category, backend=backend,
                      overlays=a.overlays, quality=a.quality, attempts=a.attempts,
                      limit=a.limit, offset=a.offset, cost_cap=a.cost_cap,
                      notify_email=a.notify_email,
                      id_column=a.id_column, sheet_name=a.sheet_name,
                      header_row=a.header_row,
                      skus=[s.strip() for s in a.skus.split(",") if s.strip()],
                      pack_sizes=[int(x) for x in re.findall(r"\d+", a.pack_sizes)] or [2],
                      workers=(int(a.workers) if str(a.workers).isdigit() else "auto"),
                      badge=a.badge,
                      max_pack_sizes=a.max_pack_sizes, skip_done=not a.no_skip_done,
                      cutout=a.cutout, stamp=a.stamp,
                      unit_cleanup=a.unit_cleanup)
    cfg._estimate_only = a.estimate_only
    cfg._parser = ap
    return cfg


def _build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--sheet", default="")
    ap.add_argument("--skus", default="", help="comma-separated, instead of a sheet")
    ap.add_argument("--no-skip-done", action="store_true",
                    help="redo products whose images are already approved "
                         "(by default they are skipped, so a rerun continues "
                         "a long list instead of starting it again)")
    # WHETHER to draw one at all, as against who draws it (--stamp).
    #
    # PROVEN 2026-10-19 rather than inferred: the "N Pack" rounded square
    # in Amazon's own listings is page chrome, not part of the seller's
    # image. Amazon's served main image for a real 24-pack (B08KGVG8TY,
    # 2487x2487 straight off its CDN) has a top-right corner measuring
    # 0.0045% non-white -- empty. The listing carries a parentAsin, so
    # the chip comes from the pack-size variation family.
    #
    # That makes it a per-DESTINATION choice, not a default:
    #   Amazon MAIN image  -> never. Amazon draws its own, so ours
    #       duplicates it, and Amazon's main-image rules prohibit added
    #       text or graphics anyway.
    #   Amazon secondary / rollover -> always. Added text is allowed
    #       there and nothing else states the count.
    #   Walmart / Target   -> always. Nothing renders one for you, so a
    #       representative group with no badge understates the pack.
    #
    # `auto` keeps the existing rule: badge exactly when a representative
    # group is shown, since a pack shown in full already states itself.
    ap.add_argument("--badge", choices=["auto", "never", "always"],
                    default="auto",
                    help="whether a representative multipack carries the "
                         "pack-count badge. Use 'never' for an Amazon MAIN "
                         "image (Amazon renders its own from the variation "
                         "family, and added text is prohibited there); "
                         "'always' for Walmart, Target or a rollover slot")
    ap.add_argument("--stamp", choices=["llm", "drawn"], default="drawn",
                    help="who draws the pack-count sticker on a representative "
                         "multipack. 'drawn' (default) renders it in Python: "
                         "exactly 17%% of frame width every run, a measured "
                         "corner, free and instant. 'llm' asks the image model "
                         "in a second edit call -- it blends the sticker in, but "
                         "it does not honor the size or placement it is asked "
                         "for: the prompt says 17%% and overlapping the packs, "
                         "and three real runs on 2026-10-13 came back at 20.4%%, "
                         "21.3%% and 21.7%%, all floating clear of the product, "
                         "with top margins of 14, 40 and 22px")
    ap.add_argument("--cutout", action="store_true",
                    help="composite path only: cut the product out with a learned "
                         "mask (BiRefNet) instead of pasting its whole photo "
                         "rectangle and painting a white zone around it")
    ap.add_argument("--max-pack-sizes", type=int, default=0,
                    help="only the first N pack sizes each sheet row lists (0 = all)")
    ap.add_argument("--pack-sizes", default="2",
                    help="multipack only, with --skus: comma-separated sizes, e.g. 2,3,6")
    ap.add_argument("--category", choices=["lifestyle", "multipack"], default="lifestyle")
    # DEFAULT CHANGED 2026-10-19, on 188 human verdicts from two offshore
    # reviewers on a real AI-generated multipack batch (2026-10-07):
    # 136 rejected, 72%. Their reasons, counted: small printed text
    # illegible 63, brand mark or logo wrong 61, color fill differs 53,
    # wrong unit count 27, wrong packaging form 26, text misspelled 9.
    # Every one of those is impossible on the composite path, which
    # pastes the real photographed pixels -- the text IS the photograph,
    # the logo IS the photograph, and the count is placed by code.
    #
    # This reverses the 2026-10-06 switch to the LLM, which was made
    # because of "a lot of issues with using composite". Those issues
    # were real and are all in this file's history -- halos, white
    # cards, prop clashes, lighting mismatch -- but every one of them is
    # about compositing onto a GENERATED SCENE. A multipack is product
    # on plain white: no scene, no props, no surface to reconcile, which
    # is the one case where compositing has none of those failure modes.
    #
    # openai remains available and is one flag away. Use it when the
    # composite genuinely cannot do the job (it cannot invent an angle
    # the reference photo does not show), and expect to check printed
    # text by eye -- the automated check does not catch it: on 57
    # matched product/pack/variant combinations from that same batch it
    # PASSED 26 the reviewers rejected, 46%, and failed none they
    # approved.
    ap.add_argument("--no-unit-cleanup", dest="unit_cleanup", action="store_false",
                    help="Do not redraw a unit photo to remove a loose "
                         "serving-suggestion sample before tiling it. The "
                         "sample then repeats once per unit.")
    ap.add_argument("--backend",
                    choices=["auto", "openai", "composite", "builtin", "replicate"],
                    default="auto",
                    help="composite keeps the real product photo (and is a superset of "
                         "builtin: identical for overlays and multipacks, and it can "
                         "also make background/in-use scenes); 'replicate' is an old "
                         "alias for it")
    ap.add_argument("--overlays", choices=["builtin", "ai"], default="builtin")
    ap.add_argument("--quality", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0,
                    help="skip this many of what is still to do first")
    ap.add_argument("--workers", default="auto",
                    help="products processed at the same time, or 'auto' to work it "
                         "out from this machine's CPUs and memory (images within a "
                         "product stay sequential either way)")
    ap.add_argument("--cost-cap", type=float, default=250.0)
    ap.add_argument("--notify-email", default=None)
    ap.add_argument("--id-column", default=None)
    ap.add_argument("--sheet-name", default=None)
    ap.add_argument("--header-row", type=int, default=None)
    ap.add_argument("--estimate-only", action="store_true")
    return ap


def main(argv=None) -> int:
    cfg = build_config(argv)
    ap = cfg._parser
    if not cfg.sheet and not cfg.skus:
        ap.error("give --sheet or --skus")
    _load_env()
    if cfg._estimate_only:
        items = cfg.skus or [r["identifier"] for r in load_sheet_skus(cfg)]
        items = items[cfg.offset:]
        if cfg.limit:
            items = items[:cfg.limit]
        rows = cfg.skus and [{"identifier": x, "pack_quantities": list(cfg.pack_sizes)}
                             for x in items] or load_sheet_skus(cfg)
        rows = rows[cfg.offset:]
        if cfg.limit:
            rows = rows[:cfg.limit]
        print(json.dumps(estimate(cfg, rows), indent=1))
        return 0
    run_batch(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
