"""
Per-product manifest: the foundational data structure the multi-product
intake scenarios (grouping a batch of images, scraping Northwind.com,
pulling from DAM) all need underneath them -- a consistent place to say
"these N images belong to SKU X, and image Y is a hero_unopened shot
from source Z." Without this, each intake path (manual upload, scrape,
DAM) would invent its own bookkeeping for the same underlying question:
which images go with which product, and which of several candidate
images for a given type is the one to actually use.

This module only tracks WHAT an image is and WHERE it came from (a file
path/URI plus metadata) -- not pixel data -- so a manifest can be built
from a DAM export or a scrape result and serialized to/from JSON without
embedding binary blobs. `ProductManifest.to_product_input()` is the
bridge into the existing pipeline: it resolves the manifest down to the
two real hero photos `run_pipeline()` already expects, so nothing about
pipeline.py/overlays.py/backend.py needs to change to consume manifests.

Deliberately NOT built yet (left for later, once this shape is proven
out): the actual grouping/clustering logic for an unlabeled image batch,
the Northwind.com scraper, and the DAM client -- this module only defines
the shape those will all populate.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum

from PIL import Image, ImageChops

from pipeline.images.validate import validate_hero_image


class ImageType(str, Enum):
    HERO_UNOPENED = "hero_unopened"
    HERO_OPENED = "hero_opened"
    BACKGROUND_SETTING = "background_setting"
    DIMENSIONS = "dimensions"
    FEATURES = "features"
    IN_USE = "in_use"
    SCALE_COMPARISON = "scale_comparison"
    PACKAGING = "packaging"    # real packaging/box shot -- not one of the 7 generated types
    UNKNOWN = "unknown"        # not yet classified -- needs triage before use


# The 2 real photos this pipeline needs to have been actually photographed
# (everything else can be generated/derived from these) -- used by
# `missing_required_types` to answer "is this product ready to run through
# run_pipeline yet?"
REQUIRED_SOURCE_TYPES = (ImageType.HERO_UNOPENED, ImageType.HERO_OPENED)


class ImageSource(str, Enum):
    MANUAL_UPLOAD = "manual_upload"
    DAM = "dam"
    SCRAPE = "scrape"
    GENERATED = "generated"    # produced by this pipeline itself (backend.py / overlays.py)


@dataclass
class ImageAsset:
    """
    One physical image, wherever it came from. `path` is a local file
    path (or cached-download location for a scrape/DAM pull) -- pixel
    data lives on disk, not in this record, so manifests stay small and
    JSON-serializable.
    """
    path: str
    image_type: ImageType
    source: ImageSource
    source_ref: str | None = None       # DAM asset id, scraped page/image URL, etc.
    captured_at: datetime | None = None  # upload/capture timestamp, if known
    # Explicit override for when the source's own "current/approved" flag
    # disagrees with recency -- a DAM's most-recently-uploaded image isn't
    # always the one to use (a newer upload can have been rejected or
    # superseded), so this takes priority over `captured_at` in
    # `ProductManifest.latest_of_type`.
    is_latest: bool = True
    validation: dict | None = None      # set by validate.py -- {"passed": bool, "checks": {...}}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["image_type"] = self.image_type.value
        d["source"] = self.source.value
        d["captured_at"] = self.captured_at.isoformat() if self.captured_at else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> ImageAsset:
        d = dict(d)
        d["image_type"] = ImageType(d["image_type"])
        d["source"] = ImageSource(d["source"])
        if d.get("captured_at"):
            d["captured_at"] = datetime.fromisoformat(d["captured_at"])
        return cls(**d)


@dataclass
class ProductManifest:
    sku: str
    title: str
    details: dict                          # category, dimensions, features -- same shape ProductInput.details already uses
    images: list[ImageAsset] = field(default_factory=list)

    def images_of_type(self, image_type: ImageType) -> list[ImageAsset]:
        return [img for img in self.images if img.image_type == image_type]

    def latest_of_type(self, image_type: ImageType) -> ImageAsset | None:
        """
        Resolves multiple candidate images of the same type down to one --
        the scenario this exists for is a DAM export containing several
        images of the same type from different points in time (or a
        scrape turning up more than one photo per product angle).

        Prefers images with `is_latest=True` (the source's own
        "current/approved" designation) over raw recency by
        `captured_at`, since those can disagree -- then breaks ties by
        the most recent `captured_at` among that preferred set. Returns
        None if this product has no image of the requested type at all.
        """
        candidates = self.images_of_type(image_type)
        if not candidates:
            return None
        flagged = [img for img in candidates if img.is_latest]
        pool = flagged or candidates
        dated = [img for img in pool if img.captured_at is not None]
        if dated:
            return max(dated, key=lambda img: img.captured_at)
        return pool[0]

    def missing_required_types(self) -> list[ImageType]:
        """Which of the 2 real hero photos this product doesn't have yet -- run_pipeline can't proceed without both."""
        return [t for t in REQUIRED_SOURCE_TYPES if not self.images_of_type(t)]

    def to_product_input(self):
        """
        Bridges a manifest down to the ProductInput pipeline.py's
        run_pipeline() already expects -- resolves each required type to
        its latest_of_type() image and opens it with PIL. Raises if the
        unopened hero (the one truly required photo) is missing; a
        missing opened hero is allowed, matching run_pipeline's existing
        fallback-to-unopened behavior.
        """
        from pipeline.images.orchestrator import ProductInput

        unopened = self.latest_of_type(ImageType.HERO_UNOPENED)
        if unopened is None:
            raise ValueError(f"SKU {self.sku!r} has no hero_unopened image -- cannot build a ProductInput")
        opened = self.latest_of_type(ImageType.HERO_OPENED)

        return ProductInput(
            title=self.title,
            details=self.details,
            hero_unopened=Image.open(unopened.path).convert("RGB"),
            hero_opened=Image.open(opened.path).convert("RGB") if opened is not None else None,
        )

    def to_dict(self) -> dict:
        return {
            "sku": self.sku,
            "title": self.title,
            "details": self.details,
            "images": [img.to_dict() for img in self.images],
        }

    @classmethod
    def from_dict(cls, d: dict) -> ProductManifest:
        return cls(
            sku=d["sku"],
            title=d["title"],
            details=d["details"],
            images=[ImageAsset.from_dict(img) for img in d.get("images", [])],
        )


IMAGE_EXTENSIONS = (".avif", ".png", ".jpg", ".jpeg", ".webp")

# Filename-substring -> ImageType, checked in order against each file's
# lowercased stem. Order matters where one keyword could be a substring
# of another context (none currently overlap, but keep specific/rare
# keywords like "scale"/"comparison" before generic ones if that changes).
_FILENAME_TYPE_HINTS: list[tuple[str, ImageType]] = [
    ("hero_unopened", ImageType.HERO_UNOPENED),
    ("hero_opened", ImageType.HERO_OPENED),
    ("background", ImageType.BACKGROUND_SETTING),
    ("setting", ImageType.BACKGROUND_SETTING),
    ("dimension", ImageType.DIMENSIONS),
    ("feature", ImageType.FEATURES),
    ("in_use", ImageType.IN_USE),
    ("inuse", ImageType.IN_USE),
    ("usage", ImageType.IN_USE),
    ("scale", ImageType.SCALE_COMPARISON),
    ("comparison", ImageType.SCALE_COMPARISON),
    ("packaging", ImageType.PACKAGING),
    ("box", ImageType.PACKAGING),
]


def _classify_by_filename(stem: str) -> ImageType:
    lowered = stem.lower()
    for keyword, image_type in _FILENAME_TYPE_HINTS:
        if keyword in lowered:
            return image_type
    return ImageType.UNKNOWN


def _run_hero_validation(path: str, filename: str, warnings: list[str]) -> dict:
    """
    Runs validate.py's real quality gate on a hero photo and returns a
    plain dict for ImageAsset.validation (JSON-serializable, unlike
    ValidationResult itself) -- also appends a warning if it fails, so a
    bad source photo surfaces in the same place an unclassifiable
    filename or a duplicate hero_opened already does, rather than only
    being caught later when run_pipeline() itself raises.
    """
    with Image.open(path) as img:
        result = validate_hero_image(img.convert("RGB"))
    if not result.passed:
        failing = [name for name, (ok, _) in result.checks.items() if not ok]
        warnings.append(f"{filename!r} failed validation checks: {', '.join(failing)}")
    return {
        "passed": result.passed,
        "checks": {name: {"passed": ok, "detail": detail} for name, (ok, detail) in result.checks.items()},
    }


def build_manifest_from_folder(sku: str, title: str, details: dict, *, root: str = "images") -> tuple[ProductManifest, list[str]]:
    """
    Scans `<root>/<sku>/` for image files and classifies each one by
    filename convention into an ImageAsset, returning a ProductManifest
    plus a list of human-readable warnings for anything that needs
    attention (a file that couldn't be confidently classified, or a
    hero_opened that turned out to be pixel-identical to hero_unopened --
    a copy/paste mistake, not a genuine second angle, per the
    hero-duplicate check this project has relied on since early testing).

    This is intentionally the SIMPLE intake case: it assumes the
    folder-per-SKU structure has already solved "which images belong to
    which product" -- that's what the folder itself encodes -- so this
    only classifies each file's TYPE within one already-known SKU's
    folder. The harder case (a genuinely unlabeled batch spanning many
    products, no folder structure at all) needs real grouping logic
    (metadata matching or visual-similarity clustering) and is
    deliberately not attempted here -- see this module's docstring.

    Source is always ImageSource.MANUAL_UPLOAD here, since this reads
    whatever a human dropped into the folder -- a future DAM/scrape
    loader would build ProductManifest the same way but tag
    ImageSource.DAM / ImageSource.SCRAPE instead, with real
    source_ref/captured_at metadata from that system rather than the
    filesystem.
    """
    manifest = ProductManifest(sku=sku, title=title, details=details)
    warnings: list[str] = []

    sku_dir = os.path.join(root, sku)
    if not os.path.isdir(sku_dir):
        warnings.append(f"no folder found at {sku_dir!r} -- manifest has zero images")
        return manifest, warnings

    unopened_path: str | None = None
    opened_candidate: tuple[str, str] | None = None  # (path, filename), held back until dup-checked

    for filename in sorted(os.listdir(sku_dir)):
        stem, ext = os.path.splitext(filename)
        if ext.lower() not in IMAGE_EXTENSIONS:
            continue
        path = os.path.join(sku_dir, filename)
        image_type = _classify_by_filename(stem)

        if image_type is ImageType.UNKNOWN:
            warnings.append(f"{filename!r} didn't match any known naming convention -- classified as unknown, needs manual triage")
        if image_type is ImageType.HERO_OPENED:
            # Held back rather than added immediately -- still needs the
            # duplicate check below, once unopened_path is known (files
            # are processed in sorted-filename order, so hero_opened
            # could be seen before hero_unopened).
            opened_candidate = (path, filename)
            continue

        validation = None
        if image_type is ImageType.HERO_UNOPENED:
            unopened_path = path
            validation = _run_hero_validation(path, filename, warnings)

        manifest.images.append(ImageAsset(path=path, image_type=image_type, source=ImageSource.MANUAL_UPLOAD, validation=validation))

    if opened_candidate is not None:
        opened_path, opened_filename = opened_candidate
        is_duplicate = False
        if unopened_path is not None:
            try:
                with Image.open(unopened_path) as u, Image.open(opened_path) as o:
                    u, o = u.convert("RGB"), o.convert("RGB")
                    is_duplicate = u.size == o.size and ImageChops.difference(u, o).getbbox() is None
            except Exception as exc:
                warnings.append(f"couldn't compare {opened_filename!r} against hero_unopened for duplicate detection: {exc}")
        if is_duplicate:
            warnings.append(
                f"{opened_filename!r} is pixel-identical to hero_unopened -- treating as no genuine "
                f"'opened' photo (matches this project's existing hero-duplicate handling)"
            )
        else:
            validation = _run_hero_validation(opened_path, opened_filename, warnings)
            manifest.images.append(ImageAsset(path=opened_path, image_type=ImageType.HERO_OPENED, source=ImageSource.MANUAL_UPLOAD, validation=validation))

    for missing in manifest.missing_required_types():
        if missing is ImageType.HERO_UNOPENED:
            warnings.append("no hero_unopened image found -- run_pipeline cannot proceed without one")

    return manifest, warnings
