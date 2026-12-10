"""
Re-check images that were already generated, against the current rules.

Rules and code both moved after a lot of these were made: the brand
accent color is now pinned in brand_rules.md, and a depth line is no
longer drawn for a product whose measurements were derived rather than
curated. Images made before those changes still have the old behavior
baked into their pixels. This finds them.

    python revalidate.py                      # free checks, report only
    python revalidate.py --scope promoted     # just the live images
    python revalidate.py --ai                 # add the paid AI pass
    python revalidate.py --apply              # actually reject the failures

Free checks run always; the AI pass costs real money and is opt-in,
priced before it runs. NOTHING is written without --apply, and even
then only the review status changes -- no image file is touched, and a
record already rejected is left alone.

What each check can and cannot do:

* brand_accent   MEASURED. Counts pixels that are the exact brand
                 accent. A drawn overlay is full of them (0.0007-0.013
                 of the frame across every real one); an AI-drawn
                 overlay has 10-100x fewer (0.00002-0.00007) because it
                 approximates the color rather than using it. Clean
                 separation, so the cutoff sits in the gap.
* no_callouts    MEASURED. An overlay with essentially no accent pixels
                 at all has no arrows or callouts drawn -- the "I got
                 back a plain photo" failure.
* phantom_depth  METADATA, certain. A dimensions image for a product
                 whose dimensions are derived, made before the fix that
                 stops a depth LINE being drawn along an edge nothing
                 has confirmed is visible.
* floating       AI ONLY. Whether a product sits believably on its
                 surface is a judgement, not a measurement. The
                 deterministic `validate_composite_image` shadow checks
                 exist but have documented false positives (they failed
                 3 of 4 images that were accepted by eye), so they are
                 reported as notes and never reject on their own.
* font type      AI ONLY, and weakly. Typeface character can be
                 described but not verified against a brand guide this
                 project does not have. Reported, never auto-rejected.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))

OVERLAY_TYPES = ("dimensions", "features", "scale")
LIFESTYLE_TYPES = ("background_setting", "in_use")

# The gap between drawn (>=0.0007) and AI-approximated (<=0.00007) is
# wide; this sits in it, 3x clear on both sides.
ACCENT_MIN = 0.0002
ACCENT_ABSENT = 0.00002
ACCENT_TOL = 14          # RGB distance still counted as "the brand red"

# The commit that stopped a derived dimensions dict drawing a depth
# line. Anything made before this had no chance of being right.
#
# IN UTC, because `GenerationRecord.created_at` is UTC-aware ISO. The
# first version of this constant was local time, so the string compare
# against "...T20:04:45+00:00" was false for records made hours AFTER
# the fix and the check silently never fired -- a no-op that looked
# like a pass.
DEPTH_FIX_AT = "2026-09-22T22:45:00+00:00"

# brand_rules.md's prompt prefix used to be a HEADING plus markdown
# bullet lists. Image models draw what looks like a document, and a real
# generation came back as an infographic OF THE RULES -- a gray banner
# reading "RULES THAT OVERRIDE ANYNYTHING BELOW" over a garbled bulleted
# list, with the product shrunk into the middle. Every AI-generated
# image made in this window carried that block in its prompt, so each is
# suspect; the ones that rendered it are unusable.
RULES_PROMPT_FROM = "2026-09-22T19:00:00+00:00"
RULES_PROMPT_FIXED = "2026-09-23T23:10:00+00:00"



class _Standin:
    """A live file with no review record behind it -- checkable, but
    there is nothing to set a status on, so it is reported only."""

    def __init__(self, sku: str, path: Path, rel: str):
        self.sku = sku
        self.file_path = rel
        self.image_type = path.stem.split("_", 1)[-1]
        self.created_at = datetime.fromtimestamp(
            path.stat().st_mtime, timezone.utc).isoformat()
        self.status = "promoted (no review record)"
        self.product_title = ""
        self.source = "unknown"


def _load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def accent_fraction(path: Path, accent=(200, 30, 30)) -> float:
    """Share of the frame that is the exact brand accent color."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((700, 700), Image.LANCZOS)
    a = np.asarray(im).astype(int)
    d = np.linalg.norm(a - np.array(accent), axis=-1)
    return float((d <= ACCENT_TOL).mean())



def product_share(path: Path) -> float:
    """How much of an overlay image the PHOTO occupies, 0-1.

    Excludes reddish pixels, which is the whole trick: measured without
    that, the callouts and their anti-aliased edges count as product and
    the broken image scores 0.878 against 0.817-0.932 for good ones --
    no separation at all. Excluding red gives 0.127 against 0.412-0.848,
    with the cutoff in a wide gap.
    """
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return 0.0
    im.thumbnail((600, 600), Image.LANCZOS)
    a = np.asarray(im).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    prod = (a.min(axis=-1) < 225) & ~((r > g + 22) & (r > b + 22))
    if prod.sum() < 50:
        return 0.0
    ys, xs = np.where(prod)
    return max(xs.max() - xs.min(), ys.max() - ys.min()) / max(im.size)


def _kind(image_type: str) -> str:
    t = image_type.lower()
    if any(k in t for k in OVERLAY_TYPES):
        return "overlay"
    if any(k in t for k in LIFESTYLE_TYPES):
        return "lifestyle"
    if "multipack" in t:
        return "multipack"
    return "other"


def free_checks(rec, details: dict, accent=(200, 30, 30)) -> list[str]:
    """Reasons this image fails, measured. Empty list = nothing found."""
    path = ROOT / rec.file_path
    if not path.exists():
        return ["the image file is missing"]
    fails: list[str] = []
    kind = _kind(rec.image_type)

    if kind == "overlay":
        frac = accent_fraction(path, accent)
        if frac < ACCENT_ABSENT:
            fails.append("no measurement arrows or callouts are drawn on it at all")
        elif frac < ACCENT_MIN:
            fails.append(
                f"the callout color is not the brand accent "
                f"(only {frac * 100:.3f}% of the frame is exactly it) — an "
                f"approximated red, so it is an AI-drawn overlay rather than "
                f"the exact drawn one")

    # COMPOSITION. Added because the content checks provably are not
    # enough: a dimensions image whose product was a speck and whose
    # labels dwarfed it passed every one of them ("all three
    # measurements present", "arrows properly oriented"), because each
    # asked what the image CONTAINS, never whether it is usable.
    if kind == "overlay":
        w, h = Image.open(path).size
        ar = w / max(1, h)
        if ar < 0.35 or ar > 2.9:
            fails.append(
                f"the image is {w}x{h} — an unusable shape ({ar:.2f}:1). The text "
                f"column collapsed, so the layout ran away vertically")
        share = product_share(path)
        if share and share < 0.25:
            fails.append(
                f"the product spans only {share:.0%} of the image — it is a speck "
                f"beside its own labels, whatever the numbers say")

    # Generated while the prompt was injecting a rules DOCUMENT into the
    # image. Metadata, not pixels: we cannot tell from the file alone
    # which ones rendered it, but they were all asked the wrong thing.
    if (RULES_PROMPT_FROM < rec.created_at < RULES_PROMPT_FIXED
            and str(getattr(rec, "source", "")).startswith(("openai", "composite"))
            and _kind(rec.image_type) in ("lifestyle", "multipack", "overlay")):
        fails.append(
            "made while a prompt bug was feeding the brand rules into the image "
            "as a document — several came back as an infographic of the rules "
            "instead of a product photo. Regenerate it")

    if "dimensions" in rec.image_type.lower():
        try:
            from pipeline.images import batch_runner
            derived = batch_runner.dimensions_are_derived(details)
        except Exception:
            derived = False
        if derived and "has_depth_face" not in details:
            dims = details.get("dimensions") or {}
            try:
                from pipeline.images import batch_runner
                dims = batch_runner._effective_dimensions(rec.sku, details)
            except Exception:
                pass
            if dims.get("width") and dims.get("length") \
                    and rec.created_at < DEPTH_FIX_AT:
                fails.append(
                    "the depth line is drawn along an edge nothing confirmed is "
                    "visible — this product's measurements were derived, not "
                    "curated (made before that was fixed)")
    return fails


def ai_checks(rec, details: dict, product_title: str,
              runs: int = 1) -> tuple[list[str], str]:
    """Judgement-based reasons, for images where pixels cannot answer.

    `runs` > 1 because this check is NOT deterministic, and that was
    measured here rather than assumed: a letter-tray in_use image whose
    product plainly floats above the desk on a hard white rectangle --
    confirmed by looking at it -- was reported as "floating/levitating
    above the desk surface with no visible support" on one run and as
    matching the reference on the next. A miss is the expensive
    direction (a broken image ships), a repeat is cheap, so anything
    flagged on ANY run counts.
    """
    from pipeline.images import ai_validate, batch_runner
    path = ROOT / rec.file_path
    product = batch_runner.resolve_product(rec.sku)
    ref = None
    if product:
        rp = product.get("hero_path") or product.get("photo")
        if rp and Path(rp).exists():
            ref = Image.open(rp).convert("RGB")
    # The zoomed text pass, for images whose product pixels were
    # REGENERATED. It is the only check that reliably reads printed
    # text -- the whole-image one is recorded in ai_validate's own
    # docstring as carrying no information at any text size -- and
    # garbled branding is exactly what a regenerated multipack gets
    # wrong ("BEAYC" for HEAVY, "Bult for Evseragy Meatls"). Skipped
    # for composited images, whose pixels are the real photograph and
    # so cannot be misspelled.
    regenerated = str(getattr(rec, "source", "")).startswith("openai")
    hard_all, soft_all = [], []
    if regenerated and ref is not None:
        try:
            z = ai_validate.review_branding_zoom(
                ref, Image.open(path).convert("RGB"),
                product_title=product_title or rec.sku,
                expected_brand=(details.get("brand") or None))
            for v in (z.get("incorrect_values") or []):
                hard_all.append(f"printed text is wrong: {v}")
        except Exception:
            pass
    for _ in range(max(1, runs)):
        result = ai_validate.review_image(
            ref, Image.open(path).convert("RGB"),
            product_title=product_title or rec.sku,
            extra_checks=ai_validate.checks_for_image_type(rec.image_type),
        )
        h, s = _split(result)
        hard_all += [x for x in h if x not in hard_all]
        soft_all += [x for x in s if x not in soft_all]
    return hard_all, "; ".join(soft_all)


def _split(result: dict) -> tuple[list[str], list[str]]:
    # Hard vs soft, because the first run showed the difference matters.
    # `fabrication_issues` is where the real guideline breaches land --
    # a hand in frame, a product floating above the surface, an invented
    # second product. `missing_values` on a lifestyle image is usually
    # "the brand name is not visible", which for a scene where the
    # product sits small or angled is normal, not a defect; and
    # `incorrect_values` there leans on the branding read that this
    # project has measured as unreliable at small sizes. Rejecting on
    # those would have thrown out 10 good images out of 13.
    hard = [str(v) for v in (result.get("fabrication_issues") or [])]
    soft = [str(v) for v in (result.get("missing_values") or [])]
    soft += [str(v) for v in (result.get("incorrect_values") or [])]
    if result.get("overall_passed") is False and not hard and not soft \
            and result.get("summary"):
        soft.append(result["summary"])
    return hard, soft


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--scope", choices=["promoted", "pending", "all"],
                    default="pending",
                    help="promoted: only images live in a product's real slot. "
                         "pending: everything awaiting review (default). "
                         "all: every record, including already-approved.")
    ap.add_argument("--ai", action="store_true",
                    help="also run the paid AI pass (floating products, "
                         "arrow correctness, typeface)")
    ap.add_argument("--apply", action="store_true",
                    help="actually reject what fails (default is report only)")
    ap.add_argument("--ai-runs", type=int, default=2,
                    help="how many times to ask the AI per image (default 2). "
                         "The check is not deterministic -- a real floating "
                         "product was caught on one run and missed on the next "
                         "-- so anything flagged on ANY run counts.")
    ap.add_argument("--types", nargs="+",
                    choices=["overlay", "lifestyle", "multipack", "other"],
                    help="only these kinds of image (e.g. --types lifestyle)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    _load_env()

    from pipeline.app import load_all_products  # noqa: PLC0415
    from pipeline.review import review
    from pipeline.shared import brand_rules

    products = load_all_products()
    all_records = review.load_all_records()
    rows = []
    if a.scope == "promoted":
        # The live numbered files, straight off disk rather than via the
        # records: an image put into a product's slot by Approve was
        # COPIED there, so no record points at that path. Checking the
        # records alone found 2 of them. A record is still matched where
        # one exists, so --apply can act; the rest are report-only, and
        # said to be.
        for f in sorted(ROOT.glob("output/*/[1-8]_*.png")):
            sku = f.parent.name
            rel = str(f.relative_to(ROOT))
            rec = next((r for r in all_records.get(sku, []) if r.file_path == rel), None)
            rows.append((sku, rec or _Standin(sku, f, rel)))
    else:
        for sku, recs in all_records.items():
            for r in recs:
                if a.scope == "pending" and r.status != "pending":
                    continue
                rows.append((sku, r))
    if a.types:
        rows = [(s, r) for s, r in rows if _kind(r.image_type) in a.types]
    if a.limit:
        rows = rows[:a.limit]

    if a.ai:
        from pipeline.images import ai_validate
        chk, _ = ai_validate.cost_per_image()
        n = sum(1 for _s, r in rows if _kind(r.image_type) in ("lifestyle", "multipack"))
        print(f"AI pass: {n} image(s) x {a.ai_runs} run(s) x ${chk:.4f} "
              f"≈ ${n * chk * a.ai_runs:.2f}\n")

    # Products resolved live during a batch are never written to
    # product_data, so `products` has nothing for them -- and every
    # details-dependent check (phantom depth, the brand accent) silently
    # did nothing for exactly the un-curated products that need them
    # most. Resolve the same way the generator does, cached per sku.
    _resolved: dict = {}

    def _details(sku: str) -> dict:
        if sku in products:
            return products[sku]
        if sku not in _resolved:
            try:
                from pipeline.images import batch_runner
                p = batch_runner.resolve_product(sku)
                _resolved[sku] = (p or {}).get("details", {}) or {}
            except Exception:
                _resolved[sku] = {}
        return _resolved[sku]

    findings, notes, checked = [], [], 0
    for sku, r in rows:
        details = _details(sku)
        accent = brand_rules.accent_rgb(details.get("brand"))
        try:
            fails = free_checks(r, details, accent)
        except Exception as e:
            fails = [f"could not be checked: {e}"]
        if a.ai and not fails and _kind(r.image_type) in ("lifestyle", "multipack"):
            try:
                more, soft = ai_checks(r, details, r.product_title, a.ai_runs)
                fails += more
                if soft and not more:
                    notes.append((sku, r, soft))
            except Exception as e:
                print(f"  (AI check failed for {sku}/{r.image_type}: {str(e)[:90]})")
        checked += 1
        if fails:
            findings.append((sku, r, fails))
            print(f"  ✗ {sku:22s} {r.image_type:26s} {fails[0][:74]}")

    print(f"\nchecked {checked}, found {len(findings)} that fail the current rules")
    if notes:
        print(f"{len(notes)} more have softer observations (usually branding not "
              f"visible in a scene) — listed in the report, NOT rejected:")
        for sku, r, s in notes[:8]:
            print(f"  · {sku:20s} {r.image_type:22s} {s[:66]}")

    out = ROOT / f"revalidation_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sku", "product", "image_type", "created_at", "file", "reasons"])
        for sku, r, fails in findings:
            w.writerow([sku, r.product_title, r.image_type, r.created_at,
                        r.file_path, "REJECT: " + " | ".join(fails)])
        for sku, r, s in notes:
            w.writerow([sku, r.product_title, r.image_type, r.created_at,
                        r.file_path, "note only: " + s])
    print(f"report: {out.name}")

    if not a.apply:
        print("\nReport only — nothing was changed. Add --apply to reject these.")
        return 0

    done = skipped_nr = 0
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for sku, r, fails in findings:
        note = f"Auto-rejected on revalidation {stamp}: " + "; ".join(fails)
        if isinstance(r, _Standin):
            skipped_nr += 1
            continue
        try:
            review.set_feedback(sku, r.file_path, status="rejected", feedback=note)
            done += 1
        except Exception as e:
            print(f"  could not update {sku}/{r.image_type}: {e}")
    print(f"\nrejected {done} image(s), each with the reason recorded.")
    if skipped_nr:
        print(f"{skipped_nr} live file(s) have no review record to reject — "
              f"listed in the report, fix or regenerate them directly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
