"""
Amazon A+ Content -- "Standard Image and Text" module generator (MVP scope).

Scoped 2026-09-03 after researching A+ Content's real module catalog
(module types, image dimensions, character limits -- see CLAUDE.md for
the full comparison against this pipeline's existing capabilities).
**Confidence caveat, same as this project's other Amazon-rules
constants**: sourced from current seller-guide roundups, not Amazon's
own Seller Central docs directly -- the 300x300/350-char figures below
should be re-verified against Seller Central before a real submission.

Deliberately scoped to ONE module type, not all of them: "Standard
Image and Text" (one square-ish image + a short text block), the type
found during scoping to be nearly free given what this pipeline
already produces -- an existing lifestyle image (background_setting/
in_use) cropped to spec, and short marketing copy generated the same
way amazon_title_generator.py already generates bullets. Three other
module types were found and deliberately NOT attempted here, since
each needs something this project doesn't have yet: a feature-icon
grid module needs isolated per-feature product shots with no baked-in
overlay text (this pipeline's existing `features` overlay bakes
callout text directly onto the hero photo -- the wrong shape for A+'s
own separate text field); a full-width banner module needs a genuinely
new landscape image crop/generation; a comparison-chart module needs a
multi-product "variant family" data model this project's `product_data/`
doesn't have at all (e.g. the two scissors color variants aren't linked
to each other). Revisit those only once this MVP module is validated.

Not wired into pipeline.py/generate_scenes.py -- a separate, standalone
stage consuming this pipeline's existing outputs, matching amazon_
listing.py's own "separate stage, not a rewrite" design.
"""
from __future__ import annotations

import json
import os
import re

import anthropic
from PIL import Image

from pipeline.copy.amazon_title_generator import _BANNED_MARKETING_WORDS, MODEL, _check_banned_language
from pipeline.shared import claude_call

# --- Standard Image and Text module spec ----------------------------------
# MEDIUM CONFIDENCE, researched 2026-09-03 (see module docstring above).
APLUS_IMAGE_TEXT_IMAGE_SIZE = (300, 300)
APLUS_IMAGE_TEXT_MAX_CHARS = 350

# --- Full-width banner/header module spec ----------------------------------
# MEDIUM CONFIDENCE, same 2026-09-03 research pass.
APLUS_BANNER_IMAGE_SIZE = (970, 300)

# --- Feature-icon grid module spec ------------------------------------
# MEDIUM CONFIDENCE, same 2026-09-03 research pass ("Feature 1 Module --
# 4 images (line) -- 220x220 pixels each").
APLUS_FEATURE_ICON_SIZE = (220, 220)
# Fraction of the hero photo's shorter side used as the crop square's
# side length -- reasoned, not measured: wide enough to show real
# context around the anchor point (not just a few pixels of texture),
# narrow enough to stay a genuine close-up rather than nearly the whole
# product. Confirmed by eye against several real SKUs before trusting it
# (see CLAUDE.md) -- not guaranteed optimal for a future product whose
# features sit closer together than this catalog's do.
APLUS_FEATURE_CROP_FRAC = 0.32


def prepare_feature_crop(hero_image: Image.Image, anchor: list[float],
                          size: tuple[int, int] = APLUS_FEATURE_ICON_SIZE,
                          crop_frac: float = APLUS_FEATURE_CROP_FRAC) -> Image.Image:
    """Crops a square region centered on `anchor` (the SAME fractional
    [x, y] coordinates product_data/*.json already stores for the
    `features` overlay's text callouts) from the CLEAN hero photo --
    deliberately the photo itself, not overlays.py's `5_features.png`
    output, so no callout text/lines are baked into the crop. This is
    the whole reason this module didn't need any new photography or AI
    generation: the anchor coordinates already exist, marking exactly
    where each real feature is visible in the photo.

    The crop window is clamped to stay fully inside the image bounds
    (shifted, not just cropped short) so a feature anchored near an edge
    still gets a full-size, non-distorted crop."""
    w, h = hero_image.size
    cx, cy = anchor[0] * w, anchor[1] * h
    side = int(min(w, h) * crop_frac)
    left = max(0, min(w - side, int(cx - side / 2)))
    top = max(0, min(h - side, int(cy - side / 2)))
    cropped = hero_image.crop((left, top, left + side, top + side))
    return cropped.resize(size, Image.LANCZOS)


# --- Comparison chart module spec ---------------------------------------
# MEDIUM CONFIDENCE, same 2026-09-03 research pass ("comparison chart
# thumbnails 150x300 px" -- portrait, unlike the square modules above).
APLUS_COMPARISON_IMAGE_SIZE = (150, 300)


def prepare_comparison_image(hero_image: Image.Image,
                              size: tuple[int, int] = APLUS_COMPARISON_IMAGE_SIZE) -> Image.Image:
    """Center-crops the (clean, white-background) hero photo to the
    comparison module's real 150:300 portrait aspect ratio and resizes.
    Uses the hero photo, not background_setting -- a comparison chart is
    meant to show the bare product for a clean side-by-side, the same
    role the Amazon main image already plays, not a lifestyle scene."""
    w, h = hero_image.size
    target_ratio = size[0] / size[1]
    if w / h > target_ratio:
        crop_w = int(h * target_ratio)
        left = (w - crop_w) // 2
        cropped = hero_image.crop((left, 0, left + crop_w, h))
    else:
        crop_h = int(w / target_ratio)
        top = (h - crop_h) // 2
        cropped = hero_image.crop((0, top, w, top + crop_h))
    return cropped.resize(size, Image.LANCZOS)


# SKUs whose background_setting composition makes a plain center crop to
# the banner's 970:300 aspect ratio look genuinely bad (checked by eye,
# not assumed -- see prepare_banner_image's docstring). Callers should
# skip generating a banner for these and flag it for manual attention
# instead of silently shipping a bad crop.
BANNER_CROP_UNSAFE_SKUS = {"binder-yellow-1in"}

CACHE_DIR = os.path.join("curated_listings", "aplus_cache")


def prepare_module_image(image: Image.Image) -> Image.Image:
    """Center-crops `image` to a square (crops the longer dimension down
    to match the shorter -- never stretches/distorts) and resizes to
    APLUS_IMAGE_TEXT_IMAGE_SIZE. This pipeline's own background_setting/
    in_use outputs are already near-square canvases, so a plain center
    crop is safe here -- doesn't need the object-detection-driven crop
    overlays.py uses elsewhere in this project, since there's no
    specific object edge this crop needs to respect (a lifestyle scene,
    not a hero product shot)."""
    w, h = image.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = image.crop((left, top, left + side, top + side))
    return cropped.resize(APLUS_IMAGE_TEXT_IMAGE_SIZE, Image.LANCZOS)


def prepare_banner_image(image: Image.Image) -> Image.Image:
    """Center-crops `image` to the banner module's 970:300 aspect ratio
    (a thin horizontal strip out of the middle of the frame) and resizes
    to APLUS_BANNER_IMAGE_SIZE.

    **Confirmed NOT a universally safe crop, checked by eye against a
    real render for every SKU before this was trusted (2026-09-04)** --
    a plain center crop looks genuinely good for lifestyle images shot
    in this pipeline's usual flat-lay style, where the product sits
    roughly centered within a mostly-empty square canvas (6 of 7 real
    catalog SKUs). It fails badly for `binder-yellow-1in` specifically,
    whose `background_setting` photo is composed differently (the
    product standing upright, filling most of the frame vertically,
    not a flat-lay) -- the same center-crop there slices through the
    product's own cover art instead of showing it in context. No
    object-detection-based smart crop was built to handle that case
    (unlike overlays.py's product-photo crops elsewhere in this
    project) -- given only 1 of 7 real SKUs hits this, the pragmatic
    fix used here is to flag/skip that SKU for a human to crop by hand
    or choose a different source image, not to build general-purpose
    smart cropping for a single known exception. Any future SKU whose
    background_setting is composed this way (product filling most of a
    tall/narrow frame rather than a flat-lay scene) should have its
    banner crop checked by eye the same way before trusting it."""
    w, h = image.size
    target_w, target_h = APLUS_BANNER_IMAGE_SIZE
    crop_h = int(w / (target_w / target_h))
    top = max(0, (h - crop_h) // 2)
    cropped = image.crop((0, top, w, min(h, top + crop_h)))
    return cropped.resize(APLUS_BANNER_IMAGE_SIZE, Image.LANCZOS)


_SYSTEM_PROMPT = f"""You are writing the text for ONE Amazon A+ Content \
"Standard Image and Text" module -- a single square lifestyle image \
paired with a short block of copy, shown below the main bullet points \
on the product detail page.

This is NOT a title and NOT a bullet list -- write 1-2 short sentences \
of genuine, benefit-focused prose (brand-storytelling style), grounded \
ONLY in the real product data given below. Never invent a claim, spec, \
or use-case not present in that data.

Hard requirement: {APLUS_IMAGE_TEXT_MAX_CHARS} characters maximum, \
including spaces and punctuation -- Amazon strips A+ Content that \
exceeds a module's own character limit.

Do NOT use promotional/marketing filler words: Premium, Reliable, High \
Quality, Best Seller, #1, Superior, Amazing, Guaranteed, or generic \
"for office/school/home" phrasing. When forced to choose between a \
marketing-sounding word and a plain factual attribute, always choose \
the factual attribute.

Do not mention price, discounts, "buy now," or any competitor product.

Reply with ONLY a JSON object: {{"text": "..."}}"""


def _build_user_prompt(product: dict) -> str:
    details = product["details"]
    lines = [
        f"Product title: {product['title']}",
        f"Brand: {details.get('brand', 'unknown')}",
        f"Category: {details.get('category', 'unknown')}",
    ]
    if details.get("description"):
        lines.append(f"Description: {details['description']}")
    features = details.get("features", [])
    feature_texts = [f["text"] if isinstance(f, dict) else f for f in features]
    if feature_texts:
        lines.append("Real features (use these as the ONLY source of factual claims):")
        for f in feature_texts:
            lines.append(f"  - {f}")
    return "\n".join(lines)


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in LLM response: {text!r}")
    return json.loads(match.group(0))


def _cache_path(sku: str) -> str:
    return os.path.join(CACHE_DIR, f"{sku}.json")


def generate_module_text(product: dict, sku: str, force: bool = False) -> dict:
    """Returns {"text": str, "warnings": [...], "cached": bool}.

    Cached at curated_listings/aplus_cache/<sku>.json -- same
    idempotency mechanism as amazon_title_generator.generate_listing_
    content, for the same reason (an LLM call is not reliably
    deterministic even at temperature 0, so this generates ONCE per sku
    and reuses the cached result on subsequent calls unless
    force=True)."""
    cache_path = _cache_path(sku)
    if not force and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        cached["cached"] = True
        return cached

    client = anthropic.Anthropic()
    response = claude_call.create(client, 
        model=MODEL,
        max_tokens=512,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _build_user_prompt(product)}],
    )
    raw_text = response.content[0].text
    parsed = _extract_json(raw_text)
    text = parsed.get("text", "").strip()

    warnings = _check_banned_language(text)
    if len(text) > APLUS_IMAGE_TEXT_MAX_CHARS:
        warnings.append(
            f"LLM's text was {len(text)} chars, over the "
            f"{APLUS_IMAGE_TEXT_MAX_CHARS}-char limit despite the instruction -- "
            f"falling back to rule-based truncation of the LLM's own text."
        )
        words = text.split(" ")
        out = ""
        for w in words:
            candidate = f"{out} {w}".strip()
            if len(candidate) > APLUS_IMAGE_TEXT_MAX_CHARS:
                break
            out = candidate
        text = out

    result = {"text": text, "warnings": warnings, "cached": False}
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2)
    return result


# --- Brand Story module, added 2026-09-08 ---------------------------------
# A genuinely different kind of A+ content: BRAND-wide (a horizontal
# carousel shown across every ASIN of a brand), not per-SKU like the 4
# modules above. Built at the user's direct request after they asked
# specifically about it.
#
# **LOWER CONFIDENCE than every other module spec in this file, and
# flagged as such** -- this module's real numbers were far less
# consistent across the same 2026-09-08 research pass than the per-ASIN
# modules were: sources cited a "3000x600" hero image for 2026 but also
# an older "1464x625" that still displays; a "362x453" figure appears in
# one summary table but not others; logo/description and ASIN-showcase
# tile sizes (315x145, 166x182) came from only one source each. Treat
# every number below as a rough starting point, MORE than usually true
# elsewhere in this file -- verify directly in Seller Central's own
# Brand Story builder before trusting any of it for a real submission.
BRAND_STORY_BANNER_SIZE = (3000, 600)
BRAND_STORY_TILE_SIZE = (166, 182)
BRAND_STORY_TEXT_MAX_CHARS = 300

BRAND_STORY_CACHE_DIR = os.path.join("curated_listings", "brand_story_cache")

# No real Northwind brand logo file exists anywhere in this project --
# confirmed by checking, not assumed. A Brand Story module normally
# includes a logo element; deliberately NOT fabricated here (this
# project has never generated a brand logo, and inventing one would be
# a much bigger claim than any image crop). Flagged as a real missing
# input a human needs to supply before this module could go into an
# actual Seller Central submission -- see the redline page's own
# warning box for this.
BRAND_STORY_LOGO_MISSING_NOTE = (
    "No real Northwind logo file exists in this project -- this module "
    "has no logo element. A Brand Story module normally includes one; "
    "supply a real logo file before using this in an actual submission."
)


def prepare_brand_banner(image: Image.Image,
                          size: tuple[int, int] = BRAND_STORY_BANNER_SIZE) -> Image.Image:
    """**Confirmed NOT usable against this pipeline's real source images
    (2026-09-08) -- kept for reference, not currently called.** The
    banner's real ~5:1 aspect ratio is far more extreme than the regular
    per-ASIN banner module's ~3.2:1 (see prepare_banner_image above),
    and a 1024x1024 square lifestyle render simply doesn't have enough
    vertical range to satisfy it from ANY crop position -- tried all
    three real candidates on a real image before concluding this, not
    assumed: centered (zooms in far too tight on the product, worse
    than the regular banner's worst case), a top strip (caught an
    unrelated background prop -- a laptop's own logo -- filling most of
    the frame with no product visible at all), and a bottom strip (bare
    desk edge, no product, no real content). Every crop position failed
    for a genuinely different reason, which is what confirms this is a
    real shape mismatch, not a fixable positioning choice. The Brand
    Story module ships without a hero banner image until either a
    purpose-shot wide source image exists, or a different, less extreme
    banner concept is chosen."""
    w, h = image.size
    target_ratio = size[0] / size[1]
    crop_h = int(w / target_ratio)
    top = max(0, (h - crop_h) // 2)
    cropped = image.crop((0, top, w, min(h, top + crop_h)))
    return cropped.resize(size, Image.LANCZOS)


def prepare_brand_showcase_tile(hero_image: Image.Image,
                                 size: tuple[int, int] = BRAND_STORY_TILE_SIZE) -> Image.Image:
    """Crops a real OTHER product's hero photo to the showcase tile's
    166:182 aspect ratio -- these tiles cross-promote the brand's own
    other real catalog items, not stock/generic imagery."""
    w, h = hero_image.size
    target_ratio = size[0] / size[1]
    if w / h > target_ratio:
        crop_w = int(h * target_ratio)
        left = (w - crop_w) // 2
        cropped = hero_image.crop((left, 0, left + crop_w, h))
    else:
        crop_h = int(w / target_ratio)
        top = (h - crop_h) // 2
        cropped = hero_image.crop((0, top, w, top + crop_h))
    return cropped.resize(size, Image.LANCZOS)


_BRAND_STORY_SYSTEM_PROMPT = f"""You are writing the short brand-description text for \
Amazon A+ Content's "Brand Story" module -- a horizontal carousel shown across every \
product of ONE brand, introducing the brand itself, not any single product.

You will be given real category and feature data for several of this brand's real \
products. Write 1-2 short sentences describing the brand's real, OBSERVABLE design \
values -- what these products actually have in common (e.g. durable construction, \
ergonomic design, practical organization) -- grounded ONLY in the real data given. \
Do NOT invent company history, "years in business," awards, or any claim not directly \
evidenced by the real product data given. Do NOT use promotional filler words: \
{", ".join(_BANNED_MARKETING_WORDS)}.

Hard requirement: {BRAND_STORY_TEXT_MAX_CHARS} characters maximum.

Reply with ONLY a JSON object: {{"text": "..."}}"""


def _brand_story_cache_path(brand_key: str) -> str:
    return os.path.join(BRAND_STORY_CACHE_DIR, f"{brand_key}.json")


def generate_brand_story_text(brand_key: str, product_summaries: list[dict], force: bool = False) -> dict:
    """Returns {"text": str, "warnings": [...], "cached": bool}. Same
    idempotent-cache pattern as every other generated field in this
    project -- cached once per BRAND (not per-SKU, since this text
    describes the brand, not one product), at
    curated_listings/brand_story_cache/<brand_key>.json.

    `product_summaries`: list of {"category": ..., "features": [...]}
    for real products of this brand -- the only source material the
    prompt is allowed to draw from."""
    cache_path = _brand_story_cache_path(brand_key)
    if not force and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        cached["cached"] = True
        return cached

    lines = ["Real products from this brand, and their real features:"]
    for p in product_summaries:
        lines.append(f"- Category: {p['category']}")
        for feat in p["features"]:
            lines.append(f"    - {feat}")

    client = anthropic.Anthropic()
    response = claude_call.create(client, 
        model=MODEL,
        max_tokens=512,
        system=_BRAND_STORY_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": "\n".join(lines)}],
    )
    parsed = _extract_json(response.content[0].text)
    text = parsed.get("text", "").strip()

    warnings = _check_banned_language(text)
    if len(text) > BRAND_STORY_TEXT_MAX_CHARS:
        warnings.append(
            f"LLM's text was {len(text)} chars, over the {BRAND_STORY_TEXT_MAX_CHARS}-char "
            f"limit -- truncated at a word boundary."
        )
        words = text.split(" ")
        out = ""
        for w in words:
            candidate = f"{out} {w}".strip()
            if len(candidate) > BRAND_STORY_TEXT_MAX_CHARS:
                break
            out = candidate
        text = out

    result = {"text": text, "warnings": warnings, "cached": False}
    os.makedirs(BRAND_STORY_CACHE_DIR, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2)
    return result
