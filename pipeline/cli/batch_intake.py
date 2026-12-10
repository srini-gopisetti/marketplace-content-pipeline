"""
Batch product intake -- the automatable half of onboarding a new SKU
into this pipeline, ready to point at the real Bynder `/products`
paginated listing endpoint once it exists (expected next week, per the
user). Until then, drive it with an explicit sku list or with
`PRODUCT_API_BACKEND=mock` (which lists product_data/*.json).

For each sku, this script:
  1. Fetches real product data via `product_api.get_product_api()`
     (NorthwindPIMBackend when PRODUCT_API_BACKEND=northwind_pim).
  2. Downloads the primary product image to `images/<sku>/hero_unopened.<ext>`
     (unmodified, straight from the real source -- same precedent as
     mesh_letter_holder/wall_file_holder this session), and any other
     listed images to `images/<sku>/reference/`. Skipped entirely if
     `images/<sku>/` already exists, so re-running is safe and won't
     clobber a folder a human has already started curating.
  3. Runs `validate_hero_image` on the downloaded hero photo. If it
     fails ONLY on `product_framing` (the single most common real
     failure mode across every SKU processed by hand this session),
     computes a candidate tighter crop and saves it to
     `images/<sku>/_crop_candidate.jpg` -- NOT applied automatically.
     Per this project's standing rule (confirmed the hard way once,
     enforced by the environment's own permission classifier since),
     a human must explicitly confirm before a crop replaces the real
     hero photo. This script only prepares the candidate and flags it.
  4. Writes a skeleton `product_data/<sku>.json` with every field the
     API can supply directly (title, brand, color, item/model number,
     features as plain strings, real_dimensions, weight_lbs,
     description) PLUS an explicit `"_needs_curation"` list naming the
     fields that still need a human to actually look at the photo --
     `category`, the photo-axis `dimensions` dict, feature anchors,
     `overlay_hero`/`has_depth_face`/`depth_side`. See
     `product_api.NorthwindPIMBackend`'s own docstring for why these
     can't be auto-filled -- this project has hit real, documented bugs
     from assuming otherwise (CLAUDE.md, mesh_letter_holder's
     "dimension-mapping bug").
  5. Does NOT touch `output/<sku>/` at all -- no overlays, no AI scene
     generation. Those need the curated fields from step 4 first, and
     the AI scenes specifically need human review of a contact sheet
     before promoting (this session's single biggest source of real
     defects -- fabricated people, furniture, halos, blur -- none of
     which the automated `validate_composite_image` check reliably
     catches on its own). Running that unattended, at batch scale,
     would reproduce all of it silently. That step stays a deliberate,
     separate, per-SKU action.

Usage:
    python batch_intake.py 24380820 24380494              # explicit skus
    python batch_intake.py --all --backend mock            # page through a source's listing
    python batch_intake.py --all --backend northwind_pim      # once the real endpoint exists
"""
from __future__ import annotations

import argparse
import json
import os
from urllib.parse import urlparse

from PIL import Image

from pipeline.images.validate import validate_hero_image
from pipeline.providers.product_api import get_product_api


def _download(url: str, dest_path: str, timeout: float = 20.0) -> bool:
    from pipeline.providers.product_api import fetch_photo
    try:
        data = fetch_photo(url, timeout=timeout)
    except Exception as e:
        print(f"    ! failed to download {url}: {e}")
        return False
    with open(dest_path, "wb") as f:
        f.write(data)
    return True


def _ext_for(url: str) -> str:
    path = urlparse(url).path
    ext = os.path.splitext(path)[1].lower()
    return ext if ext in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"


def _crop_candidate(image: Image.Image, margin_frac: float = 0.06) -> Image.Image | None:
    """Same margin-sweep-then-fixed-value approach used by hand for every
    prior SKU's product_framing failure -- tries a few margins, returns
    the first that passes every check, or None if none do."""
    try:
        import numpy as np

        from pipeline.images.mask import generate_product_mask
    except ImportError:
        return None

    w, h = image.size
    mask = generate_product_mask(image, feather=0)
    arr = np.array(mask) > 127
    ys, xs = np.where(arr)
    if len(ys) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    for margin in (0.10, 0.06, 0.03):
        side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
        left, top = cx - side / 2, cy - side / 2
        right, bottom = cx + side / 2, cy + side / 2
        crop = image.crop((int(max(0, left)), int(max(0, top)), int(min(w, right)), int(min(h, bottom))))
        if validate_hero_image(crop).passed:
            return crop
    return None


def process_sku(sku: str, api) -> dict:
    """Returns a status dict for the summary report."""
    status = {"sku": sku, "stage": "started"}

    try:
        product = api.get_product(sku)
    except KeyError:
        status["stage"] = "not_found"
        return status
    except Exception as e:
        status["stage"] = "fetch_error"
        status["error"] = str(e)
        return status

    title, details = product["title"], product["details"]
    images_dir = os.path.join("images", sku)

    if os.path.isdir(images_dir):
        status["stage"] = "skipped_images_exist"
        status["title"] = title
        return status

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(os.path.join(images_dir, "reference"), exist_ok=True)

    image_urls = details.get("images", [])
    if not image_urls:
        status["stage"] = "no_images"
        status["title"] = title
        return status

    hero_path = os.path.join(images_dir, f"hero_unopened{_ext_for(image_urls[0])}")
    if not _download(image_urls[0], hero_path):
        status["stage"] = "hero_download_failed"
        status["title"] = title
        return status

    for i, url in enumerate(image_urls[1:], start=1):
        ref_path = os.path.join(images_dir, "reference", f"image_{i}{_ext_for(url)}")
        _download(url, ref_path)

    hero_img = Image.open(hero_path).convert("RGB")
    result = validate_hero_image(hero_img)
    status["hero_validation"] = "pass" if result.passed else "fail"
    if not result.passed:
        failing = [name for name, (ok, _) in result.checks.items() if not ok]
        status["failing_checks"] = failing
        if failing == ["product_framing"]:
            candidate = _crop_candidate(hero_img)
            if candidate is not None:
                candidate_path = os.path.join(images_dir, "_crop_candidate.jpg")
                candidate.save(candidate_path, quality=95)
                status["crop_candidate"] = candidate_path

    product_data_path = os.path.join("product_data", f"{sku}.json")
    if not os.path.exists(product_data_path):
        needs_curation = ["category", "dimensions", "overlay_hero", "has_depth_face", "depth_side"]
        if any(isinstance(f, str) for f in details.get("features", [])):
            needs_curation.append("features (add anchors where the photo shows them)")
        skeleton = {
            "title": title,
            "details": {**details, "_needs_curation": needs_curation},
        }
        os.makedirs("product_data", exist_ok=True)
        with open(product_data_path, "w") as f:
            json.dump(skeleton, f, indent=2)
        status["product_data"] = product_data_path

    status["stage"] = "ok"
    status["title"] = title
    status["image_count"] = len(image_urls)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("skus", nargs="*", help="explicit sku list")
    parser.add_argument("--all", action="store_true", help="page through the backend's list_products()")
    parser.add_argument("--backend", default=None, help="override PRODUCT_API_BACKEND for this run")
    parser.add_argument("--max", type=int, default=None, help="stop after this many skus (only with --all)")
    args = parser.parse_args()

    api = get_product_api(args.backend)

    if args.all:
        skus = []
        page = 0
        while True:
            chunk, has_more = api.list_products(page=page)
            skus.extend(chunk)
            if args.max and len(skus) >= args.max:
                skus = skus[: args.max]
                break
            if not has_more:
                break
            page += 1
    elif args.skus:
        skus = args.skus
    else:
        parser.error("pass explicit skus, or --all to page through the backend's listing")
        return

    print(f"Processing {len(skus)} sku(s) via {type(api).__name__}...\n")
    results = []
    for sku in skus:
        print(f"--- {sku} ---")
        r = process_sku(sku, api)
        print(f"    {r['stage']}" + (f": {r.get('error')}" if r.get("error") else ""))
        results.append(r)

    print("\n=== Summary ===")
    by_stage: dict[str, list[str]] = {}
    for r in results:
        by_stage.setdefault(r["stage"], []).append(r["sku"])
    for stage, sku_list in by_stage.items():
        print(f"{stage}: {len(sku_list)} -- {', '.join(sku_list)}")

    needs_crop = [r["sku"] for r in results if r.get("crop_candidate")]
    if needs_crop:
        print(f"\nNeeds crop confirmation (see images/<sku>/_crop_candidate.jpg): {', '.join(needs_crop)}")
    needs_curation = [r["sku"] for r in results if r.get("product_data")]
    if needs_curation:
        print(f"\nNeeds curation (product_data/<sku>.json._needs_curation): {', '.join(needs_curation)}")


if __name__ == "__main__":
    main()
