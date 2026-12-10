"""
Generate several candidate variants of ONE image type (background_setting
or in_use) for a SKU in a single batch -- different seeds and/or different
prompt wordings -- and assemble them into one labeled contact-sheet image,
so a human can compare options at a glance and pick the best one instead
of reviewing paid generations one at a time.

Replaces try_seeds.py (stale: referenced the removed LocalBackend,
hardcoded to one product, flat-file paths, seed-only -- no prompt
variants). Each candidate is a real paid backend call -- this script
does not guess a "right" answer, it just makes comparing several
real options cheaper in review time, not in API cost.

    python generate_candidates.py <sku> <background_setting|in_use>

Edit VARIANTS below before running -- each entry is one paid generation.
"""
from __future__ import annotations

import os
import sys

from PIL import Image, ImageDraw

from pipeline.images.backend import get_backend
from pipeline.providers.product_api import get_product_api
from pipeline.shared.brief import build_scene_brief
from pipeline.shared.manifest import ImageType, build_manifest_from_folder


def generate_candidates(sku: str, image_type: str, variants: list[dict]) -> str:
    """
    variants: list of {"label": str, "seed": int, "prompt": str | None}
        prompt=None means "use brief.py's real template for this product,
        unmodified" -- the same prompt run_pipeline would actually use.
        A real prompt string overrides it, for testing wording changes
        before committing them to brief.py.

    Returns the path to the saved contact sheet.
    """
    if image_type not in ("background_setting", "in_use"):
        raise ValueError("image_type must be 'background_setting' or 'in_use'")

    product = get_product_api().get_product(sku)
    manifest, warnings = build_manifest_from_folder(sku, product["title"], product["details"])
    for w in warnings:
        print(f"warning: {w}")

    unopened = manifest.latest_of_type(ImageType.HERO_UNOPENED)
    opened = manifest.latest_of_type(ImageType.HERO_OPENED)
    if unopened is None:
        raise SystemExit(f"no hero_unopened found under images/{sku}/")
    has_open_photo = opened is not None

    hero_unopened = Image.open(unopened.path).convert("RGB")
    hero_opened = Image.open(opened.path).convert("RGB") if has_open_photo else hero_unopened
    reference_image = hero_unopened if image_type == "background_setting" else hero_opened

    brief = build_scene_brief(product["title"], product["details"], has_open_photo=has_open_photo)
    default_prompt = brief["background_prompt"] if image_type == "background_setting" else brief["usage_prompt"]

    out_dir = os.path.join("output", sku, "candidates")
    os.makedirs(out_dir, exist_ok=True)

    results = []
    for v in variants:
        label, seed, prompt = v["label"], v["seed"], v.get("prompt") or default_prompt
        print(f"--- {label} (seed={seed}) ---")
        print(prompt)
        backend = get_backend()
        backend.seed = seed
        img = backend.generate(reference_image, prompt, mode="image_to_image")
        path = os.path.join(out_dir, f"{image_type}__{label}.png")
        img.save(path)
        print(f"saved {path}\n")
        results.append((label, img))

    sheet_path = os.path.join(out_dir, f"{image_type}_contact_sheet.png")
    _build_contact_sheet(results, sheet_path)
    print(f"saved contact sheet: {sheet_path}")
    return sheet_path


def _build_contact_sheet(labeled_images: list[tuple[str, Image.Image]], out_path: str, thumb_size: int = 700):
    """Grid of labeled thumbnails, so all candidates can be reviewed in one
    image instead of one Read/view per candidate."""
    n = len(labeled_images)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    label_h = 60
    cell_w, cell_h = thumb_size, thumb_size + label_h
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(labeled_images):
        r, c = divmod(i, cols)
        thumb = img.copy()
        thumb.thumbnail((thumb_size, thumb_size))
        x = c * cell_w + (thumb_size - thumb.width) // 2
        y = r * cell_h + label_h + (thumb_size - thumb.height) // 2
        sheet.paste(thumb, (x, y))
        draw.text((c * cell_w + 10, r * cell_h + 15), label, fill="black")
    sheet.save(out_path)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: python generate_candidates.py <sku> <background_setting|in_use>")
    sku, image_type = sys.argv[1], sys.argv[2]

    if image_type == "background_setting":
        variants = [
            {
                "label": "with_desk_props",
                "seed": 7,
                "prompt": (
                    "scissors shown naturally placed on an office desk, next to a few "
                    "everyday desk items such as pens and a small notepad, resting flat "
                    "directly on the desk surface itself -- not on a sheet of paper, mat, "
                    "or other item, and not balanced, propped, or stacked on top of "
                    "anything -- realistic lighting, no added logos, text, watermarks, or "
                    "packaging in the scene, exactly one scissors in the frame -- do not "
                    "duplicate the product or add extra copies of it"
                ),
            },
            {
                "label": "classroom_craft_table",
                "seed": 7,
                "prompt": (
                    "scissors lying on a classroom or craft table, surrounded by colorful "
                    "cut construction paper shapes and scraps from an in-progress craft "
                    "project, resting flat directly on the table surface itself -- not on "
                    "a sheet of paper, mat, or other item, and not balanced, propped, or "
                    "stacked on top of anything -- realistic lighting, no added logos, "
                    "text, watermarks, or packaging in the scene, exactly one scissors in "
                    "the frame -- do not duplicate the product or add extra copies of it"
                ),
            },
        ]
    else:
        variants = [
            {
                "label": "craft_scraps_context",
                "seed": 7,
                "prompt": (
                    "the scissors resting on a classroom or craft table, surrounded by "
                    "colorful cut paper scraps and shapes from an in-progress craft "
                    "project, blades open exactly as shown, no hands or people in the "
                    "scene, realistic lighting, no added logos, text, watermarks, or "
                    "packaging in the scene"
                ),
            },
            {
                "label": "default_prompt",
                "seed": 7,
                "prompt": None,
            },
        ]

    generate_candidates(sku, image_type, variants)
