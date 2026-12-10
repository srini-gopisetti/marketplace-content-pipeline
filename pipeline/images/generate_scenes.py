"""
Edit SKU below to the product you want to generate. Produces all 7
images and -- importantly -- prints the exact prompts that would be sent
to a real generative backend, so you can sanity-check the scene logic
before any API key is involved.

    python generate_scenes.py

Title + product details come from product_api.get_product_api() (see
product_api.py), not hardcoded here -- the mock backend (default) reads
product_data/<sku>.json. This is the same pluggable-source pattern
backend.py already uses for image generation: swap PRODUCT_API_BACKEND
once a real product-data source (Northwind' PIM/catalog API, a DAM export)
is confirmed, with zero changes needed in this script. To add a new SKU,
add product_data/<sku>.json (shape: {"title": ..., "details": {...}}) --
see product_data/binder-yellow-1in.json or product_data/8in_scissors.json
for real examples, including how `dimensions`, `features` (with pixel-
fraction anchors), `depth_side`, and `overlay_hero` get used.

Real photos: drop files into images/<sku>/ (any of .avif, .png, .jpg,
.jpeg, .webp) -- filenames containing "hero_unopened"/"hero_opened" are
recognized automatically (see manifest.py's _FILENAME_TYPE_HINTS for the
full list of recognized keywords for other image types). This script
finds them via manifest.build_manifest_from_folder() and runs them
through real validation instead of the placeholder path. No code changes
needed -- just make sure images/<sku>/ matches SKU below.

To point at a real backend once you have an API key (Replicate/Fal) or
internal access (Bedrock/Databricks):
    export IMAGE_GEN_BACKEND=replicate
    export REPLICATE_API_TOKEN=...
    export REPLICATE_MODEL_VERSION=...
    python generate_scenes.py
"""
from __future__ import annotations

import os

from PIL import Image, ImageDraw

from pipeline.images.orchestrator import ProductInput, run_pipeline
from pipeline.providers.product_api import get_product_api
from pipeline.shared.brief import build_scene_brief
from pipeline.shared.manifest import ImageType, build_manifest_from_folder

# ---------------------------------------------------------------------------
# EDIT THIS -- must match both a product_data/<sku>.json file and an
# images/<sku>/ folder.
# ---------------------------------------------------------------------------
SKU = "8in_scissors"

PRODUCT = {"sku": SKU, **get_product_api().get_product(SKU)}


def _placeholder_hero(label: str, color) -> Image.Image:
    """Stand-in for a real product photo -- used only when images/<sku>/ has no hero_unopened file yet."""
    img = Image.new("RGB", (1800, 1800), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(60, 60), (1740, 1740)], outline="black", width=6)
    draw.text((100, 100), f"[SAMPLE PHOTO]\n{label}", fill="black")
    return img


def main():
    manifest, warnings = build_manifest_from_folder(PRODUCT["sku"], PRODUCT["title"], PRODUCT["details"])
    for w in warnings:
        print(f"warning: {w}")

    unopened_is_real = bool(manifest.images_of_type(ImageType.HERO_UNOPENED))
    if unopened_is_real:
        product = manifest.to_product_input()
    else:
        print(f"no hero_unopened found under images/{PRODUCT['sku']}/ -- using a placeholder photo instead")
        product = ProductInput(
            title=PRODUCT["title"],
            details=PRODUCT["details"],
            hero_unopened=_placeholder_hero("Unopened", (232, 232, 232)),
            hero_opened=None,
        )

    opened_is_real = product.hero_opened is not None
    if not opened_is_real:
        print("no genuine 'opened' photo -- in-use image will show the product "
              "as-photographed, in a realistic (but not opened) usage context")

    # Show exactly what the scene brief generator decided -- built with the
    # real has_open_photo state, so this matches what run_pipeline() will
    # actually send to the backend, not a generic preview.
    brief = build_scene_brief(PRODUCT["title"], PRODUCT["details"], has_open_photo=opened_is_real)
    print("=== Scene brief for this product ===")
    print(f"context:            {brief['context']}")
    print(f"background_prompt:  {brief['background_prompt']}")
    print(f"usage_prompt:       {brief['usage_prompt']}")
    print()

    # Only skip validation for a placeholder unopened photo -- there's no
    # placeholder for "opened" to worry about anymore (None just means no
    # real photo was provided, which pipeline.py already handles).
    result = run_pipeline(product, skip_validation=not unopened_is_real)

    out_dir = os.path.join("output", PRODUCT["sku"])
    os.makedirs(out_dir, exist_ok=True)
    for name, img in result.as_dict().items():
        path = os.path.join(out_dir, f"{name}.png")
        img.save(path)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
