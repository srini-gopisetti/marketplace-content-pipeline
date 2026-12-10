"""
Orchestrates the full flow: 2 hero images + title + product details
-> 7 Amazon lifestyle images.

    1 hero (unopened)      <- provided
    2 hero (opened)        <- provided
    3 background/setting   <- generated (pluggable backend)
    4 dimensions            <- overlay (deterministic)
    5 features               <- overlay (deterministic)
    6 in-use                <- generated (pluggable backend)
    7 scale comparison      <- overlay (deterministic)
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from pipeline.images.backend import ImageGenBackend, get_backend
from pipeline.images.overlays import (
    draw_dimensions_overlay,
    draw_features_overlay,
    draw_scale_comparison_overlay,
)
from pipeline.images.upscale import auto_upscale
from pipeline.images.validate import MIN_DIMENSION, validate_hero_image
from pipeline.shared.brief import build_scene_brief


@dataclass
class ProductInput:
    title: str
    details: dict                 # category, dimensions, features, etc.
    hero_unopened: Image.Image
    hero_opened: Image.Image | None = None  # None if no genuine "opened" photo exists


@dataclass
class LifestyleImageSet:
    hero_unopened: Image.Image
    hero_opened: Image.Image
    background_setting: Image.Image
    dimensions: Image.Image
    features: Image.Image
    in_use: Image.Image
    scale_comparison: Image.Image
    # Bonus 8th slot, beyond this pipeline's normal 7 -- a SECOND features
    # overlay drawn on whichever hero state `features` (drawn on
    # `overlay_hero`) did NOT use. None for every existing product: only
    # populated when a genuine, distinct hero_opened exists AND the
    # product data opts in via `details["features_secondary"]` (its own
    # anchor set, specific to that other photo's geometry -- anchors
    # computed for one hero photo's pose don't transfer to the other's).
    # Confirmed (2026-08-26) as a deliberate exception to the "up to 7
    # images" Amazon guideline this pipeline otherwise follows -- the
    # user was asked directly and chose to keep both features images
    # as a real bonus slot rather than force one out to stay at 7.
    features_secondary: Image.Image | None = None

    def as_dict(self) -> dict[str, Image.Image]:
        result = {
            "1_hero_unopened": self.hero_unopened,
            "2_hero_opened": self.hero_opened,
            "3_background_setting": self.background_setting,
            "4_dimensions": self.dimensions,
            "5_features": self.features,
            "6_in_use": self.in_use,
            "7_scale_comparison": self.scale_comparison,
        }
        if self.features_secondary is not None:
            result["8_features_secondary"] = self.features_secondary
        return result


def run_pipeline(
    product: ProductInput,
    backend: ImageGenBackend | None = None,
    *,
    skip_validation: bool = False,
    auto_upscale_low_res: bool = True,
) -> LifestyleImageSet:
    has_open_photo = product.hero_opened is not None

    if not skip_validation:
        heroes = {"unopened": product.hero_unopened}
        if has_open_photo:
            heroes["opened"] = product.hero_opened
        for label, img in heroes.items():
            result = validate_hero_image(img)
            if not result.passed:
                failing = [name for name, (ok, _) in result.checks.items() if not ok]
                # If resolution is the ONLY failing check, try an upscale and
                # re-validate before giving up -- a soft/miscropped/off-white
                # image should still fail even after upscaling, on purpose.
                if auto_upscale_low_res and failing == ["resolution"]:
                    upscaled = auto_upscale(img, MIN_DIMENSION)
                    retry = validate_hero_image(upscaled)
                    if retry.passed:
                        heroes[label] = upscaled
                        continue
                raise ValueError(
                    f"Hero image '{label}' failed quality checks -- fix the source photo "
                    f"or pass skip_validation=True to proceed anyway:\n{result.summary()}"
                )
        product.hero_unopened = heroes["unopened"]
        if has_open_photo:
            product.hero_opened = heroes["opened"]

    # Whichever real photo is available to represent the "opened" state --
    # falls back to the unopened photo when no genuine open photo exists,
    # so in-use generation always has a real photo to work from.
    effective_opened = product.hero_opened if has_open_photo else product.hero_unopened

    # Which hero photo the deterministic overlays (dimensions/features/
    # scale_comparison) draw on. Defaults to effective_opened, same as
    # before -- correct for a product like the binder, where "opened"
    # is a genuine, more informative pose. NOT correct for every product
    # shape, though: for a pair of scissors, the "opened" photo is an
    # X-shaped spread whose bounding box doesn't correspond to any real
    # printed measurement (confirmed visually: the detected long/short
    # axes of the open silhouette don't line up with "Overall Length" the
    # way the closed, single-axis silhouette's do -- the closed photo's
    # own long axis IS the real measured length). `overlay_hero` is an
    # explicit opt-in override for this, same pattern as the existing
    # `depth_side`/`scale_reference` keys -- absent, nothing changes for
    # any existing product.
    overlay_hero = effective_opened
    if product.details.get("overlay_hero") == "unopened":
        overlay_hero = product.hero_unopened

    backend = backend or get_backend()  # reads IMAGE_GEN_BACKEND env var if not passed explicitly
    brief = build_scene_brief(product.title, product.details, has_open_photo=has_open_photo)

    # Generative, backend-dependent (this is the part that swaps between
    # Bedrock / Databricks / mock with no other code changes)
    background_setting = backend.generate(product.hero_unopened, brief["background_prompt"], mode="image_to_image")
    in_use = backend.generate(effective_opened, brief["usage_prompt"], mode="image_to_image")

    # Deterministic, backend-independent
    dimensions_kwargs = {}
    if "depth_side" in product.details:
        dimensions_kwargs["depth_side"] = product.details["depth_side"]
    if "has_depth_face" in product.details:
        dimensions_kwargs["has_depth_face"] = product.details["has_depth_face"]
    if "precise_mask" in product.details:
        dimensions_kwargs["precise_mask"] = product.details["precise_mask"]
    dimensions_img = draw_dimensions_overlay(overlay_hero, product.details.get("dimensions", {}), **dimensions_kwargs)
    features_img = draw_features_overlay(overlay_hero, product.details.get("features", []))

    scale_kwargs = {}
    if "scale_reference" in product.details:
        scale_kwargs["reference"] = product.details["scale_reference"]
    if "scale_keep_orientation" in product.details:
        scale_kwargs["keep_product_orientation"] = product.details["scale_keep_orientation"]
    if "precise_mask" in product.details:
        scale_kwargs["precise_mask"] = product.details["precise_mask"]
    scale_comparison_img = draw_scale_comparison_overlay(overlay_hero, product.details.get("dimensions", {}), **scale_kwargs)

    # Bonus 8th image: a second features overlay on the OTHER hero state,
    # only when both a genuine (non-fallback) hero_opened exists AND the
    # product data opts in with its own anchor set for that other photo.
    # `other_hero` is whichever of the two real photos ISN'T already
    # `overlay_hero` -- e.g. for a product with overlay_hero="unopened",
    # that's effective_opened, and vice versa.
    features_secondary_img = None
    if has_open_photo and product.details.get("features_secondary"):
        other_hero = product.hero_unopened if overlay_hero is effective_opened else effective_opened
        features_secondary_img = draw_features_overlay(other_hero, product.details["features_secondary"])

    return LifestyleImageSet(
        hero_unopened=product.hero_unopened,
        hero_opened=effective_opened,
        background_setting=background_setting,
        dimensions=dimensions_img,
        features=features_img,
        in_use=in_use,
        scale_comparison=scale_comparison_img,
        features_secondary=features_secondary_img,
    )
