"""
Pluggable image-generation backend.

This is the seam that keeps us from committing to Amazon Bedrock vs.
Northwind' Databricks Model Serving before access is confirmed. Everything
downstream (pipeline.py) talks to the ImageGenBackend interface only --
it has no idea which real service is behind it.

Swap backends via env var:
    IMAGE_GEN_BACKEND=bedrock      (once Bedrock access is set up)
    IMAGE_GEN_BACKEND=databricks   (once Databricks access lands)
    IMAGE_GEN_BACKEND=replicate    (needs REPLICATE_API_TOKEN only --
                                    defaults to black-forest-labs/flux-fill-pro,
                                    no model version hash needed)
    IMAGE_GEN_BACKEND=fal          (API key only -- no internal approval needed)
    IMAGE_GEN_BACKEND=mock         (default -- no external calls, for demos)
"""
from __future__ import annotations

import os
import textwrap
from abc import ABC, abstractmethod

from PIL import Image, ImageDraw


class ImageGenBackend(ABC):
    """Common interface every image-generation backend must implement."""

    @abstractmethod
    def generate(self, reference_image: Image.Image, prompt: str, *, mode: str = "image_to_image") -> Image.Image:
        """
        reference_image : the hero image to condition on. Passing this in
                           (rather than pure text-to-image) is what keeps the
                           generated scene showing the ACTUAL product instead
                           of a hallucinated lookalike -- important since
                           generated content has to match what's in the box.
        prompt           : text description of the scene/usage to generate.
        mode              : "image_to_image" (edit/restyle the reference) or
                           "text_to_image" (looser -- product placed in a
                           wider generated scene).
        Returns a PIL Image.
        """
        raise NotImplementedError


class MockBackend(ImageGenBackend):
    """
    No external calls. Draws the prompt onto a placeholder canvas so the
    whole pipeline is runnable today, before any API access is sorted out.
    Swap for BedrockBackend or DatabricksBackend later -- zero changes
    needed anywhere else.
    """

    def generate(self, reference_image, prompt, *, mode="image_to_image"):
        canvas = reference_image.convert("RGBA").copy()
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 120))
        canvas = Image.alpha_composite(canvas, overlay).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        wrapped = "\n".join(textwrap.wrap(prompt, 38))
        draw.multiline_text((20, 20), f"[MOCK GEN -- {mode}]\n{wrapped}", fill=(255, 255, 255))
        return canvas


class BedrockBackend(ImageGenBackend):
    """
    Amazon Bedrock (SDXL / Titan Image Generator). Fallback path if
    Databricks access doesn't come through in time.
    """

    def __init__(self, model_id: str = "stability.stable-diffusion-xl-v1", region: str = "us-east-1"):
        import boto3  # deferred import so this file loads even without boto3 installed
        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = model_id

    def generate(self, reference_image, prompt, *, mode="image_to_image"):
        # TODO once Bedrock access is confirmed:
        #  1. base64-encode reference_image
        #  2. build the SDXL image-to-image request body (init_image,
        #     text_prompts, image_strength, cfg_scale, steps)
        #  3. self.client.invoke_model(modelId=self.model_id, body=...)
        #  4. decode the response body back into a PIL.Image
        raise NotImplementedError("Wire up once Bedrock access + model choice is confirmed")


class DatabricksBackend(ImageGenBackend):
    """
    Northwind' own Databricks Model Serving endpoint (SDXL/FLUX). Preferred
    path if internal access is granted -- keeps everything in-house.
    """

    def __init__(self, endpoint_url: str | None = None, token: str | None = None):
        self.endpoint_url = endpoint_url or os.environ.get("DATABRICKS_MODEL_ENDPOINT")
        self.token = token or os.environ.get("DATABRICKS_TOKEN")

    def generate(self, reference_image, prompt, *, mode="image_to_image"):
        # TODO once Databricks access is granted:
        #  1. base64-encode reference_image
        #  2. POST to self.endpoint_url with the payload shape the served
        #     model expects (varies by SDXL vs FLUX serving config)
        #  3. decode response back into a PIL.Image
        raise NotImplementedError("Wire up once Databricks access is granted")


class ReplicateBackend(ImageGenBackend):
    """
    Replicate -- hosts SDXL, FLUX, and Real-ESRGAN (upscaling) behind one
    API. The most realistic "we don't need Databricks or Bedrock access"
    option: no AWS account, no internal platform team, no procurement
    cycle -- just an API key (REPLICATE_API_TOKEN) and a credit card.

    Defaults to black-forest-labs/flux-fill-pro, an OFFICIAL model
    (published directly by Black Forest Labs, not a community fork).
    Official models are called by name only -- no version hash needed,
    unlike the ~50 community inpainting forks you'll see if you search
    Replicate's catalog directly. This also means predictable per-image
    pricing rather than per-second GPU billing, and -- as the "Pro"
    designation suggests -- commercial usage rights as part of the
    hosted API, unlike self-hosting Black Forest Labs' open "dev"
    weights, which carry a non-commercial license. Worth confirming the
    exact terms with whoever owns that decision before scaling up, but
    this is the right default to start from.

    Verified live against real Replicate credit as of 2026-08-19 (create a
    prediction, poll until it finishes, fetch the output). See CLAUDE.md for
    the fixes that were needed after the first live runs (frame padding,
    logo suppression, seed).
    """

    PAD_FACTOR = 1.6  # hero photos are tight product shots -- the product fills
                       # most of the frame, leaving no room for the requested
                       # scene to actually appear once inpainted in place. Pad
                       # onto a larger canvas first so there's real space for
                       # a background. Confirmed live 2026-08-19: without this,
                       # background_setting/in_use came back with the product
                       # still filling ~most of the frame, same failure mode
                       # LocalBackend hit before it was removed (see CLAUDE.md).

    def __init__(self, model: str | None = None, api_token: str | None = None, seed: int | None = None,
                 guidance: float | None = None):
        self.api_token = api_token or os.environ.get("REPLICATE_API_TOKEN")
        self.model = model or os.environ.get("REPLICATE_MODEL", "black-forest-labs/flux-fill-pro")
        # Confirmed live 2026-08-19: the same prompt produces wildly different
        # results run to run (fabricated logo, fabricated duplicate seal, or a
        # flat blank backdrop with no scene at all) purely from an unset seed
        # -- FLUX Fill Pro's own schema has a `seed` field ("set for
        # reproducible generation") that BFL's own docs page didn't mention.
        # Deterministic by default so a good seed can be found once (compare
        # a few, same approach used for LocalBackend) and then relied on,
        # instead of every run being an unpredictable re-roll that costs
        # real money regardless of outcome. IMAGE_GEN_SEED=random opts back
        # into a fresh seed each call.
        if seed is None:
            seed_env = os.environ.get("IMAGE_GEN_SEED", "100")
            seed = None if seed_env == "random" else int(seed_env)
        self.seed = seed
        # Not set at all before 2026-08-25 -- API used its own default
        # (60, per CLAUDE.md's live schema check) on every call. Exposed
        # here, same pattern as `seed`, to test whether pushing guidance
        # higher forces the model to commit more fully to the requested
        # scene instead of partially retaining a white-card-like remnant
        # near the product -- the exact same symptom (product "blending
        # toward the surrounding white") that LocalBackend hit with SDXL
        # and fixed via a higher guidance_scale (see CLAUDE.md). Not yet
        # confirmed this actually fixes it for THIS backend/model -- an
        # untried lever, not a verified fix.
        if guidance is None:
            guidance_env = os.environ.get("IMAGE_GEN_GUIDANCE")
            guidance = float(guidance_env) if guidance_env else None
        self.guidance = guidance

    def generate(self, reference_image, prompt, *, mode="image_to_image"):
        import base64
        import io
        import time

        import requests
        from PIL import ImageFilter

        from pipeline.images.mask import generate_product_mask, invert_for_inpainting

        # Place the original photo, centered, on a larger blank canvas so
        # there's actual room around the product for a scene to appear in.
        # The added white border is naturally picked up as "background" by
        # generate_product_mask's border-connectivity check (same brightness,
        # touches the edge) -- no separate mask-extension logic needed.
        rgb = reference_image.convert("RGB")
        w, h = rgb.size
        canvas_size = (int(w * self.PAD_FACTOR), int(h * self.PAD_FACTOR))
        offset = ((canvas_size[0] - w) // 2, (canvas_size[1] - h) // 2)
        padded = Image.new("RGB", canvas_size, "white")
        padded.paste(rgb, offset)

        buf = io.BytesIO()
        padded.save(buf, format="PNG")
        image_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

        # Real inpainting, not whole-image regeneration: mask tells the
        # model to keep the product pixels exactly and regenerate only
        # the background, in the same pass -- this is what actually fixes
        # the "pasted on" look; sending image+prompt alone does not.
        product_mask = generate_product_mask(padded)
        mask = invert_for_inpainting(product_mask)
        mask_buf = io.BytesIO()
        mask.save(mask_buf, format="PNG")
        mask_b64 = "data:image/png;base64," + base64.b64encode(mask_buf.getvalue()).decode()

        # FLUX Fill Pro has no negative_prompt parameter (confirmed against
        # BFL's own API docs -- prompt is the only text input), so unwanted
        # content has to be suppressed in the positive prompt itself. Without
        # this suffix, a real run added a fabricated "Northwind (R)" logo/icon
        # into a generated background -- brief.py's generic "no added logos
        # or text" wasn't forceful enough on its own to override whatever
        # stock-photography convention the model defaults toward.
        #
        # ROOT CAUSE of a run of bad results across THREE different seeds
        # (all came back as a flat, empty studio backdrop -- no desk, chair,
        # or props at all, despite background_prompt explicitly asking for a
        # home office desk): this suffix used to end in "unbranded plain
        # background". That was meant as "keep the background free of
        # brand marks", but the model reads "plain background" completely
        # literally -- a direct instruction to render a minimal/plain scene,
        # overriding the desk/room description entirely. Confirmed by
        # comparing seeds 7/42/100 with the old wording: all three came back
        # plain, which ruled out seed-based randomness as the cause. Fixed
        # by dropping "plain" -- "no brand marks" alone already covers the
        # actual goal without implying anything about the scene itself.
        #
        # Also tried and reverted separately: an even longer suffix telling
        # it not to duplicate the product's own printed graphics (added after
        # a garbled duplicate of the real "100% Satisfaction Guarantee" seal
        # showed up floating in a generated background). That fixed the
        # duplicate-seal problem but made the blank-background problem
        # worse, not better -- more evidence that stacking "no X" clauses on
        # a model with no real negative_prompt slot tends to crowd out the
        # positive scene description rather than surgically removing one
        # unwanted thing. If the duplicate-seal artifact recurs, solve it
        # some other way -- not with a longer version of this suffix.
        full_prompt = f"{prompt}, no watermark, no logo, no brand marks, no added text"
        input_payload = {"image": image_b64, "mask": mask_b64, "prompt": full_prompt}
        if self.seed is not None:
            input_payload["seed"] = self.seed
        if self.guidance is not None:
            input_payload["guidance"] = self.guidance
        headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
        payload = {"input": input_payload}

        # Official-model endpoint: /v1/models/{owner}/{name}/predictions,
        # no version hash. Community models instead need /v1/predictions
        # with a "version" field in the payload -- different enough that
        # switching to a community model requires more than an env var
        # change; ping me if you want to switch to one.
        resp = requests.post(
            f"https://api.replicate.com/v1/models/{self.model}/predictions",
            json=payload, headers=headers,
        )
        resp.raise_for_status()
        prediction = resp.json()

        while prediction["status"] not in ("succeeded", "failed", "canceled"):
            time.sleep(2)
            poll = requests.get(prediction["urls"]["get"], headers=headers)
            poll.raise_for_status()
            prediction = poll.json()

        if prediction["status"] != "succeeded":
            raise RuntimeError(f"Replicate prediction failed: {prediction.get('error')}")

        output_url = prediction["output"][0] if isinstance(prediction["output"], list) else prediction["output"]
        img_resp = requests.get(output_url)
        img_resp.raise_for_status()
        generated = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
        if generated.size != canvas_size:
            generated = generated.resize(canvas_size)

        # Safety net: paste the untouched original product back on top, even
        # though FLUX Fill Pro's own mask preservation already looked
        # pixel-accurate in testing -- guarantees branding/text can never
        # drift regardless of the model's behavior on any given call.
        soft_mask = product_mask.filter(ImageFilter.GaussianBlur(1))
        return Image.composite(padded, generated, soft_mask)


def _match_lighting_to_reference(background: Image.Image, hero_image: Image.Image, *, strength: float = 0.45) -> Image.Image:
    """
    Re-grades `background`'s overall color/brightness to match
    `hero_image`'s, via a real measured per-channel gain -- not another
    prompt-wording attempt.

    Confirmed necessary on a real render (2026-08-25, scissors SKU) even
    AFTER the generation prompt already asked for "bright, even, neutral
    studio lighting": the actual generated background still measured a
    real, substantial warm cast and exposure gap -- background whole-
    image mean RGB (192, 157, 116, R/B ratio ~1.65) against the hero
    photo's own whole-image mean (235, 234, 234, essentially true
    neutral, confirmed by measuring the hero's plain corner background
    separately at (255, 255, 255) too). The lighting-descriptive prompt
    phrase clearly helped visually but didn't fully deliver what it
    asked for -- this applies a real, measured correction instead of
    hoping a better-worded prompt closes the remaining gap.

    Target is the HERO PHOTO's own corner background color (not its
    whole-image mean) -- changed 2026-08-25 when generate_scene_then_
    composite_product switched from pasting just the segmented product
    to pasting the ENTIRE hero photo (see that function's docstring).
    With the whole photo now being blended in directly, what has to
    match at the seam is the hero's REAL background color -- and the
    hero's whole-image mean (used previously) is dragged well below
    that by its own dark product pixels (this photo: whole-image mean
    ~235 vs. corner background a true 255), so correcting toward the
    whole-image mean under-corrected the background and left the pasted
    photo's true-white rectangle visibly brighter than its surroundings.
    The generated background side still uses its own whole-image mean
    (no plain neutral patch to sample there, still a wood/prop scene),
    so this comparison is intentionally asymmetric now -- each side
    measured the way that's actually meaningful for it, not "the same
    method on both sides" as a first version of this function reasoned
    (correct for the old architecture, not this one).

    `strength` (0-1) damps the correction rather than applying it in
    full -- full gray-world correction assumes the whole scene SHOULD
    average to neutral, which isn't true for real wood (a genuinely
    warm-colored material, correctly so); damping corrects the light's
    color cast without fully flattening the wood's real material color.
    Gain is also clamped to a sane range so a scene with unusual color
    balance (e.g. mostly-dark) can't produce a wild, implausible shift.

    Default 0.45, calibrated (not guessed) against this same real photo:
    `strength=0.85` (the first value tried) DID eliminate the halo, but
    a multiplicative gain hits already-bright regions hardest -- it blew
    out ~29% of the frame to (250,250,250)+ (the plant pot, notebook
    cover), a visibly overexposed result. Swept 0.3/0.45/0.6 locally
    (reusing the same downloaded background, no extra API cost) and
    picked 0.45 -- clipped fraction dropped to ~1.7%, halo still
    resolved, no visible overexposure. Re-check against a fresh sweep
    if this is ever reused on a product/scene with a very different
    brightness profile -- not guaranteed to be the right value generally,
    only confirmed for photos in this same brightness range.
    """
    import numpy as np

    hero_arr = np.asarray(hero_image.convert("RGB"), dtype=np.float64)
    h, w, _ = hero_arr.shape
    p = min(20, w // 4, h // 4) or 1
    corners = np.concatenate([
        hero_arr[:p, :p].reshape(-1, 3), hero_arr[:p, -p:].reshape(-1, 3),
        hero_arr[-p:, :p].reshape(-1, 3), hero_arr[-p:, -p:].reshape(-1, 3),
    ])
    target = corners.mean(axis=0)

    bg_arr = np.asarray(background.convert("RGB"), dtype=np.float64)
    current = bg_arr.mean(axis=(0, 1))

    gain = target / np.maximum(current, 1.0)
    gain = 1.0 + strength * (gain - 1.0)
    gain = np.clip(gain, 0.5, 2.0)

    corrected = np.clip(bg_arr * gain, 0, 255).astype(np.uint8)
    return Image.fromarray(corrected)


def compute_composite_geometry(hero_image: Image.Image, canvas_size: tuple[int, int], *,
                                product_height_frac: float = 0.55, vertical_frac: float = 0.5) -> dict:
    """
    The placement/sizing math `generate_scene_then_composite_product` uses
    to lay the hero photo onto a `canvas_size` background, factored out so
    `validate.py` can independently check a finished composite against
    what SHOULD have been used -- e.g. "is there a colored prop pixel
    where the clear zone should have kept things blank" or "is the
    contact shadow within its expected width/darkness" -- without
    re-deriving (and risking drift from) this same geometry a second
    time. Deliberately returns only geometry (crop bounds, scale, pixel
    positions, the measured target_rgb/noise_std), not any generated or
    composited pixels -- callers that need those still call the full
    generate function.

    Added 2026-08-26 specifically so the real defects found and fixed in
    this session (a visible seam/color-clash where a prop wasn't kept
    clear of the pasted rectangle, an oversized/over-dark contact
    "halo" shadow) could be turned into an automated validate.py check,
    at the user's explicit request, instead of relying on manual visual
    review to catch a regression of either one in a future generation.

    vertical_frac: where the pasted rectangle sits vertically, as a
    fraction of the leftover (canvas_height - target_h) space above it
    -- 0.5 (default) centers it, matching every product's behavior
    before this parameter existed. Added 2026-08-28 at the user's
    request for the mesh_letter_holder SKU: a vertically-centered paste
    left too little clearance above the product on a scene whose props
    (laptop, notebook) sat close to the top edge, causing a visible
    overlap on some seeds. A higher value (e.g. 0.65) pushes the pasted
    rectangle further down, trading bottom clearance for more room at
    the top -- a per-call override, not a change to the default, so
    every other product's already-approved composite geometry is
    unaffected unless a caller explicitly asks for something other than
    centered.
    """
    import numpy as np

    from pipeline.images.mask import generate_product_mask, generate_product_mask_precise

    hero_full = hero_image.convert("RGB")
    product_mask = generate_product_mask_precise(hero_full)
    mask_arr = np.array(product_mask) > 20

    # Fallback to the simpler, fixed-tolerance mask when the Otsu-based
    # one implausibly under-segments the product -- confirmed as a real,
    # product-specific failure (2026-08-26, a third scissors SKU): this
    # photo's brushed-steel blade is bright/reflective enough that
    # Otsu's single global threshold folded most of the blade in with
    # the white background, leaving only a thin sliver of the blade's
    # darker highlight edge classified as "product" (5.2% foreground vs.
    # the simpler mask's 14% on the same photo -- nearly 3x more area).
    # That thin-sliver mask, used to decide which CROP pixels get
    # flattened toward white before pasting, flattened most of the real
    # blade too -- the composited product looked warped/thinned, not
    # just mis-measured. `generate_product_mask` (flat 25-level
    # tolerance from the corner brightness, not Otsu) segmented this
    # same photo correctly, and is already what overlays.py's dimension/
    # feature callouts use -- confirmed by this photo's own dimensions/
    # features overlays rendering correctly, unlike this function's
    # Otsu-based mask.
    #
    # Threshold calibrated against REAL measured ratios, not guessed --
    # an initial 0.6 cutoff was tried first and would have also
    # (wrongly) triggered the fallback on two already-shipped, already-
    # visually-confirmed-good hero photos from other SKUs (ratios 0.594
    # and 0.477) -- there is real, product-to-product variance in how
    # much the precise mask's own erosion/Otsu-adaptiveness shrinks it
    # relative to the plain mask, even for photos with no actual bug.
    # Measured across all 4 hero photos from the two prior scissors SKUs
    # (0.622, 0.594, 0.621, 0.477 -- all confirmed visually correct) vs.
    # this photo's own ratio (0.368), there's a real, if not huge, gap
    # between the lowest known-good value and this known-bad one. 0.42
    # sits in that gap.
    fallback_mask = generate_product_mask(hero_full, feather=0)
    fallback_arr = np.array(fallback_mask) > 127
    if mask_arr.sum() < 0.42 * fallback_arr.sum():
        product_mask = fallback_mask
        mask_arr = fallback_arr
    ys, xs = np.where(mask_arr)
    prod_x0, prod_x1, prod_y0, prod_y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bbox_margin = int(max(prod_x1 - prod_x0, prod_y1 - prod_y0) * 0.06)
    crop_x0 = max(0, prod_x0 - bbox_margin)
    crop_y0 = max(0, prod_y0 - bbox_margin)
    crop_x1 = min(hero_full.width, prod_x1 + bbox_margin)
    crop_y1 = min(hero_full.height, prod_y1 + bbox_margin)
    crop_w, crop_h = crop_x1 - crop_x0, crop_y1 - crop_y0
    # Product bbox re-expressed in the crop's own coordinates (matches
    # generate_scene_then_composite_product's own variable reuse).
    prod_x0, prod_x1 = prod_x0 - crop_x0, prod_x1 - crop_x0
    prod_y0, prod_y1 = prod_y0 - crop_y0, prod_y1 - crop_y0
    # The LONGER of the product's own two real extents (not always the
    # vertical one) -- every product this pipeline had seen until now
    # happened to be taller than it is wide in its hero photo, so using
    # the y-extent alone here worked by coincidence, not by design.
    # Confirmed as a real bug on a horizontally-oriented product (a
    # third scissors SKU, hero photo laid out with blades pointing
    # sideways rather than up): scaling by the (small) vertical extent
    # to reach product_height_frac of the canvas blew the (large)
    # horizontal extent out to nearly 1.4x the canvas width, rendering
    # a product that didn't fit in frame at all. Using the longer axis
    # regardless of which one it is keeps `product_height_frac` doing
    # what its name implies -- capping the product's own longest visible
    # dimension to that fraction of the frame -- for any orientation.
    product_bbox_dominant = max(1, prod_x1 - prod_x0, prod_y1 - prod_y0)

    hero_full_arr = np.asarray(hero_full, dtype=np.float64)
    p = 20
    corners = np.concatenate([
        hero_full_arr[:p, :p].reshape(-1, 3), hero_full_arr[:p, -p:].reshape(-1, 3),
        hero_full_arr[-p:, :p].reshape(-1, 3), hero_full_arr[-p:, -p:].reshape(-1, 3),
    ])
    target_rgb = tuple(int(v) for v in corners.mean(axis=0))
    noise_std = float(np.std(corners))

    bw, bh = canvas_size
    target_product_dim = int(max(bw, bh) * product_height_frac)
    scale = target_product_dim / product_bbox_dominant
    target_w = max(1, int(crop_w * scale))
    target_h = max(1, int(crop_h * scale))
    px, py = (bw - target_w) // 2, int((bh - target_h) * vertical_frac)
    clear_margin = int(max(target_w, target_h) * 0.08)

    shadow_x0 = px + int(prod_x0 * scale)
    shadow_x1 = px + int(prod_x1 * scale)
    shadow_top = py + target_h
    shadow_w = max(1, shadow_x1 - shadow_x0)
    shadow_blur = int(shadow_w * 0.08) or 1
    shadow_h = int(shadow_w * 0.05) or 1

    return {
        "px": px, "py": py, "target_w": target_w, "target_h": target_h,
        "scale": scale, "target_rgb": target_rgb, "noise_std": noise_std,
        "clear_margin": clear_margin,
        "prod_x0": prod_x0, "prod_x1": prod_x1, "prod_y0": prod_y0, "prod_y1": prod_y1,
        "crop_x0": crop_x0, "crop_y0": crop_y0, "crop_x1": crop_x1, "crop_y1": crop_y1,
        "shadow_x0": shadow_x0, "shadow_x1": shadow_x1, "shadow_top": shadow_top,
        "shadow_blur": shadow_blur, "shadow_h": shadow_h,
        "product_mask": product_mask,  # full-resolution mask -- callers that need pixel-level product/background separation (not validate.py) can reuse this instead of re-segmenting
    }


# Appended to a scene prompt ONLY when the cut-out compositor will be
# used. It is a constraint of the TECHNIQUE, not a property of the
# product's scene concept, which is why it lives here and not in
# brief.py -- the rectangle path's scenes must stay exactly as they
# are, since those were tuned over many rounds.
#
# Why it is needed, measured across 6 real products (2026-09-28):
# hero photos are straight-on product shots, so a flat 2D cut-out has
# no angle with which to meet a receding surface. Every scene shot
# perfectly overhead composited correctly (black_binder_notebook,
# mesh_letter_holder, wall_file_holder); every scene with perspective
# left the product visibly hanging in mid-air (633757 hovering in
# front of a coffee jar, 24581662 standing upright on nothing,
# recycled_desktop_stapler floating inside a drawer whose own prompt
# asks for "a slight angle, not perfectly overhead"). 6 of 6 explained
# by camera geometry alone.
#
# The rectangle path never showed this because its white clear_zone
# erased the surface the product was failing to sit on.
_FLATLAY_CLAUSE = (
    " CAMERA, and this overrides any other framing implied above: shoot "
    "straight down from directly overhead, lens perpendicular to the "
    "surface, a true flat-lay. The surface fills the whole frame and is "
    "parallel to the image plane. No receding perspective, no vanishing "
    "point, no horizon, no visible walls, no table edge, and nothing "
    "standing upright -- every object lies flat on the surface, seen "
    "from above."
)


# Measured 2026-10-01, on a real complaint that composited products
# "are placed irrelevant to the scene": the generated background came
# back as heavy bokeh (Laplacian variance 7-11 at the frame corners)
# while the pasted cut-out is tack sharp (2293) -- the product is 219x
# sharper than the scene it supposedly sits in. Nothing anywhere in
# brief.py or backend.py constrained focus, so the scene model was free
# to render shallow depth of field, and did.
#
# It is not a one-off. Re-measuring the 10-product cut-out sweep, even
# images accepted at the time run 2x-13x. A real photograph cannot have
# its subject 200x sharper than everything around it, which is exactly
# what the eye reads as "pasted on" even when it cannot name why.
#
# Fixed at source rather than corrected afterwards, which is this
# project's own repeatedly-learned lesson (see the white-surface fix):
# prefer making the generated content match a property we control over
# generating freely and reconciling later. A deep-focus scene has no
# mismatch to reconcile.
#
# Cut-out path only. On the full-redraw path the model draws the
# product itself, so its own bokeh is consistent and wanted.
_DEEP_FOCUS_CLAUSE = (
    " FOCUS: everything in the frame is in sharp focus, front to back. "
    "Deep depth of field, small aperture, no bokeh, no background blur, "
    "no shallow depth of field, no tilt-shift, nothing out of focus "
    "anywhere in the image."
)


# How much real surface a flat-lay frame shows. This constant decides
# every product's size, and it is the weakest number in this file --
# the generator never reports what scale it drew, so it cannot be
# measured, only calibrated.
#
# Two candidate calibrations, and the gap between them is the honest
# uncertainty: assuming a desk fills the frame gives ~40in, while
# back-solving from renders actually judged to look right
# (black_binder_notebook, 9.5in, good at 0.55 -> ~17in;
# mesh_letter_holder, 7.1in, good at 0.55 -> ~13in) gives ~15in. 22 is
# a deliberate middle, chosen because at 40 almost everything collapses
# to the lower clamp and at 15 almost everything hits the upper one --
# either extreme throws away the relative ordering that is the real
# point here.
#
# What this genuinely fixes is NOT absolute scale, which remains a
# guess, but RELATIVE scale: a 60in chair mat and a 6in stapler were
# both rendered at 55% of frame. Now they are not.
_SCENE_EXTENT_INCHES = 22.0
_FRAC_MIN, _FRAC_MAX = 0.20, 0.62


def suggest_product_frac(details: dict, default: float = 0.55) -> float:
    """How much of the frame this product should occupy, from its real size.

    Uses `real_dimensions` where ProductHub supplied them (90 of 142
    products at the time of writing). Falls back to `default` when
    there is no real measurement, rather than guessing from pixels --
    the hero photo's own framing says nothing about physical size.

    Clamped at both ends on purpose: below _FRAC_MIN even a correctly
    scaled small item is too small to read as a listing image, and
    above _FRAC_MAX a genuinely large one swamps the scene and stops
    looking like a photograph of a room.
    """
    rd = (details or {}).get("real_dimensions") or {}
    vals = [float(v) for v in rd.values()
            if isinstance(v, (int, float)) and 0 < float(v) < 120]
    if not vals:
        return default
    return max(_FRAC_MIN, min(_FRAC_MAX, max(vals) / _SCENE_EXTENT_INCHES))


def generate_background_scene(scene_prompt: str, *, seed: int | None = None,
                              api_token: str | None = None) -> Image.Image:
    """Just the text-to-image background, with no product in it.

    Split out of generate_scene_then_composite_product so the SAME
    generated scene can be composited more than one way -- which is the
    only honest way to compare the rectangle path against the cut-out
    path, since re-generating would change the scene underneath the
    comparison.
    """
    import io
    import time

    import requests

    api_token = api_token or os.environ.get("REPLICATE_API_TOKEN")
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}

    # 1. Background scene, generated with ZERO knowledge that a product
    # will later be placed into it -- no image, no mask, this call is
    # indistinguishable from generating a plain empty-desk photo.
    scene_payload = {"prompt": scene_prompt, "aspect_ratio": "1:1", "output_format": "png"}
    if seed is not None:
        scene_payload["seed"] = seed
    resp = requests.post(
        "https://api.replicate.com/v1/models/black-forest-labs/flux-1.1-pro/predictions",
        json={"input": scene_payload}, headers=headers,
    )
    resp.raise_for_status()
    prediction = resp.json()
    while prediction["status"] not in ("succeeded", "failed", "canceled"):
        time.sleep(2)
        poll = requests.get(prediction["urls"]["get"], headers=headers)
        poll.raise_for_status()
        prediction = poll.json()
    if prediction["status"] != "succeeded":
        raise RuntimeError(f"background scene generation failed: {prediction.get('error')}")
    output_url = prediction["output"][0] if isinstance(prediction["output"], list) else prediction["output"]
    img_resp = requests.get(output_url)
    img_resp.raise_for_status()
    background = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
    return background


def _focus_match(hero_r, mask_r, background, px, py, tw, th, *,
                 target_ratio=4.0, max_blur_frac=0.05):
    """Soften the cut-out until it is no sharper than its surroundings
    plausibly allow, and report the ratio.

    Why this exists: measured 2026-10-01, a pasted pen was 22.8x sharper
    than the objects lying beside it on the same surface. The eye reads
    that instantly as "pasted on" even when every object in the picture
    is individually correct, and the AI reviewer passed the same image
    as fully compliant.

    Two things were tried first and are recorded so they are not
    repeated:
      * Asking the SCENE for deep focus (_DEEP_FOCUS_CLAUSE). Measured
        no effect at all -- scene sharpness 10 before, 11 after. The
        model ignores it, which by this project's own rule means the
        lever is wrong, not the wording.
      * Comparing the product against the frame CORNERS. That conflates
        ordinary background bokeh -- which is correct photography -- with
        the real defect, and overstated this case as 217x. The honest
        comparison is the ring immediately around the paste site, which
        is the same depth plane as the product.

    Deliberately does NOT blur to a 1:1 match. A photographic subject
    sitting near the focal plane really is somewhat crisper than its
    surroundings, and a lifestyle image still has to show the product
    legibly -- blurring a pen until it matched a heavily defocused
    backdrop would destroy the thing the picture is of. target_ratio=4
    keeps the product the clear subject while removing the impossible
    gap, and max_blur_frac caps how far this can ever go.
    """
    import numpy as np
    from PIL import ImageFilter
    try:
        from scipy import ndimage
    except Exception:
        return hero_r, mask_r, None

    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
    lap = lambda a: float(ndimage.convolve(np.asarray(a, float), k).var())
    bw, bh = background.size

    # The ring hugging the paste site, product area excluded.
    m = int(max(tw, th) * 0.35)
    rx0, rx1 = max(0, px - m), min(bw, px + tw + m)
    ry0, ry1 = max(0, py - m), min(bh, py + th + m)
    if rx1 - rx0 < 8 or ry1 - ry0 < 8:
        return hero_r, mask_r, None
    sub = np.asarray(background.convert("L"), float)[ry0:ry1, rx0:rx1]
    keep = np.ones(sub.shape, bool)
    keep[max(0, py - ry0):py - ry0 + th, max(0, px - rx0):px - rx0 + tw] = False
    if keep.sum() < 200:
        return hero_r, mask_r, None
    local = float(ndimage.convolve(sub, k)[keep].var())

    prod = lap(hero_r.convert("L"))
    if local <= 0 or prod / local <= target_ratio:
        return hero_r, mask_r, prod / max(local, 1e-6)

    # Smallest blur that brings it into range -- bounded by TWO caps,
    # because the first version of this destroyed the product.
    #
    # Bug 1: the search assigned the largest tried radius when no
    # candidate met the target, so an unreachable target produced
    # MAXIMUM blur instead of none.
    # Bug 2: the cap scaled off max(tw, th). For a long thin product
    # (a pen pasted at 68x563) that allowed a ~7px blur against a 68px
    # width. Measured result: product sharpness 2338 -> 5, i.e. mush
    # reported as a healthy 3.2x ratio, because blurring both sides of
    # a ratio always "succeeds".
    #
    # So: size the cap off the NARROW dimension, which is what carries
    # legibility, and refuse any radius that costs more than half the
    # product's own detail. Matching the scene is never worth destroying
    # the thing the picture is of -- if the gap cannot be closed within
    # those bounds, leave it and let the backstop warn instead.
    cap = max(0.4, min(tw, th) * max_blur_frac)
    floor = prod * 0.5
    r = 0.0
    for cand in [x * 0.2 for x in range(1, 60)]:
        if cand > cap:
            break
        s = lap(hero_r.filter(ImageFilter.GaussianBlur(cand)).convert("L"))
        if s < floor:
            break                   # would cost too much real detail
        r = cand
        if s / local <= target_ratio:
            break
    if r <= 0:
        return hero_r, mask_r, prod / local
    out = hero_r.filter(ImageFilter.GaussianBlur(r))
    # A defocused object has a soft silhouette too -- a razor-sharp alpha
    # edge around a blurred product is its own tell.
    out_mask = mask_r.filter(ImageFilter.GaussianBlur(max(0.5, r * 0.5)))
    return out, out_mask, lap(out.convert("L")) / local


def composite_product_onto_background(background: Image.Image, hero_image: Image.Image, *,
                                      product_height_frac: float = 0.55,
                                      vertical_frac: float = 0.62,
                                      mask_model: str = "birefnet-general",
                                      shadow_opacity: int = 70,
                                      margin_frac: float = 0.02,
                                      match_focus: bool = True,
                                      warnings: list | None = None) -> Image.Image:
    """
    Paste the product -- and ONLY the product -- onto an already-generated
    background, using a learned mask as the alpha channel.

    This is the cut-out path. It exists as an alternative to the
    rectangle-plus-clear_zone approach in
    generate_scene_then_composite_product(), and it is worth being
    precise about why that one looks the way it does, because every
    piece of it was a rational response to the previous piece:

      classical masks could not be trusted (a white product on a white
      background came back as a skeleton, and a real through-hole was
      indistinguishable from a printed graphic)
        -> so paste the WHOLE hero rectangle, white studio backdrop and all
        -> but a white rectangle on a colored scene has a visible seam
        -> so paint a white `clear_zone` around it to hide the seam
        -> which flattens 26-53% of the generated frame to blank white
           (measured on three real products, 2026-09-25)

    That last step is the "too much white space", the washed-out props,
    and the soft rectangular boundary. None of it is needed once the
    mask is right: this function pastes an actual silhouette, so there
    is no rectangle edge to hide and nothing to flatten.

    Deliberately does NOT call _match_lighting_to_reference. That exists
    to drag the generated scene toward the hero photo's own background
    color (near-white), which only ever made sense when a white
    rectangle was about to be pasted into it. With a cut-out it would
    wash out the scene for no benefit.

    vertical_frac defaults LOWER than the rectangle path's 0.5. That is
    a measured consequence of removing the clear_zone, not a style
    preference: the white zone used to bulldoze whatever sat behind the
    product, so centering it always "looked" grounded. With the scene
    left intact, a centered product in a perspective shot visibly floats
    above the surface and in front of foreground props. Measured on
    633757 against one fixed background (2026-09-25): 0.50 floats over
    a coffee jar, 0.72 sits on the counter, 0.62 is a reasonable
    default for both perspective and flat-lay scenes. Tuned on one
    product -- worth a per-scene eye, and it is a parameter for that
    reason.

    The shadow is derived from the real silhouette rather than drawn as
    an ellipse -- a squashed, blurred copy of the product's own mask at
    its base. An ellipse under scissors reads as a floating blob; the
    product's own outline reads as contact.
    """
    import numpy as np
    from PIL import ImageFilter

    from pipeline.images.mask import generate_product_mask_ai

    bw, bh = background.size
    # A learned mask is better than the classical one on most products
    # and dramatically better on some -- but it is a SALIENT-OBJECT
    # model, and "most visually salient thing" is not always "the
    # product". Measured failure (binder-yellow-1in, 2026-09-28): the
    # binder's own front cover is a white panel carrying a dark printed
    # insert graphic, and BiRefNet cut out the GRAPHIC, discarding the
    # binder holding it -- 27% coverage against classical CV's correct
    # 74.7%.
    #
    # Two automatic detectors for this were tried and BOTH failed, so
    # do not reach for a third without reading this:
    #   * mask fragmentation -- every mask tested, including the broken
    #     one, is a single connected component (thin bridges join the
    #     pieces). No signal at all.
    #   * AI-bbox vs classical-bbox ratio -- looked clean (good cases
    #     0.86-1.02, the broken binder 0.53) until 24581662 came in at
    #     0.22 as a CORRECT cut: there BiRefNet rightly kept only the
    #     pen and discarded the "36 Retractable pens" marketing text
    #     that classical CV keeps. 0.22 good against 0.53 bad means the
    #     ratio does not separate them.
    #
    # So this is a per-product fact that cannot currently be derived,
    # which is the same conclusion this project reached for depth_side,
    # has_depth_face and multipack_crop_height_frac -- and it is
    # handled the same way, by letting a human record it once.
    # Decided by the CALLER, which knows the sku -- see
    # batch_runner._cutout_ok(). Not detected here: hero photos arrive
    # as Image.open(...).convert("RGB"), and convert() drops .filename,
    # so this function has no reliable way to know which product it is
    # looking at.
    mask_full = generate_product_mask_ai(hero_image, model=mask_model)
    arr = np.asarray(mask_full) > 127
    if not arr.any():
        raise ValueError("learned mask found no product in the hero photo")
    ys, xs = np.where(arr)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    # Crop to the real silhouette. Unlike the rectangle path there is no
    # reason to keep any studio background, so the margin is only there
    # to avoid clipping an anti-aliased edge.
    pad = int(max(x1 - x0, y1 - y0) * margin_frac)
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(hero_image.width, x1 + pad), min(hero_image.height, y1 + pad)
    hero_crop = hero_image.crop((cx0, cy0, cx1, cy1))
    mask_crop = mask_full.crop((cx0, cy0, cx1, cy1))

    scale = (max(bw, bh) * product_height_frac) / max(hero_crop.width, hero_crop.height)
    tw, th = max(1, int(hero_crop.width * scale)), max(1, int(hero_crop.height * scale))
    hero_r = hero_crop.resize((tw, th), Image.LANCZOS)
    mask_r = mask_crop.resize((tw, th), Image.LANCZOS)

    px = (bw - tw) // 2
    py = int((bh - th) * vertical_frac)

    # Match the cut-out's sharpness to what surrounds it before anything
    # is drawn, so the shadow is derived from the same softened mask.
    focus_ratio = None
    if match_focus:
        try:
            hero_r, mask_r, focus_ratio = _focus_match(
                hero_r, mask_r, background, px, py, tw, th)
        except Exception:
            pass        # never let a cosmetic pass break a generation

    canvas = background.copy()

    # Ground shadow from the product's own outline: squash it flat,
    # sit it at the base, blur it. Follows the real shape, so a pair of
    # scissors casts a scissors-shaped shadow rather than a blob.
    sh_h = max(2, int(th * 0.10))
    squashed = mask_r.resize((tw, sh_h), Image.LANCZOS)
    shadow = Image.new("L", canvas.size, 0)
    shadow.paste(squashed, (px, py + th - sh_h // 2))
    blur = max(2, int(max(tw, th) * 0.025))
    shadow = shadow.filter(ImageFilter.GaussianBlur(blur))
    shadow = shadow.point(lambda v: int(v * shadow_opacity / 255))
    canvas = Image.composite(Image.new("RGB", canvas.size, (0, 0, 0)), canvas, shadow)

    canvas.paste(hero_r, (px, py), mask_r)

    # Residual focus mismatch, measured against the ring immediately
    # around the paste site (the same depth plane), NOT the frame
    # corners -- corners conflate ordinary background bokeh, which is
    # correct photography, with the real defect.
    #
    # This is now a backstop behind _focus_match rather than the only
    # line of defense: it fires when the cap on blurring was not enough
    # to close the gap. Threshold 8x sits above the matcher's own 4x
    # target with headroom, and above the 4.9x measured on an in_use
    # image that reads fine.
    if warnings is not None and focus_ratio is not None and focus_ratio > 8.0:
        warnings.append(
            "the product is still %.0fx sharper than what surrounds it, so it "
            "reads as pasted on rather than photographed in the scene"
            % focus_ratio)
    return canvas


def generate_scene_then_composite_product(hero_image: Image.Image, scene_prompt: str, *,
                                           seed: int | None = None, api_token: str | None = None,
                                           product_height_frac: float = 0.55,
                                           vertical_frac: float = 0.5,
                                           flatten_grain_std_override: float | None = None,
                                           use_cutout: bool | None = None,
                                           details: dict | None = None,
                                           warnings: list | None = None) -> Image.Image:
    """
    A fundamentally different generation strategy from ReplicateBackend.generate()
    above, built specifically to work around a bias that ~10 rounds of prompt/
    seed/guidance tuning on THAT method never budged (real scissors SKU,
    2026-08-25 -- see CLAUDE.md's long "white card" debugging history).

    ReplicateBackend.generate() always sends the model an image whose only
    real content is the product isolated on plain white (a real Amazon
    main-image requirement) plus a mask saying "regenerate everything
    else". The working theory, after every other lever failed: that
    "isolated product on white, being extended into a scene" framing
    itself is a strong trained association with e-commerce catalog/card
    photography, independent of what the text prompt asks for -- no
    wording fully overrode it across 4+ seeds.

    This function removes that framing entirely instead of fighting it:
    the background scene is generated by PURE text-to-image
    (black-forest-labs/flux-1.1-pro -- no image, no mask, no product
    reference at all, confirmed via this model's own live Replicate
    schema, not assumed from docs), so there's no "product being
    inpainted" signal to trigger the bias in the first place. The real
    product is then composited onto that clean background ourselves,
    deterministically (PIL, reusing mask.py's segmentation, same as the
    rest of this pipeline) -- this is the "segment and composite"
    approach documented for the old, removed LocalBackend, just with the
    background now sourced from Replicate instead of guessed/stocked.

    Known real risk (documented for that same old LocalBackend): the
    hero photo's camera angle needs to roughly match the generated
    background's perspective or the product looks pasted-on. Lower risk
    here than it was there -- both this pipeline's hero photos and the
    scene_prompt below are explicitly flat-lay/top-down, not arbitrary
    angles -- but not zero; check the actual composite by eye, same as
    everywhere else in this pipeline.

    ARCHITECTURE CHANGE, 2026-08-25 (by direct request, after 5 rounds
    of chasing edge-compositing bugs): this function used to segment the
    product out (`mask.generate_product_mask_precise`), crop tightly to
    its own bbox, and paste JUST the product -- pixel-by-pixel -- onto
    the new background, using its mask (with holes punched through for
    through-holes like finger loops) as the paste alpha. That approach
    produced a genuine, unbroken chain of real bugs, each fixed and each
    revealing the next: a fixed-tolerance mask missing a soft shadow
    gradient, through-holes misclassified as solid product, a synthetic
    contact shadow bleeding into those holes, raw per-pixel segmentation
    noise along reflective edges, and finally the generated background's
    own local non-uniformity showing through the holes even after all
    of the above were fixed. Every one of these was a real, different
    mechanism -- and every one of them was a DIRECT consequence of
    trying to reconcile a complex, organic, holed product silhouette
    with a background it has no pixel-level relationship to.

    Fixed by removing the problem instead of continuing to patch it: paste
    the ENTIRE hero photo -- product AND its own already-correct white
    background together, exactly as photographed -- onto the new scene,
    instead of segmenting out just the product. The hero photo's interior
    is already internally consistent (it's a real photograph; the product
    and its background were captured together, with no seam between
    them, no holes issue, no segmentation noise -- because none of that
    pixel-level reconciliation is happening anymore). The only thing that
    now needs to blend into the new scene is a single flat rectangular
    boundary, not a holed, organically-shaped, potentially-noisy silhouette
    -- and since the hero photo's background and the new scene's surface
    are both being driven toward the SAME white (see `_match_lighting_
    to_reference` and the white-surface prompt template in `brief.py`),
    that boundary is close to invisible by construction, not because of
    careful per-pixel matching.

    `mask.generate_product_mask_precise` is still used, but ONLY to
    measure the product's real pixel extent within the hero photo -- for
    SIZING (how large to scale the whole photo so the product ends up a
    natural size in the new frame) and for placing the contact shadow
    near the product's real base. No mask pixel is ever used as a paste
    alpha anymore, so a wrong/noisy/holed mask can no longer produce a
    visible defect in the final image the way it did in every bug above.
    """
    import numpy as np
    from PIL import ImageDraw, ImageFilter


    if use_cutout is None:
        use_cutout = os.environ.get("COMPOSITE_CUTOUT", "").strip().lower() in ("1", "true", "yes")
    scene_prompt_used = (scene_prompt + _FLATLAY_CLAUSE + _DEEP_FOCUS_CLAUSE) \
        if use_cutout else scene_prompt
    background = generate_background_scene(scene_prompt_used, seed=seed, api_token=api_token)
    # Cut-out path: a learned mask makes the rectangle+clear_zone
    # workaround unnecessary. Opt in per call, or globally with
    # COMPOSITE_CUTOUT=1, so the legacy path stays reachable and
    # unchanged while the two are being compared on real output.
    if use_cutout:
        # Size from the product's real measurements when we have them.
        # Applied on this path ONLY -- the rectangle path's 0.55 is
        # entangled with its clear_zone geometry and is left alone.
        frac = suggest_product_frac(details, default=product_height_frac) if details \
            else product_height_frac
        return composite_product_onto_background(
            background, hero_image, product_height_frac=frac,
            vertical_frac=vertical_frac, warnings=warnings)
    background = _match_lighting_to_reference(background, hero_image)

    # 2. Measure the product's real extent within the hero photo, and
    # crop to its bbox plus a modest margin -- NOT the full square hero
    # photo. generate_product_mask_precise is used purely as a
    # measurement tool here (for the crop rectangle and for shadow
    # placement below), not for any pixel-level cutout/paste -- the
    # actual paste is still this whole rectangular crop, just a tighter
    # one, so none of the organic-silhouette bugs from the earlier
    # architecture (holes, edge noise, etc.) come back.
    #
    # Cropping to the bbox (not the whole photo) turned out to matter a
    # lot in practice, confirmed on a real render (2026-08-25): the
    # closed-scissors hero photo is a 4404x4404 SQUARE, but the product
    # itself is only ~1650px WIDE within it (scissors are tall and
    # narrow) -- pasting the whole square photo carried a large amount
    # of empty white space on either side of the product along for the
    # ride, and that extra width was large enough to visibly overlap
    # nearby props (a pen, a stapler) the AI had placed assuming a
    # narrower clear zone, creating a visible seam right at the
    # rectangle's edge where it crossed through them.
    hero_full = hero_image.convert("RGB")
    geom = compute_composite_geometry(hero_full, background.size, product_height_frac=product_height_frac,
                                       vertical_frac=vertical_frac)
    product_mask = geom["product_mask"]
    prod_x0, prod_x1, prod_y0, prod_y1 = geom["prod_x0"], geom["prod_x1"], geom["prod_y0"], geom["prod_y1"]
    crop_x0, crop_y0, crop_x1, crop_y1 = geom["crop_x0"], geom["crop_y0"], geom["crop_x1"], geom["crop_y1"]
    target_rgb, noise_std = geom["target_rgb"], geom["noise_std"]
    scale = geom["scale"]
    px, py, target_w, target_h = geom["px"], geom["py"], geom["target_w"], geom["target_h"]
    clear_margin = geom["clear_margin"]
    shadow_x0, shadow_x1, shadow_top = geom["shadow_x0"], geom["shadow_x1"], geom["shadow_top"]
    shadow_blur, shadow_h = geom["shadow_blur"], geom["shadow_h"]
    hero = hero_full.crop((crop_x0, crop_y0, crop_x1, crop_y1))

    # Flatten the CROP's own background pixels (everything that isn't the
    # product) toward the hero photo's true corner white, before pasting.
    # Confirmed necessary on a real render (2026-08-25, opened-scissors
    # in_use image): even with the crop edges themselves close to white,
    # a faint but real rectangular "box" was still visible against the
    # corrected pure-white generated background at 3x contrast -- the
    # hero photo's own soft studio vignette (documented earlier this
    # session as a genuine, gradual shadow gradient near the product, not
    # segmentation noise) extends inward across a meaningful portion of
    # the crop, not just its outermost edge pixels, so sampling only the
    # very edge (as done elsewhere in this function) missed it. Only the
    # product_mask's BACKGROUND pixels are touched -- the product itself
    # is read from `product_mask` and left completely untouched, so this
    # can never alter real product color/branding, only the photo's own
    # (unwanted) background shading. This mask is used PURELY as an
    # internal color correction here, never as the paste alpha -- the
    # actual paste is still the whole rectangle via `blend_mask` below,
    # so none of the earlier organic-silhouette bugs (holes, edge noise)
    # apply to this step.
    product_mask_crop = product_mask.crop((crop_x0, crop_y0, crop_x1, crop_y1))
    bg_within_crop = product_mask_crop.point(lambda v: 0 if v > 20 else 255)
    # MinFilter, not MaxFilter -- this mask's 255 means "background, will
    # be flattened". Shrinking (not growing) that region is what keeps
    # the flatten zone clear of the product's real edge; a first version
    # used MaxFilter here, which actually GREW the flatten zone into the
    # product instead, confirmed by re-checking "product pixels unchanged"
    # on a real test before this was caught. Fixed, small pixel counts
    # (not scaled to bbox_margin) -- a first attempt tied the blur radius
    # to bbox_margin*0.3 (~60px on a real photo), which massively
    # overshot: confirmed via a direct before/after pixel diff that it
    # bled into 86% of the PRODUCT's own pixels (mean diff 34, max 146),
    # not just its edge. erode=25px/blur=10px confirmed via the same
    # diff check to touch ZERO product pixels while still meaningfully
    # improving the background (243 -> 251 mean, real photo).
    bg_within_crop = bg_within_crop.filter(ImageFilter.MinFilter(25 * 2 + 1))
    bg_within_crop = bg_within_crop.filter(ImageFilter.GaussianBlur(10))
    hero = Image.composite(Image.new("RGB", hero.size, target_rgb), hero, bg_within_crop)

    # 3. Scale the cropped photo so the real product ends up the same
    # natural size as before (product_height_frac of the new frame's
    # height, per `geom`), then blend its rectangular boundary into the
    # background with a soft feather -- a much simpler problem than
    # matching an organic, holed silhouette, because the interior is
    # already internally consistent.
    hero_resized = hero.resize((target_w, target_h), Image.LANCZOS)

    # Guarantee a clear zone around the pasted rectangle, rather than
    # hoping the AI-generated scene happened to leave one. Added after a
    # real, repeated problem: a colored prop (a yellow paper sheet, on
    # one real render) landing right where the rectangle's edge falls
    # creates a genuine COLOR DISCONTINUITY (white photo backdrop vs.
    # yellow paper) that no feathering of the PASTED PHOTO's edge can
    # actually blend away -- white cannot fade into yellow without
    # either a visible blur (tried, looked like a rendering error) or a
    # visible hard edge (tried, reads as a deliberate "card" but is
    # still a real border, not a blend, and the user confirmed that's
    # not what was wanted). Tried fixing this via prompt wording (an
    # explicit "leave the central 60% bare" instruction) and a seed
    # change first -- neither reliably prevented an overlap; the
    # model's prop placement isn't reliable enough to depend on for
    # this. Fixed deterministically instead: force a zone somewhat
    # LARGER than the pasted rectangle to the same target white,
    # BEFORE the shadow/paste happen -- this is a background-to-
    # background fade (softly lightening whatever the AI drew, not
    # trying to blend a real photo's straight edge into it), which
    # looks like a natural, deliberate soft clearing around the
    # product rather than a cut/seam, and guarantees the pasted
    # rectangle's own edge always lands on a genuinely blank area no
    # matter what the AI generated.
    # Margin reduced from an earlier 0.18 -- confirmed on a real render
    # (2026-08-25) that 0.18 created a visible, oversized soft glow (a
    # whole quadrant of a colored prop washed out), which read as an
    # obvious edit rather than a natural surface -- the user's "I see the
    # yellow paper fading" complaint. A smaller footprint still prevents
    # the color-discontinuity problem this step exists for, with less of
    # a visible footprint of its own.
    clear_zone = Image.new("L", background.size, 0)
    ImageDraw.Draw(clear_zone).rectangle(
        [px - clear_margin, py - clear_margin,
         px + target_w + clear_margin, py + target_h + clear_margin],
        fill=255,
    )
    clear_zone = clear_zone.filter(ImageFilter.GaussianBlur(int(clear_margin * 0.6) or 1))

    # 2026-09-01: two attempts to make this fill smarter than a flat
    # target_rgb (a spatially-varying gradient toward a locally-sampled
    # wall tone, then a single blended-constant toward that same local
    # tone) were both tried and REVERTED after real renders came back
    # worse, not better -- kept as a record so this isn't re-attempted
    # blind. The gradient version's own reach (capped at clear_margin)
    # fell short of the alpha mask's actual Gaussian falloff tail,
    # leaving a second, harder-edged mismatch beyond the gradient's own
    # edge. The blended-constant version failed differently and more
    # subtly: `target_rgb` (the hero photo's corner white) is already
    # very close to 255, and blending toward a locally-sampled tone that
    # -- on the specific render tested -- was ALSO already close to 255
    # (because `_match_lighting_to_reference`'s own gain had already
    # brightened that region) pushed the fill's mean high enough that
    # the grain noise added just below started clipping at the 255
    # ceiling for roughly half its distribution -- confirmed directly by
    # scanning real pixel rows and finding literal flat plateaus at
    # exactly 255.0 across wide spans, not genuine photographic
    # variance. A flat-color fill this close to full white has very
    # little headroom for additive noise before it silently stops being
    # noise and starts being a visible clipped plateau -- worth
    # remembering before adding grain to any fill color, not just this
    # one. Left as the plain target_rgb flat fill (this function's
    # original, real-render-confirmed-clean behavior) rather than kept
    # broken while re-diagnosing further -- if the flatten zone's blend
    # with a naturally-toned (non-white) scene ever needs revisiting,
    # start from this note, not from re-deriving either failed attempt.
    flattened_bg = Image.new("RGB", background.size, target_rgb)
    # Match the real photo's own background grain instead of pasting a
    # perfectly flat color -- confirmed on a real render that a flat
    # patch was visible as a distinct smooth rectangle even where its
    # COLOR matched exactly, because a real photographed/generated
    # surface has fine texture and a flat fill doesn't. `noise_std` (from
    # `geom`) is measured from the hero photo's own corner patches (the
    # same ones `target_rgb` was averaged from), so the added grain
    # matches this specific photo's real noise level instead of a
    # guessed constant.
    #
    # `flatten_grain_std_override`, added 2026-09-01 (mesh_letter_holder):
    # a real, user-confirmed visible "border" showed up on a scene whose
    # hero photo has genuinely zero measured grain (a clean studio shot,
    # noise_std=0.0) but whose AI-GENERATED background has its own real,
    # visible surface texture (a fabric desk mat) -- the flat, zero-grain
    # fill read as an obviously smoother patch than the mat around it.
    # Deliberately did NOT make this auto-detected from the background's
    # own local pixel std, even though that was tried first: a plain
    # std() over a patch can't tell fine texture apart from a smooth
    # lighting GRADIENT (wall_file_holder's own already-confirmed-clean
    # wall measured a similarly "high" std purely from its natural
    # room-light falloff, not real grain) -- auto-applying that number
    # here would have risked adding visible, unwanted noise to a scene
    # that was already clean at zero grain.
    #
    # **Tried at a real, measured value (15, matching the mat's own
    # high-frequency-only std after removing the gradient component) and
    # made the border MORE visible, not less** -- confirmed on a real
    # render, both background_setting and in_use. Root cause, reasoned
    # through after seeing the result: isotropic Gaussian random noise
    # and a real woven fabric's structured diagonal pattern are two
    # different TEXTURE TYPES, not just two amplitudes -- human vision
    # is a genuinely strong texture-type-boundary detector, so a patch
    # that's "grainy but the wrong kind of grainy" reads as a MORE
    # salient boundary than a smooth, textureless patch did, even at a
    # matched amplitude. This is a real, structural limit of amplitude-
    # only grain matching against a STRUCTURED (not just noisy) real
    # texture -- don't re-attempt matching a patterned surface's texture
    # with random per-pixel noise; it is not a smaller version of the
    # same fix, it is a different, harder problem (would need to
    # actually replicate the weave pattern, not just its amplitude).
    # Left wired in as an explicit, default-off parameter (matching this
    # project's own convention for exposing a tunable that turned out to
    # need per-case, by-eye judgment) but NOT used for mesh_letter_holder
    # -- the best available result there accepts a small residual
    # softness from seed selection alone, not from this parameter.
    effective_noise_std = flatten_grain_std_override if flatten_grain_std_override is not None else noise_std
    if effective_noise_std > 0.5:
        rng = np.random.default_rng(0)
        noise = rng.normal(0, effective_noise_std, (background.size[1], background.size[0], 3))
        grained = np.clip(np.array(flattened_bg, dtype=np.float64) + noise, 0, 255).astype(np.uint8)
        flattened_bg = Image.fromarray(grained, mode="RGB")
    background = Image.composite(flattened_bg, background, clear_zone)

    # Small, fixed feather (not scaled to the rectangle's own size) --
    # confirmed necessary on a real render (2026-08-25, in_use image):
    # a larger, size-scaled feather (~15px on a ~600px rectangle) landed
    # in an uncanny middle ground wherever a prop's own straight edge
    # happened to extend into the rectangle's corner -- too soft to look
    # like a deliberately layered photo card, too small to actually
    # blend the prop's color into white gracefully, so it read as a
    # blurry, blob-shaped "bite" taken out of the prop's edge. A small,
    # near-fixed feather instead reads as a clean, intentional card-like
    # edge where a real overlap happens -- a real, common flat-lay
    # photography convention (a printed photo/card resting on top of a
    # colorful surface) -- rather than an attempted (and failed) seam.
    feather = 3
    blend_mask = Image.new("L", (target_w, target_h), 0)
    ImageDraw.Draw(blend_mask).rectangle(
        [feather, feather, target_w - feather, target_h - feather], fill=255
    )
    blend_mask = blend_mask.filter(ImageFilter.GaussianBlur(feather * 0.6))

    # Contact shadow near the product's real base (computed from its
    # measured bbox, scaled/offset into canvas coordinates) -- drawn in
    # the background BEFORE the hero photo is pasted, so it's fully
    # covered by the (now fully opaque, no holes) pasted rectangle
    # everywhere except right at its bottom edge. No exclusion/no-
    # shadow-zone logic needed anymore -- there's no hole for it to
    # bleed into, since nothing inside the pasted photo is masked out.
    # Anchored to the RECTANGLE's own bottom edge (py + target_h), not the
    # product's real (higher, margin-inset) bbox bottom used by an earlier
    # version. That earlier version measured a real, visible bug on a
    # real render (2026-08-25): positioning the shadow at the product's
    # true bottom put roughly half the shadow's already-blurred gradient
    # UNDER the opaque pasted rectangle (invisible) and left the other
    # half exposed starting mid-gradient, not at its faint tail -- a
    # direct pixel scan across that boundary confirmed a real hard step
    # (255 -> 208 in ~6px, then a flat plateau), not a soft fade. Fixed
    # by drawing the shadow entirely BELOW the rectangle's visible edge,
    # offset by its own blur radius so the blurred result is already
    # near-zero alpha right at that edge and only ramps up further down
    # -- confirmed by re-scanning the same column after this fix (see
    # CLAUDE.md).
    # Width follows the product's own real x-extent (prod_x0/prod_x1,
    # scaled) -- NOT the full pasted rectangle's width, which also
    # includes the crop's bbox_margin on both sides. Using the full
    # rectangle width here was a real, visible bug introduced by the Y-
    # anchor fix above (both were changed together without re-checking
    # X): confirmed on a real render as a wide, dark, rectangular gray
    # band spanning edge-to-edge under the product -- a "halo" bar wider
    # than the product itself, not a natural contact shadow. Fixed by
    # going back to the product's measured width for X while keeping the
    # corrected Y-anchor (rectangle's own bottom edge) from above.
    # fill/shadow_h/shadow_blur tuned down further after a real render
    # (2026-08-26) still read as a "dark halo" -- a fairly uniform,
    # wide gray band, compared directly against `3_background_setting.
    # png`'s own shadow (same function, different call) which is barely
    # visible, a thin dark line right at the product's base. Matched
    # that look: much lower fill, a shorter ellipse, and a wider blur
    # radius relative to its own height so it fades to near-zero alpha
    # (peak ~10 out of 255, vs. the previous ~48) instead of reading as
    # a distinct shape.
    canvas = background.copy()
    shadow = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(shadow).ellipse(
        [shadow_x0, shadow_top + shadow_blur * 2,
         shadow_x1, shadow_top + shadow_blur * 2 + shadow_h],
        fill=40,
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(shadow_blur))
    canvas = Image.composite(Image.new("RGB", canvas.size, (0, 0, 0)), canvas, shadow)
    canvas.paste(hero_resized, (px, py), blend_mask)

    # Automated check for the specific real defects found and fixed in
    # a real generation session (2026-08-26): a colored prop showing
    # through right against the pasted rectangle's edge despite the
    # clear-zone flatten step, a contact shadow sized/darkened into a
    # visible "halo", or a hard brightness step at the rectangle's own
    # bottom edge instead of a smooth fade. Lazy import (not at module
    # level) specifically to avoid a backend<->validate circular import,
    # since validate.py's own check imports FROM this module. Printed,
    # not raised -- a failed check here is worth a human's attention
    # before this image is used in a real listing, not a reason to
    # crash a paid generation call that already completed.
    try:
        from pipeline.images.validate import validate_composite_image
        validation = validate_composite_image(canvas, hero_image, product_height_frac=product_height_frac,
                                               vertical_frac=vertical_frac)
        if not validation.passed:
            print("WARNING: generate_scene_then_composite_product output failed automated defect checks:")
            print(validation.summary())
    except Exception as e:
        print(f"WARNING: could not run automated composite validation ({e})")

    return canvas


class FalBackend(ImageGenBackend):
    """
    Fal.ai -- similar pitch to Replicate (fast hosted inference for
    FLUX/SDXL, API-key access, no internal infra approval needed).
    Generally faster/cheaper per-image than Replicate at the cost of a
    smaller model selection. Same caveat as ReplicateBackend: written
    against Fal's documented pattern, not verified live in this sandbox.
    """

    def __init__(self, model_endpoint: str | None = None, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("FAL_API_KEY")
        self.model_endpoint = model_endpoint or os.environ.get("FAL_MODEL_ENDPOINT", "fal-ai/flux/dev/image-to-image")

    def generate(self, reference_image, prompt, *, mode="image_to_image"):
        import base64
        import io

        import requests

        buf = io.BytesIO()
        reference_image.save(buf, format="PNG")
        image_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

        headers = {"Authorization": f"Key {self.api_key}", "Content-Type": "application/json"}
        payload = {"image_url": image_b64, "prompt": prompt}
        resp = requests.post(f"https://fal.run/{self.model_endpoint}", json=payload, headers=headers)
        resp.raise_for_status()
        result = resp.json()

        output_url = result["images"][0]["url"]
        img_resp = requests.get(output_url)
        img_resp.raise_for_status()
        return Image.open(io.BytesIO(img_resp.content))


def get_backend(name: str | None = None) -> ImageGenBackend:
    """Factory -- this is the one line pipeline code calls; everything else
    about which real service is running lives in env vars / this file."""
    name = (name or os.environ.get("IMAGE_GEN_BACKEND", "mock")).lower()
    if name == "bedrock":
        return BedrockBackend()
    if name == "databricks":
        return DatabricksBackend()
    if name == "replicate":
        return ReplicateBackend()
    if name == "fal":
        return FalBackend()
    if name == "mock":
        return MockBackend()
    raise ValueError(f"Unknown backend: {name!r}. Expected bedrock, databricks, replicate, fal, or mock.")
