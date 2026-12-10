"""
Generates the product/background mask that real inpainting needs.

This is the missing piece that made the earlier generated images look
"pasted on" -- sending a plain image + prompt to a generator without a
mask means it either regenerates the whole frame (product included, so
it drifts from the real product) or gets crop-pasted after the fact
(sharp edges, mismatched shadow/lighting -- exactly what showed up in
testing).

A mask tells the model: keep these pixels exactly as-is (the product),
regenerate everything else (the background) IN THE SAME PASS, so
lighting/shadow/perspective are generated consistent with the product
instead of composited on top of it afterward.

Reuses the same corner-brightness technique as validate.py's product-
coverage check, for consistency -- this is a rough mask, good enough to
prototype with. A production version would use a real segmentation model
(rembg, SAM) for cleaner edges, especially on products with soft/complex
silhouettes.
"""
from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image, ImageFilter

from pipeline.paths import REPO_ROOT


def generate_product_mask(image: Image.Image, *, feather: int = 8) -> Image.Image:
    """
    Returns a grayscale mask image, same size as input: white = product
    (preserve), black = background (regenerate). `feather` softens the
    edge with a blur so the inpainting model blends smoothly instead of
    producing a hard cutout line -- the single biggest visible tell in
    the "pasted on" look from the last test.

    Uses border-connectivity, not a flat brightness threshold: a pixel
    only counts as background if it's reachable from the image border
    through other background-colored pixels. A flat threshold alone
    misclassifies dark regions WITHIN the product (e.g. a dark graphic
    printed on the box) as background, since it only looks at color, not
    position -- tested and confirmed this failure mode on a real product
    photo before switching to this approach.
    """
    from scipy import ndimage  # deferred import, consistent with other optional deps in this codebase

    gray = np.asarray(image.convert("L"), dtype=np.float64)
    h, w = gray.shape

    patch = min(20, w // 4, h // 4) or 1
    corners = np.concatenate([
        gray[:patch, :patch].ravel(),
        gray[:patch, -patch:].ravel(),
        gray[-patch:, :patch].ravel(),
        gray[-patch:, -patch:].ravel(),
    ])
    bg_level = float(corners.mean())

    background_like = np.abs(gray - bg_level) <= 25

    # Label connected regions of background-like pixels, then keep only
    # the ones actually touching the border -- an enclosed dark patch in
    # the middle of the product won't be connected to the border, so it
    # stays classified as product regardless of its brightness.
    labels, _ = ndimage.label(background_like)
    border_labels = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    border_labels.discard(0)  # 0 is the "not background-like" label, not a region

    true_background = np.isin(labels, list(border_labels))
    product_mask = (~true_background).astype(np.uint8) * 255

    mask_img = Image.fromarray(product_mask, mode="L")
    if feather > 0:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=feather))
    return mask_img


def generate_product_mask_precise(image: Image.Image, *, feather: int = 0, erode: int = 3,
                                   max_hole_area_frac: float = 0.06) -> Image.Image:
    """
    Tighter alternative to generate_product_mask, for compositing use
    cases where the mask needs to hug the TRUE product edge closely --
    e.g. pasting the real product directly onto a newly generated
    background with no downstream inpainting model to blend away an
    imperfect edge (backend.generate_scene_then_composite_product).

    generate_product_mask's border-connectivity uses a FIXED tolerance
    (25 gray levels) from the image corners' average brightness. That
    works for a uniformly white background, but confirmed (2026-08-25,
    real scissors hero photo) to fail on a photo with a gradual soft
    shadow/vignette near the product: real measured brightness fell
    smoothly from 255 near the corners to ~163 right next to the
    product's true edge (itself under 100) -- a soft, genuine studio-
    photography shadow, not segmentation noise. A tolerance of 25 stops
    the flood fill around gray 230, over 200 gray levels before the real
    edge, misclassifying a wide band of shadow as "product" -- visible
    as a soft light halo when that mask is used for a manual paste.

    Fixed by using Otsu's method (skimage.filters.threshold_otsu) to pick
    the background/product brightness split ADAPTIVELY per photo instead
    of a fixed constant, before the same border-connectivity labeling
    generate_product_mask already uses (kept -- still needed to correctly
    exclude enclosed dark graphics printed ON the product, Otsu alone
    doesn't help with that). Confirmed on the same real photo: Otsu
    landed the cutoff at gray 168, right at the true transition, leaving
    only a ~30px noisy sliver right at the threshold crossing instead of
    the original ~250px of misclassified shadow -- `erode` (a small
    MinFilter pass) cleans up that residual sliver.

    Deliberately NOT a replacement for generate_product_mask -- the rest
    of this pipeline (coverage measurement, PCA rotation detection for
    the dimensions/scale overlays) was built and visually confirmed
    against that function's specific behavior; switching those over is a
    bigger, separate decision this function does not make.

    `max_hole_area_frac` handles a SEPARATE, deeper problem than the
    shadow halo above, found immediately after fixing that: border-
    connectivity (both here and in generate_product_mask) fundamentally
    cannot tell a real THROUGH-HOLE in the product (e.g. scissors'
    finger loops -- background genuinely visible through them) from an
    enclosed light-colored graphic printed ON the product's surface --
    neither is connected to the image border, so both get classified as
    "product" and pasted as the ORIGINAL photo's pixels (white) rather
    than whatever new background is behind them. Invisible when pasting
    the product back onto its OWN original white background (the normal
    case elsewhere in this pipeline), but glaringly visible once
    compositing onto a different-colored background. `generate_product_
    mask_ml` (rembg) was tried as an alternative and is WORSE for this --
    confirmed it doesn't segment out the finger holes at all, treating
    the whole handle as one solid blob.

    Fixed by measuring each enclosed bright (background-colored, but not
    border-connected) region's area as a fraction of the product's own
    bounding-box area, and reclassifying it as real background if it's
    small enough. Calibrated against this photo's own two finger holes
    (measured at 2.8% and 4.1% of the product bbox) vs. the next-largest
    enclosed bright region, a small reflective glint on the blade
    (1.1%) -- a clean, well-separated gap, not a hairline call. Not
    re-validated against a product with a genuinely large light-colored
    printed graphic (which this heuristic would incorrectly punch a hole
    through if it's under the 6% cutoff) -- if that shows up on a future
    product, this cutoff needs re-checking against that product's own
    real proportions, not assumed to generalize from this one.

    Median-despeckled (2026-08-25, real render on the OPENED-scissors
    photo): the raw per-pixel Otsu classification is noisy right at the
    boundary wherever the photo itself has fine texture/reflection
    variance there (this photo's polished metal blade catches light
    unevenly along its edge) -- individual pixels flip in and out of
    "background-like" near the true edge, which border-connectivity
    labeling turns into small notches/gaps in the boundary rather than a
    clean curve. Invisible once composited back onto the product's OWN
    white background (the noise, wherever it lands, still reads as
    roughly the same color); glaringly visible as a jagged/speckled
    silhouette once composited onto a plain, high-contrast surface with
    no texture of its own to hide it in. Fixed with a median filter
    (`ImageFilter.MedianFilter`) on `background_like` BEFORE border-
    connectivity labeling -- despeckles the raw per-pixel noise while a
    real edge (a large, consistent brightness step) survives a median
    filter essentially unchanged, so this doesn't blur or round off the
    product's actual shape, just the noise superimposed on it.
    """
    from scipy import ndimage
    from skimage.filters import threshold_otsu

    gray = np.asarray(image.convert("L"), dtype=np.float64)
    otsu = threshold_otsu(gray.astype(np.uint8))
    background_like = gray >= otsu
    background_like_img = Image.fromarray((background_like.astype(np.uint8)) * 255, mode="L")
    background_like = np.array(background_like_img.filter(ImageFilter.MedianFilter(9))) > 127

    labels, _ = ndimage.label(background_like)
    border_labels = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    border_labels.discard(0)

    true_background = np.isin(labels, list(border_labels))
    product_candidate = ~true_background

    if max_hole_area_frac > 0 and product_candidate.any():
        ys, xs = np.where(product_candidate)
        bbox_area = (xs.max() - xs.min()) * (ys.max() - ys.min())
        enclosed_bright = background_like & product_candidate
        hole_labels, hole_num = ndimage.label(enclosed_bright)
        for i in range(1, hole_num + 1):
            region = hole_labels == i
            if region.sum() <= max_hole_area_frac * bbox_area:
                true_background |= region

    product_mask = (~true_background).astype(np.uint8) * 255

    mask_img = Image.fromarray(product_mask, mode="L")
    if erode > 0:
        mask_img = mask_img.filter(ImageFilter.MinFilter(erode * 2 + 1))
    if feather > 0:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=feather))
    return mask_img


def generate_product_mask_ml(image: Image.Image, *, feather: int = 8) -> Image.Image:
    """
    Real trained-model segmentation (rembg/u2net) instead of the
    border-connectivity heuristic above. Confirmed (2026-08-20, while
    debugging recolor.py against real northwind.example product images) to
    correctly handle simple product crops/close-ups that DON'T have a
    plain, uniform background for border-connectivity to key off of --
    e.g. a tightly-cropped D-ring detail shot, where the heuristic above
    picked up an implausible dark "product" color because there was no
    clean background region to correctly separate from.

    NOT a universal upgrade over `generate_product_mask` -- confirmed
    on the SAME test batch that this fails differently, but still fails,
    on: stylized marketing graphics with overlapping photo-in-photo
    elements (a diagonal cover-flap shot missed the product's own spine
    entirely; a zoomed texture shot confidently segmented the wrong
    region), and real lifestyle scenes where the product isn't the
    single dominant visual subject (a photo of an open binder segmented
    the white interior PAGES as the salient object, not the binder's own
    blue exterior cover -- the opposite of what needed recoloring). Only
    use this where a plain background is genuinely absent AND the
    product is still the frame's single dominant subject; don't reach
    for it as a default replacement for `generate_product_mask` in
    ReplicateBackend/overlays.py/validate.py, all of which are already
    confirmed working with the border-connectivity approach above on
    real hero photos -- there's no evidence that approach is wrong for
    THAT use case, only for the harder crop/graphic/scene images this
    function was added for.
    """
    from rembg import new_session, remove  # deferred import -- optional dependency, only needed here

    session = new_session("u2net")
    rgba = remove(image.convert("RGB"), session=session)
    mask_img = rgba.split()[-1]  # alpha channel: 255 = foreground (product), matching generate_product_mask's convention
    if feather > 0:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=feather))
    return mask_img


def invert_for_inpainting(mask: Image.Image) -> Image.Image:
    """
    Most inpainting APIs (including the common Replicate/SDXL convention)
    expect the mask the OPPOSITE way round from generate_product_mask's
    output: white = regenerate, black = preserve. Call this right before
    sending to the backend; keep generate_product_mask's own convention
    (white = product) for anything that reasons about the mask directly,
    since "white = the product" is the more intuitive default to build
    other logic on top of.
    """
    arr = 255 - np.asarray(mask, dtype=np.uint8)
    return Image.fromarray(arr, mode="L")


# --- learned segmentation -------------------------------------------------

_AI_SESSIONS: dict = {}
_AI_MASK_CACHE_DIR = REPO_ROOT / "output" / "_mask_cache"


import threading

# RLock: the inference path holds it and then asks for the session.
_AI_LOCK = threading.RLock()


def _ai_session(model: str):
    """One rembg session per model, reused.

    CPUExecutionProvider is forced deliberately. onnxruntime offers
    CoreML on this hardware and picks it by default, and loading a
    large model through it is effectively unusable here -- 0% CPU with
    no output, on both isnet (170MB) and BiRefNet (928MB). Left to run
    to completion it took **25,639s (7.1 hours) just to load**, then
    40.9s per inference. On CPU the same load is 0.3s and inference is
    ~10-12s. A factor of ~85,000 on load reads as a hang, not as
    slowness -- this is not a tuning preference.
    """
    with _AI_LOCK:
        if model not in _AI_SESSIONS:
            from rembg import new_session
            _AI_SESSIONS[model] = new_session(model, providers=["CPUExecutionProvider"])
        return _AI_SESSIONS[model]


def generate_product_mask_ai(image: Image.Image, *, model: str = "birefnet-general",
                             feather: int = 0, cache: bool = True) -> Image.Image:
    """
    A LEARNED product mask, same convention as the functions above
    (white = product, black = background).

    Exists because the classical approaches in this file -- border
    connectivity with a fixed tolerance, and the Otsu variant -- both
    fail on the catalog's most ordinary case: a white product on a
    white studio background. Measured 2026-09-25 on real hero photos:

      * 8in_scissors_white -- classical fills the RIGHT finger hole
        solid white (it cannot tell a real through-hole from an
        enclosed light-colored graphic) and leaves a white fringe on
        the lower handle.
      * 633757 (white sugar box) -- classical classifies most of the
        box FACE as background, leaving a speckled skeleton. Pasted on
        anything other than white it disintegrates.

      BiRefNet cuts both cleanly: both holes open, box complete, and no
      halo when composited onto a dark background.

    That last point is why this matters beyond mask quality. The whole
    "paste the entire hero rectangle and paint a white clear_zone
    around it" architecture in backend.py exists ONLY because no mask
    here could be trusted. A mask that can be trusted removes the need
    for it -- see composite_product_onto_background().

    ~10s per image for birefnet-general on CPU, 0.3s for u2net. Results
    are cached on disk by image content, so a given hero photo is
    segmented once ever.
    """
    digest = hashlib.md5(image.tobytes()).hexdigest()[:16]
    cache_path = _AI_MASK_CACHE_DIR / f"{digest}_{model}.png"
    if cache and cache_path.exists():
        try:
            m = Image.open(cache_path).convert("L")
            if m.size == image.size:
                return m.filter(ImageFilter.GaussianBlur(feather)) if feather else m
        except Exception:
            pass  # a corrupt cache entry must never break generation

    from rembg import remove
    # One inference at a time, deliberately. A batch runs up to 12
    # workers, and on 2026-10-24 sixteen sticker images hit this at once:
    # with no lock each thread loaded its OWN copy of the 928 MB model and
    # ran it in parallel, and the OS killed the run (exit 137) on a 24 GB
    # machine. Serialised, it is ~10s an image, cached on disk by content,
    # and image generation -- not this -- is what a batch waits on.
    with _AI_LOCK:
        session = _ai_session(model)
        alpha = remove(image.convert("RGB"), session=session).split()[-1]
    if cache:
        try:
            _AI_MASK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            alpha.save(cache_path)
        except Exception:
            pass  # caching is an optimisation, not a requirement
    return alpha.filter(ImageFilter.GaussianBlur(feather)) if feather else alpha
