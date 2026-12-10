"""
Pre-flight checks on a hero image before it enters the pipeline. Catches
low-quality source photos (blurry, cropped wrong, non-white background,
too small) before spending a generation call on them.

Prefers numpy + Pillow only, to keep this easy to run anywhere -- the one
exception is product-framing (see `_estimate_product_coverage`), which
reuses mask.py's real border-connectivity segmentation when available
(a genuine accuracy win, not just an alternative), falling back to the
original brightness-diff heuristic if that's not importable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

# Thresholds -- calibrated 2026-08-20 against Amazon's general seller
# guidelines (researched via industry seller-guide roundups, not Amazon's
# own Seller Central docs directly -- see CLAUDE.md's "Amazon Marketplace
# image rules" section) AND the one real test photo available (the
# Northwind binder hero photos). Still not calibrated against a real BATCH
# of known-good/known-bad Northwind photos -- see CLAUDE.md's "Known open
# items."
MIN_DIMENSION = 1600          # Amazon's hard floor is 1000px/side, their OWN "recommended" size is 2000 -- NOT raised to 2000 here: confirmed the one real test photo (700x700) needs a 2.86x upscale to reach 2000, and at that factor Lanczos-upscaled sharpness actually drops below BLUR_THRESHOLD (measured Laplacian variance 80.1 vs the required 100.0), a real regression, not a hypothetical one -- see CLAUDE.md for the full finding and the open decision on how to handle it
MIN_ASPECT = 0.8              # near-square preferred
MAX_ASPECT = 1.25
BLUR_THRESHOLD = 100.0        # Laplacian variance below this = likely blurry
WHITE_BG_THRESHOLD = 245      # corner brightness (0-255) -- tightened from 235; the real test photo measured a true 255, so this still passes real data while enforcing Amazon's literal "pure white (255,255,255)" main-image rule more closely
MIN_PRODUCT_COVERAGE = 0.60   # see _estimate_product_coverage's docstring -- Amazon's ~85% main-image guideline is NOT used directly here; kept deliberately lower pending a decision on how strictly to enforce it (real test photo measures ~75% via real segmentation)
SHAPE_COVERAGE_FRACTION = 0.75  # for elongated/sparse products (e.g. scissors) where even the tightest legal-aspect crop can't reach MIN_PRODUCT_COVERAGE -- see _max_achievable_coverage's docstring
MAX_PRODUCT_COVERAGE = 0.95   # ...and not be cropped edge-to-edge
MIN_EXPOSURE = 60             # mean brightness (0-255) -- catches too-dark images
MAX_EXPOSURE = 235            # ...and blown-out ones
SHARPNESS_REFERENCE_SIZE = 700  # see _sharpness_reference_gray -- deliberately NOT MIN_DIMENSION; every real calibration data point this project has (binder's native photo, original scissors crops) was measured natively around 700px, not 1600


@dataclass
class ValidationResult:
    passed: bool
    checks: dict = field(default_factory=dict)  # name -> (passed: bool, detail: str)

    def summary(self) -> str:
        lines = []
        for name, (ok, detail) in self.checks.items():
            mark = "PASS" if ok else "FAIL"
            lines.append(f"[{mark}] {name}: {detail}")
        return "\n".join(lines)


def validate_hero_image(image: Image.Image) -> ValidationResult:
    checks = {}
    gray = np.asarray(image.convert("L"), dtype=np.float64)

    w, h = image.size
    ok = w >= MIN_DIMENSION and h >= MIN_DIMENSION
    checks["resolution"] = (ok, f"{w}x{h}px (need >= {MIN_DIMENSION}x{MIN_DIMENSION})")

    aspect = w / h
    ok = MIN_ASPECT <= aspect <= MAX_ASPECT
    checks["aspect_ratio"] = (ok, f"{aspect:.2f} (need {MIN_ASPECT}-{MAX_ASPECT})")

    lap_var = _laplacian_variance(_sharpness_reference_gray(image))
    ok = lap_var >= BLUR_THRESHOLD
    checks["sharpness"] = (ok, f"Laplacian variance {lap_var:.1f} (need >= {BLUR_THRESHOLD})")

    corner_brightness = _corner_brightness(image)
    ok = corner_brightness >= WHITE_BG_THRESHOLD
    checks["background_whiteness"] = (ok, f"corner brightness {corner_brightness:.0f}/255 (need >= {WHITE_BG_THRESHOLD})")

    coverage, achievable_max = _estimate_product_coverage(image, gray, corner_brightness)
    min_coverage = MIN_PRODUCT_COVERAGE
    if achievable_max is not None and achievable_max * SHAPE_COVERAGE_FRACTION < MIN_PRODUCT_COVERAGE:
        min_coverage = achievable_max * SHAPE_COVERAGE_FRACTION
    ok = min_coverage <= coverage <= MAX_PRODUCT_COVERAGE
    checks["product_framing"] = (
        ok, f"product covers ~{coverage * 100:.0f}% of frame (need {min_coverage * 100:.0f}-{MAX_PRODUCT_COVERAGE * 100:.0f}%)"
    )

    mean_brightness = float(gray.mean())
    ok = MIN_EXPOSURE <= mean_brightness <= MAX_EXPOSURE
    checks["exposure"] = (ok, f"mean brightness {mean_brightness:.0f}/255 (need {MIN_EXPOSURE}-{MAX_EXPOSURE})")

    passed = all(ok for ok, _ in checks.values())
    return ValidationResult(passed=passed, checks=checks)


def validate_composite_image(composite: Image.Image, hero_image: Image.Image, *,
                              product_height_frac: float = 0.55, vertical_frac: float = 0.5) -> ValidationResult:
    """
    Checks a lifestyle image produced by `backend.generate_scene_then_
    composite_product` (background_setting/in_use) for the specific
    real defects found and fixed across a real product's (Northwind 8"
    scissors) generation session, so a future regeneration that
    reintroduces one of them gets flagged automatically instead of
    relying on manual visual review to catch it again -- added
    2026-08-26 at the user's direct request after that session.

    Uses `backend.compute_composite_geometry` (the SAME placement math
    the generator itself uses -- not a re-derived approximation) to know
    exactly where the pasted rectangle, its guaranteed clear zone, and
    its contact shadow are supposed to be, then measures the actual
    composite pixels there. This is a hard dependency on mask.py's real
    segmentation (via that function) -- there's no meaningful fallback
    without knowing where the product actually is, unlike this module's
    other checks, so this raises rather than silently skipping if
    mask.py/scipy/skimage aren't importable.

    Three checks, each tied to a specific bug from that session:

    1. `prop_clearance` -- a colored/dark prop pixel found just beyond
       the generator's own guaranteed clear zone. Catches a regression
       of the "yellow paper overlapping the product" defect (fixed by
       adding the clear-zone flatten step in the first place).
    2. `shadow_shape` -- the synthetic contact shadow spanning much
       wider than the product's own real width, or too dark. Catches a
       regression of the "dark halo" defect (caused, in the real
       session, by accidentally sizing the shadow to the full pasted
       rectangle's width -- including crop margin -- instead of the
       product's own measured width).
    3. `shadow_edge_step` -- a hard brightness step right at the pasted
       rectangle's own bottom edge, instead of a smooth fade-in. Catches
       a regression of the "hard border on the lower edge" defect
       (caused by anchoring the shadow to the product's inner bbox
       instead of the rectangle's own visible edge, which left roughly
       half the shadow's gradient hidden and exposed the rest starting
       mid-fade).

    Deliberately NOT covered here (not practically automatable with the
    tools this project already has): the earlier duplicate-product
    fabrication defect (would need real object detection/counting, not
    just pixel geometry) and general scene-quality issues (fabricated
    logos/text, mismatched lighting) -- those still need visual review,
    same as before this function existed.
    """
    from PIL import ImageDraw, ImageFilter

    from pipeline.images.backend import compute_composite_geometry

    checks = {}
    geom = compute_composite_geometry(hero_image.convert("RGB"), composite.size,
                                       product_height_frac=product_height_frac, vertical_frac=vertical_frac)
    arr = np.asarray(composite.convert("RGB"), dtype=np.float64)
    h, w, _ = arr.shape
    px, py, tw, th = geom["px"], geom["py"], geom["target_w"], geom["target_h"]
    target_rgb = np.array(geom["target_rgb"], dtype=np.float64)
    clear_margin = geom["clear_margin"]
    shadow_x0, shadow_x1 = geom["shadow_x0"], geom["shadow_x1"]
    shadow_h, shadow_blur = geom["shadow_h"], geom["shadow_blur"]

    yy, xx = np.mgrid[0:h, 0:w]
    # Vertical extent is shadow_h + shadow_blur*2, not *3 -- confirmed
    # too generous on a real render (2026-08-26): a legitimate nearby
    # prop (a ruler's own printed tick marks) sitting well below the
    # rectangle, unrelated to the contact shadow, still fell inside a
    # *3 zone and read as near-black, a false positive. The real
    # shadow's own visible extent (per a synthetic verification when
    # this shadow was first tuned) fades to near-zero well within *2.
    shadow_zone = (
        (xx >= shadow_x0) & (xx <= shadow_x1)
        & (yy >= py + th) & (yy <= py + th + shadow_h + shadow_blur * 2)
    )

    # 1. prop_clearance -- the zone within clear_margin of the pasted
    # rectangle is force-flattened toward the hero photo's own
    # background color by `generate_scene_then_composite_product` itself
    # (the same rectangle + GaussianBlur(clear_margin*0.6) mask,
    # recreated here identically rather than approximated by raw
    # distance) -- so under correct operation, wherever that mask is
    # STRONGLY flattening (>=98%, i.e. not just partway through its own
    # blur falloff), the composite should read close to target_rgb no
    # matter what the AI scene drew there. Checking by raw distance
    # instead of the actual mask value was tried first and produced a
    # false positive on a known-good image: a real prop (a plant) placed
    # just past where the Gaussian blur has already fallen to a partial
    # blend, not full flattening, read as a "leak" when it was actually
    # expected, correct behavior of the blur's own falloff.
    clear_zone_mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(clear_zone_mask).rectangle(
        [px - clear_margin, py - clear_margin, px + tw + clear_margin, py + th + clear_margin], fill=255,
    )
    clear_zone_mask = clear_zone_mask.filter(ImageFilter.GaussianBlur(int(clear_margin * 0.6) or 1))
    mask_arr = np.array(clear_zone_mask)
    dx = np.maximum(np.maximum(px - xx, xx - (px + tw)), 0)
    dy = np.maximum(np.maximum(py - yy, yy - (py + th)), 0)
    dist_to_rect = np.sqrt(dx ** 2 + dy ** 2)
    # A narrow, FIXED-distance band immediately touching the rectangle
    # (not a mask-value threshold -- tried first, but the blur radius
    # used here never lets the mask exceed ~245 anywhere, even at
    # dist=0, since that point is already `clear_margin` px in from the
    # flatten zone's own hard boundary; a strict cutoff made the check
    # vacuous -- empty ring, always 0 deviation -- and a looser one let
    # a real, legitimate nearby prop -- confirmed via a known-good image
    # with a plant near the frame edge -- produce a similar-magnitude
    # partial-flatten residual to an actual defect, since both are
    # governed by the same modest flatten strength at that distance).
    # Right at the rectangle's own edge the flatten strength is highest
    # (~240-250, confirmed by direct inspection of `mask_arr`), so a
    # real overlap defect there leaves only a small residual (~15-20 out
    # of a raw ~200+ color difference) while a legitimate prop further
    # out (where flatten strength is much weaker) is excluded by the
    # distance cutoff instead of relying on the mask value to exclude it.
    ring = (dist_to_rect >= 1) & (dist_to_rect <= 10) & (mask_arr >= 200) & ~shadow_zone
    if ring.any():
        deviation = np.abs(arr[ring] - target_rgb).max(axis=1)
        max_dev = float(deviation.max())
    else:
        max_dev = 0.0
    ok = max_dev <= 40
    checks["prop_clearance"] = (
        ok, f"max color deviation from the hero photo's own background, just beyond the guaranteed clear zone: {max_dev:.0f}/255 (need <= 40)"
    )

    # 2. shadow_shape -- checked via each ROW's MEAN darkening across the
    # product's own width, not a single peak pixel. Peak-based checking
    # was tried first and produced a false positive on a real render
    # (2026-08-26): a legitimate prop (a ruler with printed tick marks,
    # a pencil's dark tip) sitting near the shadow zone contributes a
    # small, isolated dark spot that spikes a peak-pixel reading to
    # 200+ while barely moving the row's overall mean -- a real "halo"
    # bug, by contrast, darkens a WIDE, fairly uniform band, which shows
    # up clearly in the mean. Confirmed against known-good renders
    # (max row-mean ~8-18) vs. the two real historical halo/hard-step
    # bugs kept in candidates/ as regression fixtures (~50-53).
    brightness = arr.mean(axis=2)
    darkening = float(target_rgb.mean()) - brightness
    if shadow_zone.any():
        strip = darkening[py + th: py + th + shadow_h + shadow_blur * 2, shadow_x0:shadow_x1]
        max_row_mean = float(strip.mean(axis=1).max()) if strip.size else 0.0
        dark_pixels = shadow_zone & (darkening > 5)
        xs_d = xx[dark_pixels] if dark_pixels.any() else None
        shadow_measured_width = float(xs_d.max() - xs_d.min()) if xs_d is not None and len(xs_d) else 0.0
    else:
        max_row_mean, shadow_measured_width = 0.0, 0.0
    product_w = max(1, shadow_x1 - shadow_x0)
    width_ratio = shadow_measured_width / product_w
    ok = width_ratio <= 1.4 and max_row_mean <= 25
    checks["shadow_shape"] = (
        ok, f"contact shadow spans {width_ratio * 100:.0f}% of the product's own width (need <= 140%), max row-mean darkening {max_row_mean:.0f}/255 (need <= 25)"
    )

    # 3. shadow_edge_step -- darkening should be near-zero right at the
    # pasted rectangle's own bottom edge, only ramping up further below
    # it; a real step here is exactly the "hard border" defect.
    edge_row_y = min(h - 1, py + th)
    edge_row = darkening[edge_row_y, max(0, px):min(w, px + tw)]
    edge_alpha = float(np.median(edge_row)) if edge_row.size else 0.0
    ok = edge_alpha <= 15
    checks["shadow_edge_step"] = (
        ok, f"darkening right at the pasted rectangle's own bottom edge: {edge_alpha:.0f}/255 (need <= 15 -- a hard step here reads as a visible border)"
    )

    # NOT ADDED: a dedicated check for the bright rectangle the
    # compositor paints around the pasted photo ("a lot of hollow around
    # them"). Two measures were tried and BOTH failed to separate good
    # from bad on real images, so neither shipped:
    #   ring brightness jump  -- haloed image +71, but an accepted good
    #                            one +64 and another +26
    #   boundary step         -- haloed 14.4/12.7, accepted good ones
    #                            16.2 and 12.7 -- completely overlapping
    # The defect is real and visible to a person, but neither of these
    # numbers is what makes it visible. A check that cannot tell the two
    # apart is worse than none: it either cries wolf on good images or
    # passes bad ones. `shadow_shape` already fails the real case, and
    # the AI check catches it as "floating in mid-air with no visible
    # support" -- both of which are now wired into the run's verdict.

    passed = all(ok for ok, _ in checks.values())
    return ValidationResult(passed=passed, checks=checks)


def _laplacian_variance(gray: np.ndarray) -> float:
    """Edge-detection-based sharpness score. Blurry images have low variance
    in their edge response; sharp images have high variance. Manual 3x3
    Laplacian via array slicing -- avoids an OpenCV/scipy dependency."""
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
        - 4 * gray[1:-1, 1:-1]
    )
    return float(lap.var())


def _sharpness_reference_gray(image: Image.Image) -> np.ndarray:
    """
    Grayscale array for the sharpness check: the PRODUCT's own region
    (segmented mask bbox, plus a small margin for context), downscaled to
    SHARPNESS_REFERENCE_SIZE on the long side if that region is bigger.

    Two compounding, both confirmed on a real reshoot (Northwind scissors,
    native 2322x4704 / 2748x3614), are why this isn't just "downscale the
    whole frame":

    1. `_laplacian_variance` is a raw pixel-to-pixel second-derivative --
       NOT resolution-invariant. The same real-world edge, sampled at a
       higher native resolution, spreads its brightness transition
       across more pixels, so each pixel-to-pixel step gets smaller and
       the variance drops even though the edge is exactly as sharp in
       real terms (19-29 measured at native size for a photo confirmed
       crisp by eye via a pixel-level crop of the "Northwind" pivot-screw
       engraving).
    2. Downscaling the WHOLE FRAME (not just the product) has a second,
       separate problem: any white background padding gets downscaled
       right along with the product, and flat white pixels contribute
       ~zero local variance -- diluting the population variance in
       proportion to how much padding surrounds the product. This
       directly punishes exactly the products that validate.py's own
       aspect-ratio requirement forces the most padding onto: an
       elongated product (like closed scissors, bbox aspect ~0.58) needs
       a lot of white padding to square up to MIN_ASPECT/MAX_ASPECT, and
       that padding alone was enough to swing the SAME photo from
       passing (108.9, modest crop) to failing (89.5, full frame) with
       no actual change in focus -- confirmed by testing crop margins
       across a wide range and finding sharpness tracked padding amount,
       not any visible difference in the photo. Restricting measurement
       to the product's own region (plus a little context) removes this
       confound entirely: the reading no longer depends on how much
       background padding the aspect-ratio fix happened to add.

    Reference size is SHARPNESS_REFERENCE_SIZE (700), deliberately NOT
    MIN_DIMENSION (1600): BLUR_THRESHOLD (100) was calibrated against
    real photos measured natively around 700px (the binder, the original
    scissors crops) -- the only 1600px data point on record (178.0) came
    from UPSCALING the binder photo, a different resampling direction
    that isn't a fair anchor for DOWNSCALING these higher-res photos --
    Lanczos downscaling is inherently a low-pass/anti-alias step, so it
    reads lower than an upscale at the same target size for equally
    sharp source material. 700 reuses this project's actual empirical
    calibration history instead of the one asymmetric data point.

    Falls back to the whole image (previous behavior) if mask.py isn't
    importable -- no segmentation available to find the product's own
    region, matching the existing fallback pattern used elsewhere in
    this module. Only downscales (never upscales) -- a genuinely low-res
    image should still be judged on its own real pixels, that's the
    `resolution` check's job.
    """
    try:
        from pipeline.images.mask import generate_product_mask
        mask_arr = np.array(generate_product_mask(image, feather=0)) > 127
        ys, xs = np.where(mask_arr)
        if len(ys) == 0:
            raise ValueError("empty mask")
        w, h = image.size
        bbox_w, bbox_h = int(xs.max() - xs.min()), int(ys.max() - ys.min())
        margin_x, margin_y = round(bbox_w * 0.1), round(bbox_h * 0.1)
        left = max(0, int(xs.min()) - margin_x)
        right = min(w, int(xs.max()) + margin_x)
        top = max(0, int(ys.min()) - margin_y)
        bottom = min(h, int(ys.max()) + margin_y)
        target = image.crop((left, top, right, bottom))
    except Exception:
        target = image

    w, h = target.size
    if max(w, h) <= SHARPNESS_REFERENCE_SIZE:
        return np.asarray(target.convert("L"), dtype=np.float64)
    scale = SHARPNESS_REFERENCE_SIZE / max(w, h)
    resized = target.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return np.asarray(resized.convert("L"), dtype=np.float64)


def _corner_brightness(image: Image.Image, patch: int = 20) -> float:
    """Average brightness of the four corners -- a proxy for 'is the
    background clean/white', assuming the product is centered."""
    gray = image.convert("L")
    w, h = gray.size
    p = min(patch, w // 4, h // 4) or 1
    corners = [
        gray.crop((0, 0, p, p)),
        gray.crop((w - p, 0, w, p)),
        gray.crop((0, h - p, p, h)),
        gray.crop((w - p, h - p, w, h)),
    ]
    vals = [np.asarray(c, dtype=np.float64).mean() for c in corners]
    return float(np.mean(vals))


def _estimate_product_coverage(image: Image.Image, gray: np.ndarray, bg_level: float) -> tuple[float, float | None]:
    """
    Fraction of the frame that's "product" vs. "background", plus (when
    segmentation is available) the max coverage this product's own shape
    could ever reach -- see `_max_achievable_coverage`.

    Prefers mask.py's `generate_product_mask` (real border-connectivity
    segmentation) when available -- confirmed against the real Northwind
    binder test photo that this is a MEANINGFULLY more accurate
    measurement, not just an alternative implementation: the brightness-
    diff fallback below measures this actual hero photo at only ~47%
    product coverage, while the real segmentation measures ~75%. That gap
    is a genuine bias, not noise -- the binder's own front label has a
    large white/near-white printed area, and the brightness-diff approach
    has no notion of position/connectivity, so it can't tell that white
    apart from the real white background and miscounts real product
    pixels as background. This is the same failure mode mask.py's own
    docstring already describes for dark graphics printed on a product,
    just mirrored for light-on-light instead of dark-on-light.

    Falls back to the original brightness-diff heuristic only if mask.py
    (or its scipy dependency) isn't importable, so this never hard-fails
    this module's goal of running anywhere -- in that case there's no
    segmentation to derive an achievable-max from, so it's returned as
    None (callers fall back to the flat MIN_PRODUCT_COVERAGE).
    """
    try:
        from pipeline.images.mask import generate_product_mask
        mask_img = generate_product_mask(image, feather=0)
        mask_arr = np.array(mask_img) > 127
        return float(mask_arr.mean()), _max_achievable_coverage(mask_arr)
    except Exception:
        diff = np.abs(gray - bg_level)
        non_bg = diff > 25
        return float(non_bg.mean()), None


def _max_achievable_coverage(mask_arr: np.ndarray) -> float | None:
    """
    The highest product_framing coverage this product's own shape could
    ever reach, even at the tightest crop a real product photo could use
    (bounding box of the segmented product, squared up to satisfy
    validate.py's own MIN_ASPECT/MAX_ASPECT near-square requirement).

    Exists because MIN_PRODUCT_COVERAGE (0.60) was calibrated against one
    product -- a binder, a solid rectangle whose silhouette nearly fills
    its own bounding box. A thin, elongated, diagonally-posed product
    (e.g. a pair of open scissors) can leave most of its own bounding box
    empty even in a photo that's honestly about as tightly cropped as a
    real product photo can be -- squaring that box up (required, since a
    1:2+ aspect crop would fail aspect_ratio) adds even more empty
    margin. Confirmed on a real pair of Northwind 8" scissors: the
    mathematically tightest possible square crop around the closed
    scissors' own segmentation bbox still only reached ~27% coverage --
    below MIN_PRODUCT_COVERAGE regardless of how the source photo is
    cropped, not a fixable framing mistake. Without this, product_framing
    would reject every photo of this shape of product no matter how it's
    shot, silently gatekeeping this pipeline to rectangular products.

    Returns None if no foreground pixels are found (nothing to derive
    a bounding box from).
    """
    ys, xs = np.where(mask_arr)
    if len(ys) == 0:
        return None
    bbox_w = float(xs.max() - xs.min())
    bbox_h = float(ys.max() - ys.min())
    side = max(bbox_w, bbox_h)
    if side <= 0:
        return None
    return float(mask_arr.sum()) / (side * side)


# --- Choosing the best hero photo out of several -------------------------

# Which checks actually matter when RANKING candidate photos for use as
# the reference the whole pipeline draws on. Weighted, not just counted:
# a product-only shot on a clean white background is the thing that
# makes every downstream step work (segmentation, overlays, compositing,
# the AI's reference comparison), so those two carry most of the weight.
# Resolution matters but is rarely the discriminator between shots of
# the same product; aspect ratio is a formatting concern that a crop
# fixes later, so it barely counts here.
_HERO_RANK_WEIGHTS = {
    "background_whiteness": 3.0,
    "product_framing": 3.0,
    "sharpness": 2.0,
    "resolution": 1.0,
    "exposure": 1.0,
    "aspect_ratio": 0.5,
}


# The longest side the product typically occupies in a finished
# composite (backend.composite_product_onto_background's default
# product_height_frac of 0.55 on a 1024px canvas). Used only to rank
# candidates -- the real guard in batch_runner re-checks against that
# product's own actual target.
_RANK_TARGET_PX = 563.0


def score_hero_candidate(image: Image.Image) -> tuple[float, ValidationResult]:
    """
    How suitable one photo is as THE hero/reference photo, as a score
    rather than a pass/fail.

    `validate_hero_image` answers "is this good enough to use", which is
    the wrong question when several real photos of the same product are
    on offer and one has to be picked -- often none of them passes
    outright (a listing photo may be too small, or shot at an angle) and
    a bare pass/fail can't rank the ones that don't. This reuses exactly
    the same measurements and turns them into a weighted score, so
    ranking and validating can never disagree about what "good" means.
    """
    result = validate_hero_image(image)
    score = 0.0
    for name, (ok, _detail) in result.checks.items():
        if ok:
            score += _HERO_RANK_WEIGHTS.get(name, 0.5)
    # A small tiebreaker on real pixels, so that between two otherwise
    # equal shots the bigger one wins -- it survives cropping and
    # upscaling better, which is what later stages actually do to it.
    score += min(1.0, (min(image.size) / 3000.0))
    # Two geometry defects no check above can see, both of which reached
    # a reviewer as a visibly broken composite on 2026-09-30 -- an
    # amputated silhouette and a product too small to enlarge. See
    # check_cutout_source for the measurements. Penalised heavily on
    # purpose: neither is a near-miss that a later step can rescue, so
    # such a photo should lose to an otherwise-worse one that is at
    # least whole and big enough.
    score -= 4.0 * len(check_cutout_source(image, _RANK_TARGET_PX))
    return score, result


def pick_best_hero(images: list[Image.Image]) -> tuple[int, list[tuple[float, ValidationResult]]]:
    """Index of the best candidate, plus every candidate's score, so a
    caller can show WHY one was chosen rather than just asserting it.
    Ties keep the earlier image, which preserves the source's own
    ordering (ProductHub's primary image first)."""
    scored = [score_hero_candidate(im) for im in images]
    best = max(range(len(scored)), key=lambda i: scored[i][0]) if scored else 0
    return best, scored


# --- Is this photo usable as a CUT-OUT source? ---------------------------
#
# Two defects that reached a reviewer on 2026-09-30, neither of which
# any existing check looked for, and neither caused by the mask being
# wrong:
#
#   * 24581662 (ProGel pen) -- the chosen photo is a marketing graphic
#     whose pen RUNS OFF the bottom of the frame. The silhouette is
#     therefore amputated, and the composite shows a pen ending in a
#     flat cut. No model and no prompt can recover pixels that were
#     never photographed.
#   * 24380404 (letter tray) -- the product occupies 353x160 px of a
#     2500x2500 frame (0.57%). The compositor then ENLARGES it 1.61x,
#     which is what produces the serrated edge and the pasted-on look.
#
# Why trust these when three earlier mask detectors were tried and
# rejected (see CLAUDE.md): those all tried to judge whether a mask was
# semantically CORRECT -- "is this region really the product" -- which
# is the same question the segmentation model already answered, and no
# mask-only signal separated the good cases from the bad. These two ask
# pure geometry instead ("is the silhouette clipped by the frame" /
# "am I enlarging"), which have unambiguous answers. Measured across
# the 10-product cut-out sweep plus the two failures:
#
#     signal                broken            8 known-good
#     touches frame edge    24581662: bottom  none
#     upscale factor        24380404: 1.61x   0.09x - 0.46x
#
# Deliberately uses the CLASSICAL mask, not the learned one. Verified
# on those same 10 products that the two agree exactly on edge-touch
# (10/10, including the pen's bottom edge) and within 4% on size for
# the cases that matter -- so this costs nothing, where BiRefNet is
# ~10s per candidate and the picker scores several per product.
MAX_CUTOUT_UPSCALE = 1.0


def cutout_geometry(image: Image.Image) -> dict:
    """Geometry facts about a photo's product silhouette.

    Returns product_px (longest side of the silhouette, in real source
    pixels), edge_touch (which frame edges the silhouette runs into),
    and coverage. product_px is None when nothing was segmented, which
    callers must treat as "unknown", not as "fine".
    """
    out = {"product_px": None, "edge_touch": [], "coverage": None}
    try:
        import numpy as np

        from pipeline.images.mask import generate_product_mask
        arr = np.asarray(generate_product_mask(image)) > 127
    except Exception:
        return out                      # segmentation unavailable -> unknown
    if not arr.any():
        return out
    ys, xs = np.where(arr)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    w, h = image.size
    touch = []
    if x0 <= 1:
        touch.append("left")
    if x1 >= w - 2:
        touch.append("right")
    if y0 <= 1:
        touch.append("top")
    if y1 >= h - 2:
        touch.append("bottom")
    out["product_px"] = max(x1 - x0 + 1, y1 - y0 + 1)
    out["edge_touch"] = touch
    out["coverage"] = float(arr.mean())
    return out


def check_cutout_source(image: Image.Image, target_px: float) -> list[str]:
    """Reasons this photo would make a poor cut-out at `target_px`.

    `target_px` is the longest side the product will occupy in the
    finished composite, so the upscale factor is the real one the
    compositor will apply -- not a guess. Empty list means no objection.
    """
    reasons = []
    geo = cutout_geometry(image)
    if geo["edge_touch"]:
        reasons.append(
            "the product runs off the %s of the frame, so the cut-out is "
            "amputated -- those pixels do not exist in the source"
            % " and ".join(geo["edge_touch"])
        )
    px = geo["product_px"]
    if px and target_px > 0:
        up = target_px / px
        if up > MAX_CUTOUT_UPSCALE:
            reasons.append(
                "the product is only %dpx across in the source and would be "
                "enlarged %.2fx, which softens the edge and reads as pasted on"
                % (px, up)
            )
    return reasons


def frame_cut_fraction(img, exclude: tuple | None = None,
                       band: int = 3, white: int = 245) -> dict:
    """How much non-white content touches each edge of the frame.

    Cropping is geometry, so it is measured rather than judged. Both AI
    passes were asked to judge it and neither can: the zoomed pass sees
    only TILES, so a tile edge, the real frame edge and the unit standing
    in front all look identical from inside one; and the whole-image pass
    was handed a real 20%-sliced frame on 2026-10-13 and called it clean.
    This separates them exactly -- 0.00% on eight untouched multipack
    images against 40.40% on that slice.

    `exclude` is an (x0, y0, x1, y1) box blanked before measuring, for
    the quantity stamp, which is MEANT to run off the top edge and would
    otherwise read as a cut product every time.
    """
    import numpy as np
    im = img.convert("L")
    if exclude:
        im = im.copy()
        im.paste(255, tuple(int(v) for v in exclude))
    a = np.asarray(im).astype(int)
    b = max(1, int(band))
    return {"top": float((a[:b, :] < white).mean()),
            "bottom": float((a[-b:, :] < white).mean()),
            "left": float((a[:, :b] < white).mean()),
            "right": float((a[:, -b:] < white).mean())}


def frame_cut_warning(img, exclude: tuple | None = None,
                      tolerate: float = 0.005) -> str | None:
    """A sentence naming the edges a product runs off, or None."""
    f = frame_cut_fraction(img, exclude=exclude)
    bad = {k: v for k, v in f.items() if v > tolerate}
    if not bad:
        return None
    worst = ", ".join(f"{k} {v * 100:.1f}%" for k, v in
                      sorted(bad.items(), key=lambda kv: -kv[1]))
    return (f"the product runs off the frame ({worst} of that edge is not "
            f"background) -- it is cropped, not just close to the edge")
