"""
Deterministic multipack HERO-image compositor -- a real alternative to
multipack.py's prompt-based generative approach, built 2026-09-15.

Why this exists: a live Copilot session's own self-diagnosis (pasted
directly by the user) independently reached the same conclusion this
project had already confirmed empirically for a different backend --
see CLAUDE.md's "flux-kontext-pro on Replicate" section, where an
explicit "preserve every printed logo exactly" instruction, prompt
upsampling, and multiple seeds ALL failed identically to reproduce a
small printed badge legibly, and a small-count request (2-pack) came
back with the wrong unit count on 3/3 seeds. That's not a settings
problem -- there is no "select gpt-image-1" or "force deeper
generation" toggle that fixes it, because no generative image model
(regardless of which one, or which chat surface exposes it) reliably
reproduces small printed text/logos across multiple synthesized units.
It's a structural limitation of how these models represent text as
learned visual pattern rather than encoded characters.

The only real guarantee comes from never regenerating the branding
pixels at all -- this module composites REAL, pixel-identical copies
of the actual photographed product instead. It reuses this project's
own already-proven "paste the whole real photo, don't alpha-blend a
segmented cutout" architecture (see CLAUDE.md's "Architecture change:
paste the WHOLE hero photo, not a segmented product cutout" section):
since the source hero photos are already shot on a near-pure-white
studio background, cropping tightly to the product's own bbox and
pasting that crop as a plain rectangle is seamless with no alpha/
feathering step, and never touches a single real product/branding
pixel. mask.py's segmentation is used ONLY for measurement (where the
product sits, for cropping and shadow placement), never as a paste
alpha -- a noisy mask can't corrupt the output the way it could for
the old segment-and-composite approach.

Mirrors multipack.py's own real design rules (the creative team's real
composition standards, see that module's docstring): packs below
`small_pack_threshold` show every real unit staggered/overlapping;
packs at or above it show a representative count plus an accurate,
brand-colored "N-Pack" sticker badge -- drawn deterministically here
too (plain shapes + text), so even the STICKER's own digits are never
put at risk of the same text-fidelity failure.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from pipeline.images import mask as mask_mod
from pipeline.images.overlays import _load_font

WHITE = (255, 255, 255)


def _measure_bbox_by_whiteness(image: Image.Image, *, threshold: int = 248,
                               strong_threshold: int = 235,
                               min_frac: float = 0.004) -> tuple[int, int, int, int]:
    """
    Finds the tightest bounding rectangle containing any pixel darker
    than `threshold` -- i.e. trims away only the uniformly near-pure-
    white margin around the real photographed content, from each edge
    inward, with no notion of "product vs. background" classification
    at all. Built to replace mask.py's connectivity/Otsu segmentation
    for THIS specific need, after both were confirmed (2026-09-15, a
    real product photo of a white paper sugar packet on a white studio
    background) to badly fail on a mostly-white product: both only
    picked up the printed logo/text as "product," missing the packet's
    own plain white paper body and edges entirely -- a known, already-
    documented failure class for white-on-white segmentation elsewhere
    in this codebase (see CLAUDE.md's black_binder_notebook hero_opened
    section), not a bug specific to this module. A too-tight bbox here
    silently CUTS OFF part of the real product before it's ever pasted
    -- confirmed as the direct cause of a real visible defect (a stray
    sliver of an adjacent overlapping unit showing through the gap left
    by an incomplete crop) on a real generated composite.

    This approach has no such blind spot: it only needs "is there
    anything here that isn't nearly pure white," which is true for a
    real photographed object's own edges/shading even when its
    printed graphics don't cover the whole surface. Falls back to the
    whole frame if literally nothing is found (a truly blank image).
    """
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    h, w = gray.shape

    # A single stray pixel below the threshold used to be enough to
    # claim a whole row or column as content, which on real catalog
    # photos means almost the entire frame: measured on three real
    # ProductHub heroes, the bbox came back at essentially the full image
    # and 58-82% of the resulting crop was empty white. Pasted side by
    # side that padding becomes a wide gap between units -- reported as
    # "a lot of white space between two products".
    #
    # So a row or column has to carry a real amount of content, not one
    # pixel: at least `min_frac` of it meaningfully darker than the
    # paper. Faint vignetting, JPEG noise and a soft studio shadow all
    # fall below that; a product edge does not.
    dark = gray < threshold
    strong = gray < strong_threshold
    row_hits = strong.sum(axis=1) >= max(2, int(w * min_frac))
    col_hits = strong.sum(axis=0) >= max(2, int(h * min_frac))
    rows = np.where(row_hits)[0]
    cols = np.where(col_hits)[0]
    if len(rows) == 0 or len(cols) == 0:      # very pale product: fall back
        rows = np.where(dark.any(axis=1))[0]
        cols = np.where(dark.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, 0, w, h
    return int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1


def _unit_alpha(unit: Image.Image, *, bright: int = 225, smooth: float = 2.0,
                min_cover: float = 0.15) -> Image.Image | None:
    """
    A paste mask covering the product and nothing else, so a unit's own
    white background never paints over the unit behind it.

    Pasting the crop as an opaque rectangle was the cause of the "white
    space between units" a reviewer pointed at on 2026-10-21 (sku
    24616758, a 20-pack): each crop carries its photo's white margin,
    and wherever a unit overlaps the one behind it that margin landed on
    top -- slicing the back box's bottom text off flat and chopping its
    right edge straight down. The overlap was designed in; the white
    rectangle was hiding it.

    Background is what is BRIGHT, SMOOTH and reachable from the crop's
    border. Smoothness is the part that matters: a white box face is
    paper, which is textured (633757's face: only 23% of its pixels are
    254+, half sit at 245-253), while a studio background -- including a
    soft gray shadow gradient, which the scissors photo has -- is flat.
    So the flood stops at the product's edge even where the product is
    as white as the background.

    Two simpler masks were tried first and each failed on a different
    real product, measured by rendering:

    * convex hull per object -- right for a box, wrong for anything
      concave. On 8in_scissors it covered a triangle of background per
      pair, which painted a gray ghost over the neighbour and cut its
      handle off with a vertical edge.
    * fill the holes in the printed pixels -- right for scissors, wrong
      for a white box, whose outline does not close against a white
      background. On 633757 the face went transparent in patches and the
      back row's sugar packets showed through the front box.

    Returns None -- an opaque paste, the previous behavior -- when the
    mask covers less than `min_cover` of the crop, which means this is
    not a product on white and the mask cannot be trusted.
    """
    from scipy import ndimage

    g = np.asarray(unit.convert("L"), dtype=np.float32)
    mean = ndimage.uniform_filter(g, 5)
    sd = np.sqrt(np.maximum(ndimage.uniform_filter(g * g, 5) - mean * mean, 0))
    labels, _ = ndimage.label((g >= bright) & (sd < smooth))
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    fg = ~np.isin(labels, edge[edge > 0])
    fg = ndimage.binary_fill_holes(ndimage.binary_opening(fg, iterations=2))
    if fg.mean() < min_cover:
        return None
    return Image.fromarray((fg * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1))


def crop_unit(image: Image.Image, *, margin_frac: float = 0.06, threshold: int = 248,
              crop_height_frac: float = 1.0) -> Image.Image:
    """
    Crops tightly to the real product's own measured extent plus a
    small margin -- the SAME real pixels, cropped, not resegmented or
    recolored. Measured via `_measure_bbox_by_whiteness`, not mask.py's
    segmentation (see that function's docstring for why -- segmentation
    is built to classify product-vs-background for inpainting masks, a
    different task with a different failure profile than "find the
    real edge of the photographed content").

    `crop_height_frac` (default 1.0, i.e. no change) keeps only the top
    fraction of the measured extent, trimming the bottom -- for a hero
    photo that shows the product PLUS a few loose accessory items
    (sample packets, contents, etc.) sitting separately below/in front
    of it. Confirmed real, 2026-09-15: those loose items don't fill
    their own share of the crop rectangle edge-to-edge the way the main
    product does, so when two crops overlap (see `_plan_layout`), one
    unit's own internal white margin around its loose items lands on
    top of the NEXT unit's product, visibly cutting into it -- not a
    tunable overlap-percentage problem, a genuine mismatch between this
    "paste a whole rectangular crop" technique and a source photo whose
    content doesn't fill its own bounding box. There's no reliable way
    to detect automatically where "the product" ends and "a loose
    accessory item" begins (tried a row-span-profile heuristic; it
    doesn't generalize confidently across products) -- same reasoning
    as `depth_side`/`has_depth_face` elsewhere in this codebase: ask a
    human who's looked at the actual photo once, rather than guess.
    """
    x0, y0, x1, y1 = _measure_bbox_by_whiteness(image, threshold=threshold)
    full_h = y1 - y0
    y1 = y0 + int(full_h * max(0.05, min(1.0, crop_height_frac)))
    if crop_height_frac < 1.0:
        # Real bug, confirmed 2026-09-16: x0/x1 above were measured across
        # the FULL bbox, including whatever loose accessory items are being
        # trimmed off below -- if those items extend further left/right than
        # the main product does, x0/x1 stay wide even after the items are no
        # longer in the visible y-range, leaving a dead white margin on that
        # side with nothing left in it to justify it. That margin is exactly
        # what showed up as "white space" superimposing onto the NEXT unit
        # at the overlap seam. Fixed by re-measuring x0/x1 from ONLY the
        # rows actually being kept, so the crop is tight to what's really
        # still in frame, not the pre-trim full extent.
        sub_x0, _, sub_x1, _ = _measure_bbox_by_whiteness(
            image.crop((0, y0, image.width, y1)), threshold=threshold
        )
        if sub_x1 > sub_x0:
            x0, x1 = sub_x0, sub_x1
    w, h = x1 - x0, y1 - y0
    mx, my = int(w * margin_frac), int(h * margin_frac)
    box = (
        max(0, x0 - mx), max(0, y0 - my),
        min(image.width, x1 + mx), min(image.height, y1 + my),
    )
    return image.crop(box)


def _flatten_background_to_white(crop: Image.Image, *, mask_fn=mask_mod.generate_product_mask) -> Image.Image:
    """
    If the crop's own background isn't already close to pure white
    (studio photos are usually 250-255, but a slight cast can survive
    JPEG re-encoding), flattens the background-like pixels toward true
    white so pasting this crop directly onto a white canvas leaves no
    visible seam. Reuses the same "erode the product region outward via
    MinFilter before flattening, so the flatten step can never touch a
    real product pixel" technique already proven in this codebase (see
    CLAUDE.md's "Bottom-alignment was aligning the padded PHOTO FRAME"
    section's item 1 for the MinFilter-not-MaxFilter lesson this
    mirrors). Skipped entirely (returns the crop unchanged) whenever
    the background is already close enough -- this is a small
    correction, not a general recolor.
    """
    arr = np.asarray(crop.convert("RGB"), dtype=np.float64)
    patch = min(15, crop.width // 6, crop.height // 6) or 1
    corner_mean = arr[:patch, :patch].mean()
    if corner_mean >= 250:
        return crop

    product_mask = mask_fn(crop, feather=0).convert("L")
    # Grow the product region outward (MinFilter shrinks the background
    # region, i.e. keeps the flatten zone clear of the product edge --
    # confirmed the correct direction by the CLAUDE.md lesson cited
    # above) before treating anything else as safe to flatten.
    safe_product = product_mask.filter(ImageFilter.MinFilter(5))
    flatten_zone = Image.eval(safe_product, lambda p: 255 - p).filter(ImageFilter.GaussianBlur(4))

    white_layer = Image.new("RGB", crop.size, WHITE)
    return Image.composite(white_layer, crop, flatten_zone)


def _draw_shadow(canvas: Image.Image, box: tuple[int, int, int, int], *, fill: int = 30, width_frac: float = 0.45) -> None:
    """
    A small, soft contact shadow under a unit. Fixed 2026-09-15 -- the
    original version scaled its blur radius off the unit's own WIDTH
    (~40-50px for a wide box) while the ellipse itself was very
    THIN (only ~5% of the unit's height), and spanned almost the full
    unit width. Blurring a thin, wide shape by a radius much larger
    than its own height doesn't round it off into a soft shadow -- it
    smears it into a flat, hard-edged-on-top, fading-at-bottom gray
    BAND, confirmed as a real, visible defect on an actual render (a
    wide box product made this obvious; a taller/narrower product may
    have hidden it). Fixed by deriving the blur radius from the
    ellipse's own HEIGHT instead of the unit's width, and narrowing the
    ellipse so it reads as a rounded shadow under the object rather
    than a bar spanning its full footprint.
    """
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    shadow_h = max(6, int(h * 0.035))
    shadow_w = w * width_frac
    cx = (x0 + x1) / 2
    blur = max(3, int(shadow_h * 1.8))
    layer = Image.new("L", canvas.size, 0)
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - shadow_w / 2, y1 - shadow_h, cx + shadow_w / 2, y1 + shadow_h], fill=fill)
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    dark = Image.new("RGB", canvas.size, (0, 0, 0))
    canvas.paste(dark, (0, 0), layer)


@dataclass
class _Placement:
    box: tuple[int, int, int, int]   # (x0, y0, x1, y1) on the canvas
    unit: Image.Image                # pre-scaled unit image to paste at (box[0], box[1])


def _row_geometry(n: int, rows: int, *, aspect: float, avail_w: float,
              avail_h: float, crop_w: float, landscape_stack: bool):
    """Everything the layout needs for a given row count.

    Module-level, and the ONLY place this arithmetic lives, so the row
    count can be CHOSEN by measuring (see `_plan_layout`'s scan) and the
    same numbers can be priced WITHOUT an image (see
    `stacked_front_share`, which is what tells `multipack.py` how large a
    pack can be shown in full). Two copies of this would drift, and a
    threshold that disagreed with the renderer is exactly the bug
    `multipack_plan` was created to stop.
    """
    base, rem = divmod(n, rows)
    counts = [base] * rows
    for i in range(rem):
        counts[-1 - i] += 1
    # Each row further back is drawn smaller. This is what makes a
    # deep stack read as DEPTH rather than as a grid of identical
    # tiles -- without it, 4 rows of 5 is a spreadsheet. Only past 2
    # rows, so the already-tuned 2-row look is untouched.
    dep = 0.88 if rows > 2 else 1.0
    scale = [dep ** (rows - 1 - r) for r in range(rows)]
    widest = max(counts) if counts else 1
    ov = 0.0 if widest <= 1 else min(0.4, 0.20 + 0.04 * (widest - 2))
    sf = 1 - ov
    # `landscape_stack` (small count, wide product) wants NO vertical
    # overlap -- see the note below. rows>2 is the deep stack, where a
    # real vertical overlap is what makes it read as depth.
    v_ov = (0.0 if landscape_stack else 0.35) if rows == 2 else (0.42 if rows > 2 else 0.0)
    # Width is set by the FRONT row -- it has the most units AND the
    # largest scale, so every row behind it fits by construction.
    dw = 1 + (widest - 1) * sf
    # Rows are anchored by their BOTTOM edge and step upward, so the
    # topmost pixel belongs to the backmost (smallest) row:
    #   total = (rows-1) * step_v  +  unit_h * depth**(rows-1)
    dh = (rows - 1) * (1 - v_ov) + scale[0]
    w_from_w = avail_w / dw if dw > 0 else avail_w
    w_from_h = (avail_h / dh if dh > 0 else avail_h) / aspect
    uw = max(20, min(w_from_w, w_from_h, crop_w))
    return uw, counts, scale, v_ov, sf


def stacked_front_share(n: int, aspect: float, *, canvas_px: int = 2000,
                        margin_frac: float = 0.03) -> float:
    """How much of the frame the FRONT unit gets, as a linear fraction.

    Prices the real layout without needing the photo, so `multipack.py`
    can decide how large a pack is worth showing in full using the same
    arithmetic that will actually draw it.

    The front unit is the one whose printed face a shopper reads; the
    rows behind it recede and carry the count, so this -- not an
    all-units-share-the-frame average -- is what legibility depends on.
    """
    margin = int(canvas_px * margin_frac)
    avail = canvas_px - 2 * margin
    rows = _choose_rows(n, aspect=aspect, avail_w=avail, avail_h=avail,
                        crop_w=float(canvas_px), landscape_stack=False)
    uw = _row_geometry(n, rows, aspect=aspect, avail_w=avail, avail_h=avail,
                       crop_w=float(canvas_px), landscape_stack=False)[0]
    return uw / canvas_px


def _choose_rows(n: int, **geo) -> int:
    """Row count for `n` units: measured, not guessed. See `_plan_layout`."""
    if n <= 8:
        return 2 if (n > 3 or (n >= 2 and geo["landscape_stack"])) else 1
    return max(range(2, 9),
               key=lambda r: (round(_row_geometry(n, r, **geo)[0], 2), -r))


def _plan_layout(unit_crop: Image.Image, n: int, canvas_size: tuple[int, int], *, margin_frac: float = 0.03,
                  sticker_reserve_frac: float = 0.0) -> list[_Placement]:
    """
    Deterministic layout, matching multipack.py's own real rule ("staggered
    in front of one another, or arranged in two rows if that reads more
    clearly at this quantity"): a single overlapping row for n<=3, two
    overlapping rows for n>3 -- a single wide row for a larger count wastes
    most of a square canvas's vertical space (confirmed on a real render:
    a 5-across row left roughly 2/3 of a 1600x1600 canvas as dead white
    space above/below), where two rows uses the frame the way a real
    product photographer would. The back row is drawn first and the front
    row overlaps its bottom edge, read as one unit closer to camera, one
    row further back -- not two independent, unrelated rows. Nothing here
    is randomized -- the same inputs always produce the same layout,
    matching this project's standing preference for reproducible,
    reviewable compositing.

    Also switches to 2 rows for a LANDSCAPE-shaped product (aspect < 0.85)
    even at n=2/3 (see `landscape_stack` below) -- a wide product wastes
    most of a square canvas's height in a single side-by-side row no
    matter how tight the margin gets (confirmed: measured coverage stuck
    around 10-14% even at a near-zero margin). Stacked instead of
    side-by-side, with NO vertical overlap (unlike the n>3 case, which
    keeps a real 0.35 overlap on purpose, for a staggered depth look),
    since here the goal is purely maximizing how much of the frame the
    product fills, not suggesting depth -- confirmed a real overlap here
    just hid one row's own printed logo/text without a countervailing
    benefit. `margin_frac`'s own default (0.03) was tightened for the
    same reason, real measured coverage on this project's own test SKU
    went from ~10% (original 0.08 margin, single row) to ~31% (2-row
    stack, 0.03 margin) -- still short of Amazon's ~85% main-image
    guideline, but a real, substantial, measured improvement, not a
    guess.
    """
    cw, ch = canvas_size
    margin = int(min(cw, ch) * margin_frac)
    avail_w = cw - 2 * margin
    avail_h = ch - 2 * margin - int(ch * sticker_reserve_frac)

    crop_w, crop_h = unit_crop.size
    aspect = crop_h / crop_w

    # Real, measured finding, 2026-09-16: for a landscape-shaped product
    # (aspect < ~0.85, wider than tall -- e.g. this project's own
    # sugar-box SKU, aspect 0.61), a single side-by-side row wastes most
    # of a SQUARE canvas's height even at n=2 -- confirmed directly: width
    # was the binding constraint, and the resulting units only used ~10%
    # of the frame, nowhere near Amazon's own ~85% main-image guideline
    # (already researched/documented elsewhere in this codebase), and
    # tightening the margin alone couldn't close that gap (tested down to
    # a near-zero margin, still only ~14%). Two rows lets each row's unit
    # be sized by the FULL available width (only one unit per row to
    # fit), which uses the frame far better for a wide product -- a
    # portrait/taller product (aspect >= 0.85) doesn't have this problem
    # in a single row, so it keeps the original small-count behavior.
    landscape_stack = n <= 3 and aspect < 0.85
    # MORE ROWS FOR A BIG COUNT, 2026-10-19. Two rows is right up to
    # about 8; past that a 2-row layout is still effectively wide, and
    # each unit shrinks below the point where its own printed text can
    # be read.
    #
    # Measured, using the same linear-frame-share proxy
    # `multipack.suggest_small_pack_threshold` already uses (0.37 floor):
    #
    #        N    one row    stacked (rows)
    #        6      0.38       0.53  (2)
    #       10      0.29       0.41  (2)
    #       15      0.24       0.41  (3)
    #       20      0.21       0.41  (4)
    #       24      0.19       0.38  (4)
    #
    # A single row fails from 10 up; stacked holds ~0.41 all the way to
    # 24, because only ceil(n/rows) units have to fit across the front.
    # Confirmed by rendering 10, 15 and 20 of a real product: the front
    # row stays fully legible (brand, flavor, "100 CALORIES / 3g SUGAR
    # / GLUTEN FREE") while the rows behind carry the quantity.
    #
    # This matters beyond looks. Showing ALL of them satisfies Amazon's
    # exact-quantity rule for a multipack main image, which a
    # representative group cannot -- and it removes the need for a badge,
    # so the main image no longer has to carry added text at all.
    # HOW MANY ROWS, 2026-10-19. Two rows is right up to about 8. Past
    # that a 2-row layout is still effectively one wide row, and each
    # unit shrinks below the point where its own printed text can be
    # read -- which is the whole reason big packs were being shown as a
    # representative group of 3 instead of in full.
    #
    # The row count is MEASURED rather than guessed: try each candidate
    # and keep whichever makes the front unit largest, since that is the
    # unit whose face a shopper actually reads. Fewer rows wins a tie,
    # so nothing changes unless more rows genuinely buys size. Measured
    # on three real SKUs, front-unit linear share, 2-row vs chosen:
    #
    #        N     2-row    stacked
    #       10      0.25      0.37
    #       15      0.18      0.30
    #       20      0.15      0.30
    #       24      0.12      0.27
    #
    # The ceiling is 8 rows because past that the backmost row is scaled
    # to 0.88**8 = 0.36 of the front and stops reading as the same
    # product.
    #
    # This matters beyond looks: showing ALL of them satisfies Amazon's
    # exact-quantity rule for a multipack main image, which a
    # representative group cannot -- and it removes the need for a
    # quantity badge, so the main image need not carry added text.
    geo = dict(aspect=aspect, avail_w=avail_w, avail_h=avail_h,
               crop_w=crop_w, landscape_stack=landscape_stack)
    rows = _choose_rows(n, **geo)
    unit_w, row_counts, row_scale, row_overlap_v, step_frac = _row_geometry(n, rows, **geo)
    unit_h = unit_w * aspect
    max_row_n = max(row_counts) if row_counts else 1

    # More units in a row -> more overlap; starts at a real, clearly-visible
    # overlap even at 2/row (raised 2026-09-15 from an original 0.12 that
    # read as "barely touching, not staggered" -- the creative team's own guidance
    # calls for units "staggered in front of one another," which needs a
    # real, visible overlap, not a token one). Re-tuned DOWN the same day,
    # after `crop_height_frac` started trimming loose accessory items out
    # of the crop (see `crop_unit`) -- a tighter, more front-face-filling
    # crop means the SAME overlap fraction covers proportionally more of
    # the product's own printed logo/text, confirmed on a real render
    # (0.32-0.55 visibly obscured "PICK ME UP"/"PURE SUGAR" on more than
    # one unit in a 5-across row). 0.20 baseline, capped at 0.4, keeps a
    # real visible overlap without eating into the front face's own text.
    # NOTE: the overlap, vertical overlap and unit size are all computed
    # in `_geometry` above so the row-count scan can price each candidate
    # the same way the chosen one is actually drawn. The reasoning that
    # produced those numbers is kept here.
    #
    # More units in a row -> more overlap; starts at a real,
    # clearly-visible overlap even at 2/row (raised 2026-09-15 from an
    # original 0.12 that read as "barely touching, not staggered" --
    # the creative team's own guidance calls for units "staggered in front of one
    # another," which needs a real, visible overlap, not a token one).
    # Re-tuned DOWN the same day, after `crop_height_frac` started
    # trimming loose accessory items out of the crop (see `crop_unit`) --
    # a tighter, more front-face-filling crop means the SAME overlap
    # fraction covers proportionally more of the product's own printed
    # logo/text, confirmed on a real render (0.32-0.55 visibly obscured
    # "PICK ME UP"/"PURE SUGAR" on more than one unit in a 5-across row).
    # 0.20 baseline, capped at 0.4, keeps a real visible overlap without
    # eating into the front face's own text.
    #
    # `landscape_stack` (small count, wide product) wants NO vertical
    # overlap -- the point of stacking here is purely to use the frame
    # better, not to suggest depth/staggering, and with only 1-2 units
    # per row there's no crowding to justify eating into the other row's
    # own printed logo/text (confirmed on a real render: 0.35 here hid
    # most of the back box's own "PURE SUGAR" banner). The original
    # n>3 case keeps its own already-tuned 0.35 -- that's a genuinely
    # different situation (many units, real crowding, staggering IS the
    # point) and was never shown to have this problem.

    row_v_step = unit_h * (1 - row_overlap_v)
    total_h = (rows - 1) * row_v_step + unit_h * row_scale[0]
    bottom = margin + (avail_h - total_h) / 2 + total_h
    step = unit_w * step_frac

    scaled_cache: dict[tuple[int, int], Image.Image] = {}
    placements: list[_Placement] = []
    for r, count in enumerate(row_counts):
        s_r = row_scale[r]
        uw, uh = unit_w * s_r, unit_h * s_r
        key = (max(1, int(uw)), max(1, int(uh)))
        if key not in scaled_cache:
            scaled_cache[key] = unit_crop.resize(key, Image.LANCZOS)
        scaled_unit = scaled_cache[key]
        r_step = uw * step_frac
        total_w = uw + (count - 1) * r_step if count > 0 else 0
        left_start = (cw - total_w) / 2
        y = bottom - (rows - 1 - r) * row_v_step - uh
        for i in range(count):
            x = left_start + i * r_step
            # Small deterministic alternating vertical jitter within a
            # row -- reads as a natural stack rather than a mechanically
            # tiled repeat.
            dy = (-1 if i % 2 == 0 else 1) * uh * 0.02
            placements.append(_Placement(
                box=(int(x), int(y + dy), int(x + uw), int(y + dy + uh)),
                unit=scaled_unit,
            ))
    return placements


def _draw_sticker(canvas: Image.Image, anchor_box: tuple[int, int, int, int], quantity: int, *, brand: str = "Northwind") -> None:
    """
    Brand-colored quantity badge, drawn on top of everything else,
    anchored to (overlapping, "physically attached to") the front-most
    unit's own bottom-right -- same styling rule multipack.py's prompt
    text already asks a generative model for (solid red for Northwind,
    brand-color otherwise), just guaranteed correct here since it's
    drawn, not synthesized.
    """
    x0, y0, x1, y1 = anchor_box
    unit_w, unit_h = x1 - x0, y1 - y0
    diameter = max(48, int(unit_h * 0.34))
    cx = x1 - int(diameter * 0.35)
    cy = y1 - int(diameter * 0.55)

    fill = (200, 30, 30) if brand.strip().lower() == "northwind" else (30, 60, 150)

    draw = ImageDraw.Draw(canvas)
    bbox = (cx - diameter // 2, cy - diameter // 2, cx + diameter // 2, cy + diameter // 2)
    draw.ellipse(bbox, fill=fill)

    text = f"{quantity}-Pack"
    font_size = max(14, int(diameter * 0.24))
    font = _load_font(font_size)
    while font_size > 10:
        tb = draw.textbbox((0, 0), text, font=font)
        if (tb[2] - tb[0]) <= diameter * 0.82 and (tb[3] - tb[1]) <= diameter * 0.5:
            break
        font_size -= 2
        font = _load_font(font_size)
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    draw.text((cx - tw / 2 - tb[0], cy - th / 2 - tb[1]), text, fill=(255, 255, 255), font=font)


def compose_multipack(
    hero_image: Image.Image,
    pack_quantity: int,
    *,
    brand: str = "Northwind",
    small_pack_threshold: int = 6,
    # 2000x2000, not 1600: Amazon activates its zoom feature (a real
    # conversion driver) only at 2000px on the longest side. Raised
    # 2026-09-17 after measuring that this path can genuinely deliver it
    # -- the source hero photos are ~2500px, so compositing at 2000
    # uses REAL pixel detail (measured sharpness 711 at 2000x2000, vs
    # 814 at 1600 -- a normal, mild drop, not a collapse). The AI paths
    # cannot match this: their API caps output at 1536 on the long edge
    # (confirmed live -- 2048 and 1536x1536 are both rejected), and
    # upscaling a 1024px generation to 2000 measured 51 sharpness, well
    # under this project's own blur floor of 100.
    canvas_size: tuple[int, int] = (2000, 2000),
    with_sticker: bool | None = None,
    representative_count: int = 3,
    mask_fn=mask_mod.generate_product_mask,
    crop_height_frac: float = 1.0,
    warnings: list[str] | None = None,
) -> Image.Image:
    """
    Deterministically composites `pack_quantity` real, pixel-identical
    copies of the product photographed in `hero_image` onto a plain
    white canvas -- guarantees exact branding/text fidelity, since no
    pixel of the real product is ever regenerated, only cropped,
    scaled, and repositioned with a small synthetic contact shadow.

    `with_sticker=None` (default) draws the "{N}-Pack" badge exactly
    when a REPRESENTATIVE group is shown -- i.e. whenever the image
    shows fewer units than the pack contains, where the badge is the
    only thing carrying the real count and leaving it off produces a
    misleading image. Below the threshold every unit is shown, the
    count needs no badge, and none is drawn. Pass True or False to
    force it either way.

    `representative_count` -- how many units to draw once the pack is
    too big to show in full. Pass
    `multipack.suggest_representative_count(details, pack_quantity=...)`
    so this matches what the AI prompt asks for; the default of 3 is
    the same as that function's own.

    `with_sticker=True` additionally draws an accurate "{N}-
    Pack" badge -- for packs below `small_pack_threshold` this shows
    the real exact count on the clean image already, so the sticker
    reinforces (not substitutes for) a count a shopper can already see;
    at/above the threshold only a REPRESENTATIVE number of units is
    shown, so the sticker is the only place the real, exact count
    appears -- matching multipack.py's own established rule that a
    sticker must never replace a count that could be shown directly.

    `mask_fn` is used ONLY by the background-flatten step (see
    `_flatten_background_to_white`), not for finding the product's
    extent -- that measurement uses `crop_unit`'s own whiteness-based
    trim instead, which doesn't share segmentation's white-on-white
    failure mode.

    `crop_height_frac` -- see `crop_unit`'s own docstring. Set below
    1.0 when the hero photo shows loose accessory items (sample
    packets, contents, etc.) below the main product, to trim them out
    before compositing -- confirmed real, necessary fix for a photo
    whose loose items don't fill their own crop rectangle edge-to-edge
    (see multipack_composite.py's module docstring / CLAUDE.md,
    2026-09-15).
    """
    unit_crop = crop_unit(hero_image, crop_height_frac=crop_height_frac)
    unit_crop = _flatten_background_to_white(unit_crop, mask_fn=mask_fn)

    small_pack = pack_quantity < small_pack_threshold
    shown = pack_quantity if small_pack else max(1, min(representative_count, pack_quantity))
    if with_sticker is None:
        with_sticker = not small_pack

    canvas = Image.new("RGB", canvas_size, WHITE)
    sticker_reserve = 0.12 if with_sticker and not small_pack else 0.0
    placements = _plan_layout(unit_crop, shown, canvas_size, sticker_reserve_frac=sticker_reserve)

    for p in placements:
        _draw_shadow(canvas, p.box)
    for p in placements:
        canvas.paste(p.unit, (p.box[0], p.box[1]), _unit_alpha(p.unit))

    if warnings is not None:
        # Checked here rather than left to the reviewer: whether a word
        # is clipped is geometry, and geometry can be decided exactly.
        warnings.extend(audit_crop(hero_image, _measure_bbox_by_whiteness(hero_image)))
        # A receding stack buries its back rows on purpose -- only the
        # front row has to carry the printed face -- so the "mostly
        # covered" line moves for it. The separate `invisible` check is
        # unchanged: a unit nobody can see still fails.
        deep_stack = len({p.unit.size for p in placements}) > 2
        warnings.extend(audit_composite(
            canvas, placements, max_occluded=0.80 if deep_stack else 0.45))

    if with_sticker:
        _draw_sticker(canvas, placements[-1].box, pack_quantity, brand=brand)

    return canvas


# ------------------------------------------------- cropped-content checks

def audit_crop(source: Image.Image, crop_box: tuple[int, int, int, int],
               *, edge_px: int = 3, threshold: int = 235) -> list[str]:
    """
    Whether the crop cut through the product -- which on a packaged
    product means cut through its printed text.

    The test has to be "does content continue PAST this edge", not
    "is there content at this edge". A first version checked the
    latter and fired on every product, which is obvious in hindsight:
    the crop is a tight bounding box, so content touching its boundary
    is the definition of a bounding box, not a defect. Content is only
    genuinely lost when the crop runs up against the SOURCE PHOTO's own
    border and there is content right there -- at that point the
    photograph itself has clipped the product and no crop can recover
    it.

    Deterministic on purpose: whether a word is clipped is a geometry
    question, not a reading one, so it needs no model and costs
    nothing. The AI checks are asked about clipped text as well, but a
    check that cannot be wrong should carry the case it can decide.
    """
    warnings: list[str] = []
    g = np.asarray(source.convert("L"), dtype=np.uint8)
    h, w = g.shape
    x0, y0, x1, y1 = (max(0, crop_box[0]), max(0, crop_box[1]),
                      min(w, crop_box[2]), min(h, crop_box[3]))
    at_border = {"left": x0 <= 0, "right": x1 >= w, "top": y0 <= 0, "bottom": y1 >= h}
    bands = {
        "left": g[y0:y1, x0:x0 + edge_px],
        "right": g[y0:y1, max(x0, x1 - edge_px):x1],
        "top": g[y0:y0 + edge_px, x0:x1],
        "bottom": g[max(y0, y1 - edge_px):y1, x0:x1],
    }
    for name, band in bands.items():
        if at_border[name] and band.size and (band < threshold).mean() > 0.02:
            warnings.append(
                f"the source photo itself is cut off at its {name} edge — part of the "
                f"product (and any printing there) is missing before cropping starts")
    return warnings


def audit_composite(canvas: Image.Image, placements: list[_Placement],
                    *, edge_px: int = 3, threshold: int = 235,
                    max_occluded: float = 0.45,
                    invisible: float = 0.93) -> list[str]:
    """
    Whether the finished image clips or buries anything.

    Two distinct ways a multipack loses text, both geometric:
    content running off the canvas, and a unit so far behind the one in
    front that its own printing is covered. The second is the one that
    is easy to miss, because each unit is individually perfect.

    `max_occluded` is relaxed by the caller for a receding stack (see
    `compose_multipack`), where a back unit being mostly covered is the
    intended composition rather than a defect -- only the front row has
    to carry the printed face. `invisible` is the separate, harder line
    that applies whatever the layout: a unit nobody can see does not
    count toward the quantity on show, which for a multipack main image
    is the thing the picture exists to state.
    """
    warnings: list[str] = []
    g = np.asarray(canvas.convert("L"), dtype=np.uint8)
    h, w = g.shape
    for name, band in (("left", g[:, :edge_px]), ("right", g[:, -edge_px:]),
                       ("top", g[:edge_px, :]), ("bottom", g[-edge_px:, :])):
        if (band < threshold).mean() > 0.005:
            warnings.append(f"content runs off the {name} edge of the image")

    for i, p in enumerate(placements):
        x0, y0, x1, y1 = p.box
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            warnings.append(f"unit {i + 1} extends outside the image")
        # How much of this unit do LATER (nearer) units cover?
        #
        # The UNION of the covering rectangles, not their sum. Summing
        # double-counts wherever two nearer units overlap each other,
        # which is most of the time in a receding stack: it reported a
        # perfectly ordinary back unit as "100% hidden" in a real 20-pack
        # whose own measured coverage was 40%. Harmless while a layout
        # had at most one or two overlappers; wrong as soon as it had
        # four.
        bw, bh_ = x1 - x0, y1 - y0
        area = max(1, bw * bh_)
        if bw <= 0 or bh_ <= 0:
            continue
        mask = np.zeros((bh_, bw), dtype=bool)
        for q in placements[i + 1:]:
            qx0, qy0, qx1, qy1 = q.box
            ax0, ay0 = max(x0, qx0) - x0, max(y0, qy0) - y0
            ax1, ay1 = min(x1, qx1) - x0, min(y1, qy1) - y0
            if ax1 > ax0 and ay1 > ay0:
                mask[ay0:ay1, ax0:ax1] = True
        frac = mask.sum() / area
        if frac > invisible:
            warnings.append(
                f"unit {i + 1} is {frac:.0%} hidden — it does not read as a "
                f"separate unit, so the quantity on show is wrong")
        elif frac > max_occluded:
            warnings.append(
                f"unit {i + 1} is {frac:.0%} hidden behind the one in front — "
                f"its printing may be cut off")
    return warnings


def draw_quantity_strip(img: Image.Image, quantity: int, *, brand: str = "Northwind",
                        band_frac: float = 0.11) -> Image.Image:
    """Full-width strip in a band made for it -- SUPERSEDED, not what runs.

    the creative team's team rejected this format on 2026-10-13 ("the current
    format is not valid"); `draw_quantity_stamp` replaces it. Kept
    because its reasoning still holds and is what the stamp builds on:
    make the space rather than hope for it. Nothing calls this now.

    The corner badge below picks the emptiest corner, which is a
    measurement, not a guarantee -- and a frame filled the way Amazon
    asks for may have no empty corner at all.  Measured on the four
    real 10-pack images reported on 2026-10-10, the corner it chose
    still sat on 6%, 6%, 14% and **34%** product pixels; on the worst
    the badge landed squarely on the front box over its own wordmark,
    reading as a sticker stuck to the product.  A strip laid over the
    photo would be worse again -- it spans the full width, so it covers
    more.

    So the band is CREATED rather than hoped for: the picture is scaled
    to `1 - band_frac` and the strip occupies white space that did not
    exist before.  Zero product covered, on every image, by
    construction -- no corner to pick and nothing to measure.

    It costs frame fill, and the real figure on those same four images
    is 6.0 / 5.7 / 7.6 / 6.6 points (57.6% -> 51.6% and so on), against
    a guideline this project is already short of.  That is the trade:
    a fixed, knowable cost in exchange for a defect that cannot happen.

    The canvas stays square, so Amazon's near-square main-image
    convention is unaffected, and the text is centered so a listing
    page's own corner overlays cannot sit on it.

    Text is exactly "{N}-Pack" -- the same string `batch_runner` tells
    the checker to expect, since that check compares it literally.
    """
    out = img.convert("RGB")
    w, h = out.size
    band = max(1, int(h * band_frac))

    inner = out.resize((int(w * (h - band) / h), h - band), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    canvas.paste(inner, ((w - inner.width) // 2, 0))

    # The brand's own accent, falling back through Northwind for a house
    # brand with no section of its own -- a hardcoded "red for Northwind,
    # blue otherwise" once painted a blue badge on Pick Me Up
    # Provisions, which is a Northwind house brand.
    try:
        from pipeline.shared import brand_rules
        fill = brand_rules.accent_rgb(brand)
    except Exception:
        fill = (200, 30, 30)

    d = ImageDraw.Draw(canvas)
    d.rectangle((0, h - band, w, h), fill=fill)

    text = f"{quantity}-Pack"
    size = int(band * 0.58)
    font = _load_font(size)
    while size > 10:
        tb = d.textbbox((0, 0), text, font=font)
        if (tb[2] - tb[0]) <= w * 0.88 and (tb[3] - tb[1]) <= band * 0.60:
            break
        size -= 2
        font = _load_font(size)
    tb = d.textbbox((0, 0), text, font=font)
    d.text((w / 2 - (tb[2] - tb[0]) / 2 - tb[0],
            h - band + (band - (tb[3] - tb[1])) / 2 - tb[1]),
           text, fill=(255, 255, 255), font=font)
    return canvas


# Back to the disc, 2026-10-19, on a second look at the IQ MIX
# reference: a colored circle at a top corner that OVERLAPS the image
# by a small amount with the rest outside it. The square was modeled on
# Amazon's own chrome and is kept (`style="square"`) -- it is still the
# right choice if a destination wants something that reads as metadata
# rather than as a sticker -- but the asked-for look is the stamp.
DEFAULT_STAMP_STYLE = "circle"

# What the checker should be told to look for. Lives here because this
# module decides what is drawn: batch_runner hardcoded "round" and kept
# saying so after the default became a square, which would have had the
# checker report a mismatch against a correct image.
STAMP_DESCRIPTION = {
    "square": ("a small white rounded-square badge with a thin dark outline, "
               "at a top corner, holding the number above the word \"Pack\" "
               "on two lines in black"),
    "circle": ("a round badge at a top corner, holding the number above the "
               "word \"Pack\" on two lines"),
}


def draw_quantity_stamp(img: Image.Image, quantity: int, *, brand: str = "Northwind",
                        style: str | None = None,
                        head_frac: float = 0.04, diam_frac: float | None = None,
                        edge_overhang: float | None = None,
                        corner: str | None = None, avoid: list | None = None,
                        tolerate_ink: float = 0.10, max_head_frac: float = 0.16,
                        target_overlap: float = 0.06,
                        report: list | None = None) -> Image.Image:
    """A small round stamp at the TOP -- the format the creative team's team asked for.

    Reference they gave (an IQ MIX listing, 2026-10-13): the count sits
    in a small colored circle at a top corner, reading as a stamp
    ATTACHED to the top edge rather than printed on the product -- "not
    fully on the hero image", in their words. The full-width strip this
    replaces was rejected as not a valid format.

    Three things make it work without reintroducing the defect the
    strip was built to avoid:

      * HEADROOM IS MADE, not hoped for. The picture is scaled to
        `1 - head_frac` and pasted at the BOTTOM, so the stamp has
        space of its own at the top. A corner badge on an unscaled
        frame measured 6%, 6%, 14% and 34% product underneath on four
        real images -- the 34% landed on a box over its own wordmark.
      * THE CORNER IS MEASURED, not assumed -- the emptier of the two
        TOP corners, so it does not land on a unit that happens to
        reach into the usual spot.
      * WHAT IT COVERS IS REPORTED. `report` receives the measured
        product-ink fraction under the stamp, so a number exists
        instead of an assurance. Unlike the strip this is not zero by
        construction, and saying so is the point.

    Costs about half the frame fill the strip did (head_frac 0.10
    against band_frac 0.11, and no full-width bar), while matching the
    requested format.

    Text is the number large over the word "Pack" small, as the
    reference does ("20" over "Sticks"). `batch_runner` tells the
    checker exactly that, since that check compares literally.
    """
    out = img.convert("RGB")
    w, h = out.size

    def build(hf: float):
        head = max(1, int(h * hf))
        inner = out.resize((int(w * (h - head) / h), h - head), Image.LANCZOS)
        c = Image.new("RGB", (w, h), (255, 255, 255))
        c.paste(inner, ((w - inner.width) // 2, head))
        return c

    canvas = build(head_frac)

    try:
        from pipeline.shared import brand_rules
        fill = brand_rules.accent_rgb(brand)
    except Exception:
        fill = (200, 30, 30)

    # STYLE. "square" is the default from 2026-10-19: a small outlined
    # rounded square, white, black text, number over the word "Pack",
    # sitting fully inside the top-right corner.
    #
    # It is modeled on the badge Amazon itself puts on a multipack
    # listing -- the reference screenshots show it identical in position
    # and styling across three unrelated brands, sitting beside the share
    # and wishlist icons, which is what identifies it as Amazon's own UI
    # chrome rather than anything a seller drew. Amazon therefore renders
    # its own from the listing's pack attribute whatever we do; the value
    # of matching it is that the asset reads the same way everywhere ELSE
    # -- Walmart, Target, and the file itself -- instead of carrying a
    # red circle nobody expects.
    #
    # "circle" keeps the earlier brand-colored disc that straddles the
    # top edge (the IQ MIX reference, 2026-10-13). Everything about
    # PLACEMENT below is shared and unchanged: the corner is still
    # measured rather than assumed, and the headroom still grows only
    # when a corner is genuinely too busy.
    style = style or DEFAULT_STAMP_STYLE
    square = style == "square"
    if diam_frac is None:
        # 0.17 was set against a bare product on white and read as
        # dominant the moment it sat next to a pack carrying its OWN
        # count marking: measured on a real water 6-pack, the drawn
        # badge was 17.0% of the frame against the product's printed
        # "24 pack" roundel at 7.3% -- 2.3x, so the added number looked
        # more important than the one actually on the pack, and a
        # shopper reading quickly gets "6" instead of "6 x 24".
        # 0.11 puts them within half a size of each other while staying
        # legible at thumbnail width.
        diam_frac = 0.11
    if edge_overhang is None:
        # A square badge sits fully inside, as the reference does. The
        # disc deliberately runs off the top edge; a square doing that
        # would read as a cropped label rather than a badge.
        edge_overhang = 0.0 if square else 0.25
    diam = int(w * diam_frac)               # badge WIDTH
    bh = int(diam * 1.15) if square else diam   # the reference is slightly tall
    margin = int(min(w, h) * 0.025)
    head = max(1, int(h * head_frac))
    # STRADDLE the top of the picture: the stamp's center sits on the
    # boundary, so part is in the headroom and part is over the image.
    # Asked for in those words on 2026-10-13 -- "it should be on the
    # image (part of it) and remaining outside". An earlier version grew
    # the headroom until the stamp cleared the product entirely, which
    # is the opposite of the look wanted.
    #
    # head_frac trades overlap against how much the product shrinks.
    # Measured across the 25 real images that carry a stamp:
    #     0.00 -> mean overlap 14.7%, max 49.6%, no shrink
    #     0.04 -> mean  6.7%, max 30.6%, 4% shrink   <- default
    #     0.09 -> mean  0.9%, max 11.1%, 9% shrink
    # 0.04 keeps the product effectively full size while the stamp
    # genuinely sits on the picture rather than floating above it.
    # `edge_overhang` lets the disc run OFF the top of the frame, so it
    # reads as a stamp stuck to the edge rather than a circle floating
    # inside it -- the IQ MIX reference's "not fully on the hero image".
    # Without it `max(margin, ...)` always wins at a small head_frac (on
    # a 1024px frame the unclamped y is -47 and margin is 25), so the
    # straddle the comment above describes could never actually happen.
    def place_y(hd: int) -> int:
        if edge_overhang > 0:
            return -int(bh * edge_overhang)
        # No overhang: sit fully inside, below whatever headroom exists.
        return max(margin, min(hd, h - bh - margin))

    y = place_y(head)
    cand = {"tl": margin, "tr": w - diam - margin}

    def scan(c):
        """Emptiest spot along the top band, not just the two corners.

        Two fixed corners is a thin search: on a real Perk forks
        20-pack both were partly on a box while a clear gap sat between
        the units, and the stamp went to the less-bad corner rather
        than the free space. This walks x across the whole width at the
        stamp's own y and takes the emptiest, keeping the corner
        convention as a tie-break so it only moves inward when that
        genuinely buys clear space.

        Deliberately deterministic. A vision model was asked the same
        question at full resolution and answered the upper right 3 times
        out of 3, describing it as "empty light peachy-orange
        background" -- peachy-orange being the BOX, not the backdrop.
        Measured, its spot was 64-66% product against this scan's
        single-digit figures, and it would have covered the box's own
        "100 COUNT" label: the exact defect this placement exists to
        avoid.
        """
        step = max(8, diam // 8)
        xs = list(range(margin, w - diam - margin + 1, step))
        if not xs:
            return None
        scored = []
        for xx in xs:
            # a corner is worth a small bonus, so the stamp stays in the
            # usual place unless moving inward is measurably cleaner
            edge = min(xx - margin, (w - diam - margin) - xx)
            bonus = 0.0 if edge <= step else 0.015
            scored.append((round(ink(xx), 3) + bonus, xx))
        scored.sort()
        return scored[0][1]
    # Bottom corners are reachable only when explicitly chosen -- the
    # headroom is at the top, so an unforced pick stays up there.
    if corner in ("bl", "br"):
        y = h - bh - margin
        cand = {"bl": margin, "br": w - diam - margin}

    def ink(x: int) -> float:
        # clamp to the visible region: once y is negative, cropping from
        # it would pad with black and read as solid product
        patch = canvas.crop((x, max(0, y), x + diam, y + bh)).convert("L")
        px = list(patch.getdata())
        return sum(1 for v in px if v < 245) / max(1, len(px))

    # Top-RIGHT wins a tie: it is where the reference puts it and the
    # usual e-commerce convention, so the measurement only moves the
    # stamp when the right corner is genuinely the busier one.
    order = {"tr": 0, "tl": 1, "br": 2, "bl": 3}
    def best():
        """Vision vetoes, ink chooses.

        The two methods fail in different directions and neither is
        usable alone. Ink is objective about WHAT IS THERE and blind to
        WHAT MATTERS -- it picked top-left on a real Perk forks 20-pack
        and covered the box's own "100 COUNT" label, a small dark
        rectangle that genuinely was the least ink. A vision model knows
        the label matters but is unreliable about occupancy: asked to
        place the stamp on three real images it chose a corner it
        described as "only empty background" and put the stamp on the
        product in two of them.

        So `avoid` carries the corners vision says would cover a count
        or a logo, and ink ranks whatever is left. Each is used only for
        the half it is good at. `corner` still forces a specific one,
        for a caller that has already decided.
        """
        if corner in cand:
            return (round(ink(cand[corner]), 3), 0, corner, cand[corner])
        allowed = {k: v for k, v in cand.items() if k not in (avoid or ())}
        if not allowed:                 # vetoed everywhere -- ink alone
            allowed = cand
        sc = sorted(((round(ink(x), 3), order[k], k, x) for k, x in allowed.items()))
        bestc = sc[0]
        sx = scan(bestc)
        if sx is not None and round(ink(sx), 3) + 0.02 < bestc[0]:
            side = "left" if sx < w / 2 else "right"
            return (round(ink(sx), 3), 0, f"top-{side}", sx)
        return bestc

    # The emptier top corner still wins, so the overlap lands on the
    # least busy part of the picture -- but it is no longer grown away
    # to nothing, because partial overlap is the requested look. The
    # measured figure is still reported, so it stays knowable.
    frac, _, corner, x = best()
    hf = head_frac
    # Overlap is wanted, but only onto empty product surface -- never
    # onto something the shopper needs. A real Perk forks 20-pack put
    # the stamp over the box's own "100 COUNT" label, which happens when
    # the units fill BOTH top corners: "emptiest" is then still not
    # empty. The fix is not a cleverer corner but a corner that is
    # genuinely free, so the headroom grows ONLY past `tolerate_ink` --
    # light overlap keeps the requested look, heavy overlap buys
    # clearance instead.
    #
    # A vision model was tried as the chooser and is not usable: on
    # three real images it picked a corner it described as "only empty
    # background" and put the stamp on the product in two of them, and
    # its veto list excluded a genuinely clear corner.
    # ai_validate.choose_stamp_corner is kept for a caller that wants a
    # second opinion; nothing calls it by default.
    while frac > tolerate_ink and hf < max_head_frac:
        hf = round(min(hf + 0.03, max_head_frac), 3)
        canvas = build(hf)
        y = place_y(max(1, int(h * hf)))
        cand = {"tl": margin, "tr": w - diam - margin}
        frac, _, corner, x = best()
    # ASKED FOR, 2026-10-19: "overlaps with a small portion of the image
    # and the rest outside". The corner search above maximises CLEARANCE,
    # so on a centered product it lands at 0.0% and the stamp floats on the
    # backdrop, reading as a separate graphic rather than a stamp stuck to
    # the picture.
    #
    # Two wrong shapes before this one, both worth not repeating:
    #   * slide straight DOWN from the frame corner -- on a product that
    #     does not reach that corner it walks past it entirely, still
    #     0.0%, ending halfway down the frame.
    #   * anchor to the product's BOUNDING BOX corner -- a staggered
    #     multipack's bbox corner is empty space (the top unit is
    #     centered, the lower ones are lower), so again 0.0%.
    # What works is to search for the position that ACHIEVES the target
    # rather than deriving one geometrically: a coarse grid over the top
    # band, scored on how close the overlap is to `target_overlap`
    # without passing `tolerate_ink`, with the top-right preferred on a
    # tie so the usual corner still wins when several spots qualify.
    if target_overlap > 0:
        def ink_at(xx: int, yy: int) -> float:
            patch = canvas.crop((xx, max(0, yy), xx + diam,
                                 max(0, yy) + bh)).convert("L")
            pxs = list(patch.getdata())
            return sum(1 for v in pxs if v < 245) / max(1, len(pxs))

        y_top = -int(bh * edge_overhang) if edge_overhang > 0 else margin
        ys = [y_top + round(i * bh * 0.18) for i in range(9)]
        xs = [margin + round(i * (w - diam - 2 * margin) / 11) for i in range(12)]
        best_pos, best_score = None, None
        for yy in ys:
            if yy + bh > h - margin:
                continue
            for xx in xs:
                f2 = ink_at(xx, yy)
                if f2 > tolerate_ink:
                    continue
                # A BAND, not a minimum. Scoring on distance-to-target
                # alone put the stamp mid-frame, because a center spot
                # hitting 6.1% beat a corner at 5.0% -- and the reference
                # puts it at a top corner. So anything that bites enough
                # qualifies, and among those the corner wins.
                if f2 < target_overlap * 0.5:
                    continue
                score = ((w - diam - xx) / w, (yy - y_top) / max(1, h))
                if best_score is None or score < best_score:
                    best_pos, best_score, best_frac = (xx, yy), score, f2
        if best_pos is not None:
            x, y = best_pos
            frac = best_frac

    if report is not None:
        # `rect` is what the stamp actually occupies, clamped into the
        # frame. A caller measuring whether the PRODUCT is cropped has to
        # blank this out first: the stamp is meant to run off the top
        # edge, so it reads as a cut product otherwise.
        report.append({"corner": corner, "product_ink_fraction": round(frac, 4),
                       "diameter_px": diam, "head_frac": hf,
                       "edge_overhang": edge_overhang,
                       "rect": (max(0, x), max(0, y),
                                min(w, x + diam), min(h, y + bh))})

    d = ImageDraw.Draw(canvas)
    if square:
        # White with a thin dark outline, the way the reference reads.
        # NOT the brand accent: the reference badge is deliberately
        # neutral chrome, and a red fill here competes with whatever is
        # printed on the packaging -- which is what the "24 pack is
        # overwritten with 10 pack" complaint was really about.
        radius = int(diam * 0.18)
        d.rounded_rectangle((x, y, x + diam, y + bh), radius=radius,
                            fill=(255, 255, 255), outline=(32, 32, 32),
                            width=max(2, diam // 40))
        fg = (17, 17, 17)
    else:
        d.ellipse((x, y, x + diam, y + bh), fill=fill)
        fg = (255, 255, 255)

    num, word = str(quantity), "Pack"
    # center the text in what is actually SEEN. With the disc clipped by
    # the frame its true center is above the edge, so text placed there
    # would be cut in half.
    cx, cy = x + diam / 2, (max(0, y) + y + bh) / 2

    # Measure with the SAME anchor the text is drawn with. An earlier
    # version mixed a top-left textbbox with anchor="ma" (middle-
    # ASCENDER), which measure from different origins -- the two lines
    # overlapped, "Pack" printed across the bottom of the digits.
    # 0.46/0.19, not the 0.36/0.15 this started at. Measured against
    # the model-drawn stamp on 2026-10-13: its lettering stood 121px in
    # a 209px disc (58% of it), ours 73px in 175px (42%), so the drawn
    # one read as a mostly-empty circle beside it. At 0.46 a one- or
    # two-digit count fills 52% and a three-digit one 47% -- the width
    # guard below, not the size, is what trims the long case, and it
    # keeps every count inside 59% of the disc. Going further (0.52,
    # the model's own proportion) pushed "Pack" against the edge.
    size = int(diam * 0.46)
    nf = _load_font(size)
    while size > 10 and (d.textbbox((cx, 0), num, font=nf, anchor="mt")[2]
                         - d.textbbox((cx, 0), num, font=nf, anchor="mt")[0]) > diam * 0.66:
        size -= 2
        nf = _load_font(size)
    wf = _load_font(max(9, int(diam * 0.19)))

    nb = d.textbbox((cx, 0), num, font=nf, anchor="mt")
    wb = d.textbbox((cx, 0), word, font=wf, anchor="mt")
    nh, wh = nb[3] - nb[1], wb[3] - wb[1]
    gap = int(diam * 0.05)
    top = cy - (nh + gap + wh) / 2 - nb[1]
    d.text((cx, top), num, font=nf, fill=fg, anchor="mt")
    d.text((cx, top + nh + gap), word, font=wf, fill=fg, anchor="mt")
    return canvas


def draw_quantity_badge(img: Image.Image, quantity: int, *, brand: str = "Northwind",
                        margin_frac: float = 0.035) -> Image.Image:
    """Corner badge on an UNSCALED frame -- not what runs.

    Superseded twice: by `draw_quantity_strip`, and then by
    `draw_quantity_stamp`, which is what `batch_runner` calls. Kept
    because its measured failure is the reason the stamp makes headroom
    first rather than placing a badge on the frame as-is.

    Kept because it costs no frame fill when a corner is genuinely
    empty, but it is not the default: "emptiest corner" is a
    measurement, and on four real 10-pack images the corner it picked
    still carried 6%, 6%, 14% and 34% product.  See the strip above.

    Draws the "{N}-Pack" badge onto a finished image, deterministically.

    A representative image shows fewer units than the pack holds, so it
    has to state the real count -- but asking a generative model to
    write that count is asking it to render text, which is this
    project's single most-measured failure. Two real results from one
    product on 2026-10-07:

      * told to attach it to the packaging, it printed "10-Pack" onto
        EVERY box, perspective-matched and in the carton's own style --
        which reads as each box being a 10-pack, so three of them is 30.
        A claim about the physical product that is not true.
      * told to lay it over the photo clear of the product, it placed
        one correctly but bled it off the frame edge on both tries,
        where a listing page's own badges sit.

    Drawn here, the count cannot be garbled, cannot be duplicated,
    cannot land on the packaging and cannot be clipped. The model is
    then asked for a clean image and nothing else.

    The corner is chosen by measuring, not assumed: the emptiest of the
    four, so the badge does not land on a unit that happens to reach
    into the usual spot.
    """
    out = img.convert("RGB").copy()
    w, h = out.size
    m = int(min(w, h) * margin_frac)

    # Badge size from the frame, not from any unit -- it is an overlay,
    # not something attached to the product.
    bw, bh = int(w * 0.26), int(h * 0.095)

    probe_w, probe_h = bw + 2 * m, bh + 2 * m
    corners = {
        "bl": (m, h - probe_h - m), "br": (w - probe_w - m, h - probe_h - m),
        "tl": (m, m),               "tr": (w - probe_w - m, m),
    }
    def emptiness(xy):
        x, y = xy
        patch = out.crop((x, y, x + probe_w, y + probe_h)).convert("L")
        px = list(patch.getdata())
        return sum(px) / len(px)          # higher = whiter = emptier
    # Ties go to bottom-left: dict order, and `max` keeps the first best.
    x, y = max(corners.values(), key=emptiness)
    x, y = x + m, y + m

    # The brand's own accent from brand_rules, which falls back through
    # Northwind for a house brand it has no section for -- a hardcoded
    # "red for Northwind, blue for anything else" painted a blue badge on
    # Pick Me Up Provisions, which is a Northwind house brand.
    try:
        from pipeline.shared import brand_rules
        fill = brand_rules.accent_rgb(brand)
    except Exception:
        fill = (200, 30, 30)
    d = ImageDraw.Draw(out)
    d.rounded_rectangle((x, y, x + bw, y + bh), radius=int(bh * 0.18), fill=fill)

    text = f"{quantity}-Pack"
    size = int(bh * 0.62)
    font = _load_font(size)
    while size > 10:
        tb = d.textbbox((0, 0), text, font=font)
        if (tb[2] - tb[0]) <= bw * 0.82 and (tb[3] - tb[1]) <= bh * 0.66:
            break
        size -= 2
        font = _load_font(size)
    tb = d.textbbox((0, 0), text, font=font)
    d.text((x + (bw - (tb[2] - tb[0])) / 2 - tb[0],
            y + (bh - (tb[3] - tb[1])) / 2 - tb[1]),
           text, fill=(255, 255, 255), font=font)
    return out


def _product_inset_distance(img: Image.Image) -> np.ndarray:
    """Distance (px) from every pixel to the nearest NON-product pixel.

    The product silhouette is `mask.generate_product_mask` (border-
    connected background removed) with holes filled, so a white label or
    a printed window on the packaging counts as product -- only the real
    background around the item does not. A disc of radius r centered at a
    pixel lies wholly on the product exactly when this value is >= r.
    """
    from scipy import ndimage

    from pipeline.images.mask import generate_product_mask, generate_product_mask_ai
    m = np.asarray(generate_product_mask(img, feather=0)) > 127
    # UNION with the learned mask. Alone, border connectivity reads a white
    # or clear package on white (the sugar box, trash-bag boxes, the soap,
    # the water's shrink-wrap) as background -- measured 2026-10-23, it
    # put 92-98% of correctly placed stickers "off the product" and the fit
    # then dragged them onto printed text. BiRefNet cuts those; the union
    # means either mask's blind spot cannot make real packaging background.
    try:
        m |= np.asarray(generate_product_mask_ai(img)) > 127
    except Exception:
        pass   # no rembg here: the classical mask alone, which errs inward
    m = ndimage.binary_fill_holes(m)
    return ndimage.distance_transform_edt(m)


MIN_STICKER_FRAC = 0.045   # of image width; smaller is not readable


def fit_disc_on_product(img: Image.Image, cx: float, cy: float, diam: float, *,
                        within: list | None = None, margin_frac: float = 0.012,
                        clear_frac: float = 0.35,
                        min_scale: float = 0.65, dist: np.ndarray | None = None):
    """Move (and if needed shrink) a disc so EVERY pixel of it is on the
    product -- the creative team, 2026-10-23: the stamp must never jump off the box
    or the item, for any SKU.

    A vision model's unit box is a rough rectangle: around a bottle's
    shoulder or a carton's corner much of it is background, and a nudge
    toward the edge (the soap, the forks) can carry the circle past the
    real outline. This measures the outline instead of trusting the box.

    Keeps the requested center when it already fits. Otherwise takes the
    nearest center that does (inside `within`, the unit box, when given),
    shrinking the disc in 10% steps down to `min_scale` before giving up.
    Returns (cx, cy, diam) or None -- and None means draw NOTHING, never a
    sticker hanging off the product.
    """
    w, h = img.size
    if dist is None:
        dist = _product_inset_distance(img)
    # A clear band of product all round the circle, not just "inside":
    # with a 12px margin the stickers on the sugar, towel and water cases
    # sat against the box edge and on the top/front fold, and read as
    # hanging off at listing size (the creative team's rule, 2026-10-23).
    margin = max(2.0, w * margin_frac, diam * clear_frac)
    yy, xx = np.mgrid[0:h, 0:w]
    region = np.ones((h, w), bool)
    if within:
        ux0, uy0, ux1, uy1 = (within[0] * w, within[1] * h,
                              within[2] * w, within[3] * h)
        # The center stays far enough in that the whole circle -- plus a
        # little air -- is inside the face, never across its edge or fold.
        pad = diam * 0.6
        region = ((xx >= ux0 + pad) & (xx <= ux1 - pad)
                  & (yy >= uy0 + pad) & (yy <= uy1 - pad))
    near2 = (xx - cx) ** 2 + (yy - cy) ** 2
    # Printed detail, so a correction never trades an overhang for a
    # sticker over text: on the water case the nearest on-product spot slid
    # it onto "PURIFIED WATER" (2026-10-23). Edge density is what text and
    # logos have and plain packaging does not.
    from scipy import ndimage
    g = np.asarray(img.convert("L"), dtype=np.float32)
    edges = (np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1)) > 60).astype(np.float32)
    ix = int(min(max(round(cx), 0), w - 1))
    iy = int(min(max(round(cy), 0), h - 1))
    # Edge density only ranks spots when a sticker MUST move; it is not a
    # reason to move one. Tried 2026-10-23 as a trigger and reverted: clear
    # bottles and shrink-wrap read as "busy" (0.2-0.28) with no print, and
    # it moved the water's sticker onto the TRUE CLEAR wordmark. Avoiding
    # text stays the vision call's job.
    if dist[iy, ix] >= diam / 2 + margin and region[iy, ix]:
        return float(cx), float(cy), float(diam)     # already wholly on it
    best = None
    d = float(diam)
    # Never below a readable size: shrinking to 65% left the soap and water
    # stickers as unreadable dots (2026-10-23 review). Move it instead.
    floor = max(diam * min_scale, w * MIN_STICKER_FRAC)
    while d >= floor - 1e-6:
        ok = (dist >= d / 2 + margin) & region
        if ok.any():
            busy = ndimage.uniform_filter(edges, size=max(3, int(d)))
            ys, xs = np.nonzero(ok)
            score = (np.sqrt(near2[ys, xs]) / d          # how far it moved
                     + 6.0 * busy[ys, xs]                # what it covers
                     + 8.0 * (1 - d / diam))             # how much it shrank
            k = int(np.argmin(score))
            if best is None or score[k] < best[0]:
                best = (float(score[k]), float(xs[k]), float(ys[k]), d)
        d *= 0.9
    return None if best is None else best[1:]


def largest_plain_circle(img: Image.Image, *, within: list | None = None,
                         std_max: float = 6.0, edge_margin_frac: float = 0.08,
                         dist: np.ndarray | None = None,
                         target_diam: float | None = None,
                         min_diam: float | None = None,
                         order: str = "top_right"):
    """The largest circle lying wholly on PLAIN packaging -- one flat
    color, nothing printed, not the clear bottles behind shrink-wrap --
    whose center is inside `within` (fractions). Returns (cx, cy, diam)
    in pixels, or None.

    Measured, not asked: a vision model kept choosing a spot over text on
    the TRUE CLEAR water case, where the reviewer pointed out a plain strip
    at the right end of the blue band (2026-10-23). Local color variation
    separates that strip cleanly from text and from the bottles; the
    largest circle there was 6.1-6.8% of the frame wide.
    """
    from scipy import ndimage
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = a.shape[:2]
    win = max(5, w // 120)
    m = ndimage.uniform_filter(a, size=(win, win, 1))
    m2 = ndimage.uniform_filter(a * a, size=(win, win, 1))
    std = np.sqrt(np.clip(m2 - m * m, 0, None)).mean(axis=2)
    if dist is None:
        dist = _product_inset_distance(img)
    plain = (std < std_max) & (dist > 0)
    d = ndimage.distance_transform_edt(plain)
    if within:
        x0, y0, x1, y1 = (int(within[0] * w), int(within[1] * h),
                          int(within[2] * w), int(within[3] * h))
        mask = np.zeros_like(d, bool)
        mask[max(0, y0):y1, max(0, x0):x1] = True
        d = np.where(mask, d, 0)
    if d.max() <= 0:
        return None
    k = 1 + 2 * edge_margin_frac               # a little air inside the area
    if target_diam:
        # The RIGHT-MOST spot that holds the full-size sticker, matching the
        # approved design (near the unit's right edge). On the water case
        # the biggest plain area was the band's left end, beside the
        # printed "24 pack" roundel -- the very thing a "20 CASES" sticker
        # must not sit next to; the reviewer pointed at the right end.
        # Any spot that holds a sticker of at least `min_diam` qualifies,
        # so a slightly smaller plain strip on the right beats a bigger one
        # on the left (the sticker shrinks to fit).
        need = min(target_diam, min_diam or target_diam) * k / 2
        if d.max() < need:
            return None
        ys, xs = np.nonzero(d >= need)
        # top-right first, then moving left or down (the creative team, 2026-10-23)
        # "right": the band's right end, as the user approved for the water.
        key = xs.astype(float) if order == "right" else xs.astype(float) - ys
        i = int(np.argmax(key * 10000 + d[ys, xs]))
        y, x = ys[i], xs[i]
    else:
        y, x = np.unravel_index(int(d.argmax()), d.shape)
    r = float(d[y, x])
    return float(x), float(y), 2 * r / k


def disc_off_product_fraction(img: Image.Image, rect, *,
                              dist: np.ndarray | None = None) -> float:
    """Share of a drawn disc's pixels that are NOT on the product.

    Measured on the UNSTAMPED frame (the stamped one counts the red
    circle itself as product). 0.0 is the requirement; anything above a
    sliver of anti-aliasing means the sticker hangs off the item."""
    if dist is None:
        dist = _product_inset_distance(img)
    x0, y0, x1, y1 = rect
    r = (x1 - x0) / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h, w = dist.shape
    yy, xx = np.mgrid[0:h, 0:w]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    n = int(disc.sum())
    if not n:
        return 1.0
    return float(((dist == 0) & disc).sum()) / n


def draw_sticker_disc(out: Image.Image, quantity: int, left: int, top: int,
                      diam: int, *, brand: str = "Northwind",
                      word: str = "PACK") -> Image.Image:
    """Draw the approved "N / PACK" circle IN PLACE on `out`, top-left
    corner at (left, top). The one implementation of what the sticker
    looks like: the automatic placement and a reviewer's manual move
    (`place_sticker_manually`) both call it, so a moved sticker is
    pixel-for-pixel the same design."""
    from PIL import ImageDraw
    try:
        from pipeline.shared import brand_rules
        fill = brand_rules.accent_rgb(brand)
    except Exception:
        fill = (200, 30, 30)
    # Flat, no shadow and no border: the creative team's reference is a plain
    # printed-looking circle, and the approved preview (2026-10-23) had none.
    d = ImageDraw.Draw(out)
    # No outline: the creative team's reference (the dividers' "4 SETS") is a plain
    # solid circle, and she rejected the white-edged version (2026-10-22).
    d.ellipse((left, top, left + diam, top + diam), fill=fill)
    num = str(quantity)
    fn = _load_font(int(diam * (0.46 if len(num) < 3 else 0.34)))
    fw = _load_font(int(diam * 0.19))
    # A longer unit word ("CASES") must still sit inside the circle.
    for _ in range(8):
        wb = d.textbbox((0, 0), word, font=fw)
        if wb[2] - wb[0] <= diam * 0.74:
            break
        fw = _load_font(max(6, int(fw.size * 0.9)))
    nb, wb = d.textbbox((0, 0), num, font=fn), d.textbbox((0, 0), word, font=fw)
    nh, wh = nb[3] - nb[1], wb[3] - wb[1]
    gap = int(diam * 0.04)
    ty = top + (diam - (nh + gap + wh)) / 2
    d.text((left + (diam - (nb[2] - nb[0])) / 2 - nb[0], ty - nb[1]), num,
           font=fn, fill=(255, 255, 255))
    d.text((left + (diam - (wb[2] - wb[0])) / 2 - wb[0], ty + nh + gap - wb[1]), word,
           font=fw, fill=(255, 255, 255))
    return out


def place_sticker_manually(frame: Image.Image, quantity: int, cx: float,
                           cy: float, diam_frac: float, *,
                           brand: str = "Northwind", word: str = "PACK",
                           report: list | None = None) -> Image.Image:
    """Draw the sticker where a REVIEWER put it: center (cx, cy) and
    diameter as fractions of the frame width/height/width. Drawn exactly
    there -- a person looking at the picture is the judge here, so no
    outline fit moves it -- but kept inside the frame, and how much of it
    is off the product is measured into `report` so it is visible."""
    out = frame.convert("RGB").copy()
    w, h = out.size
    diam = int(round(max(0.02, min(0.3, float(diam_frac))) * w))
    left = int(round(float(cx) * w - diam / 2))
    top = int(round(float(cy) * h - diam / 2))
    left = max(0, min(left, w - diam)); top = max(0, min(top, h - diam))
    draw_sticker_disc(out, quantity, left, top, diam, brand=brand, word=word)
    if report is not None:
        rect = (left, top, left + diam, top + diam)
        try:
            off = disc_off_product_fraction(frame, rect)
        except Exception:
            off = None
        report.append({"rect": rect, "off_product_fraction": off})
    return out



def draw_quantity_sticker_on(img: Image.Image, quantity: int, box: list, *,
                             brand: str = "Northwind", word: str = "PACK",
                             diam_px: int | None = None,
                             report: list | None = None,
                             valign: str = "center",
                             nudge: tuple | None = None,
                             within: list | None = None,
                             on_product: bool = True) -> Image.Image | None:
    """A round "N Pack" sticker drawn INSIDE `box` (fractions of the
    image), i.e. on the front unit's own empty packaging.

    the creative team's rule from her 2026-10-21 review: a pack-count sticker in
    white space is rejected ("can not be floating ... it should be in the
    empty space on the front box"). `batch_runner.place_pack_sticker`
    finds the space; this draws in it. The picture is not rescaled.

    With `on_product` (the default) the whole circle is fitted onto the
    product's real outline and None is returned -- nothing drawn -- when
    it cannot fit, rather than a sticker hanging off the item.
    """
    out = img.convert("RGB").copy()
    w, h = out.size
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    diam = int(min(x1 - x0, y1 - y0) * 0.9)
    diam = max(int(w * 0.07), min(diam, int(w * 0.15)))
    if diam_px:
        # The requested size. With `on_product` it is NOT cut down to the
        # vision model's empty-area box: that box was often small, and the
        # trail mix sticker came out 4.5% wide on a box with room for more
        # (reviewer, 2026-10-23). The outline/face fit below keeps it on the
        # product, and the caller's print check catches it landing on text.
        # Without the fit, the box still caps it, as before.
        diam = int(diam_px) if on_product else \
            min(int(diam_px), int(min(x1 - x0, y1 - y0) * 0.95))
    # Hug the right edge of the empty area (the approved design sits
    # near the unit's edge, where the packaging is plain), centered
    # vertically in it.
    cx = max(x0 + diam / 2, x1 - diam * 0.7)
    # "bottom": sit on the lower edge of the empty area -- a bottle's
    # label, or the bottom of a case when a product asks for it.
    cy = (y1 - diam / 2 - 0.005 * h) if valign == "bottom" else (y0 + y1) / 2
    if valign != "bottom":
        cy = max(cy, y0 + diam / 2)
    # "bottom" deliberately NOT pushed down to fit inside the box: the box
    # above a bottle's label was sized for a smaller sticker, and pushing
    # the 2026-10-23 larger one down put it over "Unscented Foam Handwash".
    # Its bottom stays on the label's top edge; it grows UP onto the bottle.
    if nudge:
        # A product's own `sticker_nudge`, in sticker diameters: the
        # reviewer's "a bit higher" / "more to the right" (2026-10-23),
        # kept inside the unit so a nudge can never push it off the product.
        cx += float(nudge[0]) * diam
        cy += float(nudge[1]) * diam
    if within:
        # Kept inside the unit box whether or not a nudge moved it.
        ux0, uy0, ux1, uy1 = (within[0] * w, within[1] * h,
                              within[2] * w, within[3] * h)
        cx = min(max(cx, ux0 + diam / 2), ux1 - diam / 2)
        cy = min(max(cy, uy0 + diam / 2), uy1 - diam / 2)
    if on_product:
        # The box is a vision model's rectangle; this checks the real
        # outline, so the circle can never hang off the box or the item
        # (the creative team, 2026-10-23, every SKU).
        fit = fit_disc_on_product(out, cx, cy, diam, within=within)
        if fit is None:
            return None
        cx, cy, d2 = fit
        diam = int(d2)
    left, top = int(cx - diam / 2), int(cy - diam / 2)
    left = max(0, min(left, w - diam)); top = max(0, min(top, h - diam))
    draw_sticker_disc(out, quantity, left, top, diam, brand=brand, word=word)
    if report is not None:
        report.append({"rect": (left, top, left + diam, top + diam), "corner": "top-right unit",
                       "product_ink_fraction": 0.0,
                       "off_product_fraction": disc_off_product_fraction(
                           img, (left, top, left + diam, top + diam))})
    return out
