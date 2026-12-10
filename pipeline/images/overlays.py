"""
Non-generative image work: dimension callouts and feature callouts drawn
directly on the hero images. No model calls here on purpose -- these two
images don't need generation, and skipping it removes any risk of the
model drawing something that doesn't match the real product.
"""
from __future__ import annotations

import math
import os
import re
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont


def draw_dimensions_overlay(image: Image.Image, dimensions: dict, *, depth_side: str = "left",
                             has_depth_face: bool = True, precise_mask: bool = False) -> Image.Image:
    """
    dimensions: e.g. {"length": "10.25 in", "width": "1.625 in", "height": "11.625 in"}
    depth_side: which side of the photo shows the object's depth face
        (e.g. a binder's spine) -- "left" or "right". This is the one
        thing that still has to be specified by hand, since it depends on
        which way the product happened to be posed for the photo -- but
        it's a single word, not pixel coordinates, and it's easy to get
        right by just looking at the photo once (wrong is obvious).
    has_depth_face: whether the photo shows a real, visible depth/z-axis
        face to trace a line along at all (e.g. a binder's spine, seen at
        a real tilt) -- False for a product photographed dead flat,
        straight overhead, with no receding face visible (e.g. a
        notebook's front cover). When False, the depth measurement still
        renders as plain "Depth: ..." text, just without a line/arrow
        that wouldn't correspond to anything actually visible in the
        photo. Deliberately a hand-set flag, same pattern as depth_side,
        rather than auto-detected -- two different automatic heuristics
        were tried first (the object's overall PCA rotation, then the
        local edge's own measured tilt near the corner) and BOTH gave a
        wrong answer on a real product: the whole-object rotation would
        have suppressed a binder's real, already-working depth line
        (its own overall rotation is only ~1.6 degrees, even though its
        spine's LOCAL tilt is a real ~19.6 degrees); the local-edge-tilt
        check then wrongly detected a "real" 7.85-degree deviation on a
        flat notebook cover, from a spurious irregularity in the coil
        binding's own mask boundary/shadow, not a real depth face. Confirmed
        by this project's own earlier lesson for `depth_side` -- some
        things are easier and more reliable to get right with one
        deliberate, hand-set word than to keep re-deriving automatically.

    Everything else here is DERIVED, not hand-measured, so this
    generalizes across products/photos instead of needing per-photo pixel
    coordinates re-measured by hand every time:

    - The object's actual in-frame rotation (it's common for hero photos
      to pose the product at a slight tilt, not perfectly axis-aligned)
      is detected from its own silhouette via PCA over the segmentation
      mask (reusing mask.py's `generate_product_mask`, not a second
      implementation) -- the principal axis of an elongated rectangular
      object aligns with its real height direction even when tilted.
      This detected direction is used to decide WHICH of "length"/
      "height" gets drawn on the top edge vs. the right edge (whichever
      of the two detected axes runs more horizontal vs. more vertical in
      the photo) -- but the arrows themselves are always drawn perfectly
      axis-aligned (horizontal top arrow, vertical right arrow), NOT
      tilted to match the object's own small photographed rotation.
      Confirmed as the right call directly from user feedback (2026-09-02):
      an earlier version drew both arrows tilted along the detected axes
      so they'd sit flush against the object's own tilted edge, but this
      reads as visibly "off" against the plain rectangular canvas the
      arrows are really annotating -- a shopper expects a length/width
      callout to run parallel to the image frame, not to the product's
      few-degree photographed tilt.
    - The object's actual pixel extent along each axis (how long
      "length" and "height" really are in this photo) comes from the
      segmentation mask's own real image-space bounding box (min/max x
      and y of its foreground pixels), not a guessed fraction of the
      image and not a projection onto the tilted axes -- using the real
      axis-aligned bbox is what keeps the arrows genuinely parallel to
      the canvas edges instead of just close to it.
    - Depth's SIZE relative to length is derived from the real
      length/width ratio already in `dimensions` -- physically, a
      moderate pose rotation doesn't change that ratio much, so this
      avoids measuring the spine's pixel width by hand.

    Depth is drawn tracing the ACTUAL visible depth face (e.g. the
    spine) itself -- a line from its outer edge inward to where it folds
    into the front cover, tilted the same way length/height already are
    (via length_dir) -- rather than as a separate annotation pointing
    away from the object. Earlier attempts tried exactly that (a diagonal
    receding "into the picture," at various angles, positioned in the
    padding outside the object) and went through several wrong versions
    before landing here; see CLAUDE.md for the full history if this needs
    revisiting -- each earlier version looked like a reasonable fix and
    wasn't.

    Falls back to a simple axis-aligned layout (angle 0, full-image
    extent) if segmentation isn't available for some reason, so this
    never hard-fails.
    """
    import numpy as np

    base = image.convert("RGB")
    w, h = base.size
    # Larger base font size -- per the creative team's team's follow-up feedback
    # (2026-09-08: "font should be larger"), on top of the thinner-line
    # pass above.
    font_size = max(52, w // 10)
    font = _load_font(size=font_size)
    line_color = _accent()
    # Thinner lines + smaller arrowheads + a lighter text-outline stroke,
    # per the creative team's team's 2026-09 review feedback ("thinner dimension
    # lines... more conventional styling") -- the previous values (a
    # thick line_w, a large diagonal arrowhead, and a heavy white text
    # outline) read as a bold illustrative graphic rather than a
    # conventional spec-sheet dimension callout. The underlying
    # arrow/label POSITION math (the actual hard-won part of this file,
    # per its own extensive tuning history) is untouched -- only the
    # stroke weights change.
    line_w = max(2, font_size // 24)
    arrow_size = max(8, font_size // 8)
    stroke_w = max(1, font_size // 24)
    margin = font_size * 1.0

    angle, extent = _detect_object_frame(base, precise_mask=precise_mask)
    center, length_dir, height_dir, length_extent, height_extent, mask_arr = extent

    probe = ImageDraw.Draw(base)

    half_l = length_dir * (length_extent / 2)
    half_h = height_dir * (height_extent / 2)
    tl, tr = center - half_l - half_h, center + half_l - half_h
    bl, br = center - half_l + half_h, center + half_l + half_h

    # Length/height arrows are drawn perfectly axis-aligned (horizontal
    # along the top, vertical along the right), NOT tilted to match the
    # object's own small photographed rotation -- see the docstring above
    # for why. Real image-space bbox (not the rotated tl/tr/bl/br points
    # above, which follow the tilt) gives the true horizontal/vertical
    # extent to span.
    if mask_arr is not None:
        bbox_x0, bbox_x1, bbox_y0, bbox_y1 = _arrow_bbox(mask_arr, base)
    else:
        bbox_x0, bbox_x1, bbox_y0, bbox_y1 = 0.0, float(w), 0.0, float(h)

    # `height_dir` is the PCA-DOMINANT axis by definition, but whether
    # that axis runs mostly horizontal or mostly vertical in this
    # particular photo is product-specific (e.g. a wide desk organizer
    # vs. a tall binder) -- this decides which dict key ends up on the
    # top (horizontal) arrow vs. the right (vertical) one, same
    # assignment the old tilted version produced for every SKU tested so
    # far, just computed directly instead of as a side effect of sign.
    horiz_key = "height" if abs(height_dir[0]) > abs(height_dir[1]) else "length"

    top_y = bbox_y0 - margin
    top0, top1 = np.array([bbox_x0, top_y]), np.array([bbox_x1, top_y])
    top_mid = np.array([(bbox_x0 + bbox_x1) / 2, top_y - font_size * 0.5])

    right_x = bbox_x1 + margin
    right0, right1 = np.array([right_x, bbox_y0]), np.array([right_x, bbox_y1])
    # Anchored "lm" (left-middle), NOT centered ("mm") on a point offset
    # from the line -- a fixed small gap right of the line, so the label
    # always starts clear of it and extends only rightward, regardless of
    # how wide the actual number string is. Centering was the real bug
    # here (found on a live render, 2026-09-08): a centered anchor puts
    # HALF the text to the left of its anchor point, and for a string
    # like "11.625 in" or "8 in", half its rendered width is reliably
    # bigger than the old 0.7*font_size offset -- so the line was
    # guaranteed to pass through the text every time, not just
    # occasionally, confirmed by direct pixel measurement, not just by
    # eye (the overlap wasn't visible at normal preview scale, only on a
    # tight crop).
    right_mid = np.array([right_x + font_size * 0.3, (bbox_y0 + bbox_y1) / 2])

    # All arrow/label positions computed first, in the BASE image's own
    # coordinate space (no padding offset yet) -- padding is sized from
    # these actual points afterward, rather than a fixed/guessed margin,
    # so a label or line pushed further out by a future tweak can never
    # land off the edge of the canvas the way a fixed pad could.
    # Each axis also carries its own text anchor: "mm" (centered) for the
    # horizontal top label -- safe there since the line is horizontal and
    # the label sits entirely ABOVE it, so centering doesn't risk crossing
    # it -- vs. "lm" (left-anchored) for the vertical right-side label,
    # for the reason explained at `right_mid` above.
    if horiz_key == "length":
        l0, l1, lm, l_anchor = top0, top1, top_mid, "mm"
        h0, h1, hm, h_anchor = right0, right1, right_mid, "lm"
    else:
        h0, h1, hm, h_anchor = top0, top1, top_mid, "mm"
        l0, l1, lm, l_anchor = right0, right1, right_mid, "lm"

    # Depth -- traces the same span as the ACTUAL visible depth face
    # (e.g. a binder's spine), at whatever tilt the object itself is
    # posed at (via length_dir, same rotation length/height already use),
    # but offset below the object's bottom edge (same kind of gap
    # length/height use) rather than drawn on top of the product artwork
    # itself.
    d0 = d1 = dm = None
    depth_text = None
    anchor = "rm" if depth_side == "left" else "lm"
    if "width" in dimensions and "length" in dimensions:
        try:
            depth_ratio = _parse_inches(dimensions["width"]) / _parse_inches(dimensions["length"])
        except (ValueError, ZeroDivisionError):
            depth_ratio = None
        if depth_ratio is not None:
            depth_text = f"Depth: {dimensions['width']}"
            corner = bl if depth_side == "left" else br
            fallback_inward = length_dir if depth_side == "left" else -length_dir
            depth_mag = length_extent * depth_ratio

            # Measure the LOCAL slope of the actual bottom edge near this
            # corner, rather than reusing the whole-object rotation --
            # confirmed visually that the two can differ (this photo's
            # bottom edge near the spine has a different tilt than its
            # top edge), and a line drawn right next to the real edge
            # needs to match THAT edge, not the object's average.
            #
            # Sampled over only the first ~30% of the depth span, not the
            # whole thing: the raw boundary here isn't a straight line --
            # it rises sharply right at the corner, then the rise tapers
            # off and reverses further along (checked directly against
            # the mask's pixel data). Fitting across the full span
            # averages in that later, unrelated reversal and dilutes the
            # slope; the corner-adjacent portion is what actually reads
            # as "the edge's angle" here. Narrowed from an earlier 0.45
            # to 0.30 -- 0.45 still under-read the edge's real tilt by
            # eye, confirming the window (not just the fit) needed to
            # shrink further toward the corner.
            x0, x1 = corner[0], (corner + fallback_inward * depth_mag * 0.30)[0]
            local_dir = _local_edge_dir(mask_arr, min(x0, x1), max(x0, x1), base.size)
            if local_dir is not None:
                if (local_dir[0] > 0) != (fallback_inward[0] > 0):
                    local_dir = -local_dir
                inward = local_dir
            else:
                inward = fallback_inward

            if not has_depth_face:
                # Show the measurement as plain text below the object's
                # own real image-space bottom edge -- NOT via
                # `corner + height_dir * margin` like the line below this
                # comment used to. That offset assumes height_dir points
                # "down" in image space, which held for every product
                # this was originally built against (binder, scissors,
                # notebook -- all photographed with their PCA-dominant
                # axis roughly vertical). Confirmed as a real bug on the
                # mesh letter holder (2026-08-24), whose dominant axis is
                # instead roughly HORIZONTAL: height_dir there points
                # mostly sideways, so the old offset pushed the label
                # further INTO the object's own footprint rather than
                # below it, landing "Depth: 3.7 in" on top of the
                # product's own bottom-right compartment. Using the
                # mask's own real pixel bounding box (true image-space
                # left/right/bottom, not axis-relative) plus a plain
                # vertical offset sidesteps that assumption entirely and
                # works regardless of which way the dominant axis runs.
                if mask_arr is not None:
                    ys_idx, xs_idx = np.where(mask_arr)
                    real_x0, real_x1 = float(xs_idx.min()), float(xs_idx.max())
                    real_y1 = float(ys_idx.max())
                else:
                    real_x0, real_x1, real_y1 = 0.0, float(w), float(h)
                if depth_side == "left":
                    dm = np.array([real_x0, real_y1 + margin])
                    anchor = "la"
                else:
                    dm = np.array([real_x1, real_y1 + margin])
                    anchor = "ra"
            else:
                # At the bottom edge, offset down by a slightly SMALLER gap
                # than length/height's plain `margin` -- a larger multiplier
                # (1.7x) was tried and reverted (read as pushing the line
                # toward the viewer, not wanted), and the plain 1.0x margin
                # was then confirmed slightly too far out ("move it inward,
                # away from me") -- settled on a small pull-in from there.
                # Confirmed-good perpendicular gap; a separate slide ALONG
                # the line's own diagonal (`inward`) is applied next, since
                # that's a different axis of motion than this gap.
                edge_pt = corner + height_dir * (margin * 0.65)
                # Slide the whole segment along its own diagonal direction
                # (`inward`) -- distinct from the perpendicular gap above --
                # confirmed correct in the perpendicular direction already,
                # this just moves it further along the direction it already
                # points. Positive multiples of `inward` (0.35x, then 0.7x)
                # both moved it the WRONG way (confirmed by the user) --
                # negated to slide the opposite way along the same diagonal.
                # -0.7x was confirmed as the right direction, then asked to
                # go further the same way -- bumped to -1.0x.
                edge_pt = edge_pt - inward * (margin * 1.0)

                d0 = edge_pt
                d1 = edge_pt + inward * depth_mag

                # 2026-11-30: when the spine's real bottom edge can be
                # measured, draw along IT instead: from the object's real
                # corner to the fold, just below. The block above draws the
                # depth at true scale (1.625/10.25 of the width, ~200 px on
                # the binder), but the spine is foreshortened to ~110 px on
                # the photo, so no slide could make the two line up, and
                # every Sonnet 5.5 / Opus 5.5 check failed the correct
                # binder overlay ("a short diagonal floating below the
                # corner, not spanning the spine"). The fold is the peak of
                # the bottom outline -- item 12 of the 2026-08-20 history
                # already found the outline "rises ... then reverses".
                spine = _visible_depth_edge(mask_arr, base, depth_side, depth_mag)
                if spine is not None:
                    c_pt, f_pt = spine
                    gap = np.array([0.0, margin * 0.45])
                    d0, d1 = c_pt + gap, f_pt + gap
                # Label sits outside the object (continuing past the outer
                # edge, away from the fold) -- pulled in closer to the line's
                # own start point than length/height's plain `margin` gap,
                # since a plain margin left too much empty space between the
                # line and its label here.
                # 2026-11-30: centered just BELOW the arrow's midpoint
                # instead (anchor "ma"). Left of the line's start, the long
                # "Depth: ..." text ran far out from a short arrow, and the
                # Sonnet 5.5 / Opus 5.5 checkers failed the correct binder
                # overlay for it ("label placed far to the left"). The
                # arrow itself (items 9-13 of the 2026-08-20 history) is
                # unchanged.
                mid = (d0 + d1) / 2
                dm = np.array([mid[0], max(d0[1], d1[1]) + font_size * 0.25])
                anchor = "ma"

    # Pad the canvas based on the actual extents of every point that will
    # be drawn (plus each label's own rendered text width/height at its
    # anchor), instead of a fixed/guessed margin -- so however far the
    # depth line/label get slid in a future tweak, nothing can land off
    # the edge of the canvas.
    label_specs = [(lm, dimensions.get("length", ""), l_anchor), (hm, dimensions.get("height", ""), h_anchor)]
    if dm is not None:
        label_specs.append((dm, depth_text, anchor))
    xs_min, xs_max, ys_min, ys_max = [0], [w], [0], [h]
    for pt, text, anc in label_specs:
        if not text:
            continue
        bbox = probe.textbbox(tuple(pt), text, font=font, anchor=anc,
                               stroke_width=stroke_w)
        xs_min.append(bbox[0]); xs_max.append(bbox[2])
        ys_min.append(bbox[1]); ys_max.append(bbox[3])
    line_points = []
    if "length" in dimensions:
        line_points += [l0, l1]
    if "height" in dimensions:
        line_points += [h0, h1]
    line_points += [d0, d1]
    for pt in line_points:
        if pt is None:
            continue
        xs_min.append(pt[0]); xs_max.append(pt[0])
        ys_min.append(pt[1]); ys_max.append(pt[1])

    pad_left = int(max(0, -min(xs_min))) + arrow_size
    pad_top = int(max(0, -min(ys_min))) + arrow_size
    pad_right = int(max(0, max(xs_max) - w)) + arrow_size
    pad_bottom = int(max(0, max(ys_max) - h)) + arrow_size

    canvas = Image.new("RGB", (w + pad_left + pad_right, h + pad_top + pad_bottom), "white")
    canvas.paste(base, (pad_left, pad_top))
    draw = ImageDraw.Draw(canvas)

    def to_canvas(pt):
        return pt[0] + pad_left, pt[1] + pad_top

    def label(pos, text, anchor):
        # Red fill, not black -- per the creative team's team's feedback (2026-09-08:
        # "we should use red font"), matching their own guidance elsewhere
        # in this project that red text signals current/on-brand Northwind
        # content. White outline kept for legibility against busy product
        # packaging, same as before.
        draw.text(pos, text, fill=line_color, font=font, anchor=anchor,
                   stroke_width=stroke_w, stroke_fill="white")

    # Only draw the length/height arrows when the spec actually has a
    # number for that axis -- an unlabeled arrow (no text, just a line
    # pointing at nothing) was worse than no arrow at all: it reads as a
    # missing/broken label, not as "this axis has no spec". Matches how
    # depth (d0/d1 above) was already handled -- computed and drawn only
    # when its underlying data exists, never as a bare line.
    if "length" in dimensions:
        l0c, l1c = to_canvas(l0), to_canvas(l1)
        draw.line([l0c, l1c], fill=line_color, width=line_w)
        _diag_arrowhead(draw, l0c, (l0c[0] - l1c[0], l0c[1] - l1c[1]), size=arrow_size, color=line_color, width=line_w)
        _diag_arrowhead(draw, l1c, (l1c[0] - l0c[0], l1c[1] - l0c[1]), size=arrow_size, color=line_color, width=line_w)
        label(to_canvas(lm), dimensions["length"], l_anchor)

    if "height" in dimensions:
        h0c, h1c = to_canvas(h0), to_canvas(h1)
        draw.line([h0c, h1c], fill=line_color, width=line_w)
        _diag_arrowhead(draw, h0c, (h0c[0] - h1c[0], h0c[1] - h1c[1]), size=arrow_size, color=line_color, width=line_w)
        _diag_arrowhead(draw, h1c, (h1c[0] - h0c[0], h1c[1] - h0c[1]), size=arrow_size, color=line_color, width=line_w)
        label(to_canvas(hm), dimensions["height"], h_anchor)

    if d0 is not None:
        d0c, d1c = to_canvas(d0), to_canvas(d1)
        draw.line([d0c, d1c], fill=line_color, width=line_w)
        _diag_arrowhead(draw, d0c, (d0c[0] - d1c[0], d0c[1] - d1c[1]), size=arrow_size, color=line_color, width=line_w)
        _diag_arrowhead(draw, d1c, (d1c[0] - d0c[0], d1c[1] - d0c[1]), size=arrow_size, color=line_color, width=line_w)
    # Text drawn whenever there's a depth measurement at all -- decoupled
    # from d0 (the line) specifically so a photo with has_depth_face=False
    # (d0 stays None) still shows the "Depth: ..." text, just without a
    # line/arrow next to it.
    if dm is not None:
        label(to_canvas(dm), depth_text, anchor)

    return _add_safe_margin(canvas)


def _visible_depth_edge(mask_arr, image: Image.Image, depth_side: str, depth_mag: float):
    """(corner, fold) points of the depth face's bottom edge as it appears
    on the photo, or None when it can't be read cleanly.

    Walks the object's bottom outline (shadow excluded, as in
    `_arrow_bbox`) inward from its real outer edge. On a binder the outline
    drops along the spine to the fold, then rises along the cover; the
    fold is the middle of the run of columns within 2 px of the lowest point (the
    outline is flat around it), inside a
    window of 1.5x the true-scale depth. Accepted only when the visible
    face is between 25% and 120% of the true-scale depth, so a flat
    product (no clear peak) keeps the old drawing."""
    import numpy as np
    if mask_arr is None:
        return None
    x0, x1, _, _ = _arrow_bbox(mask_arr, image)
    arr = np.asarray(image.convert("RGB")).astype(np.int16)
    lo, hi = arr.min(axis=2), arr.max(axis=2)
    real = mask_arr & ~((hi - lo < 16) & (lo > 140) & (lo < 246))
    step = 1 if depth_side == "left" else -1
    start = int(x0 + 2) if depth_side == "left" else int(x1 - 2)
    xs, ys = [], []
    for i in range(int(depth_mag * 1.5)):
        x = start + step * i
        if not (0 <= x < real.shape[1]):
            break
        col = np.nonzero(real[:, x])[0]
        if len(col):
            xs.append(x)
            ys.append(int(col.max()))
    if len(xs) < 10:
        return None
    ys = np.array(ys)
    peak = ys.max()
    near = np.nonzero(ys >= peak - 2)[0]
    k = int(round((near[0] + near[-1]) / 2))   # mid-plateau: the outline is flat around the fold
    vis = abs(xs[k] - xs[0])
    if not (0.25 * depth_mag <= vis <= 1.2 * depth_mag):
        return None
    if near[-1] >= len(xs) - 3:      # still falling at the window's end: no fold seen
        return None
    return (np.array([float(xs[0]), float(ys[0])]),
            np.array([float(xs[k]), float(ys[k])]))


def _arrow_bbox(mask_arr, image: Image.Image):
    """The span the length/height arrows cover: the mask's bounding box,
    minus a soft floor shadow the plain mask swallowed at the edge.

    Found 2026-11-30 on binder-yellow-1in: the mask runs to x=112 but the
    binder's real left edge is x~167; columns 112-166 are a thin wedge of
    neutral gray shadow under the bottom-left corner (23-81 mask rows,
    against ~1,500 for a real column). The width arrow started there, and
    every Sonnet 5.5 / Opus 5.5 check failed the image for overshooting.

    An outer COLUMN is trimmed only while all three hold: it is a thin
    sliver (under 15% of the object's tallest column), every mask pixel in
    it is neutral gray, and all of them lie in the bottom 12% of the
    object's height (a floor shadow sits under the object). The third
    test is what spares a white product: on 8in_scissors_white the
    handle's outer bulge is just as thin and just as gray (same pixel
    values as the binder's shadow), but it starts 75% of the way down,
    not 93%. Rows are never trimmed (2 px on the binder). The mask
    itself, and the PCA pose built from it, are untouched."""
    import numpy as np
    arr = np.asarray(image.convert("RGB")).astype(np.int16)
    lo, hi = arr.min(axis=2), arr.max(axis=2)
    shadow = (hi - lo < 16) & (lo > 140) & (lo < 246)
    real = mask_arr & ~shadow
    ys, xs = np.nonzero(mask_arr)
    y0, y1 = float(ys.min()), float(ys.max())
    floor = y1 - 0.12 * (y1 - y0)
    rows = np.arange(mask_arr.shape[0])[:, None]
    high = (mask_arr & (rows < floor)).any(axis=0)   # any mask pixel above the floor band
    count = mask_arr.sum(axis=0)
    idx = np.nonzero(count)[0]
    a, b = int(idx[0]), int(idx[-1])
    trim = (count < 0.15 * count.max()) & ~real.any(axis=0) & ~high
    while a < b and trim[a]:
        a += 1
    while b > a and trim[b]:
        b -= 1
    return float(a), float(b), y0, y1


def _detect_object_frame(image: Image.Image, *, precise_mask: bool = False):
    """
    Returns (angle_radians, (center, length_dir, height_dir, length_extent,
    height_extent, mask_arr)) describing the object's real pose in the
    photo: angle is its tilt from perfectly upright (0 = no rotation), the
    middle values describe its actual pixel footprint along its own
    rotated axes, and mask_arr is the raw boolean segmentation mask (None
    if segmentation wasn't available) for callers that need to measure a
    LOCAL edge slope directly rather than reuse this whole-object average.
    Falls back to (0.0, full-image axis-aligned extent, None) if
    segmentation isn't available, so callers never have to special-case
    failure for the rotation/extent values.

    `precise_mask` (default False, so every existing product's behavior is
    unchanged): uses `mask.generate_product_mask_precise` (Otsu-adaptive)
    instead of the default fixed-tolerance `generate_product_mask`.
    Confirmed as a real, necessary opt-in rather than a safe global
    default (2026-09-02): the plain mask's fixed 25-gray-level tolerance
    mistakes a soft studio shadow for product on some photos (confirmed
    directly on `mesh_letter_holder`'s hero photo -- the plain mask
    ballooned into a solid rectangle including the shadow, visibly wider
    than the real object, which inflated `length_extent`/`height_extent`
    and, downstream, made `draw_scale_comparison_overlay`'s reference
    paper render too large relative to the product). But swapping this
    mask in as the new DEFAULT for every product was tried and reverted:
    on `binder-yellow-1in`, the precise mask's Otsu split let a thin
    bridge of real background connect through the product's own large
    white front-cover label, causing border-connectivity to carve a huge
    chunk out of the product and detect a wildly wrong ~90-degree-off
    rotation -- confirmed via a direct before/after PCA-angle comparison,
    not assumed. `generate_product_mask_precise`'s own docstring already
    flagged this exact risk ("not yet validated against a product with a
    genuinely large light-colored printed graphic") before this ever hit
    a real SKU. Since neither mask is safe for every product, this is set
    per-SKU (same pattern as `depth_side`/`has_depth_face`/`overlay_hero`)
    rather than auto-detected -- confirmed visually correct (a clean,
    accurate silhouette) on both `mesh_letter_holder` and
    `wall_file_holder` before enabling it for those two specifically.
    """
    import numpy as np
    w, h = image.size
    arr = None
    try:
        if precise_mask:
            from pipeline.images.mask import generate_product_mask_precise
            mask_img = generate_product_mask_precise(image, feather=0)
        else:
            from pipeline.images.mask import generate_product_mask
            mask_img = generate_product_mask(image, feather=0)
        arr = np.array(mask_img) > 127
        ys, xs = np.nonzero(arr)
        if len(xs) < 100:
            raise ValueError("mask too small/empty")
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        cov = np.cov((pts - pts.mean(axis=0)).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        vx, vy = principal
        if vy < 0:
            vx, vy = -vx, -vy
        angle = math.atan2(vx, vy)
    except Exception:
        angle = 0.0
        arr = None
        pts = np.array([[0, 0], [w, 0], [0, h], [w, h]], dtype=np.float64)

    height_dir = np.array([math.sin(angle), math.cos(angle)])
    length_dir = np.array([math.cos(angle), -math.sin(angle)])
    # Elementwise multiply-then-sum, not `pts @ length_dir` -- mathematically
    # identical, but the matmul form triggers a spurious (harmless, values
    # are fine either way) "divide by zero" RuntimeWarning from numpy's
    # Accelerate/BLAS backend on Apple Silicon for this Nx2-by-2 shape.
    proj_l = (pts * length_dir).sum(axis=1)
    proj_h = (pts * height_dir).sum(axis=1)
    l_lo, l_hi = np.percentile(proj_l, [0.5, 99.5])
    h_lo, h_hi = np.percentile(proj_h, [0.5, 99.5])
    center = (l_lo + l_hi) / 2 * length_dir + (h_lo + h_hi) / 2 * height_dir
    return angle, (center, length_dir, height_dir, l_hi - l_lo, h_hi - h_lo, arr)


def _local_edge_dir(mask_arr, x_lo: float, x_hi: float, image_size: tuple[int, int]):
    """
    Fits a line to the mask's actual BOTTOM boundary within [x_lo, x_hi]
    (raw image pixel columns) and returns its direction as a unit vector,
    or None if there aren't enough boundary points to fit reliably.

    Exists because the whole-object rotation angle (PCA over the entire
    silhouette) is an AVERAGE, and doesn't necessarily match a specific
    edge's real local slope if the photo has genuine perspective/curvature
    -- confirmed visually on this project's real test photo, where the
    bottom edge near the spine had a noticeably different tilt than the
    top edge, and reusing the global angle for a depth indicator drawn
    right next to that specific edge looked visibly wrong even though the
    global angle itself was "correct" on average.
    """
    import numpy as np
    if mask_arr is None:
        return None
    w, h = image_size
    x_lo_i, x_hi_i = max(0, int(x_lo)), min(w, int(x_hi))
    xs, ys = [], []
    for x in range(x_lo_i, x_hi_i):
        col = mask_arr[:, x]
        idx = np.nonzero(col)[0]
        if len(idx) == 0:
            continue
        xs.append(x)
        ys.append(idx.max())
    if len(xs) < 5:
        return None
    slope, _ = np.polyfit(np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64), 1)
    direction = np.array([1.0, slope])
    return direction / np.linalg.norm(direction)


def _parse_inches(text: str) -> float:
    """'10.25 in' -> 10.25. Assumes this codebase's consistent 'NUMBER unit' format."""
    return float(text.strip().split()[0])


# Reference objects for draw_scale_comparison_overlay, keyed by a short name
# a product's details dict can select via "scale_reference". Extend this dict
# for other intuitive size references (e.g. a soda can, a smartphone) rather
# than hardcoding one option -- keeping the function itself reference-agnostic.
REFERENCE_OBJECTS = {
    "letter_paper": {"label": "Standard letter paper", "width_in": 8.5, "height_in": 11.0},
}


def draw_scale_comparison_overlay(
    image: Image.Image, dimensions: dict, *,
    reference: str = "letter_paper", keep_product_orientation: bool = False,
    precise_mask: bool = False,
) -> Image.Image:
    """
    Places the real product photo next to a plain, to-scale silhouette of
    a familiar reference object (default: a standard letter-size sheet of
    paper -- an intuitive size reference for this product's own category)
    so a shopper gets an at-a-glance sense of real-world size. This is
    distinct from the numeric `dimensions` overlay: that overlay states
    exact measurements, this one gives an intuitive "how big is this
    really" comparison, which Amazon secondary-image conventions treat as
    a separate, complementary image type rather than a duplicate.

    The reference silhouette's SIZE is derived, not guessed: it uses the
    same pixels-per-inch ratio implied by the product's own already-known
    real length (dimensions["length"]) against its actual detected pixel
    extent (`_detect_object_frame`'s length_extent) -- the same "derive
    from real measurements, don't hand-measure pixels" approach the
    dimensions overlay already uses for its depth arrow. Falls back to
    height if length is missing from `dimensions`, and to a crude
    fixed ratio only if neither real measurement is available at all.

    Drawn perfectly axis-aligned (not tilted to match the product's pose,
    unlike the dimensions overlay's arrows) -- this is a generic size
    reference, not a measurement of a specific edge, so legibility matters
    more here than matching the object's exact photographed angle.

    `keep_product_orientation` (default False, matching every prior SKU's
    behavior): the standard behavior below rotates a horizontally-laid-out
    product photo to portrait so it matches the reference silhouette's
    always-portrait default orientation. That's the right call when a
    product has no real "natural" orientation of its own (e.g. a pair of
    scissors photographed sideways). It's the WRONG call for a product
    whose real-world orientation genuinely IS landscape (e.g. a wall-
    mounted mail slot that's mounted wider than it is tall) -- forcing
    portrait there both hurts recognizability and actively misrepresents
    how the product is really used. Set this to True for those products;
    the product photo then keeps its natural orientation, and the
    reference rectangle is drawn landscape instead (swapped width/height,
    same real-world size) so the two panels' long axes still point the
    same way for an intuitive side-by-side comparison.
    """
    if reference not in REFERENCE_OBJECTS:
        raise ValueError(f"unknown reference object {reference!r}; add it to REFERENCE_OBJECTS")
    ref = REFERENCE_OBJECTS[reference]

    base = image.convert("RGB")

    # Rotate the photo 90deg for THIS overlay's own display when the
    # product's real long axis lies horizontally in the source photo --
    # confirmed as a real, visible problem (2026-08-26, a horizontally-
    # laid-out scissors photo): the reference silhouette is always drawn
    # portrait (a sheet of letter paper is taller than it is wide), so a
    # sideways product next to an upright reference gives a shopper
    # nothing to intuitively compare -- the two objects' own long axes
    # point in different directions, even though the underlying inches-
    # per-pixel MATH was already correct (confirmed separately by
    # measuring the actual rendered pixel spans of both the product and
    # the reference rectangle -- the ratio itself was fine; only the
    # orientation mismatch made it read as wrong). Purely a local,
    # cosmetic rotation for this function's own left-panel display --
    # does not touch the real hero photo used anywhere else in the
    # pipeline. `height_dir` is always the PCA-detected LONGER axis
    # (same convention `draw_dimensions_overlay` already relies on); its
    # own x/y components say whether that longer axis runs mostly
    # left-right (rotate) or already mostly up-down (leave alone).
    import numpy as np

    _, extent = _detect_object_frame(base, precise_mask=precise_mask)
    _, _, height_dir, _, _, _ = extent
    if not keep_product_orientation and abs(height_dir[0]) > abs(height_dir[1]):
        base = base.rotate(-90, expand=True)

    # Crop the DISPLAYED photo tightly to the product's own bbox (+ a
    # small margin), instead of pasting the whole hero photo as-is.
    # Confirmed as a real, separate issue from the px_per_inch fix above
    # (2026-08-27, same user report): a tall/narrow product's hero photo,
    # once squared up for the standard hero-image treatment, carries a
    # lot of empty lateral space around the product -- the reference
    # rectangle has NONE. Even with mathematically correct proportions
    # (verified separately by measuring real rendered pixel spans), a
    # mostly-empty product panel next to a fully-filled reference panel
    # still visually reads as "the product looks small" at a glance,
    # because a human comparing two panels is comparing how much of each
    # panel looks filled, not the precise pixel ratio between them.
    # Cropping tightly makes the product fill its own panel the same way
    # the reference already fills its own, so the two panels' own
    # "fullness" is directly comparable, matching how the reference has
    # always been drawn with no padding of its own.
    # `bottom_pad` tracks how many pixels of margin sit BELOW the real
    # object within the cropped photo -- needed later so bottom-alignment
    # can line up the OBJECT's own real edge with the reference
    # rectangle's edge, not just the padded photo frame's edge (see the
    # bottom-alignment comment further down for why this matters).
    bottom_pad = 0
    _, extent = _detect_object_frame(base, precise_mask=precise_mask)
    _, _, _, _, _, mask_arr = extent
    if mask_arr is not None:
        ys, xs = np.where(mask_arr)
        if len(xs) > 0:
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            mx, my = round((x1 - x0) * 0.08), round((y1 - y0) * 0.08)
            crop_bottom = min(base.height, y1 + my)
            bottom_pad = crop_bottom - y1
            base = base.crop((
                max(0, x0 - mx), max(0, y0 - my),
                min(base.width, x1 + mx), crop_bottom,
            ))

    w, h = base.size
    # Larger base font size, per the creative team's team's 2026-09-08 follow-up
    # feedback ("font should be larger"), same as draw_dimensions_overlay.
    font_size = max(40, w // 13)
    font = _load_font(size=font_size)
    # Same red accent used for the reference rectangle's outline and for
    # `draw_dimensions_overlay`'s labels -- per the creative team's team's feedback
    # ("we should use red font"), text here is red rather than black too.
    text_color = _accent()
    caption_font = _load_font(size=int(font_size * 0.75))
    # Tighter margin + thinner reference-rectangle outline, matching the
    # "thinner lines... tighter element placement" feedback applied to
    # draw_dimensions_overlay above.
    margin = int(font_size * 0.9)
    line_w = max(2, font_size // 24)

    # Re-detect on the (possibly rotated AND cropped) image actually being
    # displayed, rather than reusing the earlier extent/direction -- a
    # fresh PCA pass on the actually-displayed pixels is simpler and less
    # error-prone than trying to algebraically adjust the earlier
    # length_extent/height_extent values by hand.
    _, extent = _detect_object_frame(base, precise_mask=precise_mask)
    _, _, _, length_extent, height_extent, _ = extent

    # When BOTH length and height are available, use whichever axis gives
    # the SMALLER px/inch estimate, not just "prefer length" -- confirmed
    # as a real bug on a real product (2026-08-27): a notebook's coil
    # binding physically protrudes slightly past the cover's true edge on
    # one axis only, inflating that axis's measured pixel extent (and
    # therefore its implied px/inch) by ~12% relative to the other,
    # uncontaminated axis -- with "prefer length" hardcoded, this
    # rendered the reference paper about 12% too large relative to the
    # product, which is exactly what a real visible "the reference looks
    # oversized" complaint traced back to. A physical protrusion can only
    # ever INFLATE a measured extent, never shrink it below the object's
    # true edge, so the smaller of the two candidate estimates is the
    # more reliable one regardless of which axis happens to have the
    # protrusion on a given product.
    candidates = []
    if "length" in dimensions:
        try:
            candidates.append(length_extent / _parse_inches(dimensions["length"]))
        except (ValueError, ZeroDivisionError):
            pass
    if "height" in dimensions:
        try:
            candidates.append(height_extent / _parse_inches(dimensions["height"]))
        except (ValueError, ZeroDivisionError):
            pass
    if not candidates:
        # This used to fall back to "the photo is about 12 inches tall",
        # on the assumption that every product here has real dimensions.
        # That stopped being true once products came in from ProductHub with
        # no size on file, and the result was worse than a failure: a
        # picture captioned "shown to scale" whose scale was a guess.
        # A size comparison with no size is a fabricated claim, so raise
        # and let the caller skip it with a reason.
        raise ValueError(
            "no real measurement available for this product, so a size "
            "comparison cannot be drawn truthfully")
    px_per_inch = min(candidates)

    ref_w = int(ref["width_in"] * px_per_inch)
    ref_h = int(ref["height_in"] * px_per_inch)
    ref_w_in, ref_h_in = ref["width_in"], ref["height_in"]
    # When the product photo kept its natural (landscape) orientation,
    # draw the reference rectangle landscape too -- same real-world size,
    # just rotated -- so both panels' long axes point the same way instead
    # of a sideways product sitting next to an upright reference. The
    # CAPTION's inch figures must swap right along with the drawn pixel
    # dimensions -- confirmed as a real bug (2026-09-02, mesh_letter_
    # holder/wall_file_holder): the caption always printed the reference
    # object's fixed "(8.5 x 11 in)" regardless of this swap, so a
    # landscape-drawn rectangle (visually wider than tall) was captioned
    # with letter paper's PORTRAIT spec order (width 8.5 first, implying
    # narrower-than-tall) -- text and picture disagreed. Swapping both
    # together keeps the caption's first number matching the rectangle's
    # actual drawn width, same as `product_caption` already does for the
    # product photo's own real orientation.
    if keep_product_orientation and w > h:
        ref_w, ref_h = ref_h, ref_w
        ref_w_in, ref_h_in = ref_h_in, ref_w_in

    title = "Size reference (shown to scale)"
    caption = f'{ref["label"]}\n({ref_w_in:g} x {ref_h_in:g} in)'

    probe = ImageDraw.Draw(base)
    # Tightened from 1.6/2.4 -- per the creative team's team's feedback ("removal of
    # unnecessary bottom text... tighter element placement"), the product
    # panel no longer carries its own "Actual product" caption (see below
    # -- the title already frames the comparison, and a real photo next to
    # a plain labeled rectangle doesn't need a second label to read as
    # "the actual product"), so less vertical room needs reserving here.
    title_h = int(font_size * 1.3)
    cap_h = int(font_size * 2.1)
    caption_w = max(probe.textbbox((0, 0), line, font=caption_font)[2] for line in caption.split("\n"))
    content_h = max(h, ref_h)
    # Reserve extra vertical room for `bottom_pad` -- the photo's own
    # bottom-margin pixels now hang BELOW the shared alignment line (see
    # below), so the canvas/caption zone needs to start further down to
    # avoid the caption overlapping that margin.
    panel_h = title_h + content_h + bottom_pad + cap_h
    panel_w = w + margin + max(ref_w, caption_w) + margin

    canvas = Image.new("RGB", (panel_w, panel_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin // 2, title_h // 2), title, fill=text_color, font=font, anchor="lm")

    # Bottom-align BOTH panel images on one shared "ground line" right
    # above their captions, and give the product photo its own caption at
    # the SAME shared baseline the reference caption uses. Confirmed as a
    # real bug (2026-08-24, yellow binder): the original version
    # independently vertically-centered the product photo (no caption of
    # its own) against the reference rectangle+caption centered as its
    # own separate block -- two independently-centered blocks of
    # different total height share no common top or bottom edge, which
    # is exactly what read as "the images don't line up." A first fix
    # top-aligned both images instead -- technically aligned, but still
    # confirmed wrong by the user (2026-09-02): when the two objects are
    # different heights, top-alignment leaves the shorter one floating
    # with a large gap below it before its own caption, while the taller
    # one's caption sits right underneath -- doesn't read as two objects
    # placed side by side for comparison. Bottom-aligning instead (both
    # resting on the same implied "ground line," like two objects stood
    # next to each other on a table) puts any size-difference slack
    # ABOVE the shorter object instead, right under the mostly-empty
    # title area where it isn't visually disruptive, and both captions
    # still land on one shared baseline immediately below that ground
    # line either way.
    # Align by the OBJECT's real bottom edge, not the padded photo
    # frame's edge -- confirmed as a real, separate bug from the
    # top-vs-bottom alignment fix above (2026-09-02): the photo crop
    # keeps a small ~8% margin around the real product (see the crop
    # above), so the padded FRAME's bottom lining up with the reference
    # rectangle's bottom still left the real, visible product sitting
    # noticeably ABOVE the rectangle's bottom edge by that margin --
    # the two frames were technically aligned, but the two OBJECTS
    # a shopper is actually comparing were not, which is what actually
    # matters here. `img_y` is offset by `bottom_pad` so the object's
    # own real edge (not the crop's) lands on `content_bottom`, matching
    # the reference rectangle's edge (which has zero padding of its own).
    content_top = title_h
    content_bottom = content_top + content_h
    img_y = content_bottom - h + bottom_pad
    canvas.paste(base, (0, img_y))

    ref_x = w + margin
    ref_y = content_bottom - ref_h
    draw.rectangle([ref_x, ref_y, ref_x + ref_w, ref_y + ref_h],
                   fill=(245, 245, 245), outline=(60, 60, 60), width=line_w)

    # No caption drawn under the product photo itself -- removed per
    # the creative team's team's "unnecessary bottom text" feedback. It's still
    # bottom-aligned to the same `content_bottom` ground line the
    # reference rectangle uses (the alignment fix above), it just no
    # longer needs its own label line to do that.
    caption_baseline = content_bottom + bottom_pad + int(font_size * 0.4)
    cy = caption_baseline
    for line in caption.split("\n"):
        draw.text((ref_x + ref_w / 2, cy), line, fill=text_color, font=caption_font, anchor="ma")
        cy += int(font_size * 1.0)

    return _add_safe_margin(canvas)


def _plain_feature(text: str) -> str:
    """Feature text without HTML tags or entities."""
    import html
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def draw_features_overlay(image: Image.Image, features: list) -> Image.Image:
    """
    features: each item is either a plain string (no known location on the
    product -- listed in a compact "Also includes" strip at the bottom) or
    a dict {"text": str, "anchor": (x_frac, y_frac)} where anchor is that
    feature's actual location on the photographed product, as fractions of
    image width/height. Anchored features get a real callout: a numbered
    marker pinned directly on the product, a leader line, and a zoomed
    circular detail thumbnail of that exact spot in the margin -- not just
    a caption, an actual close-up of the thing being described.

    Only give a feature an anchor if it's genuinely visible in the
    photographed (as-provided) state of the product. Don't invent a
    location for something like an interior pocket that isn't visible
    from outside on a closed binder -- a fabricated pointer to the wrong
    spot is worse than no pointer at all.
    """
    img = image.convert("RGB")
    w, h = img.size

    normalized = [(f, None) if isinstance(f, str) else (f["text"], f.get("anchor")) for f in features]
    # ProductHub bullets can carry HTML: 2611667's last bullet was a link,
    # '<a href="https://marketingassets...">Ingredient Disclosure Statement</a>',
    # and it was printed as a feature (2026-11-13). Tags go; a bullet that
    # was only a link is a document pointer, not a feature, and is dropped.
    normalized = [(_plain_feature(t), a) for t, a in normalized
                  if not re.fullmatch(r"\s*<a\b[^>]*>.*?</a>\s*", t or "", re.I | re.S)]
    normalized = [(t, a) for t, a in normalized if t]
    # Sorted top-to-bottom by where they actually sit on the product, so the
    # numbering and leader lines read top-to-bottom on both sides instead of
    # crossing over each other -- unsorted, a feature anchored near the top
    # of the product could end up numbered last and connect to the bottom
    # slot, producing a long diagonal line that crosses every other line.
    anchored = sorted(
        ((t, a) for t, a in normalized if a is not None),
        key=lambda pair: pair[1][1],
    )
    unanchored = [t for t, a in normalized if a is None]

    # Font-size floor raised again (46, was 32, 26, then 22) per direct
    # user feedback (2026-09-08: "the font size is still small, make it
    # large") -- a bigger jump than the earlier bumps in this file's
    # history, not another small nudge.
    font_size = max(46, w // 22)
    font = _load_font(size=font_size)
    caption_font_size = int(font_size * 0.85)
    caption_font = _load_font(size=caption_font_size)
    accent = _accent()
    line_w = max(2, font_size // 16)
    thumb_d = int(w * 0.18)
    # No pinned callouts, no callout column: it was an empty white strip
    # beside the photo (2611667, 2026-11-13).
    margin_w = int(thumb_d + w * 0.20) if anchored else 0
    cap_line_h = int(font_size * 1.05)
    slot_pad = int(font_size * 0.45)

    probe = ImageDraw.Draw(img.copy())

    # A bigger font needs more horizontal room for captions than the
    # fixed-width margin column alone comfortably gives without wrapping
    # to many more lines. Per direct user feedback (2026-09-08: captions
    # "may have to... overlap the image... [on] the background, not the
    # actual product"), captions are allowed to extend leftward into the
    # photo's own frame -- but only as far as `_max_safe_caption_extension`
    # confirms is genuinely free of the real product (checked via the
    # same segmentation mask used elsewhere in this file), so a caption
    # can never actually be drawn over the product itself.
    extra_w = _max_safe_caption_extension(img, max_extra=int(w * 0.32))

    # Each callout's slot height is sized to what its own thumbnail + wrapped
    # caption actually need, instead of dividing the image height evenly --
    # a uniform split left almost no room for text once the thumbnail (sized
    # for a legible close-up) took its share, and captions overlapped the
    # next slot.
    cap_max_w = margin_w - int(font_size * 0.6) + extra_w
    # Captions are drawn as a centered paragraph block whose RIGHT edge
    # stays fixed near the canvas's own right margin (cap_right_x) --
    # rather than centered on the thumbnail's own tx, which would push a
    # wide (extended) caption's right edge off the canvas. The block's
    # left edge is then free to grow into `extra_w`'s safe zone as
    # needed, while multi-line captions still read as one centered block
    # rather than ragged-left text.
    cap_right_x = w + margin_w - int(font_size * 0.4)
    cap_center_x = cap_right_x - cap_max_w / 2
    cap_stroke_w = max(2, caption_font_size // 10) if extra_w > 0 else 0
    anchored_wrapped = [_wrap_to_width(probe, t, caption_font, cap_max_w) for t, _ in anchored]
    slot_heights = [thumb_d + slot_pad * 2 + len(lines) * cap_line_h for lines in anchored_wrapped]
    margin_content_h = sum(slot_heights)

    # Left indent for the "Also includes" bullets -- shared by the wrap-
    # width calc below and the actual drawing further down, so wrapped
    # line lengths always match where the text is really drawn. Sized to
    # clear a small icon-badge circle (added per the 2026-09-10 Copilot
    # styling pass -- see the drawing code below) rather than the old
    # plain "•" character.
    bullet_indent_x = int(font_size * 2.0)
    bullet_max_w = w - bullet_indent_x - int(font_size)
    wrapped_unanchored = [_wrap_to_width(probe, t, font, bullet_max_w) for t in unanchored]
    bottom_h = 0
    if unanchored:
        bottom_pad = int(font_size * 1.0)
        line_h = int(font_size * 1.3)
        bottom_h = (bottom_pad * 2 + int(font_size * 1.3)
                    + sum(len(lines) for lines in wrapped_unanchored) * line_h
                    + max(0, len(unanchored) - 1) * int(font_size * 0.3))

    # If the callouts need more vertical room than the photo is tall, the
    # canvas grows to fit them rather than cramming them into the photo's
    # own height -- the product image stays at its natural size at the top
    # left, with white space filling in beside/below it as needed.
    image_area_h = max(h, margin_content_h)
    canvas = Image.new("RGB", (w + margin_w, image_area_h + bottom_h), "white")
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)

    marker_r = font_size * 0.6
    tx = w + margin_w / 2
    slot_top = 0.0
    thumb_positions = []  # (thumb_pos, lines) per slot, for the caption pass below

    # Lines, thumbnails, and number markers are drawn in ONE pass first,
    # captions in a SEPARATE pass afterward -- not merged per-slot like
    # before. This matters now that captions can extend leftward past
    # their own thumbnail (see `extra_w`/`cap_center_x` above): a LATER
    # slot's leader line can geometrically cross an EARLIER slot's
    # (now-wider) caption text, and drawing per-slot in a single
    # interleaved pass meant that later line could get painted directly
    # ON TOP of the earlier slot's already-drawn text, visibly slicing
    # through it (confirmed as a real defect on a live render, 2026-09-08).
    # Drawing every line/thumbnail/marker first, then every caption last,
    # guarantees captions are always the topmost layer -- their white
    # stroke then fully occludes any line pixels that happen to fall
    # under a glyph, instead of a line being drawn over already-finished
    # text.
    for i, (text, (fx, fy)) in enumerate(anchored):
        ax, ay = fx * w, fy * h
        slot_height = slot_heights[i]
        ty = slot_top + slot_pad + thumb_d / 2
        slot_top += slot_height

        draw.line([(ax, ay), (tx, ty)], fill=accent, width=line_w)

        # zoomed circular detail thumbnail of the actual feature location
        crop_r = int(w * 0.085)
        crop_box = (max(0, int(ax - crop_r)), max(0, int(ay - crop_r)),
                    min(w, int(ax + crop_r)), min(h, int(ay + crop_r)))
        thumb = img.crop(crop_box).resize((thumb_d, thumb_d))
        mask = Image.new("L", (thumb_d, thumb_d), 0)
        ImageDraw.Draw(mask).ellipse([0, 0, thumb_d, thumb_d], fill=255)
        thumb_pos = (int(tx - thumb_d / 2), int(ty - thumb_d / 2))
        canvas.paste(thumb, thumb_pos, mask)
        draw.ellipse([thumb_pos[0], thumb_pos[1], thumb_pos[0] + thumb_d, thumb_pos[1] + thumb_d],
                     outline=accent, width=line_w)

        # numbered marker pinned on the product itself
        draw.ellipse([ax - marker_r, ay - marker_r, ax + marker_r, ay + marker_r],
                     fill=accent, outline="white", width=2)
        draw.text((ax, ay), str(i + 1), fill="white", font=font, anchor="mm")

        # matching number badge on the thumbnail
        badge_r = marker_r
        bx, by = thumb_pos[0] + badge_r + 2, thumb_pos[1] + badge_r + 2
        draw.ellipse([bx - badge_r, by - badge_r, bx + badge_r, by + badge_r],
                     fill=accent, outline="white", width=2)
        draw.text((bx, by), str(i + 1), fill="white", font=font, anchor="mm")

        thumb_positions.append(thumb_pos)

    for thumb_pos, lines in zip(thumb_positions, anchored_wrapped):
        cy = thumb_pos[1] + thumb_d + int(font_size * 0.3)
        for line in lines:
            # Red, not black -- per the creative team's team's feedback (2026-09-08:
            # "we should use red font"). Centered at `cap_center_x` (fixed
            # right edge, grows left into `extra_w`'s safe zone), not at
            # the thumbnail's own `tx` -- see the comment above `cap_max_w`.
            # A thin white stroke is added only when this caption is
            # actually using extended width (i.e. may be sitting over real
            # photo background pixels, or another slot's leader line, not
            # just the plain white canvas margin) so it stays legible and
            # fully occludes anything drawn beneath it either way.
            draw.text((cap_center_x, cy), line, fill=accent, font=caption_font, anchor="ma",
                       stroke_width=cap_stroke_w, stroke_fill="white")
            cy += cap_line_h

    if unanchored:
        y = image_area_h + int(font_size * 0.8)
        draw.line([(int(font_size), image_area_h + int(font_size * 0.3)),
                   (w - int(font_size), image_area_h + int(font_size * 0.3))],
                  fill=(200, 200, 200), width=2)
        # Red, not gray -- per direct user feedback (2026-09-08:
        # '"Also includes:" is still black, needs to be in red'). The
        # divider line above it is left its existing light gray, since
        # that's a structural rule, not text content.
        # "Also includes" only reads right under pinned callouts; alone it
        # is the whole list (2611667, 2026-11-13).
        draw.text((int(font_size), y), "Also includes:" if anchored else "Features:",
                  fill=accent, font=font)
        y += int(font_size * 1.3)
        line_h = int(font_size * 1.3)
        # Small circular icon badge (a checkmark, light red-tinted fill,
        # red ring) in place of the old plain "•" character -- styled
        # after a real reference example (a Microsoft Copilot-generated
        # Northwind product image shared by the user, 2026-09-10) that used
        # exactly this icon-badge-plus-text-row treatment for its own
        # feature list. Purely visual: the underlying bullet text and its
        # accuracy are completely unchanged, only how the row is drawn.
        badge_r = max(int(font_size * 0.34), 10)
        badge_ring_w = max(2, font_size // 18)
        check_w = max(2, font_size // 16)
        badge_cx = int(font_size) + badge_r
        badge_fill = (250, 232, 230)  # light tint of the same red accent
        for lines in wrapped_unanchored:
            badge_cy = y + int(font_size * 0.38)
            draw.ellipse(
                [badge_cx - badge_r, badge_cy - badge_r, badge_cx + badge_r, badge_cy + badge_r],
                fill=badge_fill, outline=accent, width=badge_ring_w,
            )
            s = badge_r * 0.55
            draw.line([(badge_cx - s, badge_cy), (badge_cx - s * 0.1, badge_cy + s * 0.65)],
                      fill=accent, width=check_w)
            draw.line([(badge_cx - s * 0.1, badge_cy + s * 0.65), (badge_cx + s * 0.85, badge_cy - s * 0.55)],
                      fill=accent, width=check_w)
            for line in lines:
                # Red, not black -- same "we should use red font" feedback
                # as the anchored captions above. The "Also includes:"
                # section label itself is left a muted gray on purpose --
                # a secondary heading, not content, same distinction as
                # the gray divider line above it.
                draw.text((bullet_indent_x, y), line, fill=accent, font=font, anchor="la")
                y += line_h
            y += int(font_size * 0.3)

    return _add_safe_margin(canvas)


def _wrap_to_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """Greedy word-wrap using actual glyph widths, since feature text length varies too
    much for a fixed character count to fit reliably at a given font size."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _max_safe_caption_extension(image: Image.Image, *, max_extra: int) -> int:
    """
    How many pixels a right-margin feature caption (in draw_features_
    overlay) can safely extend LEFTWARD into the product photo's own
    frame -- overlapping its plain background, never the real product --
    to make room for a larger font without wrapping to many more lines.

    Computed as ONE safe extension usable at any caption's vertical
    position, not per-slot: takes the narrowest product-free gap found
    scanning in from the photo's right edge across every row via the
    segmentation mask (a column is unsafe at ANY extension distance if
    the product appears in it at ANY row), rather than trying to predict
    which row band a given caption will actually land in -- the margin
    column's own vertical layout is a sequential flow independent of
    each anchor's real photo-space position, so there's no simple way to
    know a slot's real row range in advance. Conservative by design: if
    the product genuinely reaches close to the photo's right edge
    anywhere, this returns near 0 rather than guessing a caption is safe.

    Returns 0 (no overlap -- the original, pre-2026-09-08 behavior) if
    segmentation isn't available, matching this file's other
    segmentation-dependent functions' fallback pattern.
    """
    import numpy as np
    try:
        from pipeline.images.mask import generate_product_mask
        mask_arr = np.array(generate_product_mask(image.convert("RGB"), feather=0)) > 127
    except Exception:
        return 0
    h, w = mask_arr.shape
    col_has_product = mask_arr.any(axis=0)  # shape (w,) -- True if the product appears anywhere in that column
    extra = 0
    x = w - 1
    while x >= 0 and not col_has_product[x] and extra < max_extra:
        extra += 1
        x -= 1
    buffer_px = max(8, int(w * 0.01))  # small safety gap short of the product's own edge
    return max(0, extra - buffer_px)


def _add_safe_margin(canvas: Image.Image, *, frac: float = 0.025, min_px: int = 20) -> Image.Image:
    """
    Pads a finished overlay canvas with a uniform white border so no line,
    arrow, or label ever sits flush against the true image edge.

    Added per the creative team's team's 2026-09 review feedback: Amazon's mobile
    listing UI overlays badges/flags near an image's own corners, so a
    callout with zero edge clearance can get visually clipped by that
    chrome even though the pixel itself is present in the file. Applied
    as one final pass after each overlay function's own internal layout,
    rather than threading a safe-zone constant through every function's
    already carefully-tuned position math -- simpler and lower-risk than
    re-deriving each function's own margin logic to guarantee this
    everywhere.
    """
    w, h = canvas.size
    pad = max(min_px, int(max(w, h) * frac))
    padded = Image.new("RGB", (w + pad * 2, h + pad * 2), "white")
    padded.paste(canvas, (pad, pad))
    return padded


_BOLD_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",  # Linux
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",  # macOS
    "C:\\Windows\\Fonts\\arialbd.ttf",  # Windows
]

_FONT_DIRS = [
    "/System/Library/Fonts/Supplemental", "/System/Library/Fonts",
    "/Library/Fonts", os.path.expanduser("~/Library/Fonts"),
    "/usr/share/fonts", "/usr/local/share/fonts",
    "C:\\Windows\\Fonts",
]


@lru_cache(maxsize=64)
def _font_file_for(family: str) -> str | None:
    """A bold font file for a family NAME, e.g. "Arial" -> Arial Bold.ttf.

    brand_rules.md lets a brand state its font family, and until now
    nothing read it -- the list above was hard-coded, so the setting was
    decorative and every overlay came out in whatever the machine
    happened to have. This resolves the name against the real font
    directories, preferring a bold face because these are callouts.
    """
    want = re.sub(r"[^a-z0-9]", "", family.lower())
    if not want:
        return None
    best = None
    for d in _FONT_DIRS:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            if not n.lower().endswith((".ttf", ".otf", ".ttc")):
                continue
            stem = re.sub(r"[^a-z0-9]", "", os.path.splitext(n)[0].lower())
            if not stem.startswith(want):
                continue
            rest = stem[len(want):]
            if "italic" in rest or "oblique" in rest or "narrow" in rest:
                continue
            path = os.path.join(d, n)
            if "bold" in rest:
                return path                 # exactly what we want
            best = best or path             # regular, as a fallback
    return best


def _brand_font_candidates() -> list:
    """Font files named by brand_rules.md, best first."""
    try:
        from pipeline.shared import brand_rules
        families = brand_rules.font_candidates(None)
    except Exception:
        return []
    out = []
    for fam in families:
        f = _font_file_for(fam)
        if f and f not in out:
            out.append(f)
    return out


def _accent() -> tuple:
    """The red used for arrows, leader lines and callout text.

    Read from brand_rules.md so that file is genuinely the single source
    of truth for how generated content looks -- editing the accent there
    changes both the AI prompts and these drawn overlays, instead of the
    two drifting apart. Falls back to the value this project has always
    used if the file is missing, so overlays never depend on it.

    Not brand-specific: these functions are handed a photo and a dict,
    not a brand. Every brand in the file currently specifies the same
    red, so this is accurate today; if one ever differs, the draw
    functions will need an `accent=` argument threaded from the caller.
    """
    try:
        from pipeline.shared import brand_rules
        return brand_rules.accent_rgb(None, default=(200, 30, 30))
    except Exception:
        return (200, 30, 30)


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _brand_font_candidates() + _BOLD_FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    # load_default() ignores `size` on old Pillow, but accepts it from Pillow >=10
    return ImageFont.load_default(size=size)


def _diag_arrowhead(draw: ImageDraw.ImageDraw, tip: tuple[float, float], direction: tuple[float, float],
                     size: int = 10, color="black", width: int = 2) -> None:
    """Arrowhead at an arbitrary angle -- needed once dimension arrows can be
    tilted to match a product's real detected pose, not just the four
    cardinal directions. `direction` is the vector the arrow points along
    (need not be unit length). `width` defaults to a thin 2px (was a fixed
    3px) so the arrowhead's own stroke weight tracks the same "thinner,
    more conventional" styling as the line it caps, instead of staying
    visually heavier than an already-thinned shaft."""
    length = math.hypot(*direction) or 1.0
    ux, uy = direction[0] / length, direction[1] / length
    for sign in (1, -1):
        angle = math.radians(150) * sign
        rx = ux * math.cos(angle) - uy * math.sin(angle)
        ry = ux * math.sin(angle) + uy * math.cos(angle)
        draw.line([tip, (tip[0] + rx * size, tip[1] + ry * size)], fill=color, width=width)
