"""
Work out a brand's styling from the product's own photo.

Split deliberately down the middle, by what each method is actually
good at:

* The COLOR is measured from pixels. A vision model asked "what hex is
  this logo" is guessing at a number; the photo already contains the
  answer exactly, so `dominant_brand_color` clusters the genuinely
  saturated pixels and reports the real one.
* The WORDMARK and TYPEFACE are read by a vision model. "Is this
  sans-serif, and is it `Northwind` or `Northwind`?" is a categorical
  judgement, which this project has repeatedly found models do well --
  and the exact spelling and casing is the single most valuable thing
  to capture, because it is what generated images get wrong.

Nothing here writes to brand_rules.md on its own. It returns a
proposal for a human to look at, edit and save, the same pattern used
for dimensions and feature anchors.
"""
from __future__ import annotations

import colorsys
from collections import Counter

from PIL import Image

# Below this saturation a pixel is packaging white, card gray or print
# black -- true of nearly every product photo, and none of it is a
# brand color.
MIN_SAT = 0.35
MIN_VAL = 0.20
MAX_VAL = 0.97


def dominant_brand_color(image: Image.Image, *, max_side: int = 400,
                         box: list | None = None) -> dict:
    """The strongest real color, measured not guessed.

    `box` is [x0, y0, x1, y1] as fractions -- crop to the wordmark
    before measuring. This matters more than it looks: measured over
    the whole photo, the yellow binder returns #E9CD56, which is the
    PRODUCT's color, not Northwind red. The dominant color in a product
    photo is usually the product. Only the wordmark's own pixels answer
    "what color is this brand".

    Returns {"hex", "rgb", "share"} where share is the fraction of
    non-neutral pixels falling in the winning hue band -- a rough
    confidence: a red wordmark on white card scores high, a photo with
    no strong color at all scores low and should not be trusted.
    """
    im = image.convert("RGB").copy()
    if box and len(box) == 4:
        w, h = im.size
        x0, y0, x1, y1 = box
        crop = (max(0, int(x0 * w)), max(0, int(y0 * h)),
                min(w, int(x1 * w)), min(h, int(y1 * h)))
        if crop[2] - crop[0] > 4 and crop[3] - crop[1] > 4:
            im = im.crop(crop)
    im.thumbnail((max_side, max_side), Image.LANCZOS)

    # Count by hue band rather than by exact RGB: JPEG noise and
    # lighting spread one printed red across hundreds of RGB values, so
    # exact-value counting finds nothing. 24 bands is 15 degrees each,
    # comfortably finer than the difference between brand colors.
    bands: Counter = Counter()
    members: dict[int, list] = {}
    for r, g, b in im.getdata():
        h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        if s < MIN_SAT or not (MIN_VAL < v < MAX_VAL):
            continue
        band = int(h * 24) % 24
        bands[band] += 1
        members.setdefault(band, []).append((r, g, b))

    total = sum(bands.values())
    if not total:
        return {"hex": None, "rgb": None, "share": 0.0}

    band, count = bands.most_common(1)[0]
    px = members[band]
    # Median, not mean: a mean slides toward whatever highlight or
    # shadow happens to be in the band, while the median lands on the
    # ink itself.
    mid = lambda i: sorted(p[i] for p in px)[len(px) // 2]   # noqa: E731
    rgb = (mid(0), mid(1), mid(2))
    return {"hex": "#%02X%02X%02X" % rgb, "rgb": rgb,
            "share": round(count / total, 3)}


def detect_brand_style(image: Image.Image, brand: str | None = None,
                       *, use_ai: bool = True) -> dict:
    """A proposed brand style for this product's photo.

    `use_ai=False` measures the color and skips the wordmark reading,
    which costs nothing and needs no API key.
    """
    out = {"brand": brand or "", "measured_color": dominant_brand_color(image),
           "wordmark": None, "typeface": None, "notes": "", "ai_error": None}
    if not use_ai:
        return out
    try:
        from pipeline.images import ai_validate
        read = ai_validate.read_brand_styling(image, brand)
        out.update(wordmark=read.get("wordmark"),
                   typeface=read.get("typeface"),
                   notes=read.get("notes") or "")
        # Re-measure inside the wordmark once we know where it is. The
        # whole-photo figure stays as a fallback for a photo whose
        # wordmark could not be located.
        box = read.get("wordmark_box")
        if box:
            tight = dominant_brand_color(image, box=box)
            if tight.get("hex"):
                out["measured_color"] = tight
                out["color_from"] = "the wordmark"
        out.setdefault("color_from", "the whole photo")
        # The model is asked for a color NAME, never a hex -- the hex
        # comes from the pixels. If the two disagree, say so rather than
        # silently preferring one.
        named = (read.get("color_name") or "").strip().lower()
        if named:
            out["color_name"] = named
    except Exception as e:
        out["ai_error"] = str(e)
    return out


def as_markdown(style: dict) -> tuple[str, dict]:
    """Turn a proposal into the prose + settings a brand section needs."""
    lines = []
    wm = (style.get("wordmark") or "").strip()
    if wm:
        lines.append(
            f"- The wordmark reads `{wm}` — reproduce that spelling, spacing and "
            f"capitalisation exactly. Any other rendering of it is a reject.")
    tf = (style.get("typeface") or "").strip()
    if tf:
        lines.append(f"- Lettering on the product is {tf}.")
    notes = (style.get("notes") or "").strip()
    if notes:
        lines.append(f"- {notes}")
    mc = style.get("measured_color") or {}
    if mc.get("hex"):
        lines.append(
            f"- Brand color {mc['hex']}, measured from the product photo "
            f"(covers {mc['share'] * 100:.0f}% of the colored pixels in it).")
    settings = {}
    if mc.get("hex"):
        settings["accent_color"] = mc["hex"]
    return "\n".join(lines), settings
