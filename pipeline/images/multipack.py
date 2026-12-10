"""
Prompt generation for multipack HERO images only -- a narrower, separate
task from the rest of this pipeline (2026-09-10 planning meeting): virtual
multipacks of an EXISTING single-unit (or lower-count) product, e.g.
turning a real 1-stapler product into a 3-pack or 12-pack hero image. Only
the hero image is new; the product's existing secondary images (lifestyle,
dimensions, features) are reused as-is per the meeting's own scope
decision -- this module deliberately does not touch background_setting,
in_use, dimensions, or features generation at all.

Interim execution is manual (Copilot, "Think Deeper" mode, real DAM hero
photo attached as reference asset -- same technique already proven on the
recycled_desktop_stapler SKU), while a programmatic OpenAI-backed path is
arranged separately. This module only builds the PROMPT TEXT -- it does
not call any image-generation API itself, matching the meeting's own
"use Copilot now, API later" sequencing.

Every rule below is taken directly from the creative team's real composition
standards as summarized in that meeting (not invented/assumed):
  - Small packs: show the real product count, staggered in front of one
    another or in two rows, each unit individually visible -- not a
    quantity badge standing in for a count that could be shown.
  - Bigger packs: showing every unit would read too small on mobile, so
    show a REPRESENTATIVE count plus an accurate quantity badge
    instead. `suggest_small_pack_threshold` decides where that line
    falls per product, and `suggest_representative_count` how many to
    show -- both from the product's own shape, not a fixed number.
  - The badge is an OVERLAY on the finished photo, in an empty corner,
    clear of every unit -- never printed on or attached to the
    packaging. "Attached to the packaging" was the original wording and
    is wrong: a real run put "10-Pack" on every unit of a 3-case
    arrangement, which claims each unit is itself a 10-pack. Colors
    come from brand_rules (red for Northwind and its house brands).
    In the batch it is not asked for at all -- `badge_on_main=False`
    gets a clean image and multipack_composite.draw_quantity_strip
    draws the count afterwards on a full-width strip in a band made
    for it, where it cannot be garbled, duplicated or landed on a box.
  - Originally: no text on the MAIN image at all, with the badged
    version as a secondary/rollover image. CHANGED 2026-10-06 on direct
    instruction -- the badge now goes on the main image itself whenever
    a representative count is shown, because an image showing three
    units of a product sold in fifteens, with nothing stating the
    count, misrepresents what is being bought. The real tension is
    worth knowing: Amazon's own main-image guidance both prohibits
    added text and requires the exact quantity to be shown, and a
    representative count cannot satisfy both. `badge_on_main=False`
    restores the old split if a listing is ever rejected over it.
  - Some products (a bag of rubber bands, a pad) may not stack or
    arrange naturally -- `stacks_naturally=False` skips straight to the
    representative-count-plus-sticker approach even under the small-pack
    threshold, rather than asking the model to force an unnatural stack.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class MultipackPrompts:
    clean_hero_prompt: str          # the real MAIN image
    # A separate badged rollover image. None unless `badge_on_main=False`
    # was asked for: by default a representative main image carries its
    # own badge, so there is nothing left for a second file to add.
    sticker_rollover_prompt: str | None = None


_FRAMING_CLAUSE = (
    "The product units together must FILL THE FRAME -- at least 85% of it -- with only a thin even white margin around them, not floating small in the middle of a large empty background (Amazon's own main-image guideline). "
)


# Real catalog titles use typographic dashes, not the ASCII hyphen:
# 24377969 is "...8 fl oz Mini Bottles, 24‑Pack..." with U+2011
# NON-BREAKING HYPHEN, and 27 of 142 product_data titles carry one of
# U+2010..U+2014. Every pack-count regex below matched `[/-]` only, so
# all three silently saw no pack count at all -- which sent a real
# 24-count case through the SINGLE-ITEM prompt builder, the exact
# misframing the bundle builder exists to prevent. Normalise first,
# match second.
_DASHES = {0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2014: "-",
           0x2212: "-", 0x00AD: "-"}


def _norm_dashes(text: str) -> str:
    return (text or "").translate(_DASHES)


_EXISTING_PACK_COUNT_RE = re.compile(
    r",?\s*\d+\s*[/-]?\s*[Pp]ack\b,?", re.IGNORECASE
)


def _strip_existing_pack_count(title: str) -> str:
    """
    Several real product titles already bake in that SKU's own real pack
    size (e.g. "...Right & Left Handed, 2-Pack, Office Scissors" for
    8in_scissors, a real physical 2-pack). Building a VIRTUAL multipack
    prompt at a different quantity from that title as-is produces a
    genuinely confusing instruction ("a 3-pack of ... 2-Pack ..."),
    found while testing this on a real SKU rather than assumed in
    advance -- strip any existing "<N>-Pack"/"<N>/Pack" segment before
    the real target quantity is substituted in, and clean up the
    resulting double comma/spacing.
    """
    stripped = _EXISTING_PACK_COUNT_RE.sub("", _norm_dashes(title))
    stripped = re.sub(r",\s*,", ",", stripped)          # collapse ", ,"
    stripped = re.sub(r"\s{2,}", " ", stripped).strip(" ,")
    return stripped


# A container word means the number in front of it is how many items are
# INSIDE one sellable unit. "Roll", "Sheet", "ply" and friends are
# deliberately absent: "600 Sheets/Roll" describes the contents of one
# roll, not a pack of 600 things, and treating it as a pack count would
# ask for an image of six hundred products.
_UNIT_PACK_RE = re.compile(
    r"(\d[\d,]*)\s*(?:[A-Za-z]+\s*)?[/\-\s]\s*(pack|carton|box|case|bundle|ct|count)\b",
    re.IGNORECASE,
)


def detect_unit_pack_size(title: str, details: dict | None = None) -> int | None:
    """
    How many items are already inside ONE sellable unit of this product,
    when its own name says so -- 6 for "...600 Sheets/Roll, 6 Rolls/Pack",
    2000 for "...Packets, 2000/Box", None for a plain single item.

    This decides which of the two prompt builders below is right, so
    getting it wrong is expensive in both directions. A real case read as
    a single item produces a bundle of loose CONTENTS: asked for a 2-pack
    of a 6-roll carton of paper towels, the model returned two bare rolls
    wearing a fabricated kraft wrapper, because nothing in the prompt said
    a "unit" was the carton. A single item read as a case would instead
    put a phantom "already a 12-count case" claim in the prompt.

    Prefers the sheet's own "Current pack size" when it came through, and
    falls back to reading the title, so a hand-typed SKU works too.
    """
    det = details or {}
    for key in ("current_pack_size", "unit_pack_size"):
        raw = det.get(key)
        try:
            n = int(float(str(raw).replace(",", "")))
            if n >= 2:
                return n
        except (TypeError, ValueError):
            pass

    for num, _word in _UNIT_PACK_RE.findall(_norm_dashes(title)):
        try:
            n = int(num.replace(",", ""))
        except ValueError:
            continue
        if n >= 2:
            return n
    return None


_PACK_QUANTITY_RE = re.compile(r"(\d+)\s*[/-]?\s*[Pp]ack\b")


def extract_pack_quantity(title: str) -> int | None:
    """
    Multipacks are real, separate SKUs whose own title/description
    already states the count (e.g. "Northwind 8-Inch Scissors, 3-Pack") --
    confirmed directly by the user, not assumed. Reads that number back
    out so a UI doesn't have to ask for a quantity that's already sitting
    right there in the title. Returns None if no "<N>-Pack"/"<N>/Pack"
    pattern is found, so a caller can fall back to asking for it.
    """
    match = _PACK_QUANTITY_RE.search(_norm_dashes(title))
    return int(match.group(1)) if match else None


# Packs of 2 or 3 are always shown in full, whatever the product's shape:
# three units never crowd a frame badly enough to need a badge, and
# swapping a count that small for a badge would give up the exact
# quantity -- Amazon's own main-image requirement -- for no legibility
# gain at all.
MIN_SHOW_ALL = 4


def _elongation(details: dict | None = None, photo_aspect: float | None = None) -> float:
    """
    How far from square the product reads, as longer side / shorter
    side, clamped to 1.0-4.0 (beyond ~4:1 the layout maths below stops
    being meaningful).

    `photo_aspect` -- measured from the product's own hero photo -- is
    PREFERRED over the recorded dimensions. Real reason, found while
    testing this: `real_dimensions` can record a product's hidden DEPTH
    as one of only two available values. The desktop stapler has length
    6.18 and width 1.45 with no height at all, so dimensions alone read
    it as 4.3:1 elongated when its visible face is nowhere near that.
    What actually governs layout is the product's shape AS PHOTOGRAPHED.
    """
    if photo_aspect and photo_aspect > 0:
        e = max(photo_aspect, 1.0 / photo_aspect)
    else:
        dims = (details or {}).get("real_dimensions") or {}
        vals = sorted(
            (float(v) for v in dims.values() if isinstance(v, (int, float)) and v > 0),
            reverse=True,
        )
        # 1.0 when unknown -- never guess a product is awkwardly shaped.
        e = (vals[0] / vals[1]) if len(vals) >= 2 and vals[1] > 0 else 1.0
    return max(1.0, min(e, 4.0))


# A stacked layout is read differently from a row, so it gets its own
# floor. In a row every unit has to carry the printed face; in a stack
# only the FRONT row does, and the rows behind it recede and carry the
# count -- so the front unit can be smaller before the image stops
# working. 0.25 comes from looking at real 24-unit renders of three
# products (a bar carton, a sugar carton, a sleeve of paper plates): at
# 0.25-0.27 the front row still shows brand, variant and the on-pack
# claims. Like the row floor above it this is a JUDGEMENT about where
# printed branding stops reading at thumbnail size, not a measurement,
# and it stays overridable for that reason.
STACKED_LEGIBILITY_FLOOR = 0.25

# The largest pack still shown in full. Past this a stack stops being
# countable at a glance however legible each unit is, and the
# renderer's own 8-row ceiling is close behind.
MAX_SHOW_ALL_STACKED = 24

# The same, for a pack the IMAGE MODEL arranges instead of the
# compositor -- a much lower number, because it has to DRAW the right
# number of units and measurably cannot be relied on to.
#
# Measured on gpt-image-2.5-sunburst, one real product, asking for an
# exact count with no badge:
#
#       asked   drew
#          6      6   correct
#         12      9   WRONG
#          6      5   WRONG   <- the same count that worked above
#          8      8   correct
#          9      9   correct
#
# 3 of 5, and the failure at 6 after a success at 6 is the point: there
# is no count that is SAFE, only counts that are usually right. So this
# is not a reliability threshold, it is where the evidence stops --
# 6, 8 and 9 each came out right at least once; 12 did not.
#
# What makes showing them all workable anyway is that the count check
# CAUGHT every miss (5 != 6, 9 != 12), so a wrong count fails
# validation and is retried rather than shipped. With the usual 2-3
# attempts a count that is right ~60% of the time lands ~85-95% of the
# time, and whatever is still wrong is flagged rather than quietly
# wrong.
MAX_SHOW_ALL_AI = 10


def suggest_small_pack_threshold(
    details: dict | None = None, *, photo_aspect: float | None = None,
    legibility_floor: float = 0.37, stacked: bool = False,
    max_show_all: int | None = None,
) -> int:
    """
    Suggests, per product, the count above which showing EVERY unit
    stops being readable -- replacing a single hardcoded 6.

    Why a fixed number was wrong (raised directly, 2026-09-17): a dozen
    small sugar packets can all be shown legibly; a dozen office chairs
    cannot. What decides it is how much of the frame each unit ends up
    with, which depends on the count AND the product's own shape.

    The model: N units filling Amazon's ~85% frame-fill target leaves
    each one roughly `sqrt(0.85 / N)` of the frame linearly, and an
    elongated product loses more because its long axis eats the space,
    so `_elongation` divides in as well. The largest N whose per-unit
    share still clears `legibility_floor` is the suggested threshold,
    never below `MIN_SHOW_ALL`.

    `legibility_floor` was RAISED from 0.30 to 0.37 on 2026-10-06 after
    direct feedback that six units of a large box already reads as too
    many -- at 0.30 a squarish product came out at 8, so a 6-pack was
    shown in full. The floor was picked by solving for the behavior
    that was asked for ("even a 6 or 8 pack of a huge box can just show
    1 or 2 or 3") rather than tuned by eye: the threshold is the largest
    k with sqrt(0.85 / (k * elongation)) >= floor, so wanting a squarish
    product to land on exactly 6 pins the floor into (0.348, 0.376].
    0.37 gives squarish 6, mildly elongated 5, and 4 (the MIN_SHOW_ALL
    floor) from roughly 1.6:1 on. A judgement about where printed
    branding stops reading at thumbnail size, NOT a measurement -- it
    stays overridable in the UI for exactly that reason.

    `stacked=True` is for the DETERMINISTIC compositor, which since
    2026-10-19 arranges a big count as receding rows rather than one
    wide line. That changes the arithmetic completely -- the model below
    assumes every unit shares the frame, which a stack does not -- so
    instead of estimating, it asks `multipack_composite` to price the
    real layout it will actually draw. Measured front-unit share on this
    project's own SKUs: a 20-pack goes from 0.15 in one row to 0.30
    stacked, so counts that genuinely could not be shown in full now
    can. It is deliberately NOT the default: the generative path cannot
    be relied on to build a receding stack (it cannot reliably count),
    so for a prompt the one-row model is still the honest estimate.
    """
    elongation = _elongation(details, photo_aspect)
    if stacked:
        from pipeline.images.multipack_composite import stacked_front_share
        # The LAYOUT needs the real height/width (which way round the
        # product is matters for how many fit across), not `_elongation`'s
        # orientation-free ratio. Falls back to the recorded dimensions,
        # then to square -- never guesses an awkward shape.
        aspect = photo_aspect
        if not aspect or aspect <= 0:
            dims = (details or {}).get("real_dimensions") or {}
            vals = sorted((float(v) for v in dims.values()
                           if isinstance(v, (int, float)) and v > 0), reverse=True)
            aspect = (vals[0] / vals[1]) if len(vals) >= 2 and vals[1] > 0 else 1.0
        ceiling = MAX_SHOW_ALL_STACKED if max_show_all is None else max_show_all
        n = MIN_SHOW_ALL
        while n < ceiling:
            if stacked_front_share(n + 1, aspect) < STACKED_LEGIBILITY_FLOOR:
                break
            n += 1
        # +1 because the returned value is the smallest count NOT shown
        # in full (callers test `qty < threshold`), while `n` above is
        # the largest count that still clears the floor. Getting this
        # backwards silently dropped the top count -- a 24-pack whose
        # own measured share was comfortably over the floor came out as
        # a representative group of 3.
        return n + 1
    n = 1
    while n < 50:
        share = (0.85 / ((n + 1) * elongation)) ** 0.5
        if share < legibility_floor:
            break
        n += 1
    return max(MIN_SHOW_ALL, n)


def suggest_representative_count(
    details: dict | None = None, *, photo_aspect: float | None = None,
    pack_quantity: int | None = None,
) -> int:
    """
    How many units to actually SHOW once the pack is too big to show in
    full -- a small, explicit number rather than "enough to suggest
    several".

    Why explicit: the prompt used to ask for "enough units to clearly
    communicate multiple items", and a model given that latitude
    returned anything from one unit to a crowd, at sizes that defeated
    the whole point of switching away from the real count. Asked for
    directly (2026-10-06): show a few -- three, or two for something
    long and awkward -- and let the badge carry the real number. A
    15-pack and a 6-pack therefore look much the same, which IS the
    intent: the group says "several", the badge says exactly how many.

    Three is the default because one unit in front with two staggered
    behind it reads unambiguously as a group while leaving each one
    large enough for its printed branding to survive a mobile
    thumbnail. A strongly elongated product (roughly 2:1 or longer)
    gets two instead, since three of those crowd the frame along their
    long axis -- the same shape argument the threshold above uses.
    """
    n = 2 if _elongation(details, photo_aspect) >= 2.0 else 3
    if pack_quantity:
        n = min(n, pack_quantity)
    return max(1, n)


_SELLABLE_UNIT_CLAUSE = (
    " Each of the units you show must be the SELLABLE PACKAGE exactly as the "
    "reference photo shows it -- the box, carton, pouch or wrapped pack -- and "
    "never the loose contents of one. If the reference shows a case or sleeve "
    "behind or around the product, that case is part of the product and must "
    "appear on every unit. Do not substitute the individual items inside: not "
    "loose cups for a sleeve of cups, not loose bottles for a shrink-wrapped "
    "case, not single pouches for a retail carton."
)
# Added 2026-10-19 from 188 human verdicts on a real AI batch: 26 of the
# 136 rejections were this one mistake, across 7 products -- "only cups
# are generated instead of packets", "individual pouches instead of a
# large box", "the reference photo shows a 24-pack case behind the
# individual bottle, but the generated image shows only individual
# bottles". It is a FRAMING error rather than a fine-detail one, which is
# why it is worth a clause at all.
#
# The other five rejection modes from that round are deliberately NOT
# addressed here, and that is the honest part: illegible small print
# (63), wrong logo or brand mark (61), wrong color fill (53), wrong unit
# count (26) and misspelled packaging text (7) are all capability limits
# of regenerating product pixels. This file's own history has four
# separate rounds of "reproduce the text exactly" wording failing to fix
# them. The fix for those is not to ask harder -- it is the composite
# path, which pastes the real photograph and cannot produce any of them,
# and which is now the default backend for multipacks.

_PROPORTION_CLAUSE = (
    "PROPORTIONS -- every unit must be the real product at its real shape: the same "
    "width-to-height-to-depth proportions as the reference photo, never stretched, "
    "squashed, scaled unevenly on one axis, or redrawn as a different shape of "
    "package. All units shown must also be IDENTICAL to each other in size and "
    "proportion -- a unit taller, wider, thicker or thinner than its neighbours is a "
    "defect even if it is otherwise the right product. Perspective may foreshorten a "
    "unit sitting further back, but its underlying proportions must still read as the "
    "same object. "
)

_NO_ADDED_TEXT_CLAUSE = (
    "Do not add any TEXT, LOGO, STICKER, or WATERMARK beyond what is already printed "
    "on the product's own real packaging -- this is the primary product image and must "
    "stay free of any ADDED text. "
)


def _arrangement_clause(shown: int) -> str:
    if shown <= 1:
        return "a single unit shown straight on"
    if shown == 2:
        return ("one unit in front and one behind it, offset so both are clearly "
                "visible and neither is fully hidden")
    return ("one unit in front with the others staggered behind it, or arranged in two "
            "rows if that reads more clearly, every unit clearly visible and none "
            "fully hidden behind another")


# The default since 2026-10-23 (approved by the creative team's team and the platform lead): a
# plain flat circle drawn entirely ON the top-right unit.
# A product sold as a CASE (the TRUE CLEAR water: a 24-pack per case) with
# `details.count_word` set shows every case up to this many and draws no
# sticker, since a "10 PACK" sticker beside the case's own printed "24 pack"
# was read as 10 bottles (reviewer, 2026-10-23). Above it, a representative
# group with a sticker naming the unit ("20 CASES").
CASE_SHOW_ALL = 10


def count_word(details: dict) -> str:
    """The word under the number on the sticker: "PACK" unless the product
    names its own unit (`count_word`, e.g. "CASES")."""
    w = str((details or {}).get("count_word") or "").strip().upper()
    return w or "PACK"


STICKER_PLACEMENT = (
    "a plain flat red circle (no border, no shadow, no scalloped edge) sitting "
    "entirely ON one of the products -- ideally on or beside its label, "
    "otherwise any plain part of it, preferring the top-right unit -- about "
    "one tenth of the width of the whole group, covering none of the "
    "packaging's printed information; a sticker that extends past the "
    "product's edge onto the background is a defect"
)
# What `--stamp llm` asks the image model for (the 2026-10-21 design).
# Was "straddling the corner, part on the background" (the 2026-10-21
# IQ MIX style); the creative team, 2026-10-23: the stamp must never jump off the box
# or the item, for any SKU.
STICKER_PLACEMENT_LLM = (
    "a badge near the TOP-RIGHT corner of the top-right unit, sitting "
    "entirely ON that unit with no part of it extending past the product's "
    "edge onto the background, covering none of the product's printed text"
)


def stamp_edit_prompt(pack_quantity: int, brand: str = "Northwind") -> str:
    """Prompt for a SECOND call that adds the count sticker to a finished
    clean image -- an edit to an existing picture, not a picture to make.

    Style and placement from the IQ MIX reference the team gave on
    2026-10-21: a scalloped badge on the top-right corner of the
    top-right product, over no printed text -- originally partly off the
    product; since the creative team's 2026-10-23 rule it must sit wholly on it. the creative team had rejected every sticker floating in white
    space ("can not be floating, has to be on a box").

    Two-step on purpose: asking for the badge in the SAME call printed
    "10-Pack" onto EVERY box (2026-10-07). As an edit of a finished
    image it got the count right 6 of 6. It does not hold an exact size,
    which is why the wording gives a range rather than a figure.
    """
    try:
        from pipeline.shared import brand_rules
        r, g, b = brand_rules.accent_rgb(brand)
        color = f"solid brand red (approximately RGB {r},{g},{b})"
    except Exception:
        color = "solid red"
    return (
        f"Add exactly ONE quantity sticker to this product photo and change "
        f"nothing else about the image.\n"
        f"The sticker: a {color} round badge with a scalloped (wavy, "
        f"rosette-like) edge and a thin white outline, roughly 13-17% of the "
        f"image width across, with white bold text on two centered lines -- the "
        f"number {pack_quantity} large on the first line, the word Pack smaller "
        f"on the second. Flat and crisp with NO shadow, so it looks printed "
        f"on the packaging.\n"
        f"Placement: near the TOP-RIGHT corner of the product that is furthest "
        f"up and to the right in the picture, ENTIRELY on that product: every "
        f"part of the badge, including its edge, must sit on the package or "
        f"item itself. No part of it may extend past the product's edge onto "
        f"the background, and none of it may leave the image frame.\n"
        f"It must NOT cover any printed text, number, logo, icon or count on "
        f"any package. If the corner itself has printed text, move the badge "
        f"along the product's top or right edge until it covers none.\n"
        f"Do NOT print the number onto any package's artwork, do not add a "
        f"second badge, and do not change, move, redraw or recolor any "
        f"product."
    )

def _badge_clause(pack_quantity: int, sticker_color: str,
                  placement: str = "overlay") -> str:
    """
    The badge is what makes a representative image honest rather than
    wrong: an image showing three units of a product sold in fifteens,
    with nothing stating the count, misrepresents what is being bought.

    `placement` decides where it goes, and the two are NOT equivalent:

      "overlay"     (default) a flat label lying on top of the finished
                    photo, clear of the product. Unmistakably something
                    we added.
      "on_product"  printed onto the packaging itself.

    "on_product" was the original wording and is kept only so the choice
    can be compared. It asks the model to paint text onto real product
    packaging -- which is the fabricated-printed-text failure this
    project treats as its most serious defect class, and it was reported
    in use as reading like part of the carton artwork. A shopper cannot
    tell an added count from one the manufacturer printed, so that
    version makes a claim about the physical product that is not true.

    the creative team's recorded guidance covers the COLOR (solid red, white
    number, for Northwind); the placement was never hers.
    """
    if placement == "on_product":
        where = (
            "It must look physically attached to the product, resting on or affixed "
            "to the actual packaging rather than floating separately in the "
            "background; it must stay fully inside the product's own visible "
            "outline; and it must cover no real printed packaging text or label. "
        )
    else:
        where = (
            "Place it as a flat label lying ON TOP of the finished photograph, in "
            "the lower-left area of the plain white background. It must read as "
            "something added to the picture afterwards, NOT as part of the product: "
            "it must not touch, overlap or sit on any unit, must not follow the "
            "packaging's own printed style, curvature or perspective, and must not "
            "be shaded, lit or angled to look printed on the carton. Keep it clear "
            "of every unit, with plain white around it, and fully inside the frame with a "
            "clear margin from the edges -- never bleeding off or touching an edge, "
            "because listing pages overlay their own badges near the corners. "
        )
    return (
        f"QUANTITY BADGE -- this image shows fewer units than the pack contains, so it "
        f"MUST state the real count. Add exactly one quantity badge reading exactly "
        f'"{pack_quantity}-Pack" -- the real pack count, never an approximation and '
        f"never the number of units visible in the image. " + where +
        f"Badge styling: {sticker_color}, a plain rectangle with crisp, fully legible "
        f"text. This one badge is the ONLY added text permitted -- no other text, "
        f"logo, watermark, price or marketing claim anywhere in the image. "
    )


def _count_clause(quantity: int, badge_on_main: bool) -> str:
    """What the clean prompt says about where the real count lives.

    It used to say "and let the quantity badge carry the real count" in
    BOTH cases. With `badge_on_main=False` -- which is what the batch
    always asks for -- that image is supposed to carry no count at all:
    the badge is drawn afterwards in Python, off the product, by
    `multipack_composite.draw_quantity_strip`. So the sentence named a
    badge that was not going to be there, three clauses before telling
    the model to add no text, and a real run printed "10-Pack" onto
    every unit of a 3-case arrangement (24377969, 2026-10-07) in the
    shrink-wrap's own style, right beside the product's own real "24
    pack" roundel.

    Removing the invitation is the fix; the explicit prohibition after
    it is the belt, not the braces -- this project has measured
    repeatedly that a negative clause alone does not hold.
    """
    if badge_on_main:
        return " and let the quantity badge carry the real count."
    return (
        f" showing fewer units than the real count is correct here. Do NOT write, "
        f"draw, print or imply the number {quantity} anywhere in this image -- not "
        f"on any unit's packaging, not on a badge, sticker, label, tag or banner, "
        f"and not in the background. The count is added outside this image."
    )


def build_unit_cleanup_prompt(title: str, extras: str = "") -> str:
    """Ask for ONE sellable unit, alone, with nothing else in the frame.

    A catalog hero often shows the unit PLUS a serving-suggestion prop
    -- a loose sachet beside the carton, a single bar in front of the
    box. That is right for a single product shot and wrong the moment
    the photo is tiled: copy it twenty times and the picture claims the
    bundle contains twenty cartons AND twenty loose bars.

    Cropping usually cannot fix it, because the prop overlaps the unit
    (measured on this project's own bar carton: the packet starts inside
    the box's right edge, so a rectangular crop keeps a sliver of it).
    Picking a different catalog photo often cannot either -- all eight
    of that product's photos were either the same pairing, a lifestyle
    shot or a text panel.

    So this is one of the few places a generative edit is the right
    tool, and it is safe BECAUSE it happens once: the cleaned unit is
    saved, looked at by a human, and then copied deterministically. If
    the one image is right, all twenty copies are right, because they
    are copies. That is a completely different risk from asking a model
    to draw twenty units and hoping it counts.

    The prompt is almost entirely a list of things NOT to change. The
    measured behavior of this model on a constrained edit like this is
    good -- the real test on a bar carton kept '100 CALORIES / 3g SUGAR
    / GLUTEN FREE', 'MINI NUT BARS' and the small print '20 - 0.71 OZ
    (20g) BARS  NET WT 14.1 OZ (400g)' exactly -- but it is still a
    redraw, so the result needs a human look before it is used.
    """
    # NAME the thing to remove. Found the hard way: on a water SKU whose
    # photo shows a 24-pack shrink-wrapped case AND one loose bottle, a
    # generic "remove the loose sample" removed the CASE and kept the
    # bottle -- backwards, and the text proof-read passed it, because
    # the bottle's own printing is perfectly correct. It is the wrong
    # OBJECT, not wrong text. The detection step already works out which
    # is which ("a single loose 8 fl oz water bottle standing to the
    # left of the 24-pack shrink-wrapped bundle"), so that sentence is
    # handed over rather than thrown away.
    target = (f"In this photo the thing to remove is: {extras}.\n\n"
              if extras else "")
    return (
        f"The attached photo shows {title}.\n\n"
        + target +
        "Remove everything that is NOT the single sellable unit itself: any "
        "loose sachet, packet, bar, bottle, scoop, serving-suggestion prop or "
        "spilled contents placed beside or in front of it, together with their "
        "shadows. Leave plain pure white in their place. If the photo already "
        "shows nothing but the unit, change nothing at all.\n\n"
        "KEEP THE LARGER, SELLABLE PACK. When the photo shows a case, box, "
        "carton, bundle or shrink-wrapped multipack alongside one loose "
        "individual item, the PACK is the product and the loose item is the "
        "sample. Remove the loose item and keep the pack, never the other way "
        "round.\n\n"
        "Do not change the unit in any way. Its shape, angle, position, size, "
        "colors, lighting, photography and EVERY WORD printed on it must stay "
        "exactly as they are, pixel for pixel wherever possible: the brand "
        "name, the variant name, any count or weight roundel, any nutrition or "
        "claims row, and all of the small print. Do not re-draw, re-letter, "
        "re-spell, re-style or re-lay-out any text. Do not add anything -- no "
        "new props, no reflection, no gradient, no backdrop, no badge, no "
        "text. The ONLY difference from the attached photo is that the extra "
        "loose items and their shadows are gone."
    )


def build_multipack_prompt(
    title: str,
    pack_quantity: int,
    *,
    brand: str = "Northwind",
    small_pack_threshold: int = 6,
    representative_count: int = 3,
    badge_on_main: bool = True,
    badge_placement: str = "overlay",   # overlay | on_product
    stacks_naturally: bool = True,
    reference_asset_note: str = "the attached asset",
) -> MultipackPrompts:
    """
    title: the real product's SKU name (same convention used elsewhere in
        this project -- pull from the live listing/PIM record, not
        invented), describing the SINGLE unit, e.g. "Northwind Desktop
        Stapler with 100% Post Consumer Recycled Content, 20-Sheet
        Capacity, Northwind Included, Black".
    pack_quantity: the real multipack size being generated, e.g. 3, 6, 12.
    brand: drives badge color per the creative team's real guidance -- red for
        Northwind, brand color + white number for anything else.
    small_pack_threshold: below this, show every real unit (staggered/two
        rows); at or above it, switch to a representative count plus a
        badge. Pass `suggest_small_pack_threshold(details)` -- the
        per-product figure -- rather than relying on this default.
    representative_count: how many units to show once the pack is too
        big to show in full. Pass
        `suggest_representative_count(details, pack_quantity=...)`;
        see that function for why it is a small explicit number.
    badge_on_main: True (default) puts the "{N}-Pack" badge on the main
        image itself whenever a representative count is shown, and
        returns no separate rollover prompt. That is a deliberate
        reversal of this module's original split, made 2026-10-06 on
        direct instruction ("mention 'n' pack while generating"), and
        it is the honest arrangement: an image showing three units of a
        product sold in fifteens, with nothing stating the count,
        misrepresents what is being bought. Note the real tension --
        Amazon's own main-image guidance prohibits added text AND
        requires the exact quantity to be shown, and a representative
        count cannot satisfy both. Set False to get the old behavior
        back (a text-free main image plus a separate badged rollover)
        if a listing is ever rejected over the badge.
    stacks_naturally: False for products that don't arrange/stack
        cleanly (a bag of rubber bands, a pad) -- routes straight to the
        representative-count approach even below small_pack_threshold,
        per the author's point in the meeting that these need to be
        tested and can't just default to a forced stack.
    reference_asset_note: how the attached photo is referred to in the
        prompt text -- kept as a parameter only so a future automated
        (non-Copilot-UI) caller can swap in something like "the provided
        reference image" without editing this function's prose.
    """
    title = _strip_existing_pack_count(title)
    small_pack = stacks_naturally and pack_quantity < small_pack_threshold

    sticker_color = (
        "a solid red background with a bold white number"
        if brand.strip().lower() == "northwind"
        else f"a {brand} brand-color background with a bold white number"
    )

    loose_items = (
        "If the reference photo shows small loose sample items (single packets, "
        "contents, etc.) sitting separately in front of or beside the product, do NOT "
        "include those in this image -- show ONLY the packaged unit(s) themselves; "
        "small loose items next to the product rarely render with legible text at this "
        "scale. "
    )
    shadows = (
        "Give every unit a soft, even, minimal contact shadow, consistent in direction "
        "and softness across all units -- no dramatic or directional shadow singling "
        "out any one unit. "
    )
    fidelity = (
        "The product's own real printed branding/text must stay exactly as photographed "
        "and fully legible -- never blurred, simplified, altered, or removed. Do not "
        "alter the product's own real packaging, color, or branding. "
    )

    if small_pack:
        clean = (
            f"Create an e-commerce PDP hero image of a {pack_quantity}-pack of "
            f"{title}, utilizing {reference_asset_note} as the real product "
            f"reference. Show precisely {pack_quantity} real units of the actual "
            f"product -- not one more, not one fewer, and never a duplicate or "
            f"fabricated extra copy -- {_arrangement_clause(pack_quantity)}. "
            f"{loose_items}{_FRAMING_CLAUSE}Plain white background, no lifestyle "
            f"scene, no props, no people. {shadows}{_NO_ADDED_TEXT_CLAUSE}{fidelity}"
            f"{_PROPORTION_CLAUSE}{_SELLABLE_UNIT_CLAUSE}"
        )
        # the creative team's own guidance: a badge shouldn't replace a count that
        # can already be shown clearly, so no rollover variant is needed
        # for a genuinely small pack.
        return MultipackPrompts(clean_hero_prompt=clean, sticker_rollover_prompt=None)

    shown = max(1, min(representative_count, pack_quantity))
    tail = (_badge_clause(pack_quantity, sticker_color, badge_placement)
            if badge_on_main
            else _NO_ADDED_TEXT_CLAUSE)
    clean = (
        f"Create an e-commerce PDP hero image of a {pack_quantity}-pack of "
        f"{title}, utilizing {reference_asset_note} as the real product "
        f"reference. Showing all {pack_quantity} units individually would make each "
        f"one too small to read clearly at this quantity, so show EXACTLY {shown} "
        f"units of the real product -- {_arrangement_clause(shown)} --{_count_clause(pack_quantity, badge_on_main)} Do not show all {pack_quantity} units, "
        f"and do not show just one isolated unit. {loose_items}{_FRAMING_CLAUSE}"
        f"Plain white background, no lifestyle scene, no props, no people. "
        f"{shadows}{fidelity}{_PROPORTION_CLAUSE}{tail}{_SELLABLE_UNIT_CLAUSE}"
    )
    if badge_on_main:
        return MultipackPrompts(clean_hero_prompt=clean, sticker_rollover_prompt=None)
    sticker = (
        f"Using the same representative product arrangement as the clean version "
        f"(exactly {shown} units), add one small quantity sticker/badge that reads "
        f'exactly "{pack_quantity}-Pack" -- the real, accurate pack count, not an '
        f"approximation and not the number of units visible. The badge is an OVERLAY "
        f"laid on top of the photo, in one empty corner, clear of every unit -- it "
        f"must NOT look printed on, attached to, or affixed to any unit's packaging, "
        f"and it must appear exactly ONCE, never repeated on each unit. Told to "
        f"attach it to the packaging, a real run printed it onto every unit in the "
        f"carton's own style, which claims each unit is itself that pack size. Keep "
        f"it fully inside the frame with a clear margin, and off the product's own "
        f"real printed text. Sticker styling: "
        f"{sticker_color}. Do not add any OTHER text, logo, or watermark beyond this "
        f"one sticker and the product's own real printed packaging. This is a "
        f"SECONDARY / rollover image, not the main image."
    )
    return MultipackPrompts(clean_hero_prompt=clean, sticker_rollover_prompt=sticker)


def build_bundle_multipack_prompt(
    product_description: str,
    bundle_quantity: int,
    *,
    unit_pack_size: int | None = None,
    brand: str = "Northwind",
    small_pack_threshold: int = 6,
    representative_count: int = 3,
    badge_on_main: bool = True,
    badge_placement: str = "overlay",   # overlay | on_product
    stacks_naturally: bool = True,
    reference_asset_note: str = "the attached asset",
    unit_is_group: bool = False,
) -> MultipackPrompts:
    """
    A genuinely different scenario from `build_multipack_prompt` above,
    added 2026-09-15 for the real "Multipacks Final recommendations"
    sprint sheet: that function assumes `title` describes a single SELLABLE
    unit and strips any existing "<N>-Pack" phrase before injecting a new
    target count. This sheet's real data is different -- its `ASIN`/
    `Northwind SKU` already refers to a product that is ITSELF already a
    multi-count case (e.g. "True Clear Purified Drinking Water, 8 fl oz
    Mini Bottles, 24-Pack..."), and "Final suggested pack size" is a
    candidate count of how many of THOSE EXISTING CASES to bundle
    together into one new combo listing (i.e. `bundle_quantity=3` on a
    24-count case means 3 cases / 72 bottles total, not 3 loose bottles).

    Stripping the real "24-Pack" phrase here (like the sibling function
    does) would be actively wrong, not just redundant -- it would
    misrepresent the product being bundled. This function deliberately
    keeps `product_description` completely unmodified and explicitly
    tells the model each shown unit must stay the real, complete,
    already-packaged product exactly as photographed, not broken apart
    into loose contents.

    unit_pack_size: the base product's own real current pack size (e.g.
        24), included in the prompt purely for the model's own context
        ("each of these is itself a 24-count case") when known -- purely
        informational, not used for any strip/parse logic.

    `representative_count` / `badge_on_main` behave exactly as they do
    in `build_multipack_prompt` -- see that docstring.

    unit_is_group: the product is sold as a case but NO photo of the case
        exists -- the best catalog photo shows the {unit_pack_size}
        items standing together with no box (2611675: six aerosol cans,
        "6/Carton", no carton shot). The default framing then backfires:
        it says "never the loose contents", so the model drew 2 single
        cans for a 2-pack the customer receives as 12. With this flag
        one unit is the visible GROUP, and the prompt asks for N groups.
    """
    small_pack = stacks_naturally and bundle_quantity < small_pack_threshold
    unit_note = (f" (each one already a real {unit_pack_size}-count case, not a single item)"
                 if unit_pack_size else "")

    sticker_color = (
        "a solid red background with a bold white number"
        if brand.strip().lower() == "northwind"
        else f"a {brand} brand-color background with a bold white number"
    )

    complete_unit = (
        "Each unit shown must be the COMPLETE real product exactly as photographed, "
        "including its own existing packaging -- do not open, break apart, or show "
        "loose contents from inside any unit. "
    )
    loose_items = (
        "If the reference photo shows small loose sample items (single packets, "
        "contents, etc.) sitting separately in front of or beside the product, do NOT "
        "include those in this image -- show ONLY the packaged unit(s) themselves; "
        "small loose items next to the product rarely render with legible text at this "
        "scale. "
    )
    shadows = (
        "Give every unit a soft, even, minimal contact shadow, consistent in direction "
        "and softness across all units -- no dramatic or directional shadow singling "
        "out any one unit. "
    )
    sellable = _SELLABLE_UNIT_CLAUSE
    if unit_is_group and unit_pack_size:
        unit_note = (f" (one sellable unit is a set of {unit_pack_size} items -- there "
                     f"is no outer box or carton)")
        complete_unit = (
            f"IMPORTANT -- WHAT ONE UNIT IS: this product has no outer box or carton "
            f"in its photography -- do NOT invent one. One sellable unit is a GROUP "
            f"of {unit_pack_size} of the item shown in the reference photo (the "
            f"photo may show one item or the whole group). Every 'unit' below "
            f"therefore means one complete group of {unit_pack_size} items standing "
            f"side by side in a tidy cluster, with clear white space between one "
            f"group and the next so "
            f"each group reads as its own separate set -- never one merged grid or "
            f"rows of items. Count the items in every group: each must have exactly "
            f"{unit_pack_size}. Every item must match the reference exactly. ")
        loose_items = ""
        sellable = ""
    fidelity = (
        "The product's own real printed branding/text must stay exactly as photographed "
        "and fully legible -- never blurred, simplified, altered, or removed. Do not "
        "alter any unit's own real packaging, color, or branding. "
    )

    if small_pack:
        clean = (
            f"Create an e-commerce PDP hero image of a bundle of {bundle_quantity} "
            f"separate real units of {product_description}{unit_note}, utilizing "
            f"{reference_asset_note} as the real product reference. {complete_unit}"
            f"Show precisely {bundle_quantity} real units -- not one more, not one "
            f"fewer, and never a duplicate or fabricated extra copy -- "
            f"{_arrangement_clause(bundle_quantity)}. {loose_items}{_FRAMING_CLAUSE}"
            f"Plain white background, no lifestyle scene, no props, no people. "
            f"{shadows}{_NO_ADDED_TEXT_CLAUSE}{fidelity}{_PROPORTION_CLAUSE}{sellable}"
            + (f" In total the image shows {bundle_quantity} groups -- "
               f"{bundle_quantity * unit_pack_size} items." if unit_is_group and unit_pack_size else "")
        )
        return MultipackPrompts(clean_hero_prompt=clean, sticker_rollover_prompt=None)

    shown = max(1, min(representative_count, bundle_quantity))
    tail = (_badge_clause(bundle_quantity, sticker_color, badge_placement)
            if badge_on_main
            else _NO_ADDED_TEXT_CLAUSE)
    clean = (
        f"Create an e-commerce PDP hero image of a bundle of {bundle_quantity} "
        f"separate real units of {product_description}{unit_note}, utilizing "
        f"{reference_asset_note} as the real product reference. {complete_unit}"
        f"Showing all {bundle_quantity} units individually would make each one too "
        f"small to read clearly at this quantity, so show EXACTLY {shown} units -- "
        f"{_arrangement_clause(shown)} --{_count_clause(bundle_quantity, badge_on_main)} Do not show all {bundle_quantity} units, and do not show just one "
        f"isolated unit. {loose_items}{_FRAMING_CLAUSE}Plain white background, no "
        f"lifestyle scene, no props, no people. {shadows}{fidelity}"
        f"{_PROPORTION_CLAUSE}{tail}"
        + (f" In total the image shows {shown} groups -- {shown * unit_pack_size} "
           f"items." if unit_is_group and unit_pack_size else "")
    )
    if badge_on_main:
        return MultipackPrompts(clean_hero_prompt=clean, sticker_rollover_prompt=None)
    sticker = (
        f"Using the same representative arrangement as the clean version (exactly "
        f'{shown} units), add one small quantity sticker/badge that reads exactly '
        f'"{bundle_quantity}-Pack" -- the real, accurate bundle count, not an '
        f"approximation and not the number of units visible. The badge is an OVERLAY "
        f"laid on top of the photo, in one empty corner, clear of every unit -- it "
        f"must NOT look printed on, attached to, or affixed to any unit's packaging, "
        f"and it must appear exactly ONCE, never repeated on each unit. Told to "
        f"attach it to the packaging, a real run printed it onto every unit in the "
        f"carton's own style, which claims each unit is itself that pack size. Keep "
        f"it fully inside the frame with a clear margin, and off the product's own "
        f"real printed text. Sticker styling: {sticker_color}. Do not add "
        f"any OTHER text, logo, or watermark beyond this one sticker and the product's "
        f"own real printed packaging. This is a SECONDARY / rollover image, not the "
        f"main image."
    )
    return MultipackPrompts(clean_hero_prompt=clean, sticker_rollover_prompt=sticker)
