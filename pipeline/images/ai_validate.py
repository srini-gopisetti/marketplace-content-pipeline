"""
Vision-based AI review of generated images, using the Anthropic API
(ANTHROPIC_API_KEY -- already provisioned for amazon_title_generator.py,
no new access needed, unlike anything gated on the pending Azure OpenAI
request).

Complements, not replaces, validate.py's validate_composite_image: that
check only understands OUR OWN pasted-rectangle/shadow compositing
geometry (compute_composite_geometry's output in backend.py) and is
structurally meaningless on an externally-generated image (Copilot,
ChatGPT, whatever a reviewer ran the prompt through) -- there's no
pasted rectangle to inspect. This module works on ANY image regardless
of source, since it's just comparing pixels against a real reference
photo and a plain-language description of what's expected -- the same
kind of review a human has been doing by eye throughout this whole
project's history (see CLAUDE.md's many "zoomed into X and found Y"
sections), just automated as a first pass.

Deliberately NOT a replacement for human review -- see CLAUDE.md's own
repeated finding that a defect can look fine at normal viewing size and
only show up on a tight zoom crop (the scissors pivot-badge case is the
clearest example). This gives a fast, cheap first pass to catch the
obvious stuff and prioritize what a human should zoom into, not a final
verdict.

RE-CONFIRMED 2026-09-21 ON LARGE TEXT, WITH A REFERENCE PHOTO: the branding
limitation below is not limited to tiny engraved badges. A copy of the binder's real
hero photo was edited to read "Stapies" instead of "Northwind" -- a single-letter
misspelling in the product's own large red wordmark, the most prominent text in the
frame -- and reviewed against the unedited photo as the reference, with the expected
brand supplied as ground truth and an explicit "read it character by character"
instruction. The check returned branding_legible=true and "proper Northwind branding,
all printed text matching the reference photo". The unedited control passed
identically, so the two are indistinguishable to it. Treat branding_legible from
review_image() as carrying no information at all, at any text size.

BUT THIS IS FIXABLE, AND IS NOW FIXED -- see review_branding_zoom() at the bottom of
this module. Handed the SAME misbranded pair as zoomed crops -- the product's own
region cropped out of the reference, the image under review split into overlapping
tiles, everything upscaled -- plus an instruction to read both letter by letter and
STATE BOTH READINGS, it caught it exactly: "reference reads 'Northwind', generated reads
'Stapies'. The fourth letter is incorrect". The unedited control passed cleanly, and a
real multipack image was read precisely enough to reproduce an unusual mixed-case
wordmark ("PiCK Me UP PROVISIONS(TM)"). It reports honestly when text is too small
in-scene to read (branding_legible null) instead of guessing -- which it did on a real
lifestyle scene whose branding is a tiny pivot-screw badge. So: use
review_branding_zoom() for any verdict on printed text; review_image()'s own branding
fields remain worthless.

SIZE RATIOS ARE ALSO UNVERIFIABLE (2026-09-21): for a scale-comparison image, three
structurally different framings were tried -- a numeric height ratio, a coarse
"taller/shorter" relationship, and an explicit step-by-step height estimate. On an
image whose true rendered ratio was measured at 1.03 it reported 0.95, 1.15 and
"slightly taller"; on one whose reference object was 3.5x too small it reported 1.14,
0.70 and passed it outright. Confidently wrong on a correct image AND passing a gross
error. _EXTRA_CHECKS["scale"] now instructs it not to judge proportion at all, since a
wrong verdict is worse than none for the one property that image exists to show.

CONFIRMED, NOT HYPOTHETICAL: unit-count/fabrication checks are reliable
(caught a real 2-vs-3-scissors miscount correctly on the first try).
branding_legible / branding_notes is NOT reliable and should never be
trusted on its own -- tested 3 separate ways against a real, KNOWN-BAD
image (a scissors pivot badge that generated as illegible abstract
squiggles, confirmed by direct human zoom-in): (1) the full reference +
full generated image, (2) a wide zoomed crop of both, (3) a tight crop
of just the badge with an explicit "read it letter by letter"
instruction. ALL THREE confidently reported "Northwind" / branding_
legible=true for the generated image regardless -- the model appears to
pattern-match "a round badge exists in roughly the right place/shape"
rather than actually reading the printed characters, and doesn't
improve with a tighter crop or a more explicit instruction the way this
project's own manual zoom-in review does. Any caller surfacing this
field to a human MUST caveat it clearly (see app.py's Review Queue) --
do not present it as equivalent-confidence to the count/fabrication
fields, and do not skip a real visual zoom-in on branding just because
this field said "legible".
"""
from __future__ import annotations

import base64
import io
import json
import os
import re

import anthropic
from PIL import Image

from pipeline.shared import claude_call

# Which model does the checking -- one per pass, both defaulting to
# Sonnet. MEASURED, and the measurement changed the answer twice
# (test_validation_model.py, 2026-09-21):
#
#   Haiku 4.5 first looked like a free 3x saving: it got all four
#   whole-image fixtures right, three runs in a row. A FOURTH run missed
#   one -- a removed measurement on a dimensions image reported as fine.
#   Three clean runs were not evidence of reliability, they were a small
#   sample. For an unattended batch, where nobody re-checks, a validator
#   that misses a real defect roughly one run in four is not usable.
#
#   On the zoomed text pass Haiku failed the one that matters every
#   time: handed a real image whose pivot badge renders as an abstract
#   mark instead of "Northwind", it reported the text "clearly visible ...
#   identical in spelling, case, typeface, weight and color". A
#   confident false pass on the exact defect the pass exists to find.
#   Sonnet caught it.
#
# So the saving from a cheaper model is zero, and the real savings stay
# the structural ones: the zoomed pass only runs on regenerated pixels,
# and not at all once the whole-image check has already failed.
#
# Both stay overridable per pass -- but re-run test_validation_model.py
# several times before trusting a change, not once.
MODEL_CHECK = os.environ.get("VALIDATION_MODEL_CHECK",
                             os.environ.get("VALIDATION_MODEL", "claude-sonnet-5-5"))
MODEL_TEXT = os.environ.get("VALIDATION_MODEL_TEXT",
                            os.environ.get("VALIDATION_MODEL", "claude-sonnet-5-5"))
MODEL = MODEL_CHECK          # back-compat for anything reading MODEL

MODEL_RATES = {                 # $ per million tokens (input, output)
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


# Token counts MEASURED from what the API itself reported on four real
# images (2026-10-06), not assumed. They barely vary -- check 4,497-4,508
# in / 194-268 out, zoom 8,473-8,520 in / 178-226 out -- because every
# image is resized to the same 1,568px cap before sending and the
# checklists are fixed-length, so this is a stable figure rather than a
# sample mean with a wide spread.
#
# The previous constants (6,500 / 12,500 in, 450 out) were a guess made
# before any call was instrumented, and they overstated the real cost by
# about 55%. If a checklist is lengthened materially, re-measure rather
# than scaling these.
_CHECK_TOKENS_IN, _ZOOM_TOKENS_IN, _TOKENS_OUT = 4_500, 8_500, 230


def cost_per_image(model: str | None = None) -> tuple[float, float]:
    """(whole-image check, zoomed text check) in dollars, for the models
    actually in use -- each pass priced with its own model. Derived from
    measured token counts rather than hard-coded, so changing a model
    reprices every estimate instead of silently leaving them wrong."""
    def one(m: str, tokens_in: int) -> float:
        rate_in, rate_out = MODEL_RATES.get(claude_call.model(m), MODEL_RATES["claude-sonnet-5-5"])
        return round((tokens_in * rate_in + _TOKENS_OUT * rate_out) / 1e6, 4)

    return one(model or MODEL_CHECK, _CHECK_TOKENS_IN), one(model or MODEL_TEXT, _ZOOM_TOKENS_IN)


# The API rejects any single base64 image over 10 MB, and it downscales
# anything longer than ~1568px on its long edge before looking at it
# anyway. Sending a full-resolution hero photo therefore achieved
# nothing except failure: a real batch produced 240 rows of
# "image exceeds 10 MB maximum: 14215460 bytes" -- every product whose
# photo is large, which is most of the good ones. Resizing to the size
# the model actually sees costs no accuracy and makes each call faster.
MAX_EDGE = 1568
JPEG_QUALITY = 88


def _image_to_block(image: Image.Image) -> dict:
    image = image.convert("RGB")
    long_edge = max(image.size)
    if long_edge > MAX_EDGE:
        f = MAX_EDGE / long_edge
        image = image.resize((max(1, int(image.width * f)), max(1, int(image.height * f))),
                             Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=JPEG_QUALITY)
    data = buf.getvalue()
    if len(data) > 9_000_000:          # belt and braces; shouldn't trigger at 1568px
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=60)
        data = buf.getvalue()
    b64 = base64.standard_b64encode(data).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}


def _extract_json(text: str) -> dict:
    """The JSON object in a reply. Strict first, so a well-formed reply is
    never touched. Then two measured failure shapes (2026-11-02, 4 of 143
    photo checks): the object followed by more text or a second object
    ("Extra data"), and an unescaped inch mark inside a string (2" rings),
    repaired with the same helper the copy generator uses."""
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in LLM response: {text!r}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as first:
        start = text.index("{")
        try:
            return json.JSONDecoder().raw_decode(text[start:])[0]
        except json.JSONDecodeError:
            pass
        try:
            from pipeline.copy.amazon_title_generator import _repair_inner_quotes
            fixed = _repair_inner_quotes(text[start:])
            return json.JSONDecoder().raw_decode(fixed)[0]
        except Exception:
            raise first


_SYSTEM_PROMPT = """You are a meticulous quality-control reviewer for e-commerce product \
images. You are shown a GENERATED image (produced by an AI image model, either editing a real \
reference photo or generating a new scene around it), and -- WHEN AVAILABLE -- a REFERENCE photo \
of the real, unedited product. Your job is to catch real, specific defects a shopper or \
compliance reviewer would care about -- not to comment on artistic style or composition \
preferences.

Check specifically for:
1. UNIT COUNT: if an expected count is given, count the actual number of distinct product units \
visible in the generated image. Be precise -- overlapping/staggered units must each be counted \
individually. Does NOT need a reference photo.
2. BRANDING/TEXT FIDELITY: ONLY if a REFERENCE photo is provided -- any real printed logo, brand \
name, model number, or text visible on the reference product must be reproduced legibly in the \
generated image, not blurred, replaced with an abstract mark, or altered. Zoom your attention \
specifically to small printed details (badges, screws, labels) since these are the most likely to \
be lost. If NO reference photo is provided, there is nothing real to compare against -- set \
branding_legible to null and leave branding_notes empty rather than guessing.
3. FABRICATION: flag any hallucinated content not asked for -- extra/duplicate products, people, \
furniture, logos/watermarks that don't exist on the real product, garbled invented text. Does NOT \
need a reference photo -- fabricated content is usually obvious from the generated image alone \
(e.g. a second product, a person, nonsense text).
4. COLOR/MATERIAL FIDELITY: ONLY if a REFERENCE photo is provided -- the product's real color and \
material should match the reference. If NO reference photo is provided, set color_material_correct \
to null rather than guessing.

When REAL FACTS are supplied (expected measurements, expected feature list, and so
on), treat them as ground truth: the image must agree with them, never the other way
round. Report every disagreement -- do not smooth one over because the image "looks
reasonable".

One exception: "full product name" is there to tell you WHICH product this is. Do NOT
check it against the product's own printed packaging, and do NOT use a difference
between the two to conclude the wrong product is shown. Real packaging routinely
describes a product in different words than its catalog name -- a binder whose
catalog name says "D-Ring" really is sold in a box printed "3-Ring View Binder" --
so any such difference is a known catalog quirk, not a defect, however it is
phrased. Only report printed text that is misspelled, garbled, or contradicts the
REFERENCE PHOTO of the same product.

Respond with ONLY a JSON object, no other text, in this exact shape. Set a field to
null when it does not apply to the image type you were asked to check, and use [] for
a list with nothing to report:
{
  "unit_count_detected": <integer or null if not applicable>,
  "unit_count_correct": <true|false|null>,
  "branding_legible": <true|false|null>,
  "branding_notes": "<specific description of any branding/text issue, or empty string>",
  "fabrication_issues": ["<specific issue>", ...],
  "color_material_correct": <true|false|null>,
  "expected_values_present": <true|false|null>,
  "missing_values": ["<name of an expected value or feature absent from the image>", ...],
  "incorrect_values": ["<name>: expected X, image shows Y", ...],
  "arrows_correct": <true|false|null>,
  "arrow_notes": "<what is wrong with any arrow's direction, extent or placement, or empty string>",
  "label_text_legible": <true|false|null>,
  "label_text_notes": "<what is wrong with the overlay text, or empty string>",
  "overall_passed": <true|false>,
  "summary": "<one or two sentence plain-language summary>"
}"""


# Image-type-specific checks. The default (multipack/lifestyle) review is
# built around unit COUNT and fabricated content, which is simply the
# wrong question for an infographic overlay -- a dimensions image has one
# product in it by definition, so "is the count right" tells you nothing,
# while "do the arrows measure the axes they claim to" is the thing that
# actually goes wrong. Added 2026-09-18 after the generic wording was
# (correctly) pointed out as being reused unchanged for all three.
_EXTRA_CHECKS = {
    "dimensions": (
        "This is a DIMENSIONS infographic. Work through these four checks in order and "
        "report each one separately -- do not collapse them into one verdict.\n"
        "\n"
        "1. COMPLETENESS -- is every expected measurement actually shown? The real "
        "measurements are listed under REAL FACTS above. For EACH one, find it in the "
        "image or report it as missing by name in `missing_values` (e.g. \"width\"). "
        "Also flag the reverse: an arrow drawn with no label, or a label with no arrow.\n"
        "\n"
        "2. NUMBER CORRECTNESS -- read every number in the image character by character "
        "and compare it against the expected value for that axis. A digit, decimal point "
        "or unit that differs (7.5 vs 7.6, \"in\" vs \"cm\") is a real error: list it in "
        "`incorrect_values` as \"<name>: expected X, image shows Y\". Any number that is "
        "not one of the expected measurements at all is also an error -- report it.\n"
        "\n"
        "3. ARROWS -- judge BOTH direction and position, and set `arrows_correct`:\n"
        "   - DIRECTION: each arrow must run along the axis it measures. A height value "
        "belongs on a vertical arrow, a width/length value on a horizontal one. Two "
        "different measurements stacked end-to-end along the SAME line is a serious "
        "error -- it implies a product far larger than it really is. Say so explicitly.\n"
        "   - EXTENT: each arrow should span the product's full extent on that axis, "
        "starting and ending at its real edges -- not stopping short, not overshooting "
        "into empty space.\n"
        "   - PLACEMENT: arrows and their labels should sit clear of the product and of "
        "each other, not overlapping the product, running off the edge of the image, or "
        "colliding with another label.\n"
        "   Describe anything wrong in `arrow_notes`, naming which measurement.\n"
        "\n"
        "4. LABEL LEGIBILITY -- set `label_text_legible` and describe any problem in "
        "`label_text_notes`. Judge only the OVERLAY text (the measurement labels added "
        "on top of the photo), not printed packaging text. Report it as not legible if "
        "text is cut off at the image edge, too small to read at normal viewing size, "
        "low-contrast against what's behind it, overlapped by another element, or "
        "rendered as garbled or nonsense characters.\n"
        "\n"
        "Unit count is NOT relevant here -- leave those fields null."
    ),
    "features": (
        "This is a FEATURES callout image. Work through these checks and report each "
        "separately -- do not collapse them into one verdict.\n"
        "\n"
        "1. COMPLETENESS -- the expected feature list is under REAL FACTS above. For EACH "
        "expected feature, find its callout in the image or name it in `missing_values`.\n"
        "\n"
        "2. CAPTION FIDELITY -- read each caption and compare it against the expected "
        "feature it corresponds to. A caption that states a different number, capacity, "
        "material or claim than the spec is an error: list it in `incorrect_values` as "
        "\"expected X, image shows Y\". A caption describing something that is not in the "
        "expected list at all is invented -- report it in `fabrication_issues`.\n"
        "\n"
        "3. POINTER ACCURACY -- each callout line or marker must point at the part of the "
        "product its own caption describes. A caption about a handle pointing at a blade "
        "is the key failure. Judge each callout separately, name the ones that are wrong, "
        "and put that in `arrow_notes` with `arrows_correct` set accordingly. Also flag "
        "callout text or lines that collide with each other or obscure the product.\n"
        "\n"
        "4. PRODUCT COLOR AND TYPE -- compare the product shown against the expected "
        "color and product type under REAL FACTS, and against the reference photo if one "
        "is supplied. A different color, finish, material or a different kind of product "
        "entirely is a serious error: set `color_material_correct` false and say exactly "
        "what differs.\n"
        "\n"
        "5. LEGIBILITY -- set `label_text_legible` and `label_text_notes` for the CALLOUT "
        "text specifically (not printed packaging text). Cut off at the image edge, too "
        "small to read at normal viewing size, low-contrast against what is behind it, "
        "overlapped by another element, or rendered as garbled characters all count as "
        "not legible.\n"
        "\n"
        "Unit count is NOT relevant here -- leave those fields null."
    ),
    "lifestyle": (
        "This is a LIFESTYLE image (a background-scene or in-use shot). Staged props and "
        "a real setting are the POINT of this image, NOT defects -- do NOT report desk "
        "items, stationery, plants, furniture, surfaces or similar staging as "
        "'fabricated' or 'extra' content. Unit count is also NOT relevant: one product in "
        "a scene is correct. Leave the unit-count fields null.\n"
        "What genuinely matters here:\n"
        "- PRODUCT FIDELITY: the product itself must match the reference photo in shape, "
        "color, material and proportion, and must not be duplicated -- a SECOND copy of "
        "the product in the scene IS a real defect, unlike ordinary props.\n"
        "- PHYSICAL PLAUSIBILITY: flag a product that floats, is impossibly balanced, is "
        "cut off oddly, or whose scale against nearby objects is clearly wrong.\n"
        "- PEOPLE AND HANDS: flag any person, hand or body part if one appears.\n"
        "- FABRICATED TEXT/BRANDING on PROPS: flag invented logos, watermarks, or garbled "
        "text on props or surfaces -- but NOT the mere presence of props.\n"
        "- RENDER QUALITY: flag props that are blurred, ghosted, duplicated or "
        "half-rendered while the rest of the frame is sharp.\n"
        "\n"
        "THE PRODUCT'S OWN BRANDING IS THE MOST IMPORTANT CHECK HERE and needs the "
        "reference photo. The product in this scene is meant to be the SAME product as "
        "the reference photo, so its printed branding must survive unchanged. Compare "
        "them directly and report each of these:\n"
        "  a. BRAND NAME SPELLING -- read the brand name on the product in the generated "
        "image character by character and compare it against the reference photo and the "
        "expected brand under REAL FACTS. A misspelling, a dropped or added letter, "
        "invented words, or nonsense lettering is a SERIOUS defect: put it in "
        "`incorrect_values` as \"brand: expected X, image shows Y\" and set "
        "`branding_legible` false.\n"
        "  b. OTHER PRINTED TEXT -- any other real text on the product (model name, "
        "capacity, size) must match the reference, not be invented or altered.\n"
        "  c. FONT AND STYLE -- the lettering's typeface, weight, case and layout should "
        "look like the reference photo's, not a different font or a different "
        "arrangement of the same words.\n"
        "  d. LEGIBILITY -- if the product's printed text is blurred, smeared, or too "
        "soft to read when the rest of the product is sharp, report that too.\n"
        "  f. NOTHING CUT OFF -- printed text must be WHOLE. Report any word, logo or claim "
        "sliced by the edge of the frame, cropped by the product being partly out of "
        "shot, or hidden behind a prop so only part of it reads. A fragment counts even "
        "when the visible part is legible.\n"
        "  e. COLOR AND MATERIAL -- the product's color, finish and material must match "
        "the reference photo and the expected color under REAL FACTS. Set "
        "`color_material_correct` accordingly and say exactly what differs.\n"
        "Put a plain description of any branding problem in `branding_notes`. If no "
        "reference photo was supplied, leave `branding_legible` and "
        "`color_material_correct` null rather than guessing."
    ),
    "multipack": (
        "This is a MULTIPACK hero image: several units of the SAME product arranged "
        "together on a plain white background, for an Amazon main image. Report each "
        "check separately.\n"
        "\n"
        "1. UNIT COUNT -- count the distinct units carefully, including ones partly "
        "hidden behind others, and set `unit_count_detected`. Compare against the "
        "expected count. This is the single most important check: a multipack main "
        "image must show the exact quantity the customer receives.\n"
        "\n"
        "2. EVERY UNIT IS THE SAME PRODUCT -- all units must be the same product as the "
        "reference photo, in the same color and material. A unit that differs in color, "
        "shape, size or design from the others, or from the reference, is a serious "
        "defect: describe it in `fabrication_issues` and set `color_material_correct` "
        "false. Note that a genuine multipack of assorted colors is possible -- REAL "
        "FACTS will say so if the product's own color is described that way.\n"
        "\n"
        "3. BRANDING ON EVERY UNIT -- the printed branding must be present and correct "
        "on each unit where it would really be visible, not just on the front one. "
        "Report a unit whose branding is missing, garbled or different from the others. "
        "These units are deliberately STAGGERED, one in front of another, so a unit "
        "further back will normally have part of its branding covered by the unit in "
        "front of it. That is the intended composition and is NOT a defect -- judge a "
        "rear unit only on the part of it you can actually see.\n"
        "\n"
        "4. BACKGROUND AND EXTRAS -- the background must be plain white with no props, "
        "no scene, no shadowbox, and no added text, badges, banners or quantity "
        "stickers unless REAL FACTS says a quantity sticker is expected. If a sticker IS "
        "expected, its number must match the expected count exactly; report a wrong "
        "number in `incorrect_values`.\n"
        "\n"
        "5. LEGIBILITY -- set `label_text_legible` and `label_text_notes` for any added "
        "sticker or badge text (not the product's own printed branding).\n"
        "\n"
        "\n"
        "6. NOTHING CUT OFF BY THE FRAME -- on the FRONTMOST, least obscured unit, the "
        "printed text must be WHOLE. Report any word, logo or claim that runs off the "
        "edge of the image or is sliced by the frame. A phrase that reads as a fragment "
        "('NEW LOOK, SAME GREAT' with the rest missing, a brand name with its last "
        "letters gone) counts even when what IS visible is perfectly legible. Put it in "
        "`incorrect_values` as \"cut off: <what>\". Text on a rear unit that is simply "
        "covered by the unit standing in front of it is NOT cut off -- see check 3.\n"        "\n"
        "Leave the arrow fields null -- there are no measurement arrows here.\n"
    ),
    "scale": (
        "This is a SIZE-COMPARISON image: the real product shown beside a familiar "
        "reference object so a shopper can judge its size.\n"
        "\n"
        "DO NOT JUDGE THE SIZE RATIO. Leave any opinion about relative heights out of "
        "your answer entirely -- do not report one in `incorrect_values`, `arrow_notes` "
        "or the summary. This is not a stylistic instruction: judging it was tried three "
        "different ways (a numeric ratio, a coarse \"taller / shorter\" relationship, and "
        "an explicit step-by-step height estimate) and all three were unreliable on real "
        "images whose true ratio had been measured -- confidently wrong on a "
        "known-CORRECT image, and passing an image whose reference object was 3.5x too "
        "small. A wrong verdict here is worse than none, because proportion is the one "
        "thing a reviewer would trust this image for. A human checks it by eye.\n"
        "\n"
        "Check these instead -- all things visible without estimating proportions:\n"
        "\n"
        "1. THE REFERENCE OBJECT IS THE RIGHT ONE -- it must be the object named under "
        "REAL FACTS, not a different one, and drawn in the right orientation for its own "
        "real dimensions (a sheet of US letter paper is taller than it is wide; a square "
        "or landscape rectangle would be wrong).\n"
        "\n"
        "2. LABELING -- the reference object must be clearly identified with its real "
        "size. Any measurement printed anywhere on the image must match the expected "
        "values under REAL FACTS; report a MISMATCH in `incorrect_values`. Do NOT report "
        "the product's own measurements as missing -- this image type is not required to "
        "print them.\n"
        "\n"
        "3. THE PRODUCT IS THE RIGHT PRODUCT -- compare it against the reference photo if "
        "one is supplied, and against the expected color and product type under REAL "
        "FACTS. Set `color_material_correct` accordingly.\n"
        "\n"
        "4. LEGIBILITY -- set `label_text_legible` and `label_text_notes` for the overlay "
        "text (the title and the reference object's caption).\n"
        "\n"
        "Set `arrows_correct` to reflect check 1 only. Unit count is NOT relevant -- "
        "leave those null.\n"
    ),
}


def checks_for_image_type(image_type: str) -> str | None:
    """Maps this app's real image_type strings (e.g. "4_dimensions_ai",
    "5_features", "7_scale_comparison_ai") onto the specific checklist
    above; None for anything else, which gets the default count/
    fabrication review."""
    t = (image_type or "").lower()
    if "pack" in t or "multipack" in t or "bundle" in t:
        return _EXTRA_CHECKS["multipack"]
    if "dimension" in t:
        return _EXTRA_CHECKS["dimensions"]
    if "feature" in t:
        return _EXTRA_CHECKS["features"]
    if "scale" in t:
        return _EXTRA_CHECKS["scale"]
    # Lifestyle images were falling through to the default multipack-style
    # review, which is actively wrong for them -- confirmed on a real
    # review of an in-use scissors image that reported "Unit count:
    # detected 1" (meaningless: one product in a scene is correct) and
    # flagged the staged craft props as "extra props not part of the
    # product listing", i.e. reported the entire point of the image as a
    # defect.
    if "background" in t or "in_use" in t or "in-use" in t or "lifestyle" in t:
        return _EXTRA_CHECKS["lifestyle"]
    return None


def review_image(
    reference_image: Image.Image | None,
    generated_image: Image.Image,
    *,
    product_title: str,
    expected_count: int | None = None,
    extra_checks: str | None = None,
    expected_facts: dict | None = None,
    model: str | None = None,
) -> dict:
    """
    Returns a dict matching the schema in _SYSTEM_PROMPT, suitable for
    storing directly in a review.GenerationRecord's ai_review field.

    `expected_facts` is ground truth for the image -- the real
    measurements for a dimensions overlay, the real feature list for a
    features overlay. Supplying it is what turns "does this look
    plausible" into a real comparison: before it existed the dimensions
    checklist told the model to compare each number against "the real
    measurements given" while never actually giving them.
    Raises on a malformed/missing LLM response rather than silently
    returning a fabricated "looks fine" result -- an AI reviewer that
    fails open on its own errors would be worse than no reviewer.

    `reference_image` may be `None` -- confirmed via direct user
    feedback that offering NO check at all just because a local
    reference photo hasn't been onboarded yet (e.g. a multipack row
    resolved only via Keepa/ProductHub TITLE, no photo yet) was worse than
    offering a real, honestly-scoped PARTIAL check: unit count and
    fabrication are both genuinely judgeable from the generated image
    alone and still run for real in this mode; branding-fidelity and
    color/material-fidelity (which need a real photo to compare
    against) come back `null` rather than a guess -- never silently
    upgraded to a fabricated true/false just because a reference wasn't
    available.
    """
    user_text = f"Product: {product_title}\n"
    if expected_count is not None:
        user_text += f"Expected unit count in the generated image: {expected_count}\n"
    if expected_facts:
        # Ground truth the image is checked AGAINST. Without this the
        # dimensions checklist's "compare against the expected value"
        # instruction had nothing to compare to -- it asked the model to
        # verify numbers it was never shown, which can only ever produce
        # a guess dressed up as a verdict.
        user_text += "\nREAL FACTS (ground truth -- the image must match these):\n"
        for k, v in expected_facts.items():
            if isinstance(v, (list, tuple)):
                user_text += f"- {k}:\n"
                for item in v:
                    user_text += f"    * {item}\n"
            else:
                user_text += f"- {k}: {v}\n"
    if extra_checks:
        user_text += f"\n{extra_checks}\n\n"

    content: list[dict]
    if reference_image is not None:
        user_text += "The REFERENCE photo and GENERATED image follow."
        content = [
            {"type": "text", "text": user_text},
            {"type": "text", "text": "REFERENCE photo:"},
            _image_to_block(reference_image),
            {"type": "text", "text": "GENERATED image:"},
            _image_to_block(generated_image),
        ]
    else:
        user_text += (
            "No reference photo is available for this product -- only check what's genuinely "
            "judgeable from the generated image alone (unit count, fabrication); leave the "
            "branding and color/material fields null rather than guessing.\n"
            "The GENERATED image follows."
        )
        content = [
            {"type": "text", "text": user_text},
            {"type": "text", "text": "GENERATED image:"},
            _image_to_block(generated_image),
        ]

    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_CHECK,
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    return _extract_json(response.content[0].text)


_BRANDING_ZOOM_PROMPT = """You are proof-reading the printed text on a product photo, the way a \
pre-press checker would. You are shown ONE reference crop -- a zoomed-in view of the REAL \
product, photographed -- followed by several zoomed-in TILES covering the image under review.

Your only job is the product's own printed text: brand name, model name, printed claims, and the \
typeface/color they are set in. Ignore scene props, backgrounds, and anything not printed on the \
product itself.

Do this in order:
1. Read the brand wordmark in the REFERENCE crop letter by letter.
2. Find the product in the tiles and read its brand wordmark letter by letter. Tiles overlap, so \
the same text may appear more than once; that is not a defect.
3. Compare the two readings character by character, and against the expected brand under REAL \
FACTS if one is given. State BOTH readings explicitly in branding_notes, in the form \
"reference reads 'X', generated reads 'Y'".
4. Compare the lettering's typeface, weight, case and color against the reference.
5. Read any other printed text on the product the same way.

A single differing character is a failure. So is text that is garbled, smeared, or too soft to \
read while the rest of the product is sharp. Set branding_legible false and list the specific \
difference in incorrect_values as "brand name: expected 'X', image shows 'Y'".

Do NOT judge whether text is CUT OFF or INCOMPLETE, and never report a missing letter or word on \
that basis. Each tile is a CROP, so you are not being shown where the real image ends, and text \
can run off a tile for three reasons you cannot tell apart from inside it: the tile cut it, the \
whole image cut it, or another unit of the same product is standing in front of it. Several units \
are deliberately staggered so the ones behind are partly hidden, which is the arrangement that was \
asked for -- a back panel reading "PLASTIC FORK" because the unit in front hides the final S is \
correct. Report only what you can read as WRONG, never as missing. A separate check sees the whole \
frame and judges cropping there.

Compare the GENERATED text against the REFERENCE PHOTO only. Do NOT compare the product's \
printed packaging copy against the product's catalog name and do NOT report a difference \
between the two -- real packaging routinely describes a product in different words than its \
catalog name (a binder whose catalog name says "D-Ring" really is sold in a box printed \
"3-Ring View Binder"). If the same words appear on both the reference and the generated image, \
that is a PASS however the catalog describes the product.

If the product's text genuinely is not visible in any tile, say so in branding_notes and set \
branding_legible to null rather than guessing.

Respond with ONLY a JSON object, no other text:
{
  "branding_legible": <true|false|null>,
  "branding_notes": "<both readings, plus any typeface/color difference>",
  "incorrect_values": ["<specific difference>", ...],
  "font_matches_reference": <true|false|null>,
  "overall_passed": <true|false>,
  "summary": "<one sentence>"
}"""


def _product_crop(image: Image.Image, margin: float = 0.06) -> Image.Image:
    """The product's own region, so the zoom spends its pixels on the
    thing being proof-read rather than on background. Falls back to the
    whole frame when segmentation isn't available or doesn't find
    anything -- this is an optimisation, not a correctness requirement."""
    try:
        import numpy as np

        from pipeline.images.mask import generate_product_mask
        m = np.asarray(generate_product_mask(image).convert("L")) > 127
        ys, xs = np.where(m)
        if len(xs) < 50:
            return image
        pad_x = int((xs.max() - xs.min()) * margin)
        pad_y = int((ys.max() - ys.min()) * margin)
        return image.crop((
            max(0, int(xs.min()) - pad_x), max(0, int(ys.min()) - pad_y),
            min(image.width, int(xs.max()) + pad_x), min(image.height, int(ys.max()) + pad_y),
        ))
    except Exception:
        return image


def _zoom(image: Image.Image, min_long_side: int = 1400, cap: int = 1900) -> Image.Image:
    """Upscale a small crop so fine lettering is actually resolvable, and
    cap a huge one so the request stays a sensible size."""
    long_side = max(image.width, image.height)
    if long_side < min_long_side:
        f = min_long_side / long_side
        image = image.resize((int(image.width * f), int(image.height * f)), Image.LANCZOS)
    long_side = max(image.width, image.height)
    if long_side > cap:
        f = cap / long_side
        image = image.resize((int(image.width * f), int(image.height * f)), Image.LANCZOS)
    return image


def _overlapping_tiles(image: Image.Image, grid: int = 2, overlap: float = 0.18) -> list[Image.Image]:
    """Zoomed tiles covering the whole image, overlapping so text sitting
    on a tile boundary is still wholly visible in a neighbouring tile."""
    w, h = image.size
    tw, th = w / grid, h / grid
    ox, oy = tw * overlap, th * overlap
    tiles = []
    for r in range(grid):
        for c in range(grid):
            box = (max(0, int(c * tw - ox)), max(0, int(r * th - oy)),
                   min(w, int((c + 1) * tw + ox)), min(h, int((r + 1) * th + oy)))
            tiles.append(_zoom(image.crop(box)))
    return tiles


def review_branding_zoom(
    reference_image: Image.Image,
    generated_image: Image.Image,
    *,
    product_title: str = "",
    expected_brand: str | None = None,
    model: str | None = None,
) -> dict:
    """
    A SECOND pass that proof-reads the product's printed text at zoom.

    This exists because the whole-image check provably cannot do it. A
    copy of a real hero photo edited to read "Stapies" instead of
    "Northwind" -- in the product's own large red wordmark, with the
    correct photo supplied as the reference -- came back "proper Northwind
    branding" from the normal check, identically to the unedited
    control. Handed the SAME pair as tight zoomed crops with an explicit
    "read it letter by letter and state both readings" instruction, it
    caught it exactly: "reference reads 'Northwind', generated reads
    'Stapies'. The fourth letter is incorrect". The difference is the
    zoom and the forced read-aloud, not the model.

    So: crop the product region from the reference, tile the generated
    image, upscale everything, and ask for both readings explicitly.
    Costs one extra API call on top of the normal review.
    """
    ref_crop = _zoom(_product_crop(reference_image))
    tiles = _overlapping_tiles(generated_image)

    user_text = f"Product: {product_title}\n"
    if expected_brand:
        # The catalog brand is who SELLS the product, which is not the
        # same as what is printed on it. A Northwind-brand record book has
        # only "Record / 3 column" on its cover, and stating the brand as
        # a flat fact made the check report the generated image as
        # missing branding that the real product never had. The reference
        # photo is the authority on what is printed; this is only ever a
        # spelling guide for text that is genuinely there.
        user_text += (
            f"\nREAL FACTS:\n- brand name: {expected_brand}. This is the selling brand, "
            f"NOT necessarily printed on the product. Judge only against the REFERENCE "
            f"crop: if the reference shows no brand name on the product, the generated "
            f"image showing none is CORRECT — do not report it as missing. Use this "
            f"spelling only to check brand text that the reference actually shows.\n"
        )
    content: list[dict] = [
        {"type": "text", "text": user_text},
        {"type": "text", "text": "REFERENCE crop (the real product, zoomed in):"},
        _image_to_block(ref_crop),
    ]
    for i, t in enumerate(tiles, 1):
        content.append({"type": "text", "text": f"TILE {i} of the image under review:"})
        content.append(_image_to_block(t))

    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=1024, system=_BRANDING_ZOOM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    return _extract_json(response.content[0].text)


_PICK_REFERENCE_PROMPT = """You are choosing which of several catalog images is the best \
REFERENCE PHOTOGRAPH of a product -- the one a designer would use to build a clean pack shot from.

You want a plain photograph of the product itself (or its retail package) against a plain \
background, with the product occupying most of the frame.

Reject, and never choose:
- marketing graphics: large headline text, callout captions, feature claims, price or count \
  banners, arrows or annotations laid over the image
- lifestyle or in-use shots: hands, people, desks, props, or the product being used
- close-up detail crops that show only part of the product
- comparison charts, swatch grids or anything with multiple labeled variants

A photograph of the product's retail BOX or package on a plain background IS acceptable and is \
often the right choice, as long as the box is photographed rather than illustrated.

If several qualify, prefer the one where the product is largest and most completely visible.
If NONE qualify -- every image is a graphic, a lifestyle shot or a crop -- say so honestly \
rather than picking the least bad one.

Respond with ONLY a JSON object:
{
  "best_index": <0-based index of the chosen image, or null if none qualify>,
  "reason": "<one sentence on why that one>",
  "rejected": {"<index>": "<short reason>", ...},
  "any_usable": <true|false>
}"""


_PICK_PACK_PROMPT = """You are choosing which of several catalog images shows the \
SELLABLE UNIT of a product -- the thing a customer receives when they buy ONE of it.

This image will be COPIED N times to build a multipack picture, so it has to show one \
complete unit as it actually ships. If the product ships as a carton of 6 cans, one unit \
is the CARTON OF 6, not one can. If it ships as a case of 3 bottles, one unit is the \
THREE BOTTLES TOGETHER.

Prefer, in this order:
1. the retail carton, box or case, photographed on a plain background -- ideally with its \
   contents visible beside or in front of it
2. the complete group of units that make up one case pack, photographed together
3. a single unit, ONLY if the product genuinely ships as a single item

This is the opposite of choosing a hero shot. A clean, large photograph of ONE can is the \
WRONG answer for a product sold as a carton of six, however good the photograph is -- \
copying it would tell a shopper they are getting 6 cans when they are getting 36.

A modest caption on an otherwise real photograph ("Case Pack = 3", "6 Pack", "10 oz. \
Cans") is ACCEPTABLE here if that image is the only one showing the true unit -- say so in \
`caption_text` so a human can decide whether to clean it off. Still reject images that are \
mostly text or branding: satisfaction-guarantee panels, feature-callout graphics, \
dispenser/accessory comparison charts, and shots of the product's BACK or side showing \
only small print.

Respond with ONLY a JSON object:
{
  "best_index": <0-based index, or null if none show the sellable unit>,
  "units_in_chosen_image": <how many individual items you can see in it, or null>,
  "shows_outer_package": <true|false -- is a carton/box/case visible>,
  "caption_text": "<any text laid over that image, or empty>",
  "reason": "<one sentence>",
  "rejected": {"<index>": "<short reason>", ...},
  "any_usable": <true|false>
}"""


def choose_stamp_corner(image: Image.Image, quantity: int,
                        model: str | None = None) -> dict:
    """Which corner a pack-count stamp can sit in without covering
    anything that matters. Returns {"corner", "reason", "unsafe"}.

    Exists because the deterministic chooser provably cannot tell. It
    picks the corner with the least INK, and ink is not importance: on
    a real Perk forks 20-pack it chose top-left and landed squarely on
    the box's own "100 COUNT" label, leaving a sliver of blue showing.
    Asserting "20 Pack" on top of an obscured count claim is a
    compliance problem, not a cosmetic one -- and the label is a small
    dark rectangle, so by ink alone that corner genuinely was the
    emptiest.

    What the model is asked is a layout question, not a reading one, so
    the image goes at 512px: enough to see where the printed blocks
    are, a fraction of the cost of a full-resolution call.

    Placement only. The stamp itself is still drawn by
    multipack_composite.draw_quantity_stamp, because the model cannot
    hold a size -- measured over six calls asking for "about 17% of the
    image width" it produced 14.8% to 19.9%, against exactly 17.1%
    every time from the drawing code.
    """
    import anthropic

    small = image.convert("RGB").copy()
    small.thumbnail((512, 512))
    system = (
        "You place a small circular sticker on an e-commerce product photo. "
        "It is about 17% of the image width and will sit in one of the four "
        "corners, overlapping whatever is under it.\n"
        "Pick the corner where it hides the LEAST that matters. Ranked worst "
        "to least bad, it must not cover:\n"
        "1. any printed COUNT or quantity on the packaging (e.g. '100 COUNT', "
        "'20 BARS', a net-weight line) -- hiding a count while the sticker "
        "states a different number misrepresents the product\n"
        "2. a brand name or logo\n"
        "3. any other printed text or a product feature\n"
        "Empty background is ideal. Judge what is actually in each corner of "
        "THIS image rather than assuming a convention, and prefer top-right "
        "only when it is genuinely no worse than the others.\n"
        'Reply with ONLY JSON: {"corner": "tl"|"tr"|"bl"|"br", '
        '"reason": "...", "unsafe": ["tl", ...]} where `unsafe` lists every '
        "corner that would cover something in category 1 or 2."
    )
    client = anthropic.Anthropic()
    resp = claude_call.create(client, 
        model=model or MODEL_CHECK, max_tokens=400, system=system,
        messages=[{"role": "user", "content": [
            _image_to_block(small),
            {"type": "text", "text": f"This is a {quantity}-pack. Where should "
             f'the "{quantity} Pack" sticker go?'},
        ]}],
    )
    out = _extract_json(resp.content[0].text)
    if out.get("corner") not in ("tl", "tr", "bl", "br"):
        out["corner"] = "tr"
        out.setdefault("reason", "model gave no usable corner; fell back to top-right")
    return out


_EXTRAS_PROMPT = """You decide whether a product photo shows ONE sellable
unit on its own, or that unit plus something else.

The photo will be tiled -- copied once per unit -- to make a multipack
image. Anything in it gets repeated. So a loose sample placed beside the
pack as a serving suggestion (a single sachet next to the box of
sachets, one bar in front of the carton of bars, a few sheets beside the
ream, contents spilling out) has to go, because twenty copies of it
claims the bundle contains twenty of those too.

Things that are NOT extras, and must not be reported as such:
- anything PRINTED ON the unit, however much it looks like a separate
  object: photographs of the contents on the front of a box, an
  enlarged product shot, a serving image. If it is ink on the pack, it
  is part of the pack.
- the unit's own lid, cap, handle, window, tray or attached parts.
- a shadow or reflection belonging to the unit.
- a second PACK of the same thing. That is a different problem.

Return ONLY JSON:
{"has_extras": true, "what": "a single loose bar packet lying to the right of the box", "confident": true}
or
{"has_extras": false, "what": "just the carton, nothing beside it", "confident": true}"""


def has_loose_extras(image: Image.Image, product_title: str = "",
                     model: str | None = None) -> dict:
    """Does this photo show anything besides the single sellable unit?

    Asked before paying for an edit, because most photos do not need
    one and redrawing an already-clean photo is spend plus a real risk
    to its printed text for no benefit.

    Like `pick_reference_photo` this is a categorical judgement a vision
    model is good at, and unlike reading fine print it does not need
    resolution -- so it runs on a thumbnail, at roughly a third of a
    cent, against the ~7 cents of the edit it is deciding about.
    """
    thumb = image.copy()
    thumb.thumbnail((640, 640), Image.LANCZOS)
    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=300,
        system=_EXTRAS_PROMPT,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": (f"Product: {product_title}\n" if product_title else "")
                                     + "The photo:"},
            _image_to_block(thumb),
        ]}],
    )
    return _extract_json(response.content[0].text)


_KEPT_PROMPT = """You check that an edited product photo kept the RIGHT object.

You get two images. IMAGE A is the original catalog photo, which shows
one sellable pack plus some loose sample placed beside it. IMAGE B is an
edit of A that was supposed to remove the loose sample and keep the pack.

Decide ONE thing: is the object remaining in B the same object as the
PACK in A?

The pack is the larger, sellable one -- a box, carton, case, bundle,
shrink-wrapped multipack or bag. The sample is the single loose item
taken out of it: one bottle, one bar, one sachet, one fork. Keeping the
sample and deleting the pack is the failure this exists to catch, and it
is easy to miss because the sample's own printing is perfectly correct.

Also report it as wrong if B shows a DIFFERENT pack size, a different
variant, more than one object, or no object at all.

Return ONLY JSON:
{"kept_the_pack": true, "what_a": "a shrink-wrapped 24-pack case with one loose bottle beside it", "what_b": "the same 24-pack case, alone", "note": ""}
or
{"kept_the_pack": false, "what_a": "...", "what_b": "only the single loose bottle; the case is gone", "note": "the sample was kept instead of the pack"}"""


def kept_the_right_object(original: Image.Image, cleaned: Image.Image,
                          product_title: str = "", model: str | None = None) -> dict:
    """Did the cleanup edit keep the PACK and drop the sample, or vice versa?

    A separate check from `review_branding_zoom`, because that one
    provably cannot answer this: on a water SKU whose photo showed a
    24-pack case AND one loose bottle, the edit deleted the case and
    kept the bottle, and the text pass PASSED it -- correctly, since the
    bottle's own printing is real and right. Wrong object, not wrong
    text. Two different questions need two different checks.

    Categorical and comparative, so a thumbnail is enough.
    """
    a, b = original.copy(), cleaned.copy()
    a.thumbnail((640, 640), Image.LANCZOS)
    b.thumbnail((640, 640), Image.LANCZOS)
    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=400,
        system=_KEPT_PROMPT,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": (f"Product: {product_title}\n" if product_title else "")
                                     + "IMAGE A, the original:"},
            _image_to_block(a),
            {"type": "text", "text": "IMAGE B, the edit:"},
            _image_to_block(b),
        ]}],
    )
    return _extract_json(response.content[0].text)


_COUNT_PROMPT = """Count the separate product units in this photograph.

Count a unit once even when it is partly hidden behind another. Count
only whole separate packs, boxes, cases, cartons or bottles OF THE
PRODUCT -- never the individual items printed on a pack, visible inside
a transparent one, or shown in the packaging artwork.

Work through them deliberately: say where each one sits, numbering as
you go, and only then give the total.

Return ONLY JSON:
{"positions": ["back left", "back right", "front center"], "count": 3}"""


def count_units(image: Image.Image, model: str | None = None,
                unit_hint: str = "",
                reference: Image.Image | None = None) -> int | None:
    """How many product units are in this picture.

    Its OWN call, which is the whole point. The same model, asked the
    same question as one line of the long multipack checklist, reported
    "6 units, correct" for an image containing three -- a false pass on
    the single most important check a multipack image has. Asked on its
    own, told to enumerate positions before giving a total, it answered
    3, 6 and 9 correctly on three real images, twice each.

    So this is not a better prompt so much as a smaller one: a count is
    a counting task, and it stops being done properly when it is the
    fourth item on a list of eight.
    """
    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=600, system=_COUNT_PROMPT,
        messages=[{"role": "user", "content": (
            [{"type": "text", "text": "FIRST IMAGE: what ONE unit of this product "
              "looks like (the reference photo). SECOND IMAGE: the picture to "
              "count -- count how many of that whole unit it contains."},
             _image_to_block(reference)] if reference is not None else []
        ) + [_image_to_block(image)] + (
            [{"type": "text", "text": unit_hint}] if unit_hint else [])}],
    )
    got = _extract_json(response.content[0].text).get("count")
    return int(got) if isinstance(got, (int, float)) else None


def pick_reference_photo(images: list[Image.Image], product_title: str = "",
                         model: str | None = None, *,
                         purpose: str = "hero") -> dict:
    """
    Which of these catalog images is an actual product photograph.

    Exists because the deterministic scorer provably cannot tell: asked
    to rank six real ProductHub images for a pen SKU, `validate.pick_best_hero`
    chose a marketing graphic reading "36 / Retractable pens" over the
    photograph of the retail box, because the graphic has a cleaner
    white background and the box shot fails the frame-fill check. A
    fragmentation heuristic (largest connected blob as a share of
    content) was tried and DID NOT discriminate either -- real product
    photos scored 0.37-1.00 and graphics 0.31-1.00, overlapping
    completely -- so it was not shipped.

    This is, unlike reading fine print, a categorical judgement a vision
    model is well suited to. One cheap call per product, and it decides
    the input to every image made from that product afterwards.

    `purpose="multipack"` asks a DIFFERENT question, and the difference
    matters: a multipack copies this image once per unit, so what it
    needs is the SELLABLE UNIT as shipped -- the carton of 6, not one
    can. The hero objective ("the product largest and most completely
    visible") picks exactly the wrong image for that, measured on real
    SKUs: for 370134 it chose the single soap bottle over the photo
    captioned "Case Pack = 3", and for 2611675 the single can over the
    group of six, so a "2-pack" rendered as 2 bottles when the customer
    receives 6. That is the cause of the "image is misleading" theme in
    the 2026-10-21 reviewer feedback, not a missing photograph.
    """
    # Thumbnails, deliberately: "photo or graphic?" is decided from
    # layout and the presence of headline text, neither of which needs
    # resolution. At full size six candidates would be ~20,000 image
    # tokens (about 6 cents a product); at 512px it is nearer 2,000.
    content: list[dict] = [{
        "type": "text",
        "text": (f"Product: {product_title}\n" if product_title else "")
                + f"{len(images)} candidate images follow, in order from index 0."
    }]
    for i, im in enumerate(images):
        thumb = im.copy()
        thumb.thumbnail((512, 512), Image.LANCZOS)
        content.append({"type": "text", "text": f"Image index {i}:"})
        content.append(_image_to_block(thumb))
    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=700,
        system=(_PICK_PACK_PROMPT if purpose == "multipack"
                else _PICK_REFERENCE_PROMPT),
        messages=[{"role": "user", "content": content}],
    )
    return _extract_json(response.content[0].text)


_ANCHOR_PROMPT = """You locate product features on a product photograph.

You are given one photo and a list of feature descriptions taken from
the product's own spec sheet. For each feature, give the point on the
photo a callout arrow should point at.

Coordinates are FRACTIONS of the image, not pixels: x from 0.0 (left
edge) to 1.0 (right edge), y from 0.0 (top edge) to 1.0 (bottom edge).
Point at the middle of the physical part the feature describes.

THE IMPORTANT RULE: only give coordinates for a feature that names a
SPECIFIC PHYSICAL PART you can point at in this photo -- a tip, a
handle, a hinge, a pocket, a coil, a label, a base, a slot.

Return null for everything else, and expect that to be a large share
of the list:
- a material, capacity, pack quantity, certification or dimension
- a claim about durability, comfort, quality or value
- anything inside a closed product, or not in frame
- anything stated as ABSENT: "hangers not included", "northwind not
  included", "batteries sold separately". There is nothing in the
  picture to point at, by definition
- and in particular anything about overall LOOK rather than a part:
  "sleek aesthetic", "modern design", "rounded edges", "coordinates
  with other items". These describe the whole object, so there is no
  one place to point. Return null even though you can see the object.

A pointer aimed at the wrong place is worse than no pointer at all.
Never spread guesses around the image to fill the list.

Return ONLY JSON:
{
  "anchors": [
    {"index": 0, "x": 0.31, "y": 0.62, "what_you_see": "the metal pivot screw", "confident": true},
    {"index": 1, "x": null, "y": null, "what_you_see": "not visible in this photo", "confident": false}
  ]
}
One entry per feature, in the order given, using its index."""


def propose_feature_anchors(image: Image.Image, features: list[str],
                            product_title: str = "",
                            model: str | None = None) -> list[dict]:
    """
    Where each feature callout should point on this photo.

    Only a suggestion: `overlays.draw_features_overlay` renders an
    unanchored feature as a plain line of text beside the photo, which
    is correct and readable, while a pointer aimed at the wrong part is
    actively misleading -- so nothing here is written to product data
    without a human confirming it.

    Returns one dict per feature, in order, with x/y as fractions of
    the image or None where the model could not genuinely locate it.
    """
    if not features:
        return []
    listing = "\n".join(f"{i}. {f}" for i, f in enumerate(features))
    im = image.copy()
    im.thumbnail((1100, 1100), Image.LANCZOS)   # plenty for "where is this part"
    content = [
        {"type": "text",
         "text": (f"Product: {product_title}\n" if product_title else "")
                 + f"Features to locate:\n{listing}"},
        _image_to_block(im),
    ]
    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=1500,
        system=_ANCHOR_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    data = _extract_json(response.content[0].text)

    # Where is the product, really? An anchor that lands on empty
    # background is worse than none -- it draws a leader line to a blank
    # circle. Seen for real: "anti-skid base" placed at y=0.92 on a
    # stapler photo, below the product entirely. The model cannot check
    # this; the segmentation can, exactly.
    prod = None
    try:
        import numpy as _np

        from pipeline.images import mask as _mask
        prod = _np.asarray(_mask.generate_product_mask(image)) > 0
    except Exception:
        pass

    def _on_product(x: float, y: float) -> bool:
        if prod is None:
            return True                      # cannot check -> do not block
        h, w = prod.shape
        px, py = int(x * w), int(y * h)
        r = max(4, int(min(h, w) * 0.02))    # a small neighbourhood, not one pixel
        y0, y1 = max(0, py - r), min(h, py + r + 1)
        x0, x1 = max(0, px - r), min(w, px + r + 1)
        return bool(prod[y0:y1, x0:x1].any())

    out: list[dict] = []
    for i, feat in enumerate(features):
        hit = next((a for a in data.get("anchors", []) if a.get("index") == i), {})
        x, y = hit.get("x"), hit.get("y")
        ok = (isinstance(x, (int, float)) and isinstance(y, (int, float))
              and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and hit.get("confident") is True)
        saw = hit.get("what_you_see") or ""
        if ok and not _on_product(float(x), float(y)):
            ok = False
            saw = f"{saw} (rejected: that point is background, not the product)".strip()
        out.append({"text": feat,
                    "anchor": [round(float(x), 4), round(float(y), 4)] if ok else None,
                    "saw": saw})
    return out


_BRAND_STYLE_PROMPT = """You read branding off a product photograph.

Report only what is actually printed on the product in front of you.
Never guess a house style, never recall what you think the brand looks
like elsewhere, and never invent a typeface name.

Report:

1. wordmark -- the brand name EXACTLY as printed: letter by letter,
   preserving capitalisation and spacing. "Northwind", "perk", "Northwind".
   If it is too small or blurred to read with confidence, null. Do not
   tidy it up or correct it to what you expect.

2. typeface -- a plain description of the lettering, not a font name:
   e.g. "a bold sans-serif, all capitals, slightly condensed" or "a
   lower-case rounded sans-serif". Null if you cannot see it clearly.

3. wordmark_box -- where the wordmark sits, as [x0, y0, x1, y1]
   FRACTIONS of the image (0.0 = left/top edge, 1.0 = right/bottom).
   Draw it tightly around the brand name itself and nothing else: not
   the whole label, not the product. This box is used to measure the
   brand color from the real pixels, so anything extra inside it
   corrupts the measurement. Null if you could not read the wordmark.

4. color_name -- the color of the wordmark in plain words ("red",
   "dark blue", "black"). A NAME only; do not give a hex code, it is
   measured from the pixels separately.

5. notes -- at most one sentence about anything else a person
   reproducing this branding must not get wrong (a registered symbol, a
   two-tone treatment, a tagline set beneath it). Empty string if
   nothing stands out.

Return ONLY JSON:
{"wordmark": "Northwind", "typeface": "bold sans-serif, all capitals",
 "wordmark_box": [0.31, 0.44, 0.52, 0.49], "color_name": "red",
 "notes": ""}"""


def read_brand_styling(image: Image.Image, brand: str | None = None,
                       model: str | None = None) -> dict:
    """What the branding on this product actually looks like.

    Deliberately narrow: the wordmark's exact spelling and the
    lettering's character, which are categorical judgements a vision
    model handles well. The brand COLOR is not asked for as a number
    -- `brand_detect.dominant_brand_color` measures that from the
    pixels, which is exact where a model would be guessing.
    """
    im = _zoom(_product_crop(image), min_long_side=1500)
    content = [
        {"type": "text",
         "text": (f"The brand is said to be: {brand}\n" if brand else "")
                 + "Read the branding printed on this product."},
        _image_to_block(im),
    ]
    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=500,
        system=_BRAND_STYLE_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    return _extract_json(response.content[0].text)


_PACKAGE_PRINT_PROMPT = """You transcribe small print off a product's packaging.

You are shown overlapping zoomed tiles of ONE catalog photograph. Find
the product's OUTER package (the box, carton, case or bag it is sold in)
and read, character by character:

1. model_number -- the model / item / part code printed on the package
   (e.g. "CW58505", "TR55043"). If a hint is given, it is the code the
   catalog records; report what is ACTUALLY PRINTED, which may differ
   slightly (a missing suffix, say). Ignore codes printed on loose items
   shown beside the package -- only the outer package counts.
2. address -- the distributor / manufacturer address block printed on
   the package, exactly as printed, line breaks as " / ".

Transcribe only what you can genuinely read. If a character is not
legible, or the item is not printed on the package at all, return null
for that field -- a guessed character is worse than nothing, because
this text will be reproduced on generated images.

Return ONLY JSON:
{"model_number": "..." | null, "address": "..." | null, "notes": "<short>"}"""


def read_package_print(image: Image.Image, model_hint: str | None = None,
                       model: str | None = None) -> dict:
    """The model number and address actually printed on a product's
    package, read off its reference photo.

    Exists so a multipack prompt can tell the image model the exact
    strings to print -- but only strings that are really there. Fine
    print is small, so the photo goes as a 3x3 grid of zoomed tiles
    rather than one downscaled frame.
    """
    tiles = _overlapping_tiles(image, grid=3)
    content = [{"type": "text", "text":
                (f"Catalog model number (hint): {model_hint}\n" if model_hint else "")
                + f"{len(tiles)} overlapping tiles of one photo follow."}]
    content += [_image_to_block(t) for t in tiles]
    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=500, system=_PACKAGE_PRINT_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    return _extract_json(response.content[0].text)


_STICKER_GEOMETRY_PROMPT = """You place a round "N PACK" sticker on a multipack \
product photo. Describe the product, then PICK the sticker's center by \
following these rules exactly (the brand's reviewer, 2026-10-23/24):

1. The TOP-RIGHT unit: the unit whose top-right corner is nearest the image's \
top-right corner.
2. Its FRONT: for a box or carton, the vertical side that faces the viewer \
-- even when the box lies flat and its TOP face looks bigger in the photo; \
for a bottle, bag, jar or tub, its main body. Include the plain body around a \
label (the clear bottle above a label, the white bag above a printed band). \
EXCLUDE a box's top face or lid, side faces, flaps and tape, and a bottle's \
neck, cap, pump, nozzle or handle.
3. FOLDS: every fold or edge line between two faces of that unit that falls \
inside or along the FRONT box -- horizontal (a y value) and vertical (an x).
3b. FRONT_STARTS_Y: if the TOP face (or lid) of that unit is visible -- a \
box lying flat, or a box seen from above so its top shows above the front -- \
the y where the side FACING THE VIEWER begins (the fold between the top face \
and that side). If no top face is visible, null. A lid seam or printed line \
ACROSS an upright face that already faces the viewer is not this fold.
4. The SPOT, for a circle of the diameter given below:
   a. Start at the TOP-RIGHT corner of the FRONT, with the whole circle inside \
the FRONT and on the product.
   b. The circle must not cross a fold, and must not cover a brand name, \
product name, count, logo, icon, barcode, or a picture of the product or food. \
A slight overlap at the circle's edge with minor printing is acceptable; \
abstract decorative lines are fine to cover.
   c. If the top-right is blocked, move LEFT along the same row a little; if \
still blocked, the circle may be smaller (down to about 70% of the given \
size) at the top-right; only then keep moving LEFT, then DOWN, row by row.
   d. Prefer staying near the top-right over keeping the full size.

All values are FRACTIONS of the image (0-1). Boxes are [x0, y0, x1, y1] with \
x0 < x1 and y0 < y1, tight to the real edges. "spot" is the circle's center \
[x, y] and "diam" its diameter as a fraction of the image WIDTH.

Return ONLY JSON:
{"unit": [x0, y0, x1, y1], "front": [x0, y0, x1, y1],
 "folds_h": [y, ...], "folds_v": [x, ...], "front_starts_y": y | null,
 "spot": [x, y], "diam": d, "reason": "<short>"}"""


_STICKER_COVER_PROMPT = """This is a close-up of part of a product's \
packaging. A pack-count sticker is about to be placed over the area INSIDE \
the red ring. Does anything printed on the packaging fall inside that ring, \
even partly -- any part of any letter (small, vertical or rotated lettering \
too), word, number, logo, icon, picture of the product or food, or barcode? \
A slight overlap at the very edge of the ring with minor printing is fine -- \
answer true only if the sticker would hide part of a brand name, product name, \
count, logo, icon, barcode or picture. A picture includes an outline or line \
drawing of an object (e.g. folded \
towels, a fork, a bottle). Only ABSTRACT decorative lines, curves or swooshes \
that depict nothing do NOT count (user, 2026-10-24). \
Neither do plain packaging color, plain cardboard, a solid printed color band or stripe \
with nothing written on that part of it, the edge of a label, clear plastic, \
a bottle's cap or pump, the liquid or items seen through it, and lighting \
reflections do NOT count.

Return ONLY JSON: {"covers_print": true|false, "what": "<what is under it, short>"}"""


def sticker_covers_print(crop: Image.Image, model: str | None = None) -> dict:
    """Is there printed content under the sticker? A small categorical
    question on a close-up -- unlike edge density, which could not tell
    print from clear plastic or shrink-wrap (2026-10-23)."""
    client = anthropic.Anthropic(timeout=60.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=150, temperature=0,
        system=_STICKER_COVER_PROMPT,
        messages=[{"role": "user", "content": [_image_to_block(crop)]}])
    got = _extract_json(response.content[0].text)
    return {"covers_print": bool(got.get("covers_print")),
            "what": str(got.get("what", ""))[:120]}


def read_sticker_geometry(image: Image.Image, model: str | None = None,
                          hint: str | None = None, diam: float | None = None) -> dict:
    """The top-right unit, its front face or body, and its fold lines --
    read once, at temperature 0, so `batch_runner.place_pack_sticker` can
    run a fixed search (user's procedure, 2026-10-24). The model describes
    the product; it never picks the sticker's spot, which was the source
    of run-to-run drift."""
    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    response = claude_call.create(client, 
        model=model or MODEL_TEXT, max_tokens=1500, temperature=0,
        system=_STICKER_GEOMETRY_PROMPT,
        messages=[{"role": "user", "content": [_image_to_block(image)]
                   + ([{"type": "text", "text": f"Sticker diameter: {diam:.3f} of the "
                        f"image width."}] if diam else [])
                   + ([{"type": "text", "text": "Note for this product: " + hint}] if hint else [])}],
    )
    got = _extract_json(response.content[0].text)

    def ok(b):
        return (isinstance(b, list) and len(b) == 4
                and all(isinstance(v, (int, float)) for v in b)
                and 0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1)

    def lines(v):
        return [float(x) for x in (v or []) if isinstance(x, (int, float)) and 0 < x < 1]

    unit = got.get("unit") if ok(got.get("unit")) else None
    front = got.get("front") if ok(got.get("front")) else None
    sp = got.get("spot")
    spot = ([float(sp[0]), float(sp[1])] if isinstance(sp, list) and len(sp) == 2
            and all(isinstance(v, (int, float)) and 0 < v < 1 for v in sp) else None)
    dm = got.get("diam")
    dm = float(dm) if isinstance(dm, (int, float)) and 0 < dm < 0.5 else None
    return {"unit": [float(v) for v in unit] if unit else None,
            "front": [float(v) for v in front] if front else None,
            "folds_h": lines(got.get("folds_h")), "folds_v": lines(got.get("folds_v")),
            "spot": spot, "diam": dm,
            # Every field the prompt asks for must be passed through here:
            # this return keeps only what it names, and a field left out is
            # silently dropped -- which is how a "the AI never reports a top
            # face" test came out null on every run (2026-10-24).
            "front_starts_y": (float(got["front_starts_y"])
                               if isinstance(got.get("front_starts_y"), (int, float))
                               and 0 < got["front_starts_y"] < 1 else None),
            "reason": str(got.get("reason", ""))}
