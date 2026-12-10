"""
LLM-based title/bullet generator for Amazon listing content.

Why this exists (see CLAUDE.md for the full discussion): the rule-based
`curate_title`/`curate_bullets` in amazon_listing.py can only keep or
drop whole pre-written clauses of the ORIGINAL title -- it can't
rephrase. That's a real, demonstrated limitation: a high-value SQP
keyword like "wall file holder" can have its words scattered across
two different clauses of the source title ("...Wall File..." /
"...File Holder..."), and no amount of clause-selection logic can
combine them into one coherent phrase. An LLM can. This module asks an
LLM to write a natural, compliant, keyword-aware title and bullet set
from the real product attributes -- explicitly NOT inventing any claim
not present in the source data -- and then re-validates the result
through amazon_listing.py's own deterministic checks as a safety net,
since LLM output can't be trusted to hit an exact character budget on
its own.

**Idempotent by design, not by LLM determinism**: an LLM call is NOT
reliably deterministic even at temperature 0 (see CLAUDE.md). Rather
than fight that, this module generates ONCE per sku and caches the
result to disk (`curated_listings/llm_cache/<sku>.json`) -- re-running
this module for a sku that's already been generated returns the cached
result without a new API call, matching this project's own established
"don't silently regenerate and clobber a finalized result" pattern
(same reasoning as `batch_intake.py` skipping a sku whose images/
folder already exists). Pass `force=True` to deliberately regenerate.

**Prompt design, reconciled 2026-09-01 against a real internal
prompt framework (three role-based prompts a Northwind business
stakeholder's team was already using for this exact task) supplied by
the user as a PDF.** That document's guidance is incorporated below,
not just referenced -- see the system prompt's explicit banned-language
list, compliance-over-SEO priority rule, and category attribute-order
guidance, plus the `qa_check_coverage()` function implementing that
document's separate QA/attribute-preservation role. One finding from
that reconciliation is worth recording: the ORIGINAL version of this
module's prompt (no banned-language list) had already shipped two real
violations into cached output before this fix -- "superior comfort"
(8in_scissors) and "premium heavyweight" (black_binder_notebook), both
explicitly named as banned marketing words in the supplied framework.
Concrete proof the list needed to be explicit, not assumed implicit in
"don't fabricate claims" -- fabrication and promotional tone are two
different failure modes and need two different instructions.

**Multi-candidate generation, added 2026-09-01 after reviewing a real
reference implementation** (github.com/BWB03/helm-amazon-title-
workflow, a workflow the same business stakeholder's team had already
been using for this exact 75-char migration). That repo generates 1-3
scored title candidates per SKU rather than one auto-picked title, with
an explicit weighted scoring framework (40% retained keyword value,
25% compliance alignment, 20% readability/shopper intent, 15% risk
flags) -- adopted here directly, both because it's a genuinely better
process and because it matches this project's own established,
repeatedly-learned pattern on the image-generation side (see CLAUDE.md:
"Process correction: actually show multiple candidates, don't
pre-pick" -- collapsing to one option before showing the user real
choices was explicitly called out and fixed there once already; this
module previously made the same one-shot mistake on the text side).
`generate_listing_content` now returns `candidates: list[dict]`
(default 3), each independently re-validated (character budget, banned
language, prohibited characters, brand presence, protected terms) --
nothing is auto-selected as "the" title; a human picks, the same way
every image-generation contact sheet in this project works. The same
repo also surfaced two real, previously-missing deterministic checks
(a prohibited-character set, a brand-presence check) and a "protected
terms" concept (human-specified must-keep terms) -- all three added to
`amazon_listing.check_title_compliance` and threaded through here via
the new `protected_terms` parameter.
"""
from __future__ import annotations

import datetime
import json
import os
import re

import anthropic

from pipeline.copy.amazon_listing import (
    BULLET_COUNT,
    BULLET_HARD_LIMIT_CHARS,
    DEFAULT_MARKETPLACE,
    DESCRIPTION_MAX_BYTES,
    ITEM_HIGHLIGHTS_MAX_CHARS,
    TITLE_LEGACY_MAX_CHARS,
    TITLE_MAX_CHARS,
    _norm_words,
    check_title_compliance,
    curate_bullets,
    curate_description,
    curate_title,
    score_candidate,
    with_live_copy,
)
from pipeline.shared import claude_call

# A couple at Amazon's stated limit, the rest at the older allowance --
# asked for directly, and it matches where the evidence points: 52% of
# competitor titles in these categories are already over 75 and nothing
# is being truncated, so the long ones are the realistic options and
# the short ones are the safe comparison.
DEFAULT_NUM_CANDIDATES = 2
DEFAULT_NUM_LONG_CANDIDATES = 3

MODEL = "claude-sonnet-5-5"
CACHE_DIR = os.path.join("curated_listings", "llm_cache")

# From the supplied framework's explicit "do not use" list. Checked
# word-boundary, case-insensitive, against the final title/highlights/
# bullets as a cheap Python-side safety net -- catches the exact failure
# already proven to happen (see module docstring) without depending on
# the LLM to have reliably followed the same instruction in its own
# prose. Not exhaustive (the framework's list is illustrative, not
# closed), and deliberately NOT auto-blocking: a flagged word still
# needs a human glance, since some (e.g. "reliable") could rarely be a
# real product-name component rather than promotional filler.
_BANNED_MARKETING_WORDS = [
    "premium", "reliable", "high quality", "high-quality", "best seller",
    "bestseller", "#1", "superior", "amazing", "guaranteed", "top rated",
    "top-rated", "everyday use", "unbeatable", "world class", "world-class",
]

# From the supplied framework's category attribute-priority table.
# None of this project's current SKU categories (scissors, wall file,
# letter holder, notebook, binder) match these exactly, so this isn't
# exercised yet by any real SKU -- kept here, keyed by category string,
# so a future paper/toner/pen SKU picks up the same ordering the
# business stakeholder's own team already uses, rather than this
# module silently reinventing a different order for those categories
# later. `_GENERIC_ATTRIBUTE_ORDER` is the framework's own fallback for
# every category NOT in this table, and is what every current SKU
# actually uses today.
_CATEGORY_ATTRIBUTE_ORDER = {
    "paper": "Brand -> Paper Type -> Size -> Weight -> Brightness -> Quantity",
    "toner": "Brand -> Model Number -> Yield -> Pack Size -> Compatibility",
    "writing instruments": "Brand -> Product Type -> Point Size -> Ink Color -> Count",
    "folders & dividers": "Brand -> Product Type -> Size -> Material -> Quantity",
}
# MODEL NUMBER IS OUT of the generic order, on measurement. Asked
# whether anyone cares about it; they do not, except in the categories
# where it IS the search (toner -- "HP 410A" is literally how people
# shop, which is why it stays high in _CATEGORY_ATTRIBUTE_ORDER there).
#
# Measured 2026-10-20 across this catalog:
#   * 29 of 128 products have ANY real search term containing their own
#     model number -- and those terms run 1-6 weekly searches, against
#     3,134 for "wall file holder". Essentially nobody.
#   * 2 of 140 LIVE Amazon titles carry it.
#   * 6 of 75 competitor titles (8%) carry anything model-like.
#
# At 75 characters a 7-13 character model number is roughly a sixth of
# the budget spent on something nobody searches. It is now included
# only when this product's OWN search data shows it being searched --
# see `model_number_is_searched`, which the prompt is told about per
# product rather than guessing.
_GENERIC_ATTRIBUTE_ORDER = (
    "Brand -> Product Type -> Key Specifications -> "
    "Critical Purchase Attributes"
)


def model_number_is_searched(model_number: str | None,
                             keyword_details: list[dict] | None,
                             min_volume: int = 10) -> bool:
    """Do real shoppers search this product's model number?

    Evidence per product, not a rule of thumb -- it is genuinely the
    primary search term in some categories and dead weight in most.
    `min_volume` keeps out the handful of 1-6/week hits that are
    somebody re-ordering a SKU they already have.
    """
    if not model_number or not keyword_details:
        return False
    parts = [p.strip().lower() for p in re.split(r"[/,]", str(model_number))
             if len(p.strip()) > 3]
    if not parts:
        return False
    for k in keyword_details:
        term = str(k.get("term", "")).lower()
        vol = k.get("weekly_volume") or k.get("search_volume_monthly") or 0
        if vol >= min_volume and any(p in term for p in parts):
            return True
    return False

def _long_block(n: int, long_max: int) -> str:
    """The extra step asking for titles at the pre-2026 allowance.

    Not nostalgia. 75 characters is Amazon's current rule and these
    candidates are NOT for Amazon -- they exist because the same product
    data has to go to Walmart and Target, whose title limits are far
    longer, because Books/Music/Video/DVD keep the old allowance, and
    because seeing both side by side is the only honest way to judge
    what the 75-char version had to drop. A reviewer who only ever sees
    the short one cannot tell a good trim from a lossy one.

    Empty when none are asked for, so the prompt is unchanged for
    anything that does not want them.
    """
    if n <= 0:
        return ""
    return f"""
## Step 3b: write {n} LONGER candidate Item Names
These are for marketplaces with a longer title allowance, and as a
comparison against the short ones above. Same product, same rules, same
honesty -- the ONLY thing that changes is the budget:
- {long_max} characters or fewer, INCLUDING SPACES.
- Use the extra room for REAL attributes the short titles had to drop:
  the ones listed in their "dropped_terms". Do not pad, do not repeat an
  attribute, and do not keyword-stuff -- a shorter honest title beats a
  padded one here exactly as it does above.
- Still brand first, still no banned marketing words, still nothing
  invented.
"""


def _long_key(n: int) -> str:
    if n <= 0:
        return ""
    return ('- "long_candidates": a list of exactly %d objects with the SAME '
            "keys as `candidates`\n" % n)


def _build_system_prompt(num_candidates: int, num_long: int = 0,
                         long_max: int = TITLE_LEGACY_MAX_CHARS) -> str:
    # the content reviewer (2026-10-12): item highlights must not be "overly short" --
    # the text feeds search and conversational shopping. Measured on the
    # real cache at the time: median bullet 79 chars against a 255
    # allowance, 50 of 55 under 100, i.e. about a third of the space in
    # use. These two give the model a FLOOR; the old prompt gave only a
    # ceiling ("under 255, aim for under 200") and said "compress".
    # 2026-10-12, user's call: aim at 200 -- Amazon's own previous title
    # allowance, before it was cut to 75 on 2026-07-27. Stated as a real
    # AIM here, which the earlier version deliberately withheld.
    #
    # The measured risk, recorded because it is the thing to watch: an
    # earlier prompt asking for a 150-230 character RANGE produced median
    # 194 and padded three of five bullets with invented properties, an
    # invented mechanism detail and an invented use case. Three things
    # differ now -- the step 1/2/3 method below, the worked examples, and
    # (new, and the real guard) check_claims_against_data /
    # check_claims_supported, neither of which existed when that run was
    # judged by eye.
    #
    # And a hard constraint on how often 200 is even reachable: measured
    # across all 143 catalog products, the median product carries 427
    # characters of real feature text IN TOTAL, and only 7 carry the
    # ~1000 needed for five 200-character bullets. So for most products
    # the correct answer is still a short bullet, which is why step 3
    # outranks this number.
    return f"""Act as a Senior Amazon Merchandising Manager and Amazon SEO \
Specialist curating real listing content for an office-supply product.

You will be given the product's real attributes, its real feature list, \
and, where available, real high-value search keywords from Amazon's own \
Search Query Performance data (i.e. what shoppers actually search for, \
with real weekly search volume) and up to a few real competitor titles \
for the same product type.

## Step 1: extract the real attributes
Identify Brand, Product Type, Dimensions, Material, Quantity/Count, \
Color, Model Number, Weight, and any other concrete spec given. These \
are the raw material for the title -- do not add anything not present \
here.

## Step 2: use competitor titles as structural reference only, if given
If competitor titles are provided, use them only to see which \
attributes real competitors prioritize and what title structures they \
use. Never copy a competitor's wording or add an attribute that came \
from a competitor's title but not from THIS product's own real data.

## Step 3: write {num_candidates} candidate Item Names (titles)
Generate {num_candidates} DISTINCT candidate titles, not variations \
of the same phrasing -- vary which attributes get priority, or which \
keyword gets worked in, so the candidates represent real different \
tradeoffs for a human to choose between. For each candidate:
- {TITLE_MAX_CHARS} characters or fewer, INCLUDING SPACES.
- Brand name first.
- Work in the highest-value search keywords where they fit naturally \
-- do not keyword-stuff or sacrifice readability for it. If given \
keywords naturally combine words already present in the raw attributes \
(e.g. "wall" + "file" + "holder" scattered across the source title), \
recombine them into one coherent phrase.
- Prefer concrete, numeric attributes (e.g. "4-Compartment", "8-Inch") \
over vague descriptive filler.
- LEAVE THE MODEL NUMBER OUT unless the product brief below says it is \
searched. Measured across this catalog: only 2 of 140 live Amazon \
titles carry one, only 8% of competitor titles do, and where a model \
number appears in real search data at all it runs 1-6 weekly searches \
against thousands for the plain product phrase. At 75 characters it is \
roughly a sixth of the budget spent on something nobody looks for. \
Spend those characters on a real attribute or a searched phrase \
instead. The exception is a category where the model number IS how \
people shop -- toner above is the clear case -- and the brief will say \
so.
- Default attribute priority order (used unless a more specific order \
below applies to this product's category): {_GENERIC_ATTRIBUTE_ORDER}.
- Category-specific priority orders, use if the product's category \
matches: {json.dumps(_CATEGORY_ATTRIBUTE_ORDER)}
- Any protected terms given below MUST appear in every candidate.

For each candidate also write its Item Highlight: ONE short sentence \
saying what the product is FOR and where it is used. Aim for 55-80 \
characters; the hard limit is {ITEM_HIGHLIGHTS_MAX_CHARS} but filling \
it is wrong.

This is NOT a continuation of the title and NOT a place for \
leftover specifications. Measured across 19 of this catalog's own \
live Amazon listings, every populated Item Highlight is a single \
use-context sentence of 56-75 characters:
- "A comfortable everyday seating option for home or professional offices."
- "7.4-gallon pull-out bin for home or office shredding of bulk documents."
- "Durable alphabetical tabs for drawers, cabinets, and office filing systems."
Against which this, from an earlier version of this prompt, is what NOT \
to write: "28.2\"W x 50.8\"H, headrest adjustable for height and angle, \
swivel-tilt with 3-position lock, ST63113-CC" -- a spec list, duplicating \
the bullets, and carrying a model number into a shopper-facing field.

Item Name and Item Highlight together are ONE combined asset: the \
Highlight completes the story, never restates what the title said.

For THIS FIELD ONLY, naming a general use context is allowed even \
though it is not a literal attribute in the source data -- that is what \
the field is for, and "for home or professional offices" on an office \
chair states nothing a shopper could be misled by. The line is: a \
GENERIC context the product's own category obviously serves is fine; a \
NAMED vertical, occupation, room or customer is not. "ideal for home \
offices and workstations" is allowed; "ideal for medical offices and \
legal practices", "for teachers", "for commercial kitchens" are \
inventions and are rejected.

The license covers WHERE it is used and WHAT IT IS FOR, and nothing \
else. It does not license a quality, grade, tier or durability \
descriptor: "commercial-grade", "professional-grade", "heavy-duty", \
"industrial" are claims about the product, not its context, and are \
rejected UNLESS THE SOURCE DATA STATES THEM \u2014 and when it does, they \
are fine and should be used. The test is the data, not the word: a \
shredder whose own description says "commercial" may be called \
commercial-grade; one whose data never says it may not. Everything else \
in this prompt about never inventing a spec, a material, a capacity or a \
certification applies here unchanged.

Also self-score each candidate 0-100 on each of these four axes \
(weights shown are how a human reviewer will weigh them, for your own \
calibration -- report all four, not just a weighted sum):
- "weighted_keyword_value" (40% weight): how well the candidate works \
in the highest-value given search keywords
- "compliance_fit" (25% weight): how well it follows the compliance \
rules below
- "readability_and_intent" (20% weight): how natural/grammatical it \
reads and how well it matches real shopper search intent
- "risk_flags" (15% weight): 100 = no risk, lower = something worth a \
human double-checking (ambiguous attribute mapping, a borderline claim, etc.)
Also list, per candidate, which real attributes from the source data it \
KEPT ("retained_terms") and which real attributes present in the source \
data it left OUT of the title ("dropped_terms" -- attributes moved to \
the Item Highlight still count as retained, not dropped).

## Step 4: write the bullets (shared across all candidates)
Exactly {BULLET_COUNT} bullet strings, never longer than \
{BULLET_HARD_LIMIT_CHARS} characters each.
"The source data" below means everything in the product record you are \
given -- its title, description, features and specs -- AND this \
product's own LIVE AMAZON COPY where that is supplied. The live copy is \
real source, not an inference: Northwind has already published it on this \
exact ASIN, and it routinely carries attributes the internal record \
omits. It is NOT the competitor bullets, which are topic reference only.
Build each bullet by this method, and only this method:
1. Pick the real attributes from the source data that belong together \
   (for example a material, the dimensions and the capacity of the same \
   part of the product). You do NOT have to keep one feature per \
   bullet -- combining related real attributes is the main way a bullet \
   gets longer.
2. State each of those attributes COMPLETELY rather than in shorthand: \
   the actual measurement, capacity, count, material, color or model \
   number the source data carries, with its units, not a vague gesture \
   at it.
3. Stop. The bullet is finished when those attributes are stated in \
   full. Do not continue in order to reach a length.
Each bullet should normally carry MORE THAN ONE real attribute, written \
as a readable clause or sentence with real units -- not a bare label. \
This text is indexed for search and read aloud by shopping assistants, \
so "Holds up to 220 sheets" wastes most of a bullet that could have \
said "1-inch D-ring mechanism holds up to 220 letter-size sheets and \
lets pages lie flat". Both of those are entirely attributes from the \
data; the second just states them completely.
Aim for about {BULLET_AIM_CHARS} characters per bullet WHERE THE \
PRODUCT'S DATA SUPPORTS IT -- that is the length this text is indexed \
and read aloud at, and a bullet well under it is usually one where \
step 1 grouped too little together or step 2 used shorthand. Check \
those two before accepting a short bullet.
But {BULLET_AIM_CHARS} is an AIM, not a quota, and step 3 outranks it. \
Many products in this catalog do not carry {BULLET_AIM_CHARS} \
characters of real data per bullet; for those the correct answer is \
the short bullet. A bullet that reaches {BULLET_AIM_CHARS} characters \
by adding anything the source data does not state is a defect, not a \
success, and is rejected -- a 60-character bullet that is entirely \
true beats a {BULLET_AIM_CHARS}-character one carrying a single \
invented clause.
Worked example, using a binder whose data states: 1" D-rings, 220-sheet \
capacity, 10.25 x 1.625 x 11.625 in, vinyl cover with nonstick surface, \
two interior pockets for loose pages, custom spine label insert, \
PVC-free, yellow.
- TOO TERSE (a label, not a bullet): "Holds up to 220 sheets"
- PADDED WITH INVENTION (rejected): "Durable vinyl cover with nonstick \
  surface resists scuffs and stains, ideal for busy classrooms" -- \
  neither the resistance claim nor the classroom appears in the data
- RIGHT: "1-inch D-ring mechanism holds up to 220 letter-size sheets \
  and keeps pages lying flat, in a 10.25 x 11.625 inch letter-size \
  binder measuring 1.625 inches wide"
Do NOT add any of the following to fill space -- each is a real defect \
that has shipped before:
- a property the data never states (a cover described as "nonstick" is \
  NOT therefore "scuff-resistant" or "stain-resistant")
- an extra detail about how or where a stated feature works ("D-rings" \
  does NOT become "D-rings positioned along the back spine for \
  improved page-turning")
- any extra item, use case, room, occupation or audience the data never \
  names. If the data lists what something holds or is for, reproduce \
  that list EXACTLY -- never lengthen it with a plausible extra \
  example, and never name a user or a place the data does not
- an inference about performance, durability, certification or \
  compliance
Three things ARE allowed, and they are how a bullet reaches its full \
length honestly:
- COMBINING related real attributes into one clause (step 1).
- STATING a real attribute completely, as a readable clause rather than \
  a bare label (step 2).
- NAMING the product with the words shoppers actually search, taken \
  from the real search terms given above, even where the source record \
  uses a different word for the same object: a "Swivel Task Chair" may \
  be called a desk chair, a "Wall File" a wall file organizer, a \
  "Trash Bag" a garbage bag. That renames the object; it does not claim \
  a new one. Never do it with a word that would make it a DIFFERENT \
  product -- a surge protector is not an extension cord -- and never \
  with another company's brand name.
  This permission covers WHAT THE PRODUCT IS CALLED and nothing else. \
  It is not permission to name a place, a room, a person, an occupation, \
  an occasion or an activity. Those stay banned below even when a search \
  term happens to contain one: measured on a real wall file, bullets \
  reached their full length by adding "cubicles", "workspaces" and \
  "home office environment", none of which its record names, which is \
  padding with invention and was rejected.
Style rules for bullets, from the Amazon content team -- each is a \
reject:
- Do NOT write in all caps, and do NOT capitalise whole words for \
  emphasis. A brand written in capitals (Northwind) and standard acronyms \
  (USB, LED, PVC) are fine.
- Do NOT use abbreviations: write "pack", "count", "with", \
  "approximately", "assorted", "black", "sheets", "each", not "pk", \
  "ct", "w/", "approx.", "asst", "blk", "shts", "ea". Write units in \
  words where it reads naturally ("1-inch", "8.5 x 11 inches").
- Do NOT use a bullet for fabric content, care or cleaning \
  instructions, or country of origin, even if the data states them -- \
  those have their own fields on the listing.
The test for every clause is: could someone holding ONLY the source \
data confirm it? If yes it is a restatement, however long and however \
differently worded. If no it is invented, however plausible, and \
hedging it does not make it source.
What that test rules out is a NEW FACT, not length and not plainer \
wording. "Mountable wall file for organizing files off the desk" may \
become "Wall-mounted file organizer keeps letter-size papers and mail \
off the desk and within reach" -- same facts, renamed and stated in \
full. It may NOT become "...and frees up valuable desk space for a \
tidier workspace", which is a benefit the record never claims.

## Compliance rules -- apply to every title candidate, its highlight, AND the bullets
Do NOT use promotional claims, marketing language, or unsupported \
claims. Do NOT use a competitor's brand name. Do NOT keyword-stuff. Do \
NOT use excessive punctuation or ALL CAPS (except a real approved \
acronym already in the source data, e.g. a real model number).
Specifically avoid words like: {", ".join(_BANNED_MARKETING_WORDS)}, \
and generic framing like "for office, school & home" unless the source \
data specifically supports it.
**When forced to choose between a marketing-sounding word and a plain \
factual attribute, always choose the factual attribute.** When forced \
to choose between working in an SEO keyword and staying fully \
compliant with these rules, always choose compliance.

{_long_block(num_long, long_max)}
Write a JSON object with exactly these keys:
- "candidates": a list of exactly {num_candidates} objects, each with \
"title", "item_highlights", "retained_terms" (list of strings), \
"dropped_terms" (list of strings), "score_breakdown" (object with the \
four axes above, each 0-100)
{_long_key(num_long)}- "bullets": a list of exactly {BULLET_COUNT} strings

Critical: do not fabricate ANY detail not present in the source data. \
Reply with ONLY the JSON object, no other text."""

_QA_SYSTEM_PROMPT = """Act as an Amazon Listing QA Specialist. You will be given a \
product's ORIGINAL (pre-optimization) title, and the OPTIMIZED Item Name \
+ Item Highlight that were derived from it. Your job is to verify no \
critical attribute was LOST in optimization -- not to check formatting \
or length.

Compare the two by CONCEPT, not literal string matching -- normalize \
equivalent representations before deciding something is missing (e.g. \
"8.5 x 11" and "8.5x11" are the same value; "20 lb" and "20lbs" are the \
same value; a unit can be abbreviated or spelled out and still count as \
present). An attribute only counts as MISSING if it is completely \
absent from BOTH the optimized Item Name and the optimized Item \
Highlight combined -- moving an attribute from the title into the \
highlight is NOT a loss.

Identify the critical attributes in the original title (brand, product \
type, key specs, model number, quantity/count, color, material -- \
whichever are actually present). For each, determine whether it \
survived into the combined optimized content.

Reply with ONLY a JSON object with these keys:
- "critical_attributes": list of the critical attributes found in the original title
- "missing_attributes": list of critical attributes NOT found anywhere in the optimized content (empty list if none)
- "additional_attributes_added": list of any real attribute present in the optimized content that was not literally in the original title (e.g. a spec pulled in from other product data) -- empty list if none
- "coverage_percent": integer 0-100, the percentage of critical_attributes that were preserved
- "seo_risk": one of "Low", "Medium", "High" -- High if any brand/product-type/model-number attribute is missing, Medium if only a secondary spec is missing, Low if coverage is complete
- "recommendation": one short sentence, e.g. "Approve" or what specifically needs fixing"""


def _cache_path(sku: str) -> str:
    return os.path.join(CACHE_DIR, f"{sku}.json")


def _build_user_prompt(
    product: dict,
    priority_keywords: list[str] | None,
    competitor_titles: list[str] | None,
    protected_terms: list[str] | None,
    keyword_source: str | None = None,
    keyword_details: list[dict] | None = None,
    competitor_bullets: list[dict] | None = None,
) -> str:
    details = product["details"]
    searched_model = model_number_is_searched(details.get("model_number"),
                                              keyword_details)
    lines = [
        f"Raw title (Northwind' internal title, not Amazon-optimized): {product['title']}",
        f"Brand: {details.get('brand', 'unknown')}",
        f"Category: {details.get('category', 'unknown')}",
    ]
    for key in (
        "color", "material", "real_dimensions", "weight_lbs",
        "pack_quantity", "model_number", "item_number",
    ):
        if key in details:
            lines.append(f"{key}: {details[key]}")
    if details.get("model_number"):
        lines.append(
            "Model number IS searched for this product -- real shoppers use it, "
            "so put it in the title." if searched_model else
            "Model number is NOT searched for this product -- measured against "
            "its own real search data. Leave it OUT of the title and spend "
            "those characters on an attribute or phrase people do search.")
    if details.get("description"):
        lines.append(f"Description: {details['description']}")

    features = details.get("features", [])
    feature_texts = [f["text"] if isinstance(f, dict) else f for f in features]
    if feature_texts:
        lines.append("Real features from Northwind' own product record:")
        for f in feature_texts:
            lines.append(f"  - {f}")

    # This product's own published Amazon copy, put here by
    # amazon_listing.with_live_copy. Real source, and the reason it is
    # worth showing: measured on wall_file_holder, "vertical" and
    # "space-saving" exist ONLY in the live copy; on 8in_scissors the
    # live bullets carry "Stainless Steel finish allows for added
    # durability", which the internal record does not.
    live_bullets = details.get("live_bullets") or []
    live_hi = details.get("live_item_highlights") or ""
    if live_bullets or live_hi:
        lines.append(
            "This product's OWN LIVE AMAZON COPY, already published by "
            "Northwind on this exact ASIN -- real source you may restate "
            "and combine, exactly like the features above:")
        if live_hi:
            lines.append(f"  item highlight: {live_hi}")
        for b in live_bullets:
            lines.append(f"  - {b}")

    # An Amazon listing for the same product, found by Keepa (copy_enrich).
    # Often the ONLY rich source for a product whose own record is one
    # line. It may be sold under another seller's brand, so its facts are
    # usable and its brand name never is.
    if details.get("amazon_match_title"):
        rel = details.get("amazon_match_relation") or "same product"
        mb = details.get("amazon_match_brand") or ""
        own_brand = details.get("brand") or "this product's own brand"
        lines.append(
            f"AN AMAZON LISTING FOR THE SAME PRODUCT (matched by {rel}). Its "
            f"descriptions of the product -- what it is, size, material, use -- "
            f"are real and you may restate them. "
            + (f"It is listed under the brand '{mb}'. NEVER use '{mb}' or any other "
               f"brand name except {own_brand}. "
               if mb else "")
            + "Do not copy its wording; write your own.")
        lines.append(f"  title: {details['amazon_match_title']}")
        for b in details.get("amazon_match_bullets") or []:
            lines.append(f"  - {b}")
        if details.get("amazon_match_description"):
            lines.append(f"  description: {details['amazon_match_description'][:800]}")

    # Chosen by a reviewer from the web and data-sheet values
    # (product_facts.py), so they outrank every other source here.
    if details.get("reviewer_facts"):
        lines.append(
            "FACTS CONFIRMED BY A REVIEWER, who compared the sources and chose "
            "these values. They are the most authoritative facts you have: "
            "where anything above disagrees, use these and never the other "
            "value. You may restate them:")
        for f in details["reviewer_facts"]:
            lines.append(f"  - {f.get('attribute')}: {f.get('value')}")
    for s in details.get("datasheets") or []:
        lines.append(
            f"A PRODUCT DATA SHEET the reviewer supplied ('{s.get('name')}'). "
            "Real source about this exact product; you may restate it. If it "
            "conflicts with a reviewer-confirmed fact, the confirmed fact wins:")
        lines.append("  " + (s.get("text") or "")[:6000].replace("\n", "\n  "))

    if details.get("web_facts"):
        lines.append(
            "FACTS FOUND ONLINE about this exact product, each from the page "
            "shown (matched on " + (details.get("web_match_basis") or "unknown")
            + "). Real source -- you may restate them; add nothing beyond them:")
        for f in details["web_facts"]:
            lines.append(f"  - {f.get('fact')}")

    if priority_keywords:
        # Name the real provenance. With the competitor fallback wired
        # up, claiming every keyword list came from Search Query
        # Performance would be false for half the products that have
        # one, and the model weights an instruction by how authoritative
        # it sounds.
        if keyword_source == "competitor":
            lines.append(
                "Keywords DERIVED FROM REAL COMPETITOR TITLES in this product "
                "category (no search-volume data exists for this product, so "
                "this is a weaker signal -- work them in where they genuinely "
                "fit this product and never at the cost of accuracy, highest "
                "frequency first):"
            )
        elif keyword_source == "brand_analytics":
            lines.append(
                "Real Amazon search terms (Brand Analytics: searches on which "
                "this product or the best sellers in its category are among the "
                "most-clicked results, most searched first; each one's words "
                "are all in this product's data -- work them in where they fit, "
                "highest priority first):"
            )
        elif keyword_source == "ads":
            lines.append(
                "Real shopper searches for this product type (what shoppers "
                "typed when a Northwind ad showed, ranked by purchases and "
                "clicks; not specific to this exact product -- work them in "
                "where they genuinely describe it, highest priority first):"
            )
        elif keyword_source == "smartscout":
            lines.append(
                "Search keywords this product's Amazon listing already ranks "
                "for (SmartScout organic ranks -- work these in naturally "
                "where they fit, highest priority first):"
            )
        else:
            lines.append(
                "Real high-value search keywords (from Amazon Search Query "
                "Performance for this product's own listings -- work these in "
                "naturally where they fit, highest priority first):"
            )
        for kw in priority_keywords:
            lines.append(f"  - {kw}")
    else:
        lines.append("No priority keyword data available for this product.")

    if competitor_titles:
        lines.append(
            "Real competitor titles for this product type (structural "
            "reference only -- see Step 2, do not copy wording or add "
            "attributes from these that aren't also true of THIS product):"
        )
        for t in competitor_titles:
            lines.append(f"  - {t}")

    if competitor_bullets:
        # Capped at 5 products x 5 bullets: the five category files hold
        # 379 real competitor bullets between them, which is far more
        # than a prompt can carry, and the CSVs are already ordered best
        # sales rank first.
        lines.append(
            "Real competitor bullets for this product type, from their own "
            "live Amazon listings. TOPIC reference only: they show which "
            "subjects a buyer in this category expects a bullet to cover, "
            "and roughly how long one runs (their median is 198 "
            "characters). Do NOT copy wording, and NEVER take an "
            "attribute, material, certification, included accessory, "
            "measurement or capacity from these -- those belong to a "
            "different product:")
        for c in competitor_bullets[:5]:
            lines.append(f"  {c.get('brand') or 'competitor'}:")
            for b in (c.get("bullets") or [])[:5]:
                lines.append(f"    - {str(b)[:260]}")

    if protected_terms:
        lines.append(
            "Protected terms -- these MUST appear in every candidate title "
            "(a certification, exact model number, or spec that must never "
            "be dropped):"
        )
        for term in protected_terms:
            lines.append(f"  - {term}")

    return "\n".join(lines)


def _repair_inner_quotes(blob: str) -> str:
    """Escape unescaped double quotes that sit INSIDE a JSON string value.

    Real, measured failure this exists for: asked for a description of
    a 2-inch binder, the model intermittently writes `2" rings` -- a raw
    double quote inside the JSON string, which makes the whole object
    unparseable ("Expecting ',' delimiter"). It is intermittent because
    the same prompt sometimes yields the safe "2-inch" instead, so it
    surfaces at random and reads like a flaky API. 83 of 143 catalog
    products mention an inch dimension in their own copy, so this is the
    common case rather than an edge one.

    A quote is treated as the string's real terminator only when the next
    non-whitespace character is structural (, : } ] or end of blob); any
    other quote inside a string is escaped. Used as a FALLBACK only, so a
    well-formed response is never touched by it.
    """
    out, inside, i = [], False, 0
    while i < len(blob):
        ch = blob[i]
        if ch == "\\" and inside and i + 1 < len(blob):
            out.append(blob[i:i + 2])        # keep existing escapes intact
            i += 2
            continue
        if ch == '"':
            if not inside:
                inside = True
            else:
                nxt = next((c for c in blob[i + 1:] if not c.isspace()), "")
                if nxt in (",", ":", "}", "]", ""):
                    inside = False
                else:
                    out.append("\\")        # an inch mark, not a terminator
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_json(text: str) -> dict:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in LLM response: {text!r}")
    blob = match.group(0)
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return json.loads(_repair_inner_quotes(blob))


def _check_banned_language(*texts: str) -> list[str]:
    """Python-side safety net for the LLM's own instruction to avoid
    promotional language (see module docstring for why this was added:
    two real violations already shipped before this existed). Flags,
    does not block -- a human should glance at any hit before finalizing."""
    warnings = []
    for text in texts:
        if not text:
            continue
        lowered = text.lower()
        for word in _BANNED_MARKETING_WORDS:
            if re.search(r"\b" + re.escape(word) + r"\b", lowered):
                warnings.append(
                    f"Banned marketing word '{word}' found in: {text!r} -- "
                    f"review and rephrase with a factual attribute instead."
                )
    return warnings


def _validate_candidate(
    raw_candidate: dict,
    brand: str | None,
    priority_keywords: list[str] | None,
    protected_terms: list[str] | None,
    budget: int = TITLE_MAX_CHARS,
) -> dict:
    """Re-validates one LLM-proposed title candidate through this
    project's own deterministic checks -- character budget, banned
    marketing language, and (new, from the reviewed reference repo)
    prohibited characters/brand presence/protected terms. Each
    candidate gets its own independent warnings list; nothing here
    picks a "winner" (see module docstring for why -- a human picks
    from the contact sheet, same as every image-generation candidate
    round in this project)."""
    warnings = []
    llm_title = raw_candidate.get("title", "")
    if len(llm_title) <= budget:
        title = llm_title
        item_highlights = raw_candidate.get("item_highlights") or None
    else:
        warnings.append(
            f"LLM's title was {len(llm_title)} chars, over the {budget}-char "
            f"limit despite the instruction -- falling back to rule-based truncation "
            f"of the LLM's own title text (not the original raw title)."
        )
        title, overflow, title_warnings = curate_title(llm_title, priority_keywords)
        warnings += title_warnings
        # Keep the LLM's own Item Highlight. `curate_title` offers the
        # truncated tail for that field, which was right when the field
        # was treated as title spillover and is wrong now that it has a
        # job of its own (one use-context sentence). Surface the dropped
        # text as a warning instead, so a human sees what was lost rather
        # than finding it silently pasted into a shopper-facing field.
        item_highlights = raw_candidate.get("item_highlights") or None
        if overflow:
            warnings.append(
                f"truncation dropped this from the title: {overflow!r} -- NOT "
                f"moved into the Item Highlight, which carries its own "
                f"use-context sentence. Fold it into the title or let it go.")

    warnings += _check_banned_language(title, item_highlights or "")
    warnings += check_title_compliance(title, brand=brand, protected_terms=protected_terms)

    return {
        "title": title,
        "item_highlights": item_highlights,
        "retained_terms": raw_candidate.get("retained_terms", []),
        "dropped_terms": raw_candidate.get("dropped_terms", []),
        "score_breakdown": raw_candidate.get("score_breakdown", {}),
        "warnings": warnings,
    }


_REPAIR_SYSTEM_PROMPT = """You are shortening Amazon product titles that came \
back over the character limit. For each title you are given, return a \
rewritten version that is AT MOST the stated limit, counting every \
character including spaces.

Rules:
- Keep the brand name and every must-keep term listed for that title.
- Keep the most search-valuable attributes; drop the least valuable \
  ones rather than abbreviating a word into something unreadable.
- Never invent an attribute that was not in the original title.
- Do not end mid-word or mid-attribute. The result must read as a \
  complete, deliberate title, not a sentence that stops.

Return ONLY a JSON object: {"titles": [{"index": <int>, "title": \
"<shortened>"}]} using the index given with each title."""


def _repair_over_budget(client, raw_candidates: list[dict],
                        priority_keywords: list[str] | None,
                        budget: int = TITLE_MAX_CHARS) -> tuple[list[dict], list[str]]:
    """Ask the model to SHORTEN any over-budget title, rather than cutting it.

    the content lead reported (2026-10-12) that candidate titles were being cut
    off. They were: `_validate_candidate` fell back to
    `curate_title`'s rule-based truncation, which drops whole clauses at
    a word boundary and leaves a title that reads as though it stopped
    rather than ended. Measured on the cache at the time: 4 of 33
    candidates (12%) shipped that way.

    Asking the prompt more firmly does not fix this. LLMs are
    unreliable at exact character counting -- a finding this project has
    recorded several times -- so a 75-character instruction will keep
    being missed at some rate no matter how it is worded. What DOES fix
    it is measuring the result deterministically and sending the
    failures back with their real lengths, which is what this does: one
    extra call for every over-budget candidate together, never one per
    candidate.

    Returns (candidates, warnings). A candidate the repair could not
    bring inside the budget is left exactly as it was, so
    `_validate_candidate`'s truncation still catches it as a last
    resort -- this reduces cut titles, it does not pretend to eliminate
    them, and the warning says which happened.
    """
    over = [(i, c) for i, c in enumerate(raw_candidates)
            if len(c.get("title", "")) > budget]
    if not over:
        return raw_candidates, []

    keep = ", ".join(priority_keywords or []) or "(none specified)"
    lines = [f'index {i}: ({len(c["title"])} chars, limit {budget}) {c["title"]}'
             for i, c in over]
    user = ("Shorten each of these to at most "
            f"{budget} characters.\nMust-keep terms: {keep}\n\n"
            + "\n".join(lines))

    warnings: list[str] = []
    try:
        resp = claude_call.create(client, 
            model=MODEL, max_tokens=1024,
            system=_REPAIR_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user}],
        )
        fixed = {int(t["index"]): t["title"]
                 for t in _extract_json(resp.content[0].text).get("titles", [])}
    except Exception as e:  # a repair failure must never lose the candidates
        return raw_candidates, [f"Could not run the shorten-to-fit pass ({e}); "
                                f"over-length titles fall back to truncation."]

    out = list(raw_candidates)
    for i, c in over:
        new = (fixed.get(i) or "").strip()
        if new and len(new) <= budget:
            out[i] = {**c, "title": new}
            warnings.append(
                f"Candidate {i + 1} came back {len(c['title'])} chars; rewritten "
                f"to {len(new)} to fit the {budget}-char limit rather than cut."
            )
        else:
            warnings.append(
                f"Candidate {i + 1} was {len(c['title'])} chars and the "
                f"shorten-to-fit pass could not bring it inside {budget} -- it "
                f"falls back to truncation, so check it before using it."
            )
    return out, warnings


def _thin_source_warning(product: dict) -> list[str]:
    """Warn when the product cannot supply the bullet length we ask for.

    The bullet aim is 200 characters (see _build_system_prompt), so five
    bullets want ~1000 characters of real material. Measured across the
    143-product catalog: the median product carries 427 characters of
    real feature text in total and only 7 carry 1000+. Asking a thin
    product for 200-character bullets is what produces padding, and a
    real test confirmed it -- a 1229-character product generated five
    200-character bullets with ZERO flagged claims, while a
    200-character product generated three.

    So this is the predictor, computed for free from the same source
    string both claim checks treat as the only thing a claim may rely
    on. It does NOT block: a thin product's copy is still worth having,
    it just needs the claim flags read carefully rather than skimmed.
    """
    from pipeline.copy.amazon_listing import _source_text
    details = product.get("details", {}) or {}
    src = _source_text(details, product.get("title", ""))
    have = len(src)
    want = BULLET_COUNT * 200
    if have >= want:
        return []
    return [
        f"Thin source data: {have} characters of real product data "
        f"against the ~{want} that five 200-character bullets want "
        f"({have / want:.0%}). Bullets here are likely to be padded -- "
        f"read the unsupported-claim flags before accepting them."
    ]


def _repair_low_coverage(client, raw_candidates: list[dict], keywords: list[dict] | None,
                         details: dict, budget: int,
                         floor: float = 0.25) -> tuple[list[dict], list[str]]:
    """Send back any candidate that missed the keywords, with the misses named.

    The companion to `_repair_over_budget`, and for the same reason: the
    model is asked for something it cannot verify about its own output,
    so measure the result and hand the failures back with the real
    numbers. Over-budget was measured in characters; this is measured in
    weighted keyword coverage.

    It is needed because `retained_terms` -- the only per-candidate
    keyword signal there was -- is self-reported AND reports the wrong
    thing: it lists attributes ("Northwind", "8-Inch") while the question
    is whether the real search terms landed. Measured on the live cache,
    two of one product's three candidates covered ZERO of its top three
    SQP terms while confidently listing retained_terms for each.

    `floor` is 0.25 of weighted demand, not a count: covering one
    3,000-search term is worth more than three 7-search ones, so a flat
    "cover N terms" would reward the wrong candidates. Deliberately
    lenient -- this catches a candidate that missed the keywords
    ENTIRELY, which is what was happening, and leaves genuine editorial
    tradeoffs alone.
    """
    if not keywords or not raw_candidates:
        return raw_candidates, []
    weak = []
    for i, c in enumerate(raw_candidates):
        sc = score_candidate(c.get("title", ""), keywords=keywords, details=details)
        cov = sc.get("keyword_coverage")
        if cov is not None and cov < floor:
            weak.append((i, c, sc))
    if not weak:
        return raw_candidates, []

    lines = []
    for i, c, sc in weak:
        lines.append(
            f'{i + 1}. "{c.get("title", "")}" covers {sc["keyword_coverage"]:.0%} of '
            f'search demand. It is MISSING: {", ".join(sc["keywords_missed"][:6])}')
    ask = (
        "These candidate titles missed the search terms they were given.\n\n"
        + "\n".join(lines)
        + f"\n\nRewrite each one to work in the missing terms where they are "
          f"TRUE of this product, staying within {budget} characters and keeping "
          f"every rule you were given -- brand first, no invented attributes, no "
          f"marketing words. A term that is not true of the product stays out; "
          f"say so rather than forcing it.\n\n"
          'Reply with ONLY {"rewritten": [{"index": 1, "title": "..."}]}, '
          "index being the number above."
    )
    try:
        resp = claude_call.create(client, model=MODEL, max_tokens=1200,
                                      messages=[{"role": "user", "content": ask}])
        fixed = {int(r["index"]) - 1: r["title"]
                 for r in _extract_json(resp.content[0].text).get("rewritten", [])
                 if r.get("title")}
    except Exception as e:
        return raw_candidates, [f"Could not improve keyword coverage: {e}"]

    warnings = []
    for i, c, sc in weak:
        new = fixed.get(i)
        if not new or len(new) > budget:
            warnings.append(
                f"Candidate {i + 1} covers only {sc['keyword_coverage']:.0%} of search "
                f"demand and could not be improved; missing "
                f"{', '.join(sc['keywords_missed'][:3])}.")
            continue
        after = score_candidate(new, keywords=keywords, details=details)
        if (after.get("keyword_coverage") or 0) > (sc.get("keyword_coverage") or 0):
            raw_candidates[i] = {**c, "title": new}
            warnings.append(
                f"Candidate {i + 1} rewritten: keyword coverage "
                f"{sc['keyword_coverage']:.0%} -> {after['keyword_coverage']:.0%}.")
        else:
            warnings.append(
                f"Candidate {i + 1} covers only {sc['keyword_coverage']:.0%} of search "
                f"demand; a rewrite did not improve it, so the original is kept.")
    return raw_candidates, warnings


_READS_PROMPT = """You read product titles the way a shopper does and say
whether each one actually makes sense.

You get a product's real attributes and several candidate titles. For
each one, judge ONLY how it reads -- not its SEO, not its length, not
whether you would have chosen different attributes.

Report a problem when the title:
- does not parse: a dangling clause, a missing noun, two attributes
  run together into something that is not English
- says something self-contradictory ("Right-Handed" next to
  "Ambidextrous", "Black" next to "White, Blue")
- attaches an attribute to the wrong thing, so it reads as describing
  something it does not ("8-Inch Stainless Steel Handle" when the
  BLADES are the steel part)
- names something that is not this product
- orders attributes so oddly that the product type is hard to find
- repeats an attribute in two different words ("2-Pack ... 2 Count")

Do NOT report: comma-separated attribute lists (that is the normal and
correct form for this kind of title, not a grammar error), missing
articles, Title Case, or an abbreviation a shopper would know.

Return ONLY JSON:
{"titles": [{"index": 1, "reads_well": true, "problem": ""},
            {"index": 2, "reads_well": false,
             "problem": "says Right-Handed and Ambidextrous"}]}"""


def check_titles_read_well(titles: list[str], product: dict,
                           client=None) -> list[dict]:
    """Does each title actually make grammatical and semantic sense?

    `score_candidate`'s readability check is deliberately mechanical --
    doubled punctuation, a repeated word, ending mid-phrase -- and says
    so, because no regex judges whether a sentence makes sense. This is
    the part that genuinely needs a model, so it gets its own call.

    Its OWN call, deliberately, and for a reason this project has
    already measured once: the same model, asked to count units as one
    line of a long image checklist, reported "6 units, correct" for a
    picture containing three; asked only to count, it was right every
    time. A judgement stops being made properly when it is the fourth
    item on a list of eight. Reading is the same kind of task.

    One call for all candidates together, not one per candidate.
    """
    titles = [t for t in titles if t]
    if not titles:
        return []
    d = product.get("details") or {}
    facts = {k: d[k] for k in ("brand", "color", "material", "real_dimensions",
                               "pack_quantity", "model_number") if d.get(k)}
    feats = [f["text"] if isinstance(f, dict) else f
             for f in (d.get("features") or [])][:8]
    msg = ("The product, as recorded:\n"
           + json.dumps(facts, indent=1) + "\n"
           + ("Its real features:\n" + "\n".join(f"  - {f}" for f in feats) + "\n"
              if feats else "")
           + "\nCandidate titles:\n"
           + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(titles)))
    client = client or anthropic.Anthropic()
    try:
        resp = claude_call.create(client, model=MODEL, max_tokens=900,
                                      system=_READS_PROMPT,
                                      messages=[{"role": "user", "content": msg}])
        got = {int(r["index"]) - 1: r
               for r in _extract_json(resp.content[0].text).get("titles", [])
               if r.get("index")}
    except Exception as e:
        return [{"reads_well": None, "problem": f"could not check: {e}"} for _ in titles]
    return [got.get(i, {"reads_well": None, "problem": ""}) for i in range(len(titles))]


# Module level, not inside _build_system_prompt, because the retry loop
# measures bullets against the SAME number the prompt asks for. Two
# copies would drift and the loop would chase a target the model was
# never given.
BULLET_AIM_CHARS = 200

TITLE_ATTEMPTS = 3


def _problems(candidates: list[dict], bullets: list[str], product: dict,
              keyword_details: list[dict] | None, reads: list[dict],
              rich_source: bool) -> tuple[list[str], set[str]]:
    """Everything wrong right now, as instructions plus a signature.

    Deliberately the same shape as the image pipeline's
    `fix_instructions` + `_failure_signature`, because the problem is
    identical: the model is asked for things it cannot verify about its
    own output (an exact character count, whether a keyword landed,
    whether a sentence parses), so the only way through is to measure
    the result and hand the specific failures back.

    The signature is the KINDS of failure, not their wording. Two
    attempts with the same signature mean it was told what was wrong and
    did it anyway -- a much stronger stop signal than two blind rolls,
    and the same reasoning that stopped the image runs retrying a
    capability limit three times.
    """
    fixes: list[str] = []
    kinds: set[str] = set()
    for i, c in enumerate(candidates):
        t = c.get("title", "")
        budget = c.get("budget", TITLE_MAX_CHARS)
        n = i + 1
        if len(t) > budget:
            fixes.append(f'Title {n} is {len(t)} characters, {len(t) - budget} over '
                         f'its {budget} limit. Shorten it; do not cut it off.')
            kinds.add("over_budget")
        sc = score_candidate(t, keywords=keyword_details, details=product["details"])
        cov = sc.get("keyword_coverage")
        if cov is not None and cov < 0.25 and sc.get("keywords_missed"):
            fixes.append(f'Title {n} covers only {cov:.0%} of search demand. Work in '
                         f'whichever of these are TRUE of the product: '
                         f'{", ".join(sc["keywords_missed"][:5])}.')
            kinds.add("low_coverage")
        for issue in sc.get("readability_issues") or []:
            fixes.append(f"Title {n} {issue}. Fix it.")
            kinds.add("mechanical")
        rd = reads[i] if i < len(reads) else {}
        if rd.get("reads_well") is False and rd.get("problem"):
            fixes.append(f"Title {n} does not read properly: {rd['problem']}. Rewrite it.")
            kinds.add("reads")

    # DISTINCTNESS, per tier. Found the hard way: the retry loop pushes
    # every candidate toward the same keyword-optimal phrasing, and on a
    # real run the two 75-character candidates converged to a
    # byte-identical string. The whole point is giving the business real
    # options to choose between, so two copies of one answer is a
    # failure even though each copy passes every other check.
    for tier in ("amazon_75", "legacy_long"):
        group = [(i + 1, c.get("title", "")) for i, c in enumerate(candidates)
                 if c.get("tier") == tier and c.get("title")]
        dupes = []
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                ta, tb = group[a][1], group[b][1]
                if ta == tb:
                    dupes.append((group[a][0], group[b][0], "identical"))
                else:
                    wa, wb = set(_norm_words(ta)), set(_norm_words(tb))
                    if wa and len(wa & wb) / len(wa | wb) > 0.9:
                        dupes.append((group[a][0], group[b][0], "almost the same words"))
        for x, y, why in dupes:
            fixes.append(f"Titles {x} and {y} are {why}. Make them genuinely "
                         f"different options -- change which attributes lead, or "
                         f"which keyword phrase is worked in, so there is a real "
                         f"choice between them.")
            kinds.add("duplicate")

    # Bullets, and ONLY where the product can actually support it.
    # Pushing length on a thin product is what produced fabrication
    # before -- see _thin_source_warning -- so a short bullet on a thin
    # product is the correct outcome, not a defect to fix.
    if rich_source and bullets:
        short = [i + 1 for i, b in enumerate(bullets) if len(b) < BULLET_AIM_CHARS * 0.6]
        if short:
            fixes.append(
                f"Bullets {', '.join(map(str, short))} are well under the "
                f"{BULLET_AIM_CHARS}-character aim and this product has enough real "
                f"material to say more. Expand them using attributes already in the "
                f"source -- state the real specs more completely. Do NOT add a claim, "
                f"use case, audience or benefit that is not in the data; a shorter "
                f"honest bullet still beats a padded invented one.")
            kinds.add("thin_bullets")
    # Style rules from the content team (the copy reviewer, 2026-11-02). Exact, so
    # a breach is handed back like any other measured failure.
    if bullets:
        from pipeline.copy.amazon_listing import check_bullet_style
        for v in check_bullet_style(bullets, product["details"].get("brand", "")):
            fixes.append(f'Bullet {v["bullet"]} breaks the "{v["rule"]}" rule '
                         f'("{v["found"]}"). Rewrite it without that.')
            kinds.add("bullet_style")
    # Restricted claims and other companies' trademarks (the content lead, 2026-11-06).
    from pipeline.copy.amazon_listing import check_restricted_claims
    parts = {f"Bullet {i + 1}": b for i, b in enumerate(bullets or [])}
    for i, c in enumerate(candidates):
        parts[f"Title {i + 1}"] = c.get("title", "")
        parts[f"Item Highlight {i + 1}"] = c.get("item_highlights", "")
    for v in check_restricted_claims(parts, product.get("details") or {}, product.get("title", "")):
        fixes.append(f'{v["where"]} has "{v["found"]}": {v["rule"]}. Remove it or say it '
                     f'another way that makes no such claim.')
        kinds.add("restricted_claim")
    return fixes, kinds


def generate_listing_content(
    product: dict,
    sku: str,
    priority_keywords: list[str] | None = None,
    competitor_titles: list[str] | None = None,
    protected_terms: list[str] | None = None,
    # After protected_terms on purpose: inserting it before would shift
    # every positional argument after it for any caller that does not
    # use keywords.
    competitor_bullets: list[dict] | None = None,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    # Candidates at the PRE-2026 allowance, alongside the compliant
    # ones. For Walmart/Target (longer limits), the exempt Amazon
    # categories, and so a reviewer can see what 75 characters cost.
    num_long_candidates: int = DEFAULT_NUM_LONG_CANDIDATES,
    long_title_max: int = TITLE_LEGACY_MAX_CHARS,
    keyword_source: str | None = None,
    keyword_details: list[dict] | None = None,
    marketplace: str = DEFAULT_MARKETPLACE,
    force: bool = False,
) -> dict:
    """Returns {"candidates": [{"title", "item_highlights",
    "retained_terms", "dropped_terms", "score_breakdown", "warnings"},
    ...], "bullets": [...], "warnings": [...], "raw_llm_output": {...},
    "cached": bool}.

    Generates `num_candidates` distinct, independently-scored title
    candidates rather than one auto-picked title -- deliberately does
    NOT select a "best" one; that's a human decision, same as every
    other multi-candidate contact sheet in this project (see module
    docstring). `protected_terms`: real terms (certifications, an exact
    model number) that must survive into every candidate -- checked via
    amazon_listing.check_title_compliance, not just asked for in the
    prompt.

    Cached at curated_listings/llm_cache/<sku>.json -- a second call for
    the same sku returns the cached result without a new API call unless
    force=True. This is the idempotency mechanism (see module docstring
    for why the LLM call itself can't be relied on to be idempotent)."""
    cache_path = _cache_path(sku)
    if not force and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        cached["cached"] = True
        return cached

    # This product's own published Amazon copy becomes source, for the
    # prompt AND for both claim checks, by merging it in ONCE here. Done
    # in one place deliberately: the prompt, _source_text,
    # check_claims_against_data and check_claims_supported must agree
    # about what counts as source, and this project has already paid for
    # two code paths disagreeing on exactly that.
    product = {**product, "details": with_live_copy(product["details"], sku)}

    client = anthropic.Anthropic()
    system_prompt = _build_system_prompt(num_candidates, num_long_candidates,
                                         long_title_max)
    user_prompt = _build_user_prompt(product, priority_keywords, competitor_titles,
                                    protected_terms, keyword_source, keyword_details,
                                    competitor_bullets)
    # RETRY LOOP, the same shape as the image pipeline's. Previously
    # each problem got ONE one-shot repair pass (over budget, low
    # coverage) and "does not read properly" got none at all -- it only
    # warned. Measured consequence on the live cache: bullets sat at a
    # median of 128 characters against a 200 aim with only 8% reaching
    # it, and a title flagged as unreadable shipped unchanged.
    #
    # Now: measure everything, hand back every specific failure at once,
    # and stop as soon as it is clean OR the same KINDS of failure come
    # back twice -- which means it was told and did it anyway, not a bad
    # roll. Exactly the reasoning that stopped the image runs retrying a
    # capability limit.
    brand = product["details"].get("brand")
    rich_source = not _thin_source_warning(product)
    messages = [{"role": "user", "content": user_prompt}]
    raw_output: dict = {}
    attempt_notes: list[str] = []
    previous_kinds: set | None = None
    attempts_used = 0

    for attempt in range(1, TITLE_ATTEMPTS + 1):
        attempts_used = attempt
        response = claude_call.create(client, model=MODEL, max_tokens=2600,
                                          system=system_prompt, messages=messages)
        raw_text = response.content[0].text
        raw_output = _extract_json(raw_text)

        shorts = [{**c, "budget": TITLE_MAX_CHARS, "tier": "amazon_75"}
                  for c in raw_output.get("candidates", [])]
        longs_r = [{**c, "budget": long_title_max, "tier": "legacy_long"}
                   for c in (raw_output.get("long_candidates", [])
                             if num_long_candidates > 0 else [])]
        both = shorts + longs_r
        bl = raw_output.get("bullets", []) or []

        # Reading is a judgement, so it only runs when the cheap,
        # deterministic checks are already satisfied -- no point paying
        # to be told a 90-character title reads badly when it is about
        # to be rewritten for length anyway.
        cheap, cheap_kinds = _problems(both, bl, product, keyword_details,
                                       [{} for _ in both], rich_source)
        reads = ([] if cheap_kinds & {"over_budget", "low_coverage", "mechanical"}
                 else check_titles_read_well([c.get("title", "") for c in both],
                                             product, client=client))
        fixes, kinds = _problems(both, bl, product, keyword_details,
                                 reads or [{} for _ in both], rich_source)
        if not fixes:
            break
        if kinds == previous_kinds or attempt == TITLE_ATTEMPTS:
            attempt_notes.append(
                f"After {attempt} attempt(s), still: " + " ".join(fixes[:4])
                + (" — same problems as the attempt before, so it was not "
                   "retried again." if kinds == previous_kinds else ""))
            break
        previous_kinds = kinds
        attempt_notes.append(f"Attempt {attempt}: " + "; ".join(sorted(kinds)))
        messages += [
            {"role": "assistant", "content": raw_text},
            {"role": "user", "content":
                "Some of that did not meet the rules you were given. Measured:\n\n"
                + "\n".join(f"- {f}" for f in fixes)
                + "\n\nReturn the COMPLETE JSON object again in the same shape, "
                  "with those fixed and everything else unchanged."},
        ]

    raw_candidates = raw_output.get("candidates", [])
    repair_warnings = list(attempt_notes)
    candidates = [
        _validate_candidate(c, brand, priority_keywords, protected_terms)
        for c in raw_candidates
    ]
    for c in candidates:
        c["budget"] = TITLE_MAX_CHARS
        c["tier"] = "amazon_75"
        # MEASURED, beside the model's own score_breakdown. One is
        # checkable and the other is the model marking its own homework;
        # the UI labels which is which.
        c["measured"] = score_candidate(c.get("title", ""), keywords=keyword_details,
                                        details=product["details"],
                                        product_title=product.get("title", ""))

    long_candidates = []
    if num_long_candidates > 0:
        for c in raw_output.get("long_candidates", []):
            v = _validate_candidate(c, brand, priority_keywords, protected_terms,
                                    budget=long_title_max)
            v["budget"] = long_title_max
            v["tier"] = "legacy_long"
            v["measured"] = score_candidate(v.get("title", ""), keywords=keyword_details,
                                            details=product["details"],
                                            product_title=product.get("title", ""))
            long_candidates.append(v)

    llm_bullets = raw_output.get("bullets", [])
    bullets, bullet_warnings = curate_bullets(llm_bullets)
    bullet_warnings += _check_banned_language(*bullets)
    bullet_warnings += repair_warnings
    bullet_warnings += _thin_source_warning(product)

    all_cands = candidates + long_candidates
    for c, verdict in zip(all_cands,
                          check_titles_read_well([c.get("title", "") for c in all_cands],
                                                 product, client=client)):
        c["reads"] = verdict
        if verdict.get("reads_well") is False and verdict.get("problem"):
            c.setdefault("warnings", []).append("Reads badly — " + verdict["problem"])

    result = {
        "candidates": candidates,
        "long_candidates": long_candidates,
        "bullets": bullets,
        "warnings": bullet_warnings,
        "raw_llm_output": raw_output,
        "cached": False,
        # Why this is stored rather than recomputed for display: these
        # are the inputs that produced THIS content, and the keyword
        # data on disk can change (a fresh SQP export, new competitor
        # rows). A reviewer asking "why does the title say this?" needs
        # what the generator was actually given, not what it would be
        # given today.
        "audit": {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "model": MODEL,
            "marketplace": marketplace,
            "attempts": attempts_used,
            "keyword_source": keyword_source or ("provided" if priority_keywords else "none"),
            # Two records on purpose: `keywords_used` is the literal
            # list of strings the prompt received, which is the audit;
            # `keyword_details` carries the search volume / frequency
            # behind them, which only the review UI needs.
            "keywords_used": list(priority_keywords or []),
            "keyword_details": list(keyword_details or []),
            "competitor_titles_used": list(competitor_titles or []),
            "competitor_bullets_used": [
                {"brand": c.get("brand", ""), "bullets": list(c.get("bullets") or [])}
                for c in (competitor_bullets or [])[:5]],
            "live_copy_used": bool(product["details"].get("live_bullets")
                                   or product["details"].get("live_item_highlights")),
            "protected_terms": list(protected_terms or []),
            "user_prompt": user_prompt,
            "system_prompt": system_prompt,
        },
    }

    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


def qa_check_coverage(original_title: str, optimized_title: str, item_highlights: str | None) -> dict:
    """Separate QA pass, implementing the "attribute-preservation
    coverage" role from the supplied framework -- distinct from
    generate_listing_content's own safety net, which only checks
    character budgets and banned words, never whether the OPTIMIZED
    content actually still says everything the ORIGINAL title said.

    Deliberately a real second LLM call, not a Python string-overlap
    check: the framework explicitly requires comparing by CONCEPT (unit
    normalization, "moved" vs "lost") rather than literal keyword
    matching, which is exactly the kind of judgment a plain substring
    check can't make reliably. Not cached -- cheap, and meant to be
    re-run any time the optimized content changes."""
    client = anthropic.Anthropic()
    combined_optimized = optimized_title + (f" | {item_highlights}" if item_highlights else "")
    user_prompt = (
        f"Original title: {original_title}\n\n"
        f"Optimized Item Name: {optimized_title}\n"
        f"Optimized Item Highlight: {item_highlights or '(none)'}\n"
        f"Combined optimized content: {combined_optimized}"
    )
    response = claude_call.create(client, 
        model=MODEL,
        max_tokens=1024,
        system=_QA_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return _extract_json(response.content[0].text)


# --- Are the generated CLAIMS supported by the product data? ----------
# The business stakeholders' own example: a generated bullet once
# described a product as "moisture-free", a property nothing in its data
# states. amazon_listing.check_claims_against_data already catches a
# fabricated NUMBER exactly and for free; this is the half that needs
# judgement, because "keeps pages lying flat" is a legitimate
# restatement of "D-ring design" and no string match will ever confirm
# it. Same reasoning as qa_check_coverage: a real second call, because
# the question is conceptual.
#
# Not cached, and not run automatically: it costs a call, and it is
# meant to be re-run whenever the copy changes.
_CLAIMS_SYSTEM_PROMPT = """You are an Amazon listing compliance reviewer. \
You are given a product's REAL SOURCE DATA and the MARKETING COPY written \
from it. Your only job is to find claims in the copy that the source data \
does not support.

Rules:
- A claim is SUPPORTED if the source data states it, or if it is a plain \
restatement or direct consequence of something the source data states. \
"Keeps pages lying flat" is supported by "D-ring design". "Holds 220 \
sheets" is supported by a stated 220-sheet capacity.
- A claim is UNSUPPORTED if nothing in the source data establishes it. \
Typical cases: a material, treatment or property that is never mentioned \
(moisture-free, antimicrobial, acid-free, recycled); a certification or \
standard (FSC, ANSI, BPA-free); a performance or durability claim with no \
basis; a use case, room, occupation or audience the data never names.
- A LENGTHENED LIST is unsupported, and is easy to miss, so check for it \
specifically. Where the source data says what something holds, fits or \
is for, the copy must not add further examples: an item that is \
plausible for that kind of product is still unsupported if the data \
never names it. BEFORE reporting one, search the WHOLE source data for \
that item -- every title, feature line and description, not just the \
line the bullet is closest to. An item named ANYWHERE in the source is \
supported, even if it appears in a different feature from the one the \
bullet is about. Report only genuinely new items, severity low unless an \
added item implies a capability the product may not have.
- Judge ONLY against the source data given. Do not use outside knowledge \
of the brand or product line, and do not assume an unstated property is \
true because it is typical for this kind of product.
- Treat the source data as ONE POOL of facts. A bullet may draw on any \
part of it, so a word or spec that appears anywhere in the title, any \
feature line or the description is supported no matter which bullet \
uses it. Never report something as unsupported without first checking \
the whole source for it.
- Where the source data CONTRADICTS itself (for example a title saying \
"right and left handed" while a feature says "designed for right-handed \
use"), say so: report the copy's claim with severity high and explain \
that the source disagrees with itself, because that needs a human \
decision rather than a silent choice between the two.
- Generic marketing language that asserts no factual property ("stay \
organized") is NOT a claim. Do not report it.
- Be specific: quote the exact phrase, do not paraphrase it.

Return ONLY valid JSON:
{
  "unsupported_claims": [
    {"phrase": "<exact words from the copy>",
     "where": "title" | "item_highlights" | "bullet 1" ... ,
     "why": "<what the source data would need to say for this to be fine>",
     "severity": "high" | "medium" | "low"}
  ],
  "verdict": "clean" | "issues",
  "summary": "<one sentence>"
}
Severity: high = a factual property, certification or safety/compliance \
claim; medium = a specific capability with no stated basis; low = a soft \
implication worth a second look."""


def check_claims_supported(product: dict, *, title: str = "",
                           item_highlights: str = "",
                           bullets: list[str] | None = None,
                           description: str = "") -> dict:
    """Claims in the copy that the product's own data does not support.

    Returns the model's JSON: {"unsupported_claims": [...], "verdict",
    "summary"}. Pair it with amazon_listing.check_claims_against_data,
    which covers fabricated numbers exactly and costs nothing.
    """
    from pipeline.copy.amazon_listing import _source_text
    details = product.get("details", {}) or {}
    src = _source_text(details, product.get("title", ""))
    copy_lines = []
    if title:
        copy_lines.append(f"title: {title}")
    if item_highlights:
        copy_lines.append(f"item_highlights: {item_highlights}")
    for i, b in enumerate(bullets or []):
        copy_lines.append(f"bullet {i + 1}: {b}")
    if description:
        copy_lines.append(f"description: {description}")

    user_prompt = ("REAL SOURCE DATA (the only thing a claim may rely on):\n"
                   f"{src}\n\n"
                   "MARKETING COPY TO CHECK:\n" + "\n".join(copy_lines))
    client = anthropic.Anthropic()
    response = claude_call.create(client, 
        model=MODEL,
        max_tokens=1536,
        system=_CLAIMS_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return _extract_json(response.content[0].text)


# --- Description generation, added 2026-09-04 --------------------------
# Real, previously-unaddressed gap: amazon_listing.curate_description
# only ever VALIDATES/truncates whatever raw description already sits in
# product_data/*.json -- it was never rewritten/optimized the way the
# title and bullets were. This closes that gap with the same LLM-plus-
# safety-net pattern already proven for titles (generate_listing_
# content) and A+ Content text (amazon_aplus_content.generate_module_
# text) -- same model, same idempotent on-disk cache, same banned-
# language re-validation, same "the LLM's own stated length isn't
# trusted, curate_description's real byte-count truncation is the
# actual enforcement" safety net.
DESCRIPTION_CACHE_DIR = os.path.join("curated_listings", "description_cache")

# The anti-invention half of this prompt is deliberately a near-copy of
# the bullet prompt's (step-4 block above), because that wording was
# arrived at by measurement: the bullet prompt ALSO once carried only a
# single "never invent a claim" sentence and still produced three
# fabrications in five bullets, and what fixed it was the enumerated
# defect list plus worked examples, not more prohibition. This prompt
# had the one-sentence version until 2026-10-13 and failed the same
# way -- a real 8in_scissors description added "eliminating the
# looseness that can develop in standard scissors", "reduce hand
# fatigue during extended cutting sessions" and "the enhanced edge
# retention of titanium coating", none of which its source data states.
# Note the extra trap specific to THIS field: a description is asked
# for prose that gives a fuller sense of the product, which is itself
# an invitation to explain what an attribute implies -- so "fuller" has
# to be defined as stating the real attributes more completely, or the
# positive ask beats the prohibition again.
_DESCRIPTION_SYSTEM_PROMPT = f"""Act as a Senior Amazon Merchandising Manager writing the \
long-form Product Description for an office-supply listing -- the free-text \
block shown below the bullet points, distinct from both the title and the \
bullets.

Write 2-4 short paragraphs of readable prose (not another bullet list, not a \
repeat of the title) that gives a shopper a fuller sense of the product than \
the terse bullets do.

"Fuller" means stating the product's REAL attributes more completely and in \
connected prose -- the actual measurements, materials, capacities, counts and \
mechanisms the source data carries, with their units, joined into sentences \
that read naturally. It does NOT mean adding what those attributes imply. \
Every clause must be traceable to a specific phrase in the source data.

Do NOT add any of the following. Each is a real defect that has shipped \
before in this exact field:
- a property the data never states (a pivot described as "reinforced" is NOT \
  therefore proof against parts loosening; a "titanium coating" does NOT \
  therefore provide edge retention)
- a benefit or mechanism inferred from a stated attribute (a handle described \
  as "ergonomic, for comfort and control" does NOT become one that "reduces \
  hand fatigue during extended sessions")
- a comparison with other products, named or unnamed ("unlike standard \
  scissors", "eliminating the looseness that develops over time")
- any extra material, item, use case, room, occupation, task or audience the \
  data never names. If the data lists what something cuts, holds or is for, \
  reproduce that list EXACTLY -- never lengthen it with a plausible extra \
  example, and never name a user, a place or a task the data does not
- an inference about performance, durability, certification or compliance

If you find yourself writing a clause that explains what an attribute MEANS \
or implies for the shopper, delete it. Prose is the format; inference is not \
licensed by it. A shorter description that is entirely true beats a longer \
one carrying a single invented clause.

If the source data CONTRADICTS ITSELF about an attribute (for example a title \
saying "right and left handed" while a feature says "designed for right-\
handed use"), omit that attribute from the description entirely rather than \
picking a side -- the title and this description are both live on the same \
listing, and asserting what the title denies is worse than saying nothing.

Hard requirement: the full description must be under {DESCRIPTION_MAX_BYTES} \
bytes (UTF-8), including all whitespace and punctuation.

Do NOT use promotional/marketing filler words: {", ".join(_BANNED_MARKETING_WORDS)}, \
or generic "for office/school/home" framing not supported by the source \
data. When forced to choose between a marketing-sounding word and a plain \
factual attribute, always choose the factual attribute. Do not mention \
price, discounts, "buy now," or any competitor product or brand name.

Only <br> is a permitted HTML tag (for paragraph breaks) -- write plain \
text otherwise, no other markup.

Reply with ONLY a JSON object: {{"description": "..."}}"""


def _description_cache_path(sku: str) -> str:
    return os.path.join(DESCRIPTION_CACHE_DIR, f"{sku}.json")


def generate_description(product: dict, sku: str, force: bool = False, *,
                         priority_keywords: list[str] | None = None,
                         competitor_titles: list[str] | None = None,
                         competitor_bullets: list[dict] | None = None,
                         keyword_source: str | None = None,
                         keyword_details: list[dict] | None = None) -> dict:
    """Returns {"description", "warnings", "cached", "audit"}.

    Cached at curated_listings/description_cache/<sku>.json -- same
    idempotency mechanism and reasoning as generate_listing_content and
    amazon_aplus_content.generate_module_text (an LLM call is not
    reliably deterministic even at temperature 0, so this generates
    ONCE per sku and reuses the cached result unless force=True).

    The keyword arguments were added 2026-10-12 and close the same gap
    the title/bullet generator had: this call passed
    `_build_user_prompt(product, None, None, None)`, so the single
    largest block of indexed visible copy in a listing -- 2000 bytes of
    it -- was written with no sight of the real search terms, while the
    75-character title got them. Same tiering as the title
    (`keyword_source` names which of real SQP / competitor-derived
    produced them, so the prompt can say how much weight to give them
    rather than implying first-party funnel data it may not have).

    The audit is stored rather than rebuilt from today's code, for the
    reason the title's own audit records: the rules change, and a
    reconstruction would describe rules the copy was never written
    under. A cached result from before this says so.
    """
    cache_path = _description_cache_path(sku)
    if not force and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        cached["cached"] = True
        return cached

    # Same merge as generate_listing_content, and for the same reason:
    # the description is claim-checked against _source_text, so it must
    # be written against the same source pool the check will use.
    product = {**product, "details": with_live_copy(product["details"], sku)}
    user_prompt = _build_user_prompt(product, priority_keywords,
                                     competitor_titles, None,
                                     keyword_source=keyword_source,
                                     keyword_details=keyword_details,
                                     competitor_bullets=competitor_bullets)
    client = anthropic.Anthropic()
    response = claude_call.create(client, 
        model=MODEL,
        max_tokens=1024,
        system=_DESCRIPTION_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    parsed = _extract_json(response.content[0].text)
    raw_description = parsed.get("description", "").strip()

    # Same safety net as every other generated field in this project:
    # don't trust the LLM's own stated length, re-validate through the
    # real deterministic checker.
    description, warnings = curate_description(raw_description)
    warnings += _check_banned_language(description)

    result = {
        "description": description,
        "warnings": warnings,
        "cached": False,
        "audit": {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "model": MODEL,
            "marketplace": "amazon",
            "keyword_source": keyword_source or "none",
            "keywords_used": list(priority_keywords or []),
            "keyword_details": list(keyword_details or []),
            "competitor_titles_used": list(competitor_titles or []),
            "competitor_bullets_used": [
                {"brand": c.get("brand", ""), "bullets": list(c.get("bullets") or [])}
                for c in (competitor_bullets or [])[:5]],
            "live_copy_used": bool(product["details"].get("live_bullets")
                                   or product["details"].get("live_item_highlights")),
            "system_prompt": _DESCRIPTION_SYSTEM_PROMPT,
            "user_prompt": user_prompt,
        },
    }
    os.makedirs(DESCRIPTION_CACHE_DIR, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2)
    return result
