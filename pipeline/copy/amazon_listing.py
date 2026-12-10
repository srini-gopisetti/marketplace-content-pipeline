"""
Amazon Marketplace content-curation stage.

Takes this pipeline's real product data (the `{"title": ..., "details":
{...}}` shape `product_api.get_product_api().get_product(sku)` already
returns) and validates/reformats it against Amazon's real listing
content rules -- title, bullet points, description, backend search
terms, main image -- flagging anything that needs a human decision
rather than silently guessing.

Deliberately a SEPARATE stage from image generation, not a rewrite of
it: reuses the same product data and generated images this pipeline
already produces, the same way `backend.py`/`product_api.py` are
pluggable stages rather than one monolithic script.

**Rules sourced from live web research (2026-08-28), NOT Amazon's own
Seller Central docs directly** -- same caveat this project's own
"Amazon Marketplace image rules" section (see CLAUDE.md) already
carries for the image side. Confidence varies by rule -- see each
constant's own comment. The TITLE_MAX_CHARS=75 rule is the one
high-confidence exception: corroborated by many independent sources
citing a specific Seller Central announcement (posted 2026-06-10,
effective 2026-07-27 -- already in effect as of today) and a real
Seller Central forum thread. Everything else here is a best-effort
synthesis of current seller-guide consensus and should be re-verified
against actual Seller Central docs (or your own team's known
requirements) before a real submission -- this module makes that
re-verification easier by keeping every rule as one named constant
with its own sourcing note, not scattered magic numbers.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from PIL import Image

# --- Title -------------------------------------------------------------
# The POLICY is real and the ENFORCEMENT is not, and this constant has
# to say both because it was previously labeled HIGH CONFIDENCE in a
# way that read as "titles over this are impossible". They are not.
#
# The policy: effective 2026-07-27 for all categories except Books/
# Music/Video/DVD (which keep the older ~200-char allowance). Announced
# 2026-06-10 in Seller Central ("Updates to improve your product titles
# begin on July 27"), corroborated by a Seller Central forum thread and
# several independent seller-tool writeups.
#
# MEASURED AGAINST LIVE AMAZON, 2026-10-20, after the business pushed
# back that plenty of listings are still long. They were right:
#
#     this catalog's own live titles   140 sampled   10% over 75   median 66, max 135
#     competitor titles in our categories 143 sampled  52% over 75   median 82, max 206
#                                                                    31 of 143 over 150
#
# So nothing is being forcibly truncated, and OUR titles are shorter
# than our competitors' -- median 66 against 82 -- which is a search-
# coverage disadvantage, not compliance.
#
# What that evidence does NOT settle, and nobody should pretend it
# does: every long title of ours that can be dated was listed before
# the rule (latest 2025-03-20), so these are grandfathered. Whether a
# NEW submission or an UPDATE to an existing ASIN is accepted over 75
# is untested, and matters here because this catalog is updating live
# ASINs. One update with an 85-char title would settle it.
#
# Amazon also auto-rewrites over-limit titles with its own AI
# (brand-registered sellers get a 14-day review window; others do not),
# which is a reason to choose the wording deliberately either way.
TITLE_MAX_CHARS = 75   # CONFIRMED by the content lead 2026-11-02 (via Irene)

# The allowance BEFORE Amazon's 2026-07-27 cut, and still the live limit
# in three places, which is why it is a named constant rather than
# history: the exempt categories (Books, Music, Video, DVD); Walmart and
# Target, whose own title limits are far longer than 75 and which this
# catalog is being syndicated to; and as a straight comparison, so a
# reviewer can see what the 75-char version had to give up rather than
# guessing.
TITLE_LEGACY_MAX_CHARS = 200
# New companion field Amazon introduced alongside the 75-char cut, for
# whatever no longer fits in the title -- also searchable/indexed.
ITEM_HIGHLIGHTS_MAX_CHARS = 125   # CONFIRMED by the content lead 2026-11-02

# --- Bullet points (Key Product Features) -------------------------------
# MEDIUM CONFIDENCE on the hard cap, now with real evidence against the
# conservative reading. Sources disagreed (255 most often for
# third-party/Seller Central, some citing 500 for Vendor Central), so
# this module took 255. Then 379 real competitor bullets were fetched
# from live Amazon listings in these five categories (2026-10-20,
# competitor_data/bullets/) and measured: 90 of them (24%) exceed 255,
# the longest is exactly 500, and NONE exceed 500. Same shape as the
# measured finding about the 75-character title rule -- a documented
# limit the marketplace is not enforcing at the figure we assumed. 500
# looks like the real cap.
#
# 255 is kept anyway for now, because it is not currently binding: the
# AIM is 200 and our longest generated bullet is 252. Raising it only
# matters once bullets are asked to run longer, and it is a compliance
# change for the business to make rather than one to take off a
# competitor sample.
#
# 200 as the aim is now corroborated rather than just "best practice":
# the median of those same 379 real competitor bullets is 198.
BULLET_COUNT = 5
BULLET_SOFT_LIMIT_CHARS = 200
BULLET_HARD_LIMIT_CHARS = 255


# --- Bullet style rules, from the copy reviewer via the content lead, 2026-11-02 -------------
# "Brief descriptive text, called out via a bullet point, regarding a
# specific aspect of the product. These display directly under or next to
# your product photo, it is useful to put interesting information in
# these fields. Do NOT use all caps or abbreviations. Please do NOT use
# for fabric content, care instructions or country as these are
# populated in different fields."
# She did not answer whether bullets may exceed 255, so the cap stays.

# Upper-case tokens that are not "all caps" writing: standard acronyms a
# shopper reads as words. A brand's own wordmark (Northwind) and anything
# containing a digit (model numbers, ST55043) are allowed separately.
_ALLOWED_CAPS = {
    "USB", "LED", "LCD", "HDMI", "UV", "PVC", "BPA", "ANSI", "FSC", "UL",
    "AC", "DC", "HP", "ID", "PDF", "TV", "PC", "CD", "DVD", "ISO", "ASTM",
    "NSF", "EPA", "SDS", "OSHA", "ADA", "AAA", "AA", "RFID", "USA", "US",
    "GHS", "ADF", "DPI", "PPM", "RGB", "SKU", "UPC", "XL", "XXL", "BIFMA",
    "CSA", "ETL", "GFCI", "LLC", "AM", "PM", "OK", "ABS", "PET", "HDPE",
    "LDPE", "PP", "PS", "EVA", "CPSIA", "TSA", "IQ", "VOC", "BTU", "WIFI",
    "SATA", "NAND", "TLC", "MLC", "SSD", "HDD", "RAM", "MIMO", "OFDMA",
    "DECT", "II", "III", "IV", "NVME", "PCIE", "GB", "TB", "MB", "GHZ",
}

# Merchant shorthand. Standard units (oz, lb, in, mm) are deliberately NOT
# here: "8 fl oz" is how a shopper reads a drink, and fighting it would
# make bullets worse. The prompt asks for units in words where natural.
_ABBREVIATIONS = re.compile(
    r"(?<![A-Za-z])(pk|pks|ct|qty|w/o?|approx\.?|asst|assrtd|blk|wht|pcs|"
    r"shts?|ea|dz|doz|ctn|bx|hvy|dty|lg|sm|med|reg|std|w/)(?![A-Za-z])", re.I)

_FORBIDDEN_TOPICS = [
    ("fabric content", re.compile(
        r"\b(\d{1,3}\s*%\s*(cotton|polyester|nylon|spandex|rayon|wool|linen|acrylic)"
        r"|fabric content|fiber content)\b", re.I)),
    ("care instructions", re.compile(
        r"\b(machine[- ]wash\w*|hand[- ]wash\w*|dry[- ]clean\w*|tumble[- ]dry\w*|"
        r"line dry|do not bleach|wipe clean|care instructions?|launder\w*|"
        r"dishwasher[- ]safe)\b", re.I)),
    ("country of origin", re.compile(
        r"\b((?i:made in) (the )?[A-Z][a-z]+(?: [A-Z][a-z]+)?|country of origin|"
        r"(?i:imported from)|(?i:assembled in) (the )?[A-Z][a-z]+(?: [A-Z][a-z]+)?)\b")),
]


def check_bullet_style(bullets: list[str], brand: str = "") -> list[dict]:
    """Breaches of the bullet style rules above, per bullet. Exact and
    free, so a breach can be handed back to the generator as a fix."""
    brand_tokens = {t.upper() for t in re.findall(r"[A-Za-z]+", brand or "")}
    out = []
    for i, b in enumerate(bullets or []):
        if not b:
            continue
        # "All caps" means words written in capitals, not acronyms: a lone
        # USB-C, DECT or CONUS is how those are spelled. So flag a RUN of
        # two or more capitalised words ("HEAVY DUTY") or a bullet that is
        # mostly capitals. Measured on 53 cached products: single tokens
        # were 32 false flags and 0 real ones.
        def exempt(w: str) -> bool:
            if any(ch.isdigit() for ch in w):           # model numbers, sizes
                return True
            parts = [x for x in re.split(r"[-/&']", w) if x]
            return all(x in _ALLOWED_CAPS or x in brand_tokens or len(x) <= 1
                       for x in parts)

        runs, cur, shout, total = [], [], 0, 0
        for raw in b.split():
            w = raw.strip(".,;:!?()[]\"“”")
            if not any(ch.isalpha() for ch in w):
                continue
            letters = sum(ch.isalpha() for ch in w)
            if w.isupper() and letters >= 2 and not exempt(w):
                cur.append(w)
                shout += letters
            else:
                if len(cur) >= 2:
                    runs.append(" ".join(cur))
                cur = []
            if not exempt(w):
                total += letters
        if len(cur) >= 2:
            runs.append(" ".join(cur))
        mostly = total >= 20 and shout / total > 0.5
        if runs or mostly:
            out.append({"bullet": i + 1, "rule": "all caps",
                        "found": ", ".join(runs) or b[:60]})
        ab = [m.group(0) for m in _ABBREVIATIONS.finditer(b)]
        if ab:
            out.append({"bullet": i + 1, "rule": "abbreviation",
                        "found": ", ".join(dict.fromkeys(ab))})
        for topic, rx in _FORBIDDEN_TOPICS:
            m = rx.search(b)
            if m:
                out.append({"bullet": i + 1, "rule": f"{topic} (has its own field)",
                            "found": m.group(0)})
    return out


# --- Restricted claims and trademarks (the content lead, 2026-11-06) --------------
# A starting list from the meeting. the content lead is collecting Amazon's and
# Northwind' full rules; add them here.
#
# Pesticide claims (killing germs, bacteria, viruses, mould, insects) make
# a product a pesticide in Amazon's and the EPA's eyes and need an EPA
# registration, so they are allowed only when our own product data makes
# them. Safety claims are banned outright on pesticide labels (40 CFR
# 156.10: "safe", "non-toxic", "harmless"), so on a pesticide-type product
# they are always flagged. On anything else (markers, glue) "non-toxic"
# is a real, common claim, so it is flagged only when the data doesn't
# say it.
_PESTICIDE_CLAIM = re.compile(
    r"\b(anti-?bacterial|anti-?microbial|anti-?viral|disinfect\w*|sanitiz\w*|steriliz\w*|"
    r"germicid\w*|(kills?|destroys?|eliminates?|removes?|reduces?)( up to)? (\d+(\.\d+)?% of )?"
    r"(harmful |household |common )?(germs|bacteria|viruses|microbes|mold|mould|mildew|"
    r"insects|bugs|fleas|ticks|mosquitoes)|"
    r"(mold|mould|mildew)[- ]resistant|insect[- ]repell\w*|repels? (insects|bugs|mosquitoes)|"
    r"pesticide|insecticid\w*)\b", re.I)
_SAFETY_CLAIM = re.compile(
    r"\b(non-?toxic|nontoxic|pet[- ]safe|safe for (pets|kids|children|babies|animals)|"
    r"(kid|child|baby)[- ]safe|safe (around|near) (pets|kids|children|babies)|harmless|"
    r"chemical[- ]free|eco[- ]safe|all[- ]natural)\b", re.I)
# Other companies' trademarks, including ones shoppers use as generic
# words. Allowed in "compatible with X" / "for use with X" / "fits X", and
# for the product's own brand.
_TRADEMARKS = {
    "Tylenol", "Advil", "Motrin", "Keurig", "K-Cup", "Nespresso", "Post-it",
    "Sharpie", "Kleenex", "Velcro", "Ziploc", "Clorox", "Lysol", "Band-Aid",
    "Bubble Wrap", "Styrofoam", "Q-tips", "Scotch", "Crock-Pot",
    "Windex", "Purell", "Febreze", "Dixie", "Brita", "Swiffer",
}
_TM_RX = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(t) for t in sorted(_TRADEMARKS, key=len, reverse=True))
                    + r")s?(?![A-Za-z])", re.I)
_COMPATIBLE = re.compile(r"(compatible with|for use (with|in)|works (with|in)|fits|for)\s+(the\s+)?(\w+\s+){0,2}$", re.I)


def _claim_kind(claim: str) -> str:
    """Germs, mould or insects: the source supports a claim when it makes one of the same kind,
    whatever the wording ("sterilizes" in the copy, "UV-C disinfection" in the data)."""
    c = claim.lower()
    if re.search(r"mold|mould|mildew", c):
        return "mould"
    if re.search(r"insect|bug|flea|tick|mosquito|pesticide", c):
        return "insects"
    return "germs"


def check_restricted_claims(parts: dict, details: dict | None = None,
                            product_title: str = "", brand: str = "") -> list[dict]:
    """Restricted claims and other companies' trademarks in the copy.

    `parts` maps where -> text ({"Title": ..., "Bullet 2": ...}). Returns
    [{"where", "rule", "found"}]. Exact and free, so a breach goes back to
    the generator as a fix, like the style rules."""
    details = details or {}
    source = _source_text(details, product_title) if (details or product_title) else ""
    copy = " ".join(t for t in parts.values() if t)
    pesticidal = bool(_PESTICIDE_CLAIM.search(source) or _PESTICIDE_CLAIM.search(copy))
    source_kinds = {_claim_kind(m.group(0)) for m in _PESTICIDE_CLAIM.finditer(source)}
    own = {t.casefold() for t in re.findall(r"[A-Za-z][A-Za-z-]+", brand or details.get("brand") or "")}
    out = []
    for where, text in parts.items():
        if not text:
            continue
        for m in _PESTICIDE_CLAIM.finditer(text):
            if _claim_kind(m.group(0)) not in source_kinds:
                out.append({"where": where, "rule": "pesticide claim not in our product data "
                            "(needs an EPA registration)", "found": m.group(0)})
        for m in _SAFETY_CLAIM.finditer(text):
            if pesticidal:
                out.append({"where": where, "rule": "safety claim on a pesticide-type product "
                            "(not allowed)", "found": m.group(0)})
            elif not re.search(re.escape(m.group(0)).replace(r"\-", "[- ]?"), source, re.I):
                out.append({"where": where, "rule": "safety claim not in our product data",
                            "found": m.group(0)})
        for m in _TM_RX.finditer(text):
            if m.group(1).casefold() in own or _COMPATIBLE.search(text[:m.start()]):
                continue
            out.append({"where": where, "rule": "another company's trademark", "found": m.group(0)})
    return out

# --- Description ---------------------------------------------------------
# MEDIUM CONFIDENCE: 2000 BYTES (not characters) is the widely-repeated
# figure. HTML support is explicitly contested across sources -- some
# say only <br> survives, others say all HTML was deprecated in 2021.
# This module takes the more conservative reading (strip everything
# except <br>) since that's a safe subset of both claims.
DESCRIPTION_MAX_BYTES = 2000
DESCRIPTION_ALLOWED_TAGS = {"br"}

# --- Backend search terms -------------------------------------------------
# HIGH-ish CONFIDENCE on the byte-vs-character distinction and the
# "exceed it and Amazon silently drops the whole field" behavior --
# repeated consistently and specific enough to sound like real
# documented behavior, not just seller folklore.
BACKEND_SEARCH_TERMS_MAX_BYTES = 249

# --- Main image ------------------------------------------------------------
# Same rules as CLAUDE.md's existing "Amazon Marketplace image rules"
# section, re-confirmed this round (pure white RGB 255,255,255, product
# fills 85%+ of frame, 1000px min / 2000px recommended, no text/logos/
# watermarks/props on the main image) -- kept here as a SEPARATE,
# clearly-Amazon-numbered check, not a change to validate.py's own
# internal quality gate. validate.py's MIN_PRODUCT_COVERAGE is
# deliberately looser than 85% (see its own long comment on why --
# real product photos this pipeline has processed don't reliably hit
# 85%) -- this function reports against Amazon's actual published
# number for compliance-awareness, without touching that internal gate
# or blocking anything on its own.
AMAZON_MAIN_IMAGE_MIN_DIMENSION = 1000
AMAZON_MAIN_IMAGE_RECOMMENDED_DIMENSION = 2000
AMAZON_MAIN_IMAGE_MIN_COVERAGE = 0.85
AMAZON_MAIN_IMAGE_WHITE_RGB = 255

# --- Title character/content compliance ------------------------------------
# Sourced 2026-09-01 from a real internal reference (github.com/BWB03/
# helm-amazon-title-workflow, a workflow a Northwind business stakeholder's
# team had already been using for the same 75-char title-migration task).
# Its own Node.js validation script hard-codes this exact character set as
# "prohibited" -- kept here as a plain constant since this project already
# has its own Python title-curation path and no reason to shell out to a
# separate JS script for a one-line character check.
TITLE_PROHIBITED_CHARS = {"!", "$", "?", "_", "{", "}", "^", "¬", "¦"}


# --- Marketplace rules -----------------------------------------------------
# the content lead asked (2026-10-12) for requirements beyond Amazon: other
# marketplaces, their own title/highlight limits, and mobile-vs-desktop
# presentation. This dict is the shape that makes a second marketplace a
# CONFIG ENTRY rather than a rewrite -- `rules_for()` is what the
# generator and the validators read, so adding one means adding a key
# here plus its real sourced numbers.
#
# Amazon is deliberately the ONLY entry. Every number in it traces to the
# sourced constants above, built FROM them rather than copied, so there
# is exactly one place each figure lives and its provenance comment stays
# attached to it. No other marketplace is present because nothing about
# any other marketplace's rules has been sourced -- inventing a Walmart
# title limit to make the dict look complete would be worse than an
# honest single entry, and this project has a standing rule against
# stating an unverified number as a fact.
MARKETPLACE_RULES: dict[str, dict] = {
    "amazon": {
        "label": "Amazon",
        "title_max_chars": TITLE_MAX_CHARS,
        "highlights_max_chars": ITEM_HIGHLIGHTS_MAX_CHARS,
        "bullet_count": BULLET_COUNT,
        "bullet_soft_limit": BULLET_SOFT_LIMIT_CHARS,
        "bullet_hard_limit": BULLET_HARD_LIMIT_CHARS,
        "description_max_bytes": DESCRIPTION_MAX_BYTES,
        "search_terms_max_bytes": BACKEND_SEARCH_TERMS_MAX_BYTES,
        "prohibited_chars": TITLE_PROHIBITED_CHARS,
        # Amazon's own search result truncates a title well before its
        # 75-char cap on a phone. The figure is NOT sourced, so it is
        # used only to say "the first N characters are what a phone
        # shopper sees" in the UI -- never to cut or reject a title.
        "mobile_visible_chars": 60,
    },
}

DEFAULT_MARKETPLACE = "amazon"


def rules_for(marketplace: str = DEFAULT_MARKETPLACE) -> dict:
    """The limits for one marketplace, raising on an unknown name.

    Deliberately raises rather than falling back to Amazon: silently
    applying Amazon's 75-char cap to a marketplace someone named is the
    kind of wrong-but-plausible behavior this project keeps finding
    months later. An unknown name is a missing config entry, and should
    say so at the call site.
    """
    try:
        return MARKETPLACE_RULES[marketplace]
    except KeyError:
        known = ", ".join(sorted(MARKETPLACE_RULES))
        raise KeyError(
            f"No sourced rules for marketplace {marketplace!r}. Known: {known}. "
            f"Add an entry to MARKETPLACE_RULES with its REAL limits."
        ) from None


def _byte_len(s: str) -> int:
    return len(s.encode("utf-8"))


def _truncate_to_bytes(s: str, max_bytes: int) -> str:
    """Truncate at a word boundary, never mid-word, never mid-multibyte-char."""
    if _byte_len(s) <= max_bytes:
        return s
    words = s.split(" ")
    out = ""
    for w in words:
        candidate = f"{out} {w}".strip()
        if _byte_len(candidate) > max_bytes:
            break
        out = candidate
    return out


def _feature_text(feature) -> str:
    """This project's features list mixes plain strings and
    {"text": ..., "anchor": [...]} dicts (see product_data/*.json) --
    extract just the text either way."""
    return feature["text"] if isinstance(feature, dict) else feature


@dataclass
class CuratedListing:
    title: str
    item_highlights: str | None
    bullets: list[str]
    description: str
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Title ({len(self.title)}/{TITLE_MAX_CHARS} chars): {self.title}",
        ]
        if self.item_highlights:
            lines.append(f"Item Highlights ({len(self.item_highlights)}/{ITEM_HIGHLIGHTS_MAX_CHARS} chars): {self.item_highlights}")
        lines.append(f"Bullets ({len(self.bullets)}/{BULLET_COUNT}):")
        for i, b in enumerate(self.bullets, 1):
            lines.append(f"  {i}. ({len(b)} chars) {b}")
        lines.append(f"Description ({_byte_len(self.description)}/{DESCRIPTION_MAX_BYTES} bytes)")
        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        return "\n".join(lines)


_CLAUSE_SPLIT_PATTERN = re.compile(r"\s+-\s+")


def _split_title_clauses(title: str) -> list[str]:
    """Real titles in this project's product_data are comma-separated
    attribute lists, sometimes with a trailing " - description" suffix
    (e.g. "Northwind Wire Mesh Letter Holder, 4-Compartment, Matte Black
    - Vertical Desktop Organizer for Mail & Documents"). Splits on ", "
    and on a SPACED hyphen (" - ") only -- deliberately not on bare
    hyphens, which are common inside a single attribute ("4-Compartment",
    "Non-Stick") and would wrongly fragment those."""
    parts = []
    for chunk in title.split(", "):
        parts.extend(_CLAUSE_SPLIT_PATTERN.split(chunk))
    return [p.strip() for p in parts if p.strip()]


def _joined_length(clauses: list[str], indices: set[int]) -> int:
    """Length of `clauses` at the given indices, joined by ', ' in their
    ORIGINAL relative order -- i.e. exactly how they'd appear in the
    final title, regardless of the order `indices` was selected in."""
    ordered = [clauses[i] for i in sorted(indices)]
    return len(", ".join(ordered))


def curate_title(raw_title: str, priority_keywords: list[str] | None = None) -> tuple[str, str | None, list[str]]:
    """Returns (title, item_highlights_or_None, warnings). If raw_title
    already fits, item_highlights is None -- don't invent content for a
    field that has nothing left to hold.

    `priority_keywords`: real high-value search terms (e.g. from Amazon
    Search Query Performance -- see CLAUDE.md's SQP findings) to prefer
    keeping when truncation must drop something. Without this, truncation
    is purely positional (keep the first N characters) -- a real,
    documented gap this project hit: mechanical truncation has no way to
    know that a generic term buried later in the title ("wall file
    holder") has real search volume while an earlier, more specific
    clause doesn't. With keywords, clauses (split on comma/" - ") that
    contain a priority keyword are preferred for inclusion; clauses
    without one are dropped first if something has to give. The KEPT
    clauses are still emitted in their original relative order, so the
    result stays grammatical -- only WHICH clauses survive is
    keyword-driven, not their order."""
    warnings = []
    if len(raw_title) <= TITLE_MAX_CHARS:
        return raw_title, None, warnings

    if not priority_keywords:
        title = _truncate_to_bytes(raw_title, TITLE_MAX_CHARS)
        remainder = raw_title[len(title):].strip(" ,-")
        item_highlights = _truncate_to_bytes(remainder, ITEM_HIGHLIGHTS_MAX_CHARS) if remainder else None
        warnings.append(
            f"Title was {len(raw_title)} chars, over the {TITLE_MAX_CHARS}-char limit -- "
            f"truncated to a word boundary (no priority_keywords given, so this was purely "
            f"positional) and moved the remainder into Item Highlights. "
            f"REVIEW: automatic truncation can cut off a distinguishing detail (pack size, "
            f"color, key spec) that matters for search/conversion -- don't trust this blindly, "
            f"a human should confirm the truncated title still reads correctly and the most "
            f"important keywords survived."
        )
        if remainder and len(remainder) > ITEM_HIGHLIGHTS_MAX_CHARS:
            warnings.append(
                f"Title overflow ({len(remainder)} chars) was itself longer than Item "
                f"Highlights' {ITEM_HIGHLIGHTS_MAX_CHARS}-char limit -- some content was "
                f"dropped entirely, not just moved. Review the original title manually."
            )
        return title, item_highlights, warnings

    clauses = _split_title_clauses(raw_title)
    kw_lower = [k.lower() for k in priority_keywords]

    def has_keyword(clause: str) -> bool:
        c = clause.lower()
        return any(k in c for k in kw_lower)

    # Priority order for INCLUSION: keyword-bearing clauses first (in
    # their original relative order among themselves), then non-keyword
    # clauses (also in original order). Greedily add by this priority,
    # but always measure the resulting length in ORIGINAL title order
    # (via _joined_length) so the final output reads naturally.
    priority_order = sorted(range(len(clauses)), key=lambda i: (not has_keyword(clauses[i]), i))

    kept: set[int] = set()
    for i in priority_order:
        if _joined_length(clauses, kept | {i}) <= TITLE_MAX_CHARS:
            kept.add(i)

    if not kept:
        # Even the single shortest clause didn't fit alone (unlikely,
        # but don't emit an empty title) -- fall back to plain truncation.
        title = _truncate_to_bytes(raw_title, TITLE_MAX_CHARS)
        dropped_clauses = clauses
    else:
        title = ", ".join(clauses[i] for i in sorted(kept))
        dropped_clauses = [clauses[i] for i in range(len(clauses)) if i not in kept]

    remainder = ", ".join(dropped_clauses) if dropped_clauses else None
    item_highlights = _truncate_to_bytes(remainder, ITEM_HIGHLIGHTS_MAX_CHARS) if remainder else None

    matched_keywords = [
        k for k in priority_keywords
        if any(k.lower() in clauses[i].lower() for i in kept)
    ]
    warnings.append(
        f"Title was {len(raw_title)} chars, over the {TITLE_MAX_CHARS}-char limit -- "
        f"truncated using {len(priority_keywords)} priority keyword(s). Kept clauses "
        f"containing: {', '.join(matched_keywords) if matched_keywords else 'none matched -- fell back to positional priority'}. "
        f"Dropped clause(s): {'; '.join(dropped_clauses) if dropped_clauses else 'none'}. "
        f"REVIEW: clause selection prioritizes keyword coverage over original phrasing -- "
        f"confirm the reordered/trimmed title still reads naturally, since dropping a clause "
        f"can occasionally leave an awkward grammatical gap even though each kept clause "
        f"reads fine on its own."
    )
    if remainder and len(remainder) > ITEM_HIGHLIGHTS_MAX_CHARS:
        warnings.append(
            f"Title overflow ({len(remainder)} chars) was itself longer than Item "
            f"Highlights' {ITEM_HIGHLIGHTS_MAX_CHARS}-char limit -- some content was "
            f"dropped entirely, not just moved. Review the original title manually."
        )
    return title, item_highlights, warnings


def curate_bullets(features: list) -> tuple[list[str], list[str]]:
    """Returns (bullets, warnings). Always returns exactly BULLET_COUNT
    entries when >=BULLET_COUNT source features exist; fewer only if the
    product genuinely doesn't have enough real features to fill 5 slots
    (padding with an invented bullet would be worse than leaving it
    short -- flagged as a warning either way, not silently accepted)."""
    warnings = []
    texts = [_feature_text(f) for f in features]

    if len(texts) > BULLET_COUNT:
        dropped = texts[BULLET_COUNT:]
        texts = texts[:BULLET_COUNT]
        warnings.append(
            f"{len(dropped)} feature(s) dropped to fit the {BULLET_COUNT}-bullet limit: "
            + "; ".join(dropped)
        )
    elif len(texts) < BULLET_COUNT:
        warnings.append(
            f"Only {len(texts)}/{BULLET_COUNT} bullet slots filled -- consider adding "
            f"more real features rather than leaving slots empty, but don't invent one "
            f"just to hit the count."
        )

    bullets = []
    for text in texts:
        if len(text) > BULLET_HARD_LIMIT_CHARS:
            truncated = _truncate_to_bytes(text, BULLET_HARD_LIMIT_CHARS)
            warnings.append(
                f"Bullet truncated from {len(text)} to {len(truncated)} chars "
                f"(hard limit {BULLET_HARD_LIMIT_CHARS}): {text!r}"
            )
            text = truncated
        elif len(text) > BULLET_SOFT_LIMIT_CHARS:
            warnings.append(
                f"Bullet is {len(text)} chars, over the {BULLET_SOFT_LIMIT_CHARS}-char "
                f"best-practice target (not truncated, still under the hard limit): "
                f"{text!r}"
            )
        bullets.append(text)

    return bullets, warnings


_ALLOWED_TAG_PATTERN = re.compile(r"</?(\w+)[^>]*>")


def curate_description(description: str) -> tuple[str, list[str]]:
    """Strips any HTML tag not in DESCRIPTION_ALLOWED_TAGS, then
    truncates to DESCRIPTION_MAX_BYTES on a word boundary."""
    warnings = []

    def _strip_tag(match: re.Match) -> str:
        tag = match.group(1).lower()
        return match.group(0) if tag in DESCRIPTION_ALLOWED_TAGS else ""

    stripped = _ALLOWED_TAG_PATTERN.sub(_strip_tag, description)
    if stripped != description:
        warnings.append("Removed HTML tags other than <br> from the description.")

    if _byte_len(stripped) > DESCRIPTION_MAX_BYTES:
        truncated = _truncate_to_bytes(stripped, DESCRIPTION_MAX_BYTES)
        warnings.append(
            f"Description was {_byte_len(stripped)} bytes, over the "
            f"{DESCRIPTION_MAX_BYTES}-byte limit -- truncated at a word boundary. "
            f"REVIEW: confirm the truncated description doesn't end mid-thought."
        )
        stripped = truncated

    return stripped, warnings


def check_backend_search_terms(terms: str, title: str, bullets: list[str]) -> list[str]:
    """Read-only check (this module doesn't generate search terms --
    that's real keyword research, a different task, not a formatting
    rule this function can safely automate). Byte-length check plus a
    naive overlap warning against title/bullet words, since Amazon's
    own guidance says not to repeat visible-content words here."""
    warnings = []
    byte_len = _byte_len(terms)
    if byte_len > BACKEND_SEARCH_TERMS_MAX_BYTES:
        warnings.append(
            f"Backend search terms are {byte_len} bytes, over the "
            f"{BACKEND_SEARCH_TERMS_MAX_BYTES}-byte limit -- Amazon reportedly ignores "
            f"the ENTIRE field if this is exceeded, not just the overflow. Must be "
            f"shortened, not just noted."
        )
    visible_words = set(re.findall(r"\w+", (title + " " + " ".join(bullets)).lower()))
    term_words = re.findall(r"\w+", terms.lower())
    overlap = [w for w in term_words if w in visible_words and len(w) > 3]
    if overlap:
        warnings.append(
            f"These backend search terms repeat words already visible in the title/"
            f"bullets (wasted bytes, per Amazon's own guidance not to duplicate visible "
            f"content here): {', '.join(sorted(set(overlap)))}"
        )
    return warnings


def generate_backend_search_terms(
    priority_keywords: list[dict], visible_text: str, *,
    max_bytes: int = BACKEND_SEARCH_TERMS_MAX_BYTES,
) -> tuple[str, list[str]]:
    """
    Generates (not just validates) the backend search terms field --
    the real gap `check_backend_search_terms` above always flagged as
    out of scope ("real keyword research, a different task"). Now that
    real SQP search-volume data exists for this catalog (`sqp_data/`,
    same source that drove the title work), ranking and packing it is
    no longer a research problem, just a formatting one -- which this
    function CAN safely automate, unlike keyword research itself.

    Deliberately rule-based, NOT an LLM call -- unlike titles/bullets
    (see amazon_title_generator.py's own reasoning for why THOSE needed
    an LLM: natural language needs rephrasing, and rule-based clause
    selection couldn't do that). Backend search terms have no grammar
    or readability requirement at all -- Amazon indexes this field as a
    bag of words, not a sentence a shopper reads -- so a deterministic
    rank-and-pack is not just adequate but more apt than an LLM would
    be here: fully reproducible, and immune to an LLM inventing a
    plausible-sounding but non-existent search phrase.

    `priority_keywords`: real ranked terms from `sqp_data/keyword_
    mapping.json`, e.g. [{"term": "magazine holder", "weekly_volume":
    18154}, ...] -- already sorted by volume by that file's own
    construction, but re-sorted here too in case a future caller passes
    an unsorted list.
    `visible_text`: the title(s) and bullets already chosen/candidate
    for this listing -- used to compute which words are already visible
    content, per Amazon's own "don't duplicate the title/bullets here"
    guidance (the same rule `check_backend_search_terms` already
    checks for). Pass the UNION of every candidate title's words (not
    just one) when multiple candidates are still under review and no
    single one has been picked yet -- keeps the generated terms safe
    regardless of which candidate a human ultimately chooses, at the
    cost of being slightly more conservative (a word unique to a
    non-chosen candidate still gets excluded here).

    Deduplicates at the WORD level, not the phrase level: once a word
    has been included (via any earlier, higher-volume term), a later
    lower-volume term contributes only its remaining NEW words, not the
    whole phrase again -- Amazon's own field is a bag of words, so
    repeating an already-included word in a different phrase order
    burns bytes without adding a real new match. Stops adding terms the
    moment the next candidate word would exceed `max_bytes` (checked
    against the real UTF-8 byte length, not character count, matching
    `check_backend_search_terms`'s own measurement).

    Returns (terms_string, notes) -- notes lists which real candidate
    terms were skipped and why (fully duplicate of visible content, or
    didn't fit the byte budget), so a human reviewing this can see the
    real tradeoffs rather than just the final packed string.
    """
    # ASCII-only word extraction, not \w+ (which matches any unicode
    # letter) -- confirmed necessary, not just defensive: the saved SQP
    # CSV (sqp_data/northwind_sqp_2026-08-29.csv) has real mojibake from an
    # earlier copy/paste (a hyphen corrupted into "â", e.g. "8-inch"
    # saved as "8âinch"), and \w+ would treat that "â" as part of a word,
    # leaking garbage tokens into the generated field. [a-z0-9]+ instead
    # treats the stray "â" as a delimiter, splitting "8âinch" into the
    # correct "8"/"inch" -- the same result a properly-hyphenated source
    # would have given, without needing to fix the CSV's encoding itself.
    visible_words = set(re.findall(r"[a-z0-9]+", visible_text.lower()))
    used_words: set[str] = set()
    notes: list[str] = []
    out_words: list[str] = []
    out_len = 0

    # Ad-report and Brand Analytics terms carry no weekly volume and
    # arrive already ranked; a missing volume keeps that order (a bare
    # k["weekly_volume"] raised KeyError and left the field empty for
    # every ad-sourced product, 2026-11-04 to 11-06).
    for kw in sorted(priority_keywords, key=lambda k: -(k.get("weekly_volume") or 0)):
        term = kw["term"]
        candidate_words = [w for w in re.findall(r"[a-z0-9]+", term.lower()) if len(w) > 2]
        new_words = [w for w in candidate_words if w not in visible_words and w not in used_words]
        if not new_words:
            notes.append(f'skipped "{term}" (vol {kw.get("weekly_volume")}) -- fully covered by visible title/bullets or an already-included term')
            continue
        addition = " ".join(new_words)
        added_len = len(addition.encode("utf-8")) + (1 if out_words else 0)
        if out_len + added_len > max_bytes:
            notes.append(f'skipped "{term}" (vol {kw.get("weekly_volume")}) -- would exceed the {max_bytes}-byte budget ({out_len}/{max_bytes} used so far)')
            continue
        out_words.append(addition)
        out_len += added_len
        used_words.update(new_words)

    return " ".join(out_words), notes


_BACKEND_TERMS_STOPWORDS = {
    "with", "and", "for", "the", "your", "this", "that", "from", "each",
    "pack", "inch", "inches", "size", "color", "black", "white",
}


def clean_keyword_term(term: str) -> str:
    """Repair the orphaned mojibake byte in a real SQP export.

    `sqp_data/northwind_sqp_2026-08-29.csv` has genuine encoding damage
    from an earlier copy/paste: a dash arrives as a bare "\u00e2" with its
    continuation bytes lost, so "8-inch" reads "8\u00e2inch". Unlike the
    sprint workbook's mojibake (a full 3-byte sequence, mechanically
    reversible by encode("cp1252").decode("utf-8")), this one is NOT
    recoverable -- that round trip raises UnicodeDecodeError on every
    affected term here, verified rather than assumed.

    What IS certain from context is that the lost character was a dash
    of some kind; only WHICH dash is unknown. So the orphan becomes a
    plain hyphen between two word characters ("8-inch", "non-stick") and
    a spaced hyphen when it stands alone as a separator. This matters
    because these terms are fed to the title generator as priority
    keywords: left as-is, the model can reproduce "8\u00e2inch" in a real
    product title. `generate_backend_search_terms` solves the same
    problem differently and correctly for its own purpose -- it extracts
    ASCII words only, so the orphan acts as a delimiter -- and is left
    alone.
    """
    if "\u00e2" not in term:
        return term
    out = re.sub(r"(?<=\w)\u00e2(?=\w)", "-", term)
    out = re.sub(r"\s*\u00e2\s*", " - ", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def derive_keywords_from_competitor_titles(competitor_rows: list[dict]) -> list[dict]:
    """
    Fallback keyword source for `generate_backend_search_terms` when a
    SKU has no real Amazon Search Query Performance (SQP) data --
    confirmed a real, non-hypothetical gap (2026-09-04): 2 of this
    catalog's 7 SKUs have no SQP coverage at all (8in_scissors_pointed
    is Northwind-branded, outside the Northwind-filtered SQP export;
    binder-yellow-1in's category has zero rows in that export).

    `competitor_rows`: real rows from competitor_data/*.csv (fetched via
    the Keepa API), each with at least "title" and "brand" keys.

    Counts word frequency across the real competitor titles and returns
    them in the same `[{"term": ..., "weekly_volume": ...}]` shape
    `generate_backend_search_terms` already expects -- reuses that
    function's exact ranking/dedup/packing logic unchanged, just fed a
    differently-sourced ranking signal.

    **Explicitly a lower-confidence signal than real SQP data, and
    labeled as such wherever it's shown** -- a word's frequency across
    competitor TITLES is a real, sourced proxy for "words this product
    category cares about," but it is NOT the same claim as "shoppers
    actually search for this word N times a week." Use real SQP data
    whenever it exists; only fall back to this when it genuinely
    doesn't.

    **Real compliance bug caught testing against real data, fixed before
    this ever shipped**: an initial version counted every word in every
    competitor title with no exclusions beyond generic stopwords, and
    the real output for two SKUs included competitor BRAND NAMES
    ("westcott", "avery") as generated backend search terms -- a real
    Amazon policy violation (using a competitor's trademark in listing
    metadata), not just a quality nit; this project's own title-
    generation prompt already states "Do NOT use a competitor's brand
    name" for exactly this reason, and that rule applies here too, not
    just to titles. Fixed by collecting every real `brand` value present
    in `competitor_rows` and excluding all of its words from the counted
    vocabulary -- not just a generic stopword list, which can't know
    competitor brand names in advance. Also excludes pure-digit tokens
    (e.g. a stray model-number fragment like "05751" isn't a real
    search term on its own).
    """
    from collections import Counter
    brand_words = set()
    for row in competitor_rows:
        brand_words |= set(re.findall(r"[a-z0-9]+", (row.get("brand") or "").lower()))

    # Coined trade names (e.g. "BinderX", a real competitor product-line
    # name found testing this against real data) slip past the `brand`
    # column, since it names the SELLER ("Sooez"), not the product
    # line. A single mid-token capital letter (camelCase-style,
    # e.g. "BinderX") is a cheap, real signal for "this looks like a
    # coined name, not a plain English word" -- checked against the
    # ORIGINAL (pre-lowercased) title text, since the signal is
    # destroyed once everything is lowercased.
    coined_name_pattern = re.compile(r"\b[A-Z][a-z]+[A-Z]\w*\b")
    coined_words = set()
    for row in competitor_rows:
        for match in coined_name_pattern.findall(row.get("title", "")):
            coined_words |= set(re.findall(r"[a-z0-9]+", match.lower()))

    counts = Counter()
    for row in competitor_rows:
        words = {w for w in re.findall(r"[a-z0-9]+", row.get("title", "").lower()) if len(w) > 3}
        words -= _BACKEND_TERMS_STOPWORDS
        words -= brand_words
        words -= coined_words
        words = {w for w in words if not w.isdigit()}
        # sorted(), not the set itself: iterating a set of strings has
        # process-dependent order (CPython randomises str hashing by
        # default), and Counter.most_common breaks frequency TIES by
        # insertion order -- so the same competitor file produced a
        # different term order, and a different most_common(30) cut, on
        # every run. Measured 2026-10-12 on black_binder_notebook: three
        # separate processes gave three orderings and two different byte
        # counts for the same backend-terms field. That matters because a
        # human approves this string and the export writes it later; they
        # have to be the same string. The set itself stays -- deduping a
        # word repeated within ONE competitor title is deliberate -- only
        # the order it is consumed in is pinned. Alphabetical is arbitrary
        # but stable, which is the property needed here.
        counts.update(sorted(words))
    return [{"term": term, "weekly_volume": count} for term, count in counts.most_common(30)]


def check_title_compliance(
    title: str, brand: str | None = None, protected_terms: list[str] | None = None
) -> list[str]:
    """Deterministic checks this module didn't previously have: a
    prohibited-character scan, brand presence, and a "protected terms"
    check -- a human-specified list of terms (a certification, an exact
    model number, a spec that must never silently drop out of a title
    during curation/LLM rewriting) that this function verifies survived,
    word-boundary case-insensitive. `protected_terms` is opt-in and
    empty by default; nothing about existing callers changes if it's
    never passed. Read-only, like every other `check_*` function in this
    module -- flags, does not rewrite."""
    warnings = []
    if title != title.strip():
        warnings.append("Title has leading/trailing whitespace.")

    found_chars = sorted({c for c in title if c in TITLE_PROHIBITED_CHARS})
    if found_chars:
        warnings.append(
            f"Title contains prohibited character(s): {', '.join(found_chars)}"
        )

    if brand and brand.lower() not in title.lower():
        warnings.append(f"Title does not contain the brand name '{brand}'.")

    for term in protected_terms or []:
        if not re.search(r"\b" + re.escape(term) + r"\b", title, re.IGNORECASE):
            warnings.append(f"Protected term '{term}' is missing from the title.")

    return warnings


def check_main_image_compliance(image: Image.Image) -> list[str]:
    """Reports the real product photo against Amazon's specifically
    published main-image numbers -- informational, does not touch or
    replace validate.py's own (deliberately looser) internal quality
    gate. See this module's own header for why the two thresholds are
    allowed to disagree."""
    import numpy as np

    from pipeline.images.validate import _corner_brightness, _estimate_product_coverage

    warnings = []
    w, h = image.size
    if min(w, h) < AMAZON_MAIN_IMAGE_MIN_DIMENSION:
        warnings.append(
            f"{w}x{h}px is below Amazon's stated {AMAZON_MAIN_IMAGE_MIN_DIMENSION}px "
            f"minimum on the shortest side."
        )
    elif min(w, h) < AMAZON_MAIN_IMAGE_RECOMMENDED_DIMENSION:
        warnings.append(
            f"{w}x{h}px is above Amazon's {AMAZON_MAIN_IMAGE_MIN_DIMENSION}px minimum "
            f"but below the {AMAZON_MAIN_IMAGE_RECOMMENDED_DIMENSION}px Amazon "
            f"recommends for the zoom feature to activate."
        )

    corner = _corner_brightness(image)
    if corner < AMAZON_MAIN_IMAGE_WHITE_RGB - 3:
        warnings.append(
            f"Corner brightness {corner:.0f}/255 is not pure white (255) -- Amazon's "
            f"stated main-image background rule is exact RGB 255,255,255."
        )

    gray = np.asarray(image.convert("L"), dtype=np.float64)
    coverage, _ = _estimate_product_coverage(image, gray, corner)
    if coverage < AMAZON_MAIN_IMAGE_MIN_COVERAGE:
        warnings.append(
            f"Product covers ~{coverage*100:.0f}% of the frame -- below Amazon's "
            f"stated {AMAZON_MAIN_IMAGE_MIN_COVERAGE*100:.0f}% main-image guideline "
            f"(this pipeline's OWN internal gate uses a looser, shape-aware floor -- "
            f"see validate.py -- so passing that does not mean this Amazon-specific "
            f"number is also met)."
        )
    return warnings


def curate_listing(
    product: dict,
    backend_search_terms: str = "",
    priority_keywords: list[str] | None = None,
    protected_terms: list[str] | None = None,
) -> CuratedListing:
    """product: the {"title": ..., "details": {...}} shape
    product_api.get_product_api().get_product(sku) returns. Uses
    details["features"] for bullets and details.get("description", "")
    for the description -- both already real fields on every SKU
    fetched via NorthwindPIMBackend this session.

    priority_keywords: real high-volume search terms for this product
    (e.g. pulled from a Search Query Performance export, brand-filtered
    -- see CLAUDE.md for the real Northwind SQP findings this was built
    against) -- passed straight through to curate_title. Optional:
    without it, title truncation is purely positional.

    protected_terms: a human-specified list of terms that must survive
    into the final title (a certification, an exact model number, a
    spec) -- checked via check_title_compliance. Optional, empty by
    default."""
    title, item_highlights, title_warnings = curate_title(product["title"], priority_keywords)
    bullets, bullet_warnings = curate_bullets(product["details"].get("features", []))
    description, desc_warnings = curate_description(product["details"].get("description", ""))

    warnings = title_warnings + bullet_warnings + desc_warnings
    warnings += check_title_compliance(
        title, brand=product["details"].get("brand"), protected_terms=protected_terms
    )
    if backend_search_terms:
        warnings += check_backend_search_terms(backend_search_terms, title, bullets)

    return CuratedListing(
        title=title,
        item_highlights=item_highlights,
        bullets=bullets,
        description=description,
        warnings=warnings,
    )


# --------------------------------------------------- specs vs. the images

# Things a shopper cannot reliably read off a photo. If a product states
# one, the listing COPY has to carry it -- an image may show the object
# beautifully and still leave the buyer unable to answer "will it fit?".
_SPEC_PATTERNS = {
    "dimensions": r"\b\d+(?:\.\d+)?\s*(?:in|inch|inches|\"|cm|mm)\b",
    "capacity / sheet count": r"\b\d+\s*(?:sheets?|pages?|cards?|count|ct)\b",
    "pack quantity": r"\b\d+\s*(?:/|per\s+)?(?:pack|pk|box|ct)\b|\bpack of \d+",
    "weight": r"\b\d+(?:\.\d+)?\s*(?:lb|lbs|oz|kg|g)\b",
}


def check_specs_in_copy(details: dict, title: str = "", bullets=None,
                        description: str = "") -> dict:
    """Which real specs are missing from the listing text.

    The point, in the words it was asked for: "make sure the content
    specs and details have the needed info if it is not legible in the
    image". A dimensions overlay can be perfect and still be unreadable
    on a phone at thumbnail size, and nothing in an in-use photo states
    a sheet capacity at all. So anything the product data KNOWS and the
    copy does not SAY is reported.

    Returns {"missing": [...], "present": [...], "checked": n} -- a
    report, never a rewrite: what to do about a gap is an editorial
    decision.
    """
    copy = " ".join([title or "", " ".join(bullets or []), description or ""]).lower()

    known: dict[str, str] = {}
    real = details.get("real_dimensions") or {}
    dims = details.get("dimensions") or {}
    if real or dims:
        known["dimensions"] = " ".join(str(v) for v in (real or dims).values())
    for f in (details.get("features") or []):
        text = f if isinstance(f, str) else f.get("text", "")
        low = text.lower()
        for label, pat in _SPEC_PATTERNS.items():
            if label == "dimensions":
                continue
            if re.search(pat, low):
                known.setdefault(label, text)
    if details.get("weight_lbs"):
        known.setdefault("weight", f"{details['weight_lbs']} lbs")

    missing, present = [], []
    for label, evidence in known.items():
        if re.search(_SPEC_PATTERNS[label], copy):
            present.append(label)
        else:
            missing.append({"spec": label, "from the product data": evidence[:90]})
    return {"missing": missing, "present": present, "checked": len(known)}


# --------------------------------------------------------------------
# Does the copy claim anything the product data does not support?
#
# `check_specs_in_copy` above runs the OPPOSITE direction -- real specs
# the copy fails to mention. This is the direction the business
# stakeholders actually raised: a generated bullet once described a
# product as "moisture-free", a property nothing in its data states.
#
# Deliberately split into what can be checked exactly and what cannot.
# A fabricated NUMBER is a pure set-membership question and is checked
# here, free and with no judgement involved -- measured across all 11
# real cached products, after normalising "13" and "13.0" to the same
# value, it produces zero false positives. A fabricated QUALITY
# ("moisture-free", "FSC certified") is a conceptual judgement a
# substring test cannot make: "keeps pages lying flat" is a legitimate
# restatement of "D-ring design" that no string match will ever
# confirm. That half is `amazon_title_generator.check_claims_supported`,
# a real second model call, kept separate so this one stays free and
# certain.

_UNIT_AFTER = r"(?:\s*(?:in|inch|inches|\"|cm|mm|ft|lb|lbs|oz|g|kg|sheet|sheets|pack|ct|count|pt|pack)\b)?"


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}


def _numeric_tokens(text: str) -> set[float]:
    """Every number in `text`, normalised so 13 and 13.0 are one value.

    Numbers SPELLED OUT count as that number, because this set is the
    SOURCE side of the fabrication check while the copy side only ever
    looks for digits. Real measured false positive this fixes: the
    chair's own feature says "Four locking recline positions" and the
    generated bullet wrote "4 locking recline positions", so the check
    reported a fully-sourced claim as invented -- the failure
    `_source_text`'s own docstring calls the worse one. Same shape as
    the notation gaps `_norm_words` fixes for keyword coverage.

    Safe in one direction only, deliberately: adding words to the
    SOURCE's token set can remove a false flag and can never create a
    new one, since nothing is added to the copy side.

    Compound words ("twenty-four") are not handled. This catalog's
    copy spells out small cardinals and uses digits above twenty, so
    the gap has not been observed; if one turns up it reads as a false
    flag on a sourced claim, not as a missed fabrication.
    """
    out = set()
    for m in re.findall(r"\d+(?:[.,]\d+)?", text or ""):
        try:
            out.add(float(m.replace(",", "")))
        except ValueError:
            pass
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        if w in _NUMBER_WORDS:
            out.add(float(_NUMBER_WORDS[w]))
    return out


# Keys in `details` that describe how THIS PIPELINE draws or generates,
# or where a value came from -- never what the product is. They must stay
# out of claim checking: a provenance note is prose that mentions real
# attributes ("the printed insert graphic..."), so including one would
# let an invented claim about that attribute look supported.
_NON_PRODUCT_KEYS = frozenset({
    "overlay_hero", "has_depth_face", "depth_side", "precise_mask",
    "cutout", "multipack_crop_height_frac", "scale_keep_orientation",
    "scale_reference", "product_height_frac", "vertical_frac",
    "crop_height_frac", "images", "amazon_browse_node",
    # routing, not a product attribute: names the SKU that owns this
    # listing's copy when two SKUs share one ASIN.
    "listing_copy_sku",
    # image-pipeline placement settings, not product facts
    "sticker_spot", "sticker_nudge", "count_word", "sticker_place", "show_all_up_to",
})


LIVE_COPY_DIR = "live_listings"


def load_live_copy(sku: str) -> dict:
    """This product's own live Amazon copy, as fetch_live_listings saved it.

    Returns {} when we have not fetched that SKU -- 20 of 141 products
    have a live listing on disk, so the absent case is the common one
    and must never be an error.
    """
    try:
        with open(os.path.join(LIVE_COPY_DIR, f"{sku}.json")) as f:
            d = json.load(f)
    except Exception:
        return {}
    return {k: d[k] for k in ("title", "bullets", "item_highlights")
            if isinstance(d, dict) and d.get(k)}


def with_live_copy(details: dict, sku: str) -> dict:
    """`details` plus this product's own PUBLISHED Amazon copy, as source.

    Returns a new dict; never mutates the caller's.

    Why this counts as source rather than fabrication: these are claims
    Northwind has already published on this exact ASIN. Before this,
    `_source_text` read `product_data/<sku>.json` alone, so both claim
    checks flagged as unsupported things the live listing already says --
    measured on wall_file_holder, "vertical" and "space-saving" appear
    only in the live copy, and on 8in_scissors the live bullets carry
    "Stainless Steel finish allows for added durability" and "Straight
    shape for greater precision", both of which `product_data` lacks and
    the prompt would otherwise call an inference about performance.

    It cuts the other way too, and that is deliberate: the live title
    and the live bullets can CONTRADICT each other (the scissors' live
    title says Right/Left Handed while its live bullet says "Designed
    for right handed use"). Putting both in the pool means
    check_claims_supported sees the contradiction and reports it, which
    is what already happened for that product and is the right outcome
    -- a product fact nobody here can adjudicate belongs in front of
    someone who can.
    """
    live = load_live_copy(sku)
    if not live:
        return details
    out = dict(details)
    if live.get("bullets"):
        out["live_bullets"] = list(live["bullets"])
    if live.get("item_highlights"):
        out["live_item_highlights"] = live["item_highlights"]
    if live.get("title"):
        out["live_title"] = live["title"]
    return out


def _source_text(details: dict, product_title: str = "") -> str:
    """Everything the product data actually says, for claim checking.

    Deliberately generous: the cost of missing a real source field is a
    false accusation of fabrication, which is worse here than letting a
    coincidental match through. So every scalar attribute counts unless
    it is pipeline config or a provenance note (`_NON_PRODUCT_KEYS`, and
    any `*_source` / `*_note`) -- an allow-list silently omitted real
    attributes like `handle_shape` and `sub_brand`, which made the check
    accuse the copy of inventing values the data states.
    """
    parts = [product_title or "", details.get("description") or ""]
    for f in details.get("features", []) or []:
        parts.append(f.get("text", "") if isinstance(f, dict) else str(f))
    # The product's own live Amazon copy, when `with_live_copy` put it
    # here. Added without the key name as a prefix because this string is
    # also read by check_claims_supported as context, where "live_title
    # Northwind ..." reads as noise.
    parts.append(details.get("live_title") or "")
    parts.append(details.get("live_item_highlights") or "")
    for b in details.get("live_bullets", []) or []:
        parts.append(str(b))
    # A matched Amazon listing for the same product (copy_enrich). Its
    # BRAND is deliberately left out: it is often another seller's, and
    # counting it as source would let a title using it pass the check.
    parts.append(details.get("amazon_match_title") or "")
    parts.append(details.get("amazon_match_description") or "")
    for b in details.get("amazon_match_bullets", []) or []:
        parts.append(str(b))
    for f in details.get("web_facts", []) or []:
        parts.append(str(f.get("fact", "")) if isinstance(f, dict) else str(f))
    # Reviewer-confirmed facts and uploaded data sheets (product_facts.py).
    for f in details.get("reviewer_facts", []) or []:
        if isinstance(f, dict):
            parts.append(f"{f.get('attribute', '')} {f.get('value', '')}")
    for s in details.get("datasheets", []) or []:
        if isinstance(s, dict):
            parts.append(s.get("text") or "")
    for key in ("real_dimensions", "dimensions"):
        val = details.get(key)
        if isinstance(val, dict):
            parts.extend(f"{k} {v}" for k, v in val.items())
    handled = {"description", "features", "real_dimensions", "dimensions",
               "amazon_asins", "live_title", "live_bullets",
               "live_item_highlights", "amazon_match_title",
               "amazon_match_bullets", "amazon_match_description",
               "amazon_match_brand", "amazon_match_relation",
               "amazon_match_asin", "internal_name_source", "web_facts",
               "web_match_basis", "reviewer_facts", "datasheets"}
    for key, val in details.items():
        if key in handled or key in _NON_PRODUCT_KEYS:
            continue
        if key.endswith("_source") or key.endswith("_note"):
            continue
        if isinstance(val, bool) or not isinstance(val, (str, int, float)):
            continue
        if str(val).strip():
            parts.append(f"{key} {val}")
    for a in details.get("amazon_asins", []) or []:
        parts.append(str(a))
    return " \n".join(str(p) for p in parts)


_READABILITY_FLAGS = (
    (r"\s,", "space before a comma"),
    (r",\s*,", "doubled comma"),
    (r"\s{2,}", "double space"),
    (r"[,\-–—/&+]\s*$", "ends on punctuation, which reads as cut off"),
    (r"\b(\w+)\s+\1\b", "a word repeated back to back"),
    (r"\(\s*\)|\[\s*\]", "empty brackets"),
    (r"[,/]{2,}", "doubled separator"),
)


def _norm_words(text: str) -> list[str]:
    """Words of `text`, lowercased, with notation and plurals normalised.

    Normalised because the raw tokens UNDER-REPORT coverage in two ways
    that are purely notational, both measured on real catalog data:

    `1"` tokenises to `1`, so `Northwind Standard 1" D-Ring View Binder`
    scored ZERO against the term "1 inch binders 3 ring" (95,614
    searches/month, 63% of that product's whole demand) despite stating
    every part of it. An inch or foot mark after a digit is expanded to
    the word a shopper actually types.

    "binder" did not match "binders", so the same title scored zero on
    the plural alone. A trailing "s" is dropped from words longer than
    three characters that do not end in "ss" ("glass" is left alone).

    Both normalisations are applied to BOTH sides of every comparison --
    every caller passes the title AND the thing it is compared against
    through this function -- so they can only ever reveal a match that
    was always true, never invent one. That symmetry is what makes a
    crude stemmer safe here; it is not a general-purpose stemmer and
    should not be used as one.

    This mattered beyond the metric: `generate_listing_content`'s retry
    loop asks the model to raise a low coverage score, so a false zero
    spent a real attempt -- and a paid call -- demanding keywords the
    title already carried.
    """
    t = (text or "").lower()
    t = re.sub(r'(\d)\s*"', r"\1 inch ", t)
    t = re.sub(r"(\d)\s*'", r"\1 foot ", t)
    out = []
    for w in re.findall(r"[a-z0-9]+", t):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


_LINKING = {"a", "an", "and", "the", "for", "with", "of", "in", "on", "to", "by",
            "&", "or", "per", "x"}


def features_left_out(title: str, others: list[str]) -> list[str]:
    """Phrases the OTHER candidates for the same product name and this
    title does not, in the order they appear.

    The other candidates are the product's own idea of what matters, so
    no list of features has to be guessed. On the Retrobox Mini
    (24540484, 2026-11-04) candidate 1 dropped "Portable" and "12-Hour
    Battery" and candidate 2 dropped "Bluetooth Speaker" and "FM", while
    both kept the color; nothing said so. A phrase is a run of
    consecutive words in another candidate that this title lacks, so
    "12-Hour Battery" comes back whole rather than as two words.
    """
    have = set(_norm_words(title))
    out: list[str] = []
    seen: set[str] = set()
    for other in others or []:
        if not other or other == title:
            continue
        run: list[str] = []
        for raw in re.findall(r"[A-Za-z0-9][A-Za-z0-9\"'./-]*", other) + [""]:
            ws = _norm_words(raw)
            missing = bool(ws) and not all(w in have for w in ws) and \
                raw.lower() not in _LINKING
            if missing:
                run.append(raw)
                continue
            if run:
                phrase = " ".join(run).strip(" ,-")
                key = " ".join(_norm_words(phrase))
                if key and key not in seen:
                    seen.add(key)
                    out.append(phrase)
            run = []
    return out


def score_candidate(title: str, *, keywords: list[dict] | None = None,
                    details: dict | None = None,
                    product_title: str = "") -> dict:
    """MEASURED quality of one candidate title. No model, no cost.

    Exists because the only per-candidate quality signal was the LLM's
    own `score_breakdown` and `retained_terms` -- both self-reported,
    and `retained_terms` does not even report keywords. It lists
    attributes ("Northwind", "8-Inch", "Titanium Coated") while the thing
    anyone actually wants to know is whether the real search terms made
    it in. Measured on the live cache, they often did not: one product's
    candidates covered 5 of its top 8 SQP terms, another's covered ZERO
    of 3, and nothing anywhere said so.

    Three things, all checkable without asking anyone:

    `keyword_coverage` -- which priority terms appear, weighted by the
    term's own real demand rather than counted flat, because covering
    one 3,000-search term beats covering three 7-search ones. A term
    counts when all of its words are present, not as a literal
    substring: "wall file holder" is covered by "Wall File Holder,
    Single-Pocket" and a substring test would miss it.

    `attribute_coverage` -- which of the product's own real,
    distinguishing attributes (color, size, count, model) survive.

    `readability` -- the mechanical tells of a title that reads badly:
    doubled punctuation, a repeated word, ending mid-phrase. This is NOT
    a judgement of whether the title reads well -- no regex does that --
    it only catches the defects that are certain.
    """
    words = set(_norm_words(title))
    out: dict = {"title": title, "length": len(title)}

    # --- keywords, weighted by real demand -------------------------
    covered, missed, total_w, got_w = [], [], 0.0, 0.0
    for k in (keywords or []):
        term = (k.get("term") or "") if isinstance(k, dict) else str(k)
        if not term:
            continue
        w = float((k.get("weekly_volume") or k.get("search_volume_monthly")
                   or k.get("impressions") or k.get("weight") or 1)
                  if isinstance(k, dict) else 1) or 1.0
        total_w += w
        if all(t in words for t in _norm_words(term)):
            covered.append(term); got_w += w
        else:
            missed.append(term)
    out["keywords_covered"] = covered
    out["keywords_missed"] = missed
    out["keyword_coverage"] = round(got_w / total_w, 3) if total_w else None

    # --- the product's own distinguishing attributes ---------------
    d = details or {}
    want: dict[str, str] = {}
    for key in ("brand", "color", "model_number", "sub_brand"):
        if d.get(key):
            want[key] = str(d[key])
    dims = d.get("real_dimensions") or {}
    if dims:
        want["size"] = " ".join(f"{v:g}" for v in dims.values() if isinstance(v, (int, float)))
    present = {k: any(t in words for t in _norm_words(v)) for k, v in want.items()}
    out["attributes_present"] = [k for k, v in present.items() if v]
    out["attributes_missing"] = [k for k, v in present.items() if not v]
    out["attribute_coverage"] = (round(sum(present.values()) / len(present), 3)
                                 if present else None)

    # --- mechanical readability ------------------------------------
    issues = [why for pat, why in _READABILITY_FLAGS
              if re.search(pat, title or "", re.IGNORECASE)]
    if title and d.get("brand"):
        first = _norm_words(title)[:len(_norm_words(d["brand"]))]
        if first and first != _norm_words(d["brand"]):
            issues.append("does not start with the brand")
    out["readability_issues"] = issues
    return out


def check_claims_against_data(details: dict, *, title: str = "",
                              bullets: list[str] | None = None,
                              description: str = "",
                              product_title: str = "") -> dict:
    """Numbers in the generated copy that the product data does not state.

    Returns {"checked": int, "unsupported": [{"number", "where",
    "context"}], "source_numbers": [...]}.

    `checked` counts the distinct numbers found in the copy, so a caller
    can tell "nothing to check" from "checked and clean".
    """
    src = _numeric_tokens(_source_text(details, product_title))
    fields = [("title", title), ("description", description)]
    fields += [(f"bullet {i + 1}", b) for i, b in enumerate(bullets or [])]

    seen: dict[float, dict] = {}
    checked: set[float] = set()
    for where, text in fields:
        if not text:
            continue
        for m in re.finditer(r"\d+(?:[.,]\d+)?" + _UNIT_AFTER, text):
            try:
                val = float(m.group(0).split()[0].rstrip('"').replace(",", ""))
            except ValueError:
                continue
            checked.add(val)
            if val in src or val in seen:
                continue
            lo, hi = max(0, m.start() - 34), min(len(text), m.end() + 34)
            seen[val] = {"number": m.group(0).strip(), "where": where,
                         "context": ("…" if lo else "") + text[lo:hi].strip()
                                    + ("…" if hi < len(text) else "")}
    return {"checked": len(checked),
            "unsupported": [seen[k] for k in sorted(seen)],
            "source_numbers": sorted(src)}


# ---------------------------------------------------------------- why this title

_COVER_STOP = {"for", "with", "and", "the", "of", "in", "a", "an", "to", "&"}


def _cover_words(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z0-9#]+", (text or "").lower()):
        out.add(re.sub(r"(es|s)$", "", w) if len(w) > 3 else w)
    return out


def keyword_strength(k: dict) -> tuple[float, str]:
    """(weight for sorting, what the number is) for one keyword, from whichever source it came."""
    if k.get("weekly_volume"):
        v = k["weekly_volume"]
        return float(v), f"{v:,} search{'' if v == 1 else 'es'}/wk"
    if k.get("search_rank"):
        return 1e7 / float(k["search_rank"]), f"search rank {k['search_rank']:,}"
    if k.get("impressions"):
        return float(k["impressions"]) / 10, f"{k['impressions']:,} ad impressions"
    if k.get("avg_rank"):
        return 100 / float(k["avg_rank"]), f"listing ranks #{k['avg_rank']:g}"
    return 0.0, ""


def title_coverage(title: str, keywords: list[dict]) -> set[str]:
    """The search terms a title fully contains: every word of the term (plurals folded)."""
    words = _cover_words(title)
    out = set()
    for k in keywords:
        need = _cover_words(k.get("term", "")) - _COVER_STOP
        if need and need <= words:
            out.add(k["term"])
    return out


def compare_titles(new: str, old: str, keywords: list[dict]) -> dict:
    """Search terms the new title gains and drops against the old one, strongest first, so a
    reviewer approves on evidence, not on "sounds fine"."""
    order = sorted(keywords, key=lambda k: -keyword_strength(k)[0])
    a, b = title_coverage(new, keywords), title_coverage(old, keywords) if old else set()
    row = lambda k: {"term": k["term"], "strength": keyword_strength(k)[1]}
    return {"gained": [row(k) for k in order if k["term"] in a - b],
            "dropped": [row(k) for k in order if k["term"] in b - a],
            "kept": [row(k) for k in order if k["term"] in a & b],
            "missed": [row(k) for k in order if k["term"] not in a | b][:5],
            "new_covers": len(a), "old_covers": len(b), "of": len(keywords)}
