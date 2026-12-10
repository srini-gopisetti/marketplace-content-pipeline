"""Where our product data, the live Amazon listing and the photo disagree.

Asked for in the 2026-11-02 meeting with the content lead: flag conflicts
between a product's title, feature lines, image and Amazon attributes
for a person to resolve, instead of letting the copy generator quietly
pick a side. The example given was the scissors: the photo shows a
right-handed pair, while the live title says "Right/Left Handed".

Two kinds of check:

* Rule checks, free and exact about WHAT disagrees: handedness, color,
  pack count, brand and model number, each read from every text source
  that states it. They can't tell which side is right; that's the
  reviewer's call, and the sheet has columns for it.
* An optional image check (--image, about 1-2 cents a product): one
  vision call with the product photo and the text claims, asking what
  the photo itself shows. It's labeled "AI" in the sheet because it
  can be wrong; check by eye before acting on it.

Sources, all read from disk (no VPN, no Keepa tokens):
    product_data/<sku>.json      our record (title, features, fields)
    reports/_amazon_content_*.json  Amazon's own catalog record and our
                                 listing's status and errors, pulled from
                                 Snowflake by amazon_snapshot.py (SP-API
                                 data Northwind already lands there; catalog
                                 refreshed every 3-4 days, listings daily).
                                 Item Highlights is not in Snowflake, so
                                 it is no longer compared.
    the product photo            output/<sku>/1_hero_unopened.*, the
                                 ProductHub preview cache, or images/<sku>/

Usage:
    python discrepancy_report.py                 # rule checks, all products
    python discrepancy_report.py --image         # plus the photo check
    python discrepancy_report.py --skus 8in_scissors,24622702 --image
Writes reports/discrepancies_<date>.xlsx.
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import re
from pathlib import Path

from pipeline.paths import REPO_ROOT
from pipeline.shared import claude_call

ROOT = REPO_ROOT
PRODUCT_DIR = ROOT / "product_data"
LIVE_DIR = ROOT / "live_listings"
OUT_DIR = ROOT / "reports"
PRODUCTHUB_CACHE = ROOT / "output" / "_producthub_preview_cache"


# --------------------------------------------------------------- reading

def _feature_text(f) -> str:
    return f.get("text", "") if isinstance(f, dict) else str(f)


def _live_bullets(live: dict) -> list[str]:
    b = live.get("bullets") or []
    if isinstance(b, str):                    # stored as a repr in older fetches
        try:
            import ast
            b = ast.literal_eval(b)
        except Exception:
            b = [b]
    return [str(x) for x in b if x]


def _null(v) -> str:
    s = "" if v is None else str(v).strip()
    return "" if s.lower() in ("none", "nan", "null") else s


def sources_for(sku: str, data: dict, live: dict | None) -> dict[str, str]:
    """Every text source that might state an attribute, by a label a
    reviewer can recognise."""
    d = data.get("details", {})
    src = {
        "Our title": _null(data.get("title")),
        "Our feature lines": " | ".join(_feature_text(f) for f in d.get("features", [])),
    }
    if live:
        src["Amazon title"] = _null(live.get("title"))
        src["Amazon bullets"] = " | ".join(_live_bullets(live))
        src["Amazon description"] = _null(live.get("description"))
    return {k: v for k, v in src.items() if v}


def photo_for(sku: str) -> Path | None:
    """Filesystem only, same order as app._source_photo_for."""
    out = ROOT / "output" / sku
    for ext in (".png", ".jpg", ".jpeg"):
        p = out / f"1_hero_unopened{ext}"
        if p.exists():
            return p
    for name in (f"{sku}.jpg", f"{sku}_0.jpg"):
        p = PRODUCTHUB_CACHE / name
        if p.exists():
            return p
    for ext in (".jpg", ".jpeg", ".png"):
        p = ROOT / "images" / sku / f"hero_unopened{ext}"
        if p.exists():
            return p
    return None


# ----------------------------------------------------------- rule checks

# What a shopper sees and acts on comes first. A model-number mismatch
# is usually Amazon carrying the supplier's own part number: worth
# knowing, rarely a customer-facing error.
PRIORITY = {"Handedness": "high", "Pack count": "high", "Brand": "high",
            "Color": "medium", "Catalog conflict": "medium", "Model number": "low"}

_BOTH = re.compile(
    r"\b(ambidextrous|right\s*(?:/|&|and|or|-)\s*left|left\s*(?:/|&|and|or|-)\s*right"
    r"|left-?\s*(?:and|or|&)\s*right-?\s*hand|right-?\s*(?:and|or|&)\s*left-?\s*hand"
    r"|either hand|both hands?)\b", re.I)
_RIGHT = re.compile(r"\bright[\s-]*hand(?:ed)?\b", re.I)
_LEFT = re.compile(r"\bleft[\s-]*hand(?:ed)?\b", re.I)


def handedness(text: str) -> str | None:
    if not text:
        return None
    if _BOTH.search(text):
        return "right and left"
    r, l = bool(_RIGHT.search(text)), bool(_LEFT.search(text))
    if r and l:
        return "right and left"
    return "right only" if r else "left only" if l else None


_COLORS = ["black", "white", "gray", "silver", "blue", "red", "green", "yellow",
            "orange", "pink", "purple", "brown", "beige", "clear", "tan", "gold",
            "navy", "ivory", "teal", "smoke", "assorted"]
_COLOR_RE = re.compile(r"\b(" + "|".join(_COLORS + ["gray"]) + r")\b", re.I)


def colors(text: str, brand: str = "") -> set[str]:
    """Color words in a text, ignoring any that are part of a brand
    name (Northwind, True Clear)."""
    if not text:
        return set()
    for b in {brand, "Northwind", "True Clear"}:
        if b:
            text = re.sub(re.escape(b), " ", text, flags=re.I)
    return {("gray" if m.lower() == "gray" else m.lower())
            for m in _COLOR_RE.findall(text)}


_PACK_RE = re.compile(
    r"\b(\d{1,4})\s*(?:-|/)?\s*(?:pack|pk|pks|count|ct)\b|\bpack of (\d{1,4})\b", re.I)


def pack_counts(text: str) -> set[int]:
    text = text.replace("‑", "-").replace("–", "-")
    out = set()
    for a, b in _PACK_RE.findall(text or ""):
        n = int(a or b)
        if n > 0:
            out.add(n)
    return out


def _norm_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")


def _models_agree(ours: str, theirs: str, details: dict) -> bool:
    """True unless the two genuinely name different models. Amazon's
    model field often holds something that isn't a model number at
    all: our item number, "TUD"+item number, a UPC, or the sub-brand
    (Dexley). And ST26511 / 26511 / 20239-CC are the same model."""
    b = _norm_id(theirs)
    item = _norm_id(str(details.get("item_number", "")))
    if (b in (item, "tud" + item) or b == _norm_id(details.get("sub_brand", ""))
            or (item and _digits(b) == _digits(item))):          # 472506-US
        return True
    if re.fullmatch(r"\d{11,14}", b):                 # a UPC/EAN, not a model
        return True
    for x in (_norm_id(x) for x in re.split(r"[/,;]", ours)):
        if not x:
            continue
        if x.startswith(b) or b.startswith(x):
            return True
        dx, db = _digits(x), _digits(b)
        if len(dx) >= 4 and dx == db:
            return True
    return False


def rule_checks(sku: str, data: dict, live: dict | None) -> list[dict]:
    d = data.get("details", {})
    brand = _null(d.get("brand"))
    src = sources_for(sku, data, live)
    found: list[dict] = []

    def flag(attribute, values, note):
        found.append({"attribute": attribute, "values": values, "note": note,
                      "found_by": "rule", "priority": PRIORITY.get(attribute, "medium")})

    # Handedness: only for products where any source mentions a hand.
    hand = {k: handedness(v) for k, v in src.items()}
    if _null(d.get("hand_orientation")):
        hand["Our hand_orientation field"] = handedness(
            d["hand_orientation"].replace("_", " ") + " handed")
    hand = {k: v for k, v in hand.items() if v}
    if len(set(hand.values())) > 1:
        flag("Handedness", hand,
             "Sources disagree on which hand this is for. A left-handed shopper "
             "is told different things on different parts of the page.")

    # Color: the two color FIELDS against each other, then each title
    # against its own record's field.
    ours_c = colors(_null(d.get("color")), brand)
    live_c = colors(_null(live.get("color")), brand) if live else set()
    if ours_c and live_c and not (ours_c & live_c):
        flag("Color", {"Our color field": d.get("color"), "Amazon color field": live.get("color")},
             "The two color fields share no color.")
    for label, field in (("Our title", ours_c), ("Amazon title", live_c)):
        tc = colors(src.get(label, ""), brand)
        if tc and field and not (tc <= field) and "assorted" not in field:
            extra = ", ".join(sorted(tc - field))
            flag("Color", {label: src.get(label), "Color field": ", ".join(sorted(field))},
                 f"{label} names {extra}, which the color field doesn't.")

    # Pack count: explicit counts in each title, plus a recorded pack size.
    counts = {k: pack_counts(src.get(k, "")) for k in ("Our title", "Amazon title")}
    if _null(d.get("pack_quantity")):
        try:
            counts["Our pack_quantity field"] = {int(float(d["pack_quantity"]))}
        except ValueError:
            pass
    counts = {k: v for k, v in counts.items() if v}
    if len(counts) > 1 and len({frozenset(v) for v in counts.values()}) > 1:
        flag("Pack count", {k: ", ".join(map(str, sorted(v))) for k, v in counts.items()},
             "Different pack counts. Check what the customer actually receives.")

    if live:
        lb = _null(live.get("brand"))
        if brand and lb and _norm_id(brand) not in _norm_id(lb) and _norm_id(lb) not in _norm_id(brand):
            flag("Brand", {"Our brand": brand, "Amazon brand": lb},
                 "Different brand on the live listing.")
        lm, om = _null(live.get("model")), _null(d.get("model_number"))
        if lm and om and not _models_agree(om, lm, d):
            flag("Model number", {"Our model number": om, "Amazon model": lm},
                 "Different model number on the live listing.")
        from pipeline.providers import amazon_snapshot
        for attr, ours_v, amz_v in amazon_snapshot.catalog_conflicts(live.get("errors")):
            flag("Catalog conflict", {"Attribute": attr, "We submitted": ours_v,
                                      "Amazon catalog has": amz_v},
                 "Amazon rejected our value because its catalog already holds a "
                 "different one (Amazon error 8541). Our update doesn't show "
                 "until one side changes.")
    return found


# ---------------------------------------------------------- image check

_IMAGE_PROMPT = """You check a product photo against what the product's own
listing text says about it. Report only what the PHOTO itself shows.

For each attribute below that the photo can actually show, say what you
see. Then list every CONFLICT: a claim in the text that the photo
contradicts. Not a conflict: something the photo simply can't show
(capacity, material grade, warranty), or a claim the photo is neutral
on. If unsure, leave it out.

Pack count: a main photo showing ONE unit of a 2-pack or 12-pack is
normal and NOT a conflict. Only report a pack count when a number
PRINTED on the packaging disagrees with the text, or the photo shows
MORE units than the text says.

Attributes to look at, when visible: color of the product itself;
handedness (scissors: which hand the handles and blade overlap are
shaped for; any printed "right"/"left" marking); how many units are
shown or printed as the pack count; product type; any printed model
number or pack count on the packaging.

Return ONLY JSON:
{"photo_shows": {"<attribute>": "<what you see>"},
 "conflicts": [{"attribute": "...", "photo_shows": "...",
                "text_says": "...", "text_source": "<which source>",
                "confidence": "high|medium|low"}]}"""


CACHE_DIR = ROOT / "reports" / "_photo_check_cache"

_CANT_SEE = re.compile(r"cannot (?:be )?determine|not (?:visible|shown)|can't tell|unclear", re.I)
_ESTIMATE = re.compile(r"\b(approximately|about|roughly|estimated?|appears? to be|~)\b", re.I)


def _photo_conflicts(photo: Path, title: str, src: dict[str, str],
                     cache_only: bool = False) -> list[dict] | None:
    """The model's raw conflicts, cached by photo and text, so a rerun of
    the report (after a rule change, say) costs nothing."""
    import hashlib
    key = hashlib.sha1((str(photo) + str(photo.stat().st_mtime) + title
                        + json.dumps(src, sort_keys=True)).encode()).hexdigest()
    cached = CACHE_DIR / f"{key}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    if cache_only:
        return None
    import anthropic
    from PIL import Image

    from pipeline.images import ai_validate
    img = Image.open(photo).convert("RGB")
    text = f"PRODUCT: {title}\n\nTEXT SOURCES:\n" + "\n".join(
        f"- {k}: {v[:1500]}" for k, v in src.items())
    client = anthropic.Anthropic(timeout=120.0, max_retries=2)
    resp = claude_call.create(client, 
        model=ai_validate.MODEL_CHECK, max_tokens=1200, temperature=0,
        system=_IMAGE_PROMPT,
        messages=[{"role": "user", "content": [ai_validate._image_to_block(img),
                                               {"type": "text", "text": text}]}])
    got = ai_validate._extract_json(resp.content[0].text)
    conflicts = [c for c in (got.get("conflicts") or []) if isinstance(c, dict)]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(conflicts))
    return conflicts


def image_check(photo: Path, title: str, src: dict[str, str],
                cache_only: bool = False) -> list[dict] | None:
    """None when cache_only and this product has not been checked yet."""
    raw = _photo_conflicts(photo, title, src, cache_only)
    if raw is None:
        return None
    out = []
    for c in raw:
        seen = str(c.get("photo_shows", ""))
        conf = c.get("confidence", "?")
        attr = str(c.get("attribute", "")).replace("_", " ").capitalize() or "Other"
        if _CANT_SEE.search(seen):
            # Not a photo finding at all: the model noticed two TEXT
            # sources disagreeing (275 vs 250 lb). Worth keeping, but
            # labeled as what it is.
            out.append({"attribute": attr,
                        "values": {c.get("text_source") or "Text": c.get("text_says", "")},
                        "note": "Two text sources disagree (spotted by AI, not shown in the photo).",
                        "found_by": "AI (text)", "priority": "medium"})
            continue
        estimated = bool(_ESTIMATE.search(seen))
        prio = {"high": "high", "medium": "medium"}.get(conf, "low")
        if estimated and prio == "high":
            prio = "medium"           # counting pallet cartons by eye is not a reading
        out.append({
            "attribute": attr,
            "values": {"Photo (AI reading)": seen,
                       c.get("text_source") or "Text": c.get("text_says", "")},
            "note": (f"Photo check, {conf} confidence"
                     + (", an estimate from the picture" if estimated else "")
                     + ". Check the photo by eye."),
            "found_by": "AI (photo)", "priority": prio})
    return out


# ------------------------------------------------------- multipack families

def _brand_in(title: str) -> str:
    m = OWN_BRANDS.search(title or "")
    return m.group(1).lower() if m else ""


def family_checks(skus: list[str] | None = None) -> list[dict]:
    """Members of our multipack families that look like a different product or brand from
    the family (from multipack_copy's run): the single-item listing under another own brand
    ("Northwind 13-Pocket Expanding File" in a Northwind accordion-file family), and members
    the copy writer left out because they share too few words with the family's product."""
    from pipeline.copy import multipack_copy as mc
    out = []
    for r in mc.load_all():
        if skus and r["sku"] not in skus:
            continue
        fam_title = next(iter(r["packs"].values()))["title"]
        fam_brand = _brand_in(fam_title)
        base = {"sku": r["sku"], "item_number": "", "product": r.get("base_title") or fam_title, "photo": ""}
        for p, c in r["packs"].items():
            live = c.get("live_title") or ""
            lb = _brand_in(live)
            if fam_brand and lb and lb != fam_brand and fam_brand not in live.lower():
                out.append({**base, "asin": c.get("asin", ""), "attribute": "Multipack family",
                            "values": {f"{p}-pack listing title": live, "Family's product": fam_title},
                            "note": f"The {p}-pack listing is under {lb.title()}, the family under "
                                    f"{fam_brand.title()}: a different product, or the wrong brand.",
                            "found_by": "rule", "priority": "medium", "kind": "brand"})
        for n in r.get("notes") or []:
            m = re.match(r"left out (\w+) \('(.*)'\): not this product", n)
            if m:
                out.append({**base, "asin": m.group(1), "attribute": "Multipack family",
                            "values": {"Family member title": m.group(2), "Family's product": fam_title},
                            "note": "This family member shares almost no words with the family's product, "
                                    "so it was left out of the pack copy.",
                            "found_by": "rule", "priority": "medium", "kind": "member"})
    return out


# ------------------------------------------------------- suggested action

# the content lead asked for a recommended action per issue (2026-11-06). Free and rule-based, from
# which SIDE each source is on: ProductHub is the system of record, so when our own sources
# agree, the fix goes on the Amazon listing; when ours disagree with each other, or the
# photo's printed text sides with Amazon, someone checks the product before anything changes.

_PRINTED = re.compile(r"\b(printed|label|spine|box|packaging|carton)\b", re.I)
OWN_BRANDS = re.compile(r"(?i)\b(northwind|Northwind|coastwide|union & scale|perk|pick me up|nxt|brighton)\b")


def _side(label: str) -> str:
    """'ours', 'amazon' or 'both' for a source label ("Our title", "Amazon bullets",
    "title, Amazon title, ..." as the photo check writes them)."""
    lab = label.lower()
    amz = "amazon" in lab
    ours = bool(re.search(r"\bour\b|^title|^feature|, title|feature lines|field", lab)) and not lab.startswith("amazon")
    if "all" in lab.split() or (amz and ours) or "both" in lab:
        return "both"
    return "amazon" if amz else "ours"


def suggest(r: dict) -> tuple[str, str]:
    """(suggested decision, one or two sentences on what to do)."""
    attr, vals, by = r["attribute"], r["values"], r["found_by"]
    if attr == "Catalog conflict":
        a, ours, amz = vals.get("Attribute"), vals.get("We submitted"), vals.get("Amazon catalog has")
        return ("Fix Amazon listing",
                f"Amazon's catalog keeps {a} = {amz} and rejects our {ours}. If ours is right, open a "
                f"Seller Central case (Catalog > fix a product detail page) asking Amazon to accept our {a} "
                "as the brand owner. If Amazon's is right, change it in ProductHub so the next feed stops failing.")
    if attr == "Multipack family":
        if r.get("kind") == "brand" and {_brand_in(v) for v in r["values"].values()} <= {"northwind", "Northwind"}:
            return ("Needs product check", "Likely the same product under the older Northwind name (Northwind is the "
                    "newer Northwind sub-brand). Confirm the brand ProductHub should carry, then align the listing's "
                    "brand (through Brand Registry) and title, so every pack size in the selector shows one brand.")
        if r.get("kind") == "brand":
            return ("Needs product check", "Open both listings. If it's the same product, change the listing's "
                    "brand and title to the family's; if it's another product, take it out of the family "
                    "(remove the parent link) so it doesn't show in this pack-size selector.")
        return ("Needs product check", "If it really is another product, remove it from the family's variation "
                "set; if it's the same product with a poor title, fix its title and write its pack copy.")
    if attr == "Model number" and by == "rule":
        return ("Both fine", "Usually Amazon showing the supplier's part number. Check once; change the listing's "
                "model number only if it belongs to a different product.")
    if attr == "Brand" and by == "rule":
        ours, amz = vals.get("Our brand", ""), vals.get("Amazon brand", "")
        both_own = OWN_BRANDS.search(ours or "") and OWN_BRANDS.search(amz or "")
        return ("Fix Amazon listing",
                f"Amazon shows {amz}; our record says {ours}. "
                + ("Both are Northwind brands, so confirm which sub-brand is intended, then ask the Brand "
                   "Registry owner to change the listing's brand (a brand change needs Brand Registry)."
                   if both_own else
                   "Ask the Brand Registry owner to correct the listing's brand, or fix ProductHub if "
                   f"{amz} is right."))
    if by == "AI (text)":
        return ("Needs product check", "Two text sources disagree. Confirm the right value from the product "
                "or supplier spec, then fix whichever source is wrong.")
    if by == "AI (photo)":
        photo = str(vals.get("Photo (AI reading)", ""))
        text = {k: v for k, v in vals.items() if k != "Photo (AI reading)"}
        sides = {_side(k) for k in text}
        where = ", ".join(text)
        printed = bool(_PRINTED.search(photo)) or attr.lower() in ("brand", "model number")
        said = "; ".join(str(v) for v in text.values())
        norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
        if said and norm(said) and norm(said) in norm(photo):
            return ("Both fine", f"{where} agrees with the photo ({said}); nothing to change here. Any other "
                    f"finding on {attr.lower()} for this product says which source is wrong.")
        if _ESTIMATE.search(photo) or not printed and r.get("priority") == "low":
            return ("Needs product check", f"The photo reading ({photo[:60]}) is an estimate from the "
                    "picture. Probably fine; glance at the photo before changing anything.")
        if printed:
            fix = ("Fix Amazon listing" if sides == {"amazon"} else "Fix our data")
            return (fix, f"The photo reads \"{photo[:80]}\", but {where} says \"{said[:80]}\". "
                    "Printed text is usually right: confirm with the product, then correct "
                    + ("the Amazon listing." if fix == "Fix Amazon listing"
                       else "ProductHub first and the Amazon listing after." if "both" in sides or "amazon" in sides
                       else "ProductHub."))
        return ("Needs product check", f"The photo looks like {photo[:80]}; {where} says \"{said[:80]}\". A reading of the "
                "picture (not printed text) can be wrong: check the product (or a second photo) before changing data.")
    # rule checks with several sources: handedness, color, pack count
    by_side = {"ours": {}, "amazon": {}}
    for k, v in vals.items():
        side = _side(k) if k != "Color field" else None
        if side in by_side:
            by_side[side][k] = str(v)
    if "Color field" in vals:   # one record's title against its own color field
        rec = "ours" if any(_side(k) == "ours" for k in vals if k != "Color field") else "amazon"
        return (("Fix our data" if rec == "ours" else "Fix Amazon listing"),
                f"{'Our' if rec == 'ours' else 'The Amazon'} title and color field disagree. Correct "
                f"whichever is wrong in {'ProductHub' if rec == 'ours' else 'the listing'}.")
    ours_v, amz_v = set(by_side["ours"].values()), set(by_side["amazon"].values())
    if len(ours_v) > 1:
        return ("Fix our data" if attr != "Pack count" else "Needs product check",
                "Our own sources disagree (" + "; ".join(f"{k}: {v}" for k, v in by_side["ours"].items())
                + "). Check what the customer actually receives, fix ProductHub, then the listing.")
    if ours_v and amz_v - ours_v:
        val = next(iter(ours_v))
        wrong = [k for k, v in by_side["amazon"].items() if v != val]
        return ("Fix Amazon listing", f"All our sources say {val}. Change {', '.join(wrong)} on Amazon to "
                f"match (a listing edit or flat file in Seller Central).")
    return ("Needs product check", "The sources disagree and none of them settles it: check the product.")


# -------------------------------------------------------------- the run

def load_products(skus: list[str] | None) -> dict[str, dict]:
    out = {}
    for p in sorted(PRODUCT_DIR.glob("*.json")):
        if skus and p.stem not in skus:
            continue
        try:
            out[p.stem] = json.loads(p.read_text())
        except Exception:
            pass
    return out


def load_live(sku: str, details: dict | None = None) -> dict | None:
    """Amazon's record of this product, from the latest Snowflake pull."""
    from pipeline.providers import amazon_snapshot
    if details is None:
        try:
            details = json.loads((PRODUCT_DIR / f"{sku}.json").read_text()).get("details", {})
        except Exception:
            return None
    return amazon_snapshot.for_sku(sku, details)


def build(skus: list[str] | None = None, with_image: bool = False,
          progress=None, photo_cache_only: bool = False) -> tuple[list[dict], list[dict]]:
    """Returns (discrepancy rows, one summary row per product checked).

    photo_cache_only: include photo findings already on disk and make no
    API call -- what the app page uses, so opening it is free and instant."""
    rows, checked = [], []
    products = load_products(skus)
    for i, (sku, data) in enumerate(products.items()):
        d = data.get("details", {})
        live = load_live(sku, d)
        found = rule_checks(sku, data, live)
        photo = photo_for(sku)
        img_err, photo_checked = "", False
        if (with_image or photo_cache_only) and photo:
            try:
                got = image_check(photo, data.get("title", ""),
                                  sources_for(sku, data, live),
                                  cache_only=photo_cache_only and not with_image)
                if got is not None:
                    found += got
                    photo_checked = True
            except Exception as e:                       # one bad call shouldn't end the run
                img_err = f"photo check failed: {e}"[:200]
        asins = d.get("amazon_asins") or []
        base = {"sku": sku, "item_number": d.get("item_number", ""),
                "asin": (live or {}).get("asin") or (asins[0] if asins else ""),
                "product": data.get("title", ""), "photo": str(photo) if photo else ""}
        for f in found:
            sd, sa = suggest(f)
            rows.append({**base, **f, "id": row_id(sku, f), "suggested_decision": sd, "suggested_action": sa})
        checked.append({**base, "live_listing": "yes" if live else "no",
                        "photo_found": "yes" if photo else "no",
                        "photo_checked": "yes" if photo_checked else "no",
                        "issues": len(found), "note": img_err})
        if progress:
            progress(i + 1, len(products), sku)
    for f in family_checks(skus):
        sd, sa = suggest(f)
        rows.append({**f, "id": row_id(f["sku"] + f["asin"], f), "suggested_decision": sd, "suggested_action": sa})
    rows.sort(key=lambda r: ({"high": 0, "medium": 1, "low": 2}.get(r.get("priority"), 3),
                             r["attribute"], r["sku"]))
    return rows, checked


def row_id(sku: str, f: dict) -> str:
    """Stable id for one finding, so a reviewer's decision stays attached
    to it across reruns. Built from what was found, not its position."""
    import hashlib
    key = json.dumps([sku, f["attribute"], f["found_by"], f["values"]],
                     sort_keys=True, default=str)
    return hashlib.sha1(key.encode()).hexdigest()[:16]


DECISIONS = ["", "Fix our data", "Fix Amazon listing", "Both fine", "Needs product check"]


def decisions_path() -> Path:
    """Next to the review records, so a shared REVIEW_DATA_DIR shares these."""
    from pipeline.review import review
    return review._review_dir() / "discrepancy_decisions.json"


def _use_db() -> bool:
    # Decisions move to Postgres behind SSO (stamped with the signed-in
    # user, kept with history); off -> the JSON file beside the review
    # records (laptop / offline). The findings are recomputed either way.
    try:
        from pipeline.data import datastore
        return datastore.enabled()
    except Exception:
        return False


def load_decisions() -> dict:
    if _use_db():
        from pipeline.data import datastore
        return datastore.all_discrepancy_decisions()
    p = decisions_path()
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except Exception:
        return {}


def save_decision(rid: str, decision: str, correct: str, notes: str,
                  reviewer: str, row: dict) -> None:
    if _use_db():
        from pipeline.data import datastore
        datastore.record_discrepancy_decision(
            rid, decision, correct, notes, actor=(reviewer or None), finding=row)
        return
    d = load_decisions()
    d[rid] = {"decision": decision, "correct_value": correct, "notes": notes,
              "reviewer": reviewer, "sku": row.get("sku"),
              "attribute": row.get("attribute"),
              "at": datetime.datetime.now().isoformat(timespec="seconds")}
    p = decisions_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(p)


def _thumb(path: str):
    from openpyxl.drawing.image import Image as XLImage
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((110, 110))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    buf.seek(0)
    return XLImage(buf)


def write_xlsx(rows: list[dict], checked: list[dict], path: Path,
               thumbnails: bool = True, decisions: dict | None = None) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "Discrepancies"
    head = ["Photo", "Priority", "SKU", "Item number", "ASIN", "Product", "Attribute",
            "What each source says", "Why it's flagged", "Found by", "Suggested action",
            "Reviewer decision", "Correct value", "Reviewer notes"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="C81E1E")
    widths = [16, 9, 14, 12, 13, 40, 14, 60, 45, 11, 50, 18, 22, 30]
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    last_photo_sku = None
    for r in rows:
        said = "\n".join(f"{k}: {v}" for k, v in r["values"].items())
        ws.append(["", r.get("priority", ""), r["sku"], r["item_number"], r["asin"], r["product"],
                   r["attribute"], said, r["note"], r["found_by"],
                   f"{r.get('suggested_decision', '')}: {r.get('suggested_action', '')}".strip(": "),
                   *(lambda dd: [dd.get("decision", ""), dd.get("correct_value", ""),
                                 dd.get("notes", "")])((decisions or {}).get(r.get("id"), {}))])
        n = ws.max_row
        for c in ws[n]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[n].height = 86
        if thumbnails and r["photo"] and r["sku"] != last_photo_sku:
            try:
                ws.add_image(_thumb(r["photo"]), f"A{n}")
                last_photo_sku = r["sku"]
            except Exception:
                pass
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:N{max(ws.max_row, 1)}"

    from openpyxl.worksheet.datavalidation import DataValidation
    dv = DataValidation(type="list", allow_blank=True,
                        formula1='"Fix our data,Fix Amazon listing,Both fine,Needs product check"')
    ws.add_data_validation(dv)
    dv.add(f"L2:L{max(ws.max_row, 2)}")

    s = wb.create_sheet("Products checked")
    s.append(["SKU", "Item number", "ASIN", "Product", "Live listing on file",
              "Photo found", "Issues", "Note"])
    for c in s[1]:
        c.font = Font(bold=True)
    for c in checked:
        s.append([c["sku"], c["item_number"], c["asin"], c["product"],
                  c["live_listing"], c["photo_found"], c["issues"], c["note"]])
    for col, w in zip("ABCDEFGH", (16, 12, 13, 60, 10, 10, 8, 40)):
        s.column_dimensions[col].width = w

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skus", help="comma-separated product keys (default: all)")
    ap.add_argument("--image", action="store_true",
                    help="also check each photo against the text (about 1-2 cents a product)")
    ap.add_argument("--out", help="output .xlsx path")
    a = ap.parse_args(argv)
    if a.image:
        from pipeline.images import batch_runner
        batch_runner._load_env()
    skus = [s.strip() for s in a.skus.split(",")] if a.skus else None
    rows, checked = build(skus, a.image,
                          progress=lambda i, n, s: print(f"\r{i}/{n} {s:30}", end="", flush=True))
    print()
    out = Path(a.out) if a.out else OUT_DIR / f"discrepancies_{datetime.date.today():%Y%m%d}.xlsx"
    write_xlsx(rows, checked, out)
    by = {}
    for r in rows:
        by[r["attribute"]] = by.get(r["attribute"], 0) + 1
    print(f"{len(rows)} discrepancies across {len({r['sku'] for r in rows})} of "
          f"{len(checked)} products: {by}")
    print(out)


if __name__ == "__main__":
    main()
