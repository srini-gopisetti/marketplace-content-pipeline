"""Listing copy for every pack size in a multipack family (the content lead, 2026-11-06).

Our multipack families on Amazon got their titles one at a time, so the
1-pack and the 2-pack of the same paper read differently. Here a family
is written ONCE, as a template, and the code fills in each pack size, so
every pack reads the same way and its numbers are exact:

    title       "<base product words>, {pack} Pack, {total} {units}"
    highlight   one sentence with the pack and the total
    bullet 1    what's in the pack; bullets 2-5 are the base product's

Wording, from Amazon's search-term report (docs/CLAUDE_HISTORY.md,
2026-11-13): "N Pack", never "Pack of N" (almost never searched); the
total in the shopper's own unit, reams for paper, count for cups, plates,
pods and pens.

Claude picks the unit and how many of it one pack holds; the code checks
that number is in our product data before using it, works out each
total, and checks every filled-in pack: length limits, "N Pack" in the
title, the bullet style rules, restricted claims, and numbers our data
doesn't state.

    python multipack_copy.py 24562871              # one family, its live pack sizes
    python multipack_copy.py 2611667 --packs 2,3,6 # any SKU, chosen sizes
    python multipack_copy.py --families 20         # first 20 own-brand families
    python multipack_copy.py ... --force           # rewrite cached families

Output: curated_listings/multipack_copy/<sku>.json and
reports/multipack_copy_<date>.xlsx.
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
from pathlib import Path

from pipeline.paths import REPO_ROOT
from pipeline.shared import claude_call

ROOT = REPO_ROOT
OUT = ROOT / "curated_listings" / "multipack_copy"
REPORTS = ROOT / "reports"
ATTEMPTS = 3


# ---------------------------------------------------------------- families

def families() -> list[dict]:
    """Our multipack families from the last multipack pull:
    [{"parent", "parent_title", "base_sku", "children": [{"asin", "pack", "title"}]}]."""
    from pipeline.alerts import multipack_listings as m
    data = m.load(m.latest_pull())
    ours = {r["asin"]: r for r in data["listings"]}
    parent_rel = {p["asin"]: m._rel(p["rel"]) for p in data["parents"]}
    claimed = {}
    for r in data["listings"]:
        r["_rel"] = m._rel(r.get("rel"))
        for p in r["_rel"]["parents"]:
            claimed.setdefault(p, []).append(r["asin"])
    out = []
    for r in data["listings"]:
        named = next((mm.group(1) for s in (r.get("skus") or "").split(", ")
                      for mm in [m._PARENT_SKU.match(s)] if mm), None)
        if not named:
            continue
        rel = r["_rel"] if r["_rel"]["children"] else parent_rel.get(r["asin"], r["_rel"])
        kids = []
        for a in dict.fromkeys(list(rel["children"]) + claimed.get(r["asin"], [])):
            k = ours.get(a)
            if not k:
                continue
            pack = m.pack_in(k.get("style_name")) or m.pack_in(k.get("title"))
            if pack:
                kids.append({"asin": a, "pack": pack, "title": k.get("title") or k.get("listing_name") or "",
                             "unit_count": k.get("unit_count"), "unit_type": k.get("unit_type")})
        base = re.match(r"\d+", named)
        if base and kids:
            out.append({"parent": r["asin"], "parent_title": r.get("title") or "",
                        "base_sku": base.group(0),
                        "children": sorted(kids, key=lambda k: k["pack"])})
    return out


# ---------------------------------------------------------------- the base product

def base_product(sku: str) -> dict:
    """Facts (ProductHub, via copy_enrich) and copy for the 1-pack: the reviewed copy when there
    is one (copy_sheet.final_copy), else ProductHub's own title and bullets."""
    from pipeline.copy import copy_enrich, copy_sheet
    en = copy_enrich.enrich(sku)
    details = en.get("details") or {}
    copy = None
    f = ROOT / "curated_listings" / "llm_cache" / f"{sku}.json"
    if f.exists():
        try:
            d = json.loads(f.read_text())
            copy = copy_sheet.final_copy(d.get("result") or d)
        except Exception:
            copy = None
    if not copy or not copy.get("title"):
        feats = [x.get("text", "") if isinstance(x, dict) else str(x)
                 for x in details.get("features") or []]
        copy = {"title": en.get("title") or "", "item_highlights": "",
                "bullets": [re.sub(r"<[^>]+>", "", b).strip() for b in feats
                            if b and not re.fullmatch(r"\s*<a\b.*", b, re.S)][:5]}
        copy["from"] = "ProductHub"
    else:
        copy["from"] = "reviewed copy" if copy.get("picked") or copy.get("edited_by") else "generated copy"
    return {"sku": sku, "title": en.get("title") or "", "details": details, "copy": copy}


# ---------------------------------------------------------------- writing

_PROMPT = """You write Amazon listing copy for every pack size of one
product family at once, as TEMPLATES the code fills in per pack.

Title placeholders: {pack} = number of packs (2), {total} = total units
across the packs (1,000), {units} = the unit word, singular or plural.
Highlight and bullet placeholder: {contents} = what the shopper gets,
written by the code from your item_singular / item_plural, e.g.
"2 boxes of 25 legal-size hanging folders (50 folders total)", "1 box of
25 legal-size hanging folders", "3 smoke plastic desk shelves" or "1 smoke
plastic desk shelf". It already NAMES the item, so carry on with what it
does or has: "{contents} with five detachable tabs for...", "Get
{contents} for...". Never "{contents} of ..." (that names it twice). Put
{contents} exactly ONCE in each of highlight_template and
bullet1_template, and never write a pack count, total, container or unit
word next to a number yourself: no {pack} or {total} there. Never "This
{contents} includes", never "each", never "total" (the code says those).

1. Pick the unit a shopper searches in for this product: reams for
   copy/printer paper (shoppers type "10 ream case"), sheets for other
   paper pads, otherwise the count of items (cups, plates, pods, pens,
   cans, folders...). Use the short plain noun ("Folders", "Cards",
   "Shelves"), Title Case. Give how many of that unit ONE pack (the base
   product) holds, read from the product data. If it holds a single item
   with no count (one binder, one chair), use units_per_pack 1, and the
   unit word is the item ("Desk Shelf" / "Desk Shelves").
2. container_singular / container_plural: what one pack physically is
   (box, carton, ream, pad, pack), lowercase.
   item_singular / item_plural: the item as a short descriptive noun
   phrase ending in the counted unit's noun, no "with ..." tail,
   lowercase except proper nouns, 2 to 5 words, no numbers
   ("legal-size hanging folder" / "legal-size hanging folders", "10 oz"
   is not allowed: "tropic breeze aerosol can" / "...cans").
3. title_template, at most {title_max} characters once filled for the
   biggest pack: the base product's brand and key words first (shorten
   them if needed, keep the brand), then ", {pack} Pack, {total} {units}".
   Write "N Pack", never "Pack of N". Drop ", {total} {units}" only when
   units_per_pack is 1 and the item has no count.
4. highlight_template: ONE sentence, 90 to {ih_max} characters filled,
   with {contents} and what the product is for.
5. bullet1_template: the first bullet, about 200 characters (never over
   255): {contents}, then the product's main features and use.
   Style: no all caps, no abbreviations (pk, ct, w/), no claims the base
   copy doesn't make, no other company's brand.

Reply with ONLY JSON:
{"unit_singular": "Ream", "unit_plural": "Reams", "units_per_pack": <number>,
 "container_singular": "carton", "container_plural": "cartons",
 "item_singular": "...", "item_plural": "...",
 "title_template": "...", "highlight_template": "...", "bullet1_template": "..."}"""

VERSION = 3   # 2: the code writes the pack phrase ({contents}); v1 read "1 box with 25 folders each for 25 total"
#             3: {contents} names the item; v2 read "1 box of 25 folders of legal-size hanging folders"


def _contents(pack: int, upp: float, unit_s: str, unit_p: str, box_s: str, box_p: str,
              item_s: str = "", item_p: str = "") -> str:
    """What the shopper gets, in plain words, for one pack size."""
    unit_s, unit_p = unit_s.lower(), unit_p.lower()
    item_s, item_p = item_s or unit_s, item_p or unit_p
    box = box_s if pack == 1 else box_p
    num = lambda x: f"{x:,.0f}" if float(x).is_integer() else f"{x:,}"
    if upp and upp != 1:
        per = f"{pack} {box} of {num(upp)} {item_p}"
        return per if pack == 1 else f"{per} ({num(pack * upp)} {unit_p} total)"
    if upp == 1 and item_s:
        return f"{pack} {item_s if pack == 1 else item_p}"
    return f"{pack} {box} of {item_p}" if item_p else f"{pack} {box}"


def _fill(t: str, pack: int, total: float | None, unit_s: str, unit_p: str,
          box_s: str = "pack", box_p: str = "packs", lower: bool = False, contents: str = "") -> str:
    t = t.replace("{contents}", contents)
    if lower:  # Title Case belongs in the title only
        unit_s, unit_p = unit_s.lower(), unit_p.lower()
    if total is None:
        if not lower:  # title: no total to show
            t = re.sub(r",?\s*\{total\}\s*\{units\}", "", t)
        total = float(pack)  # a sentence: one item a pack, so the total is the pack count
    tot = f"{total:,.0f}" if total is not None and float(total).is_integer() else (
        f"{total:,}" if total is not None else "")
    out = (t.replace("{pack}", str(pack)).replace("{total}", tot)
           .replace("{units}", unit_s if total == 1 else unit_p)
           .replace("{container}", box_s if pack == 1 else box_p))
    return re.sub(r"\s+,", ",", re.sub(r"\s{2,}", " ", out)).strip(" ,")


def _problems(filled: dict, base: dict, t: dict) -> list[str]:
    from pipeline.copy import amazon_listing as al
    out = []
    for pack, c in filled.items():
        for k in ("title", "item_highlights"):
            # sentences get their count phrase from the code now, so only the title is checked
            # ("1 stainless steel scissor" tripped a plural-after-1 check)
            if k == "title" and (re.search(r"(?i)\bpack of\b", c[k]) or re.search(r"\b1 [a-z]+s\b", c[k])):
                out.append(f'{pack}-pack {k} reads "{c[k]}": no "Pack of", and use the placeholders '
                           "so a single pack is singular.")
        if len(c["title"]) > al.TITLE_MAX_CHARS:
            out.append(f"{pack}-pack title is {len(c['title'])} characters, over {al.TITLE_MAX_CHARS}: shorten "
                       "the base words in title_template.")
        if not re.search(rf"\b{pack} Pack\b", c["title"]):
            out.append(f"{pack}-pack title lacks '{pack} Pack': keep ', {{pack}} Pack' in title_template.")
        if len(c["item_highlights"]) > al.ITEM_HIGHLIGHTS_MAX_CHARS and not any("highlight is" in o for o in out):
            room = al.ITEM_HIGHLIGHTS_MAX_CHARS - (len(c["item_highlights"]) - len(t.get("highlight_template", ""))
                                                    + len("{contents}"))
            out.append(f"{pack}-pack highlight is {len(c['item_highlights'])} characters, over "
                       f"{al.ITEM_HIGHLIGHTS_MAX_CHARS}: {{contents}} becomes \"{c.get('contents', '')}\", so "
                       f"highlight_template must be at most {room} characters including \"{{contents}}\".")
        if len(c["bullets"][0]) > al.BULLET_HARD_LIMIT_CHARS and not any("first bullet" in o for o in out):
            room = al.BULLET_HARD_LIMIT_CHARS - (len(c["bullets"][0]) - len(t.get("bullet1_template", ""))
                                                  + len("{contents}"))
            out.append(f"{pack}-pack first bullet is {len(c['bullets'][0])} characters, over "
                       f"{al.BULLET_HARD_LIMIT_CHARS}: bullet1_template must be at most {room} characters "
                       "including \"{contents}\".")
    for k in ("highlight_template", "bullet1_template"):
        v = t.get(k) or ""
        if v.count("{contents}") != 1:
            out.append(f"Put {{contents}} exactly once in {k}.")
        if re.search(r"\{(pack|total|units|container)\}", v):
            out.append(f"In {k}, use only {{contents}}: no {{pack}}, {{total}}, {{units}} or {{container}}.")
        if re.search(r"\{contents\}\s+of\b", v):
            out.append(f'In {k}, "{{contents}} of ..." names the item twice: follow it with "with", "for" or a comma.')
        if re.search(r"(?i)\b(each|total)\b|\bthis \{contents\}", v):
            out.append(f'In {k}, leave out "each", "total" and "This {{contents}}": {{contents}} says them.')
    def head(w):  # the head noun: "unruled memo cubes with color sheets" -> "cube"
        w = re.split(r"\s+(?:with|for|in|of|and)\s+", (w or "").lower())[0].split()
        return re.sub(r"(es|s)$", "", w[-1]) if w else ""
    if any(float(c.get("total") or 0) > 1 for c in filled.values()) and head(t.get("item_plural")) != head(t.get("unit_plural")):
        out.append(f'item_plural "{t.get("item_plural")}" must end in the counted unit "{t.get("unit_plural")}" '
                   f'(e.g. "unruled memo sheets" for sheets), since {{contents}} reads "1 pack of 500 <item_plural>".')
    for k in ("item_singular", "item_plural"):
        if re.search(r"\d", t.get(k) or ""):
            out.append(f"{k} must have no numbers (the code adds the count).")
    one = next(iter(filled.values()))
    parts = {"Title": one["title"], "Item Highlight": one["item_highlights"], "Bullet 1": one["bullets"][0]}
    for v in al.check_bullet_style([one["title"], one["item_highlights"], one["bullets"][0]],
                                   base["details"].get("brand", "")):
        out.append(f'"{v["rule"]}" rule broken ("{v["found"]}").')
    for v in al.check_restricted_claims(parts, base["details"], base["title"]):
        out.append(f'{v["where"]} has "{v["found"]}": {v["rule"]}.')
    # numbers Claude wrote itself (the placeholders are ours, so they're left out)
    bare = {k: re.sub(r"\{(pack|total|units|contents|container)\}", "", t.get(k) or "")
            for k in ("title_template", "highlight_template", "bullet1_template")}
    num = al.check_claims_against_data(base["details"], title=bare["title_template"],
                                       bullets=[bare["highlight_template"], bare["bullet1_template"]],
                                       product_title=base["title"])
    for u in num.get("unsupported") or []:
        out.append(f'The number {u.get("number")} ("{u.get("context", "")}") is not in the product data.')
    return out


_WORD = re.compile(r"[a-z]{4,}")
_SKIP_WORDS = {"northwind", "Northwind", "pack", "inch", "letter", "legal", "size", "assorted", "white"}


def _parse(g, text: str) -> dict:
    """Claude's JSON; 16 of 400 replies (2026-11-16) had a trailing comma before the closing brace."""
    try:
        return g._extract_json(text)
    except Exception:
        body = text[text.index("{"):text.rindex("}") + 1]
        return json.loads(re.sub(r",\s*([}\]])", r"\1", body))


def _same_product(base_title: str, child_title: str) -> bool:
    """A family member that is plainly another product (an easel in an index-card family,
    measured 2026-11-13) shares under two real words with the base product."""
    a = set(_WORD.findall(base_title.lower())) - _SKIP_WORDS
    b = set(_WORD.findall(child_title.lower())) - _SKIP_WORDS
    return len(a & b) >= 2 or not a or not b


MAX_PACKS = 24   # a real pack count; a bigger option is an item count


def _packs_from(values: list[int]) -> tuple[dict[int, int], list[int]]:
    """({option value: number of packs}, values that aren't a whole number of packs).

    A family is usually the original single item plus a new multipack SKU (354 of 403
    families, 2026-11-13), and the options are either item counts ("25", "75" folders) or
    pack counts ("1", "3" memo cubes). Either way the SMALLEST option is one pack and the
    others are multiples of it: 75 / 25 = 3 packs. Reading options against the base SKU's own
    count instead wrote "100 Pack, 30,000 Cards" and "1 Pack" for a 3-pack."""
    vmin = min(values)
    out, bad = {}, []
    for v in values:
        if v % vmin == 0 and v // vmin <= MAX_PACKS:
            out[v] = int(v // vmin)
        else:
            bad.append(v)
    return out, bad


def write_family(sku: str, packs: list[int] | None = None, children: list[dict] | None = None,
                 force: bool = False) -> dict:
    """Copy for each pack size of one product. `packs` are numbers of packs; without them the
    family's live options are used and turned into packs once the base count is known.
    Cached per SKU and sizes."""
    from pipeline.copy import amazon_listing as al
    from pipeline.copy import amazon_title_generator as g
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{sku}.json"
    base = None
    notes = []
    values = sorted(set(int(p) for p in (packs or [c["pack"] for c in children or []])))
    if f.exists() and not force:
        have = json.loads(f.read_text())
        if have.get("packs_asked") == values and have.get("version") == VERSION:
            return have
        if (have.get("review") or {}).get("status") in ("approved", "rejected") or (have.get("review") or {}).get("edits"):
            return have   # a reviewer has decided or edited it: only --force rewrites it
    base = base_product(sku)
    kids_ok = []
    for c in children or []:
        if _same_product(base["copy"]["title"] or base["title"], c["title"]):
            kids_ok.append(c)
        else:
            notes.append(f"left out {c['asin']} ('{c['title'][:50]}'): not this product")
    if children is not None and not packs:
        values = sorted(set(c["pack"] for c in kids_ok))
        if not values:
            raise ValueError("no family member is this product")
    src_numbers = al._numeric_tokens(al._source_text(base["details"], base["title"]))
    smallest = min(kids_ok, key=lambda c: c["pack"]) if kids_ok else {}
    small_numbers = al._numeric_tokens(smallest.get("title", ""))
    try:
        amazon_units = float(smallest.get("unit_count") or 0)
    except (TypeError, ValueError):
        amazon_units = 0
    known_upp = None if packs or not values else (
        float(min(values)) if min(values) > 1 else (amazon_units or None))
    user = json.dumps({"base_title": base["copy"]["title"], "base_item_highlight": base["copy"]["item_highlights"],
                       "base_bullets": base["copy"]["bullets"], "product_data_title": base["title"],
                       "product_data": {k: v for k, v in base["details"].items()
                                        if k not in ("images", "image_urls")},
                       "live_option_values": values,
                       "smallest_option_live_title": smallest.get("title", ""),
                       "one_pack_holds": (f"{known_upp:g} item(s): use units_per_pack {known_upp:g}; the "
                                          "base product data may describe the bigger multipack, so never "
                                          "copy a per-pack count from it" if known_upp else None),
                       "note": ("the family's live options. The SMALLEST is ONE pack; give "
                                "units_per_pack for that one pack (the base product data may "
                                "describe a bigger multipack SKU)")},
                      ensure_ascii=False, default=str)[:12000]
    system = _PROMPT.replace("{title_max}", str(al.TITLE_MAX_CHARS)).replace(
        "{ih_max}", str(al.ITEM_HIGHLIGHTS_MAX_CHARS))
    client = g._get_client() if hasattr(g, "_get_client") else None
    import anthropic
    client = client or anthropic.Anthropic(timeout=180.0, max_retries=3)
    messages = [{"role": "user", "content": user}]
    problems, t, filled, to_pack = [], {}, {}, {}
    for attempt in range(1, ATTEMPTS + 1):
        resp = claude_call.create(client, model=g.MODEL, max_tokens=2000, system=system, messages=messages)
        text = resp.content[0].text
        t = _parse(g, text)
        try:
            upp = float(t.get("units_per_pack") or 0)
        except (TypeError, ValueError):
            upp = 0
        # when the smallest option is an item count (25 folders), that IS one pack's count;
        # when it is "1", Amazon's unit count on that listing says what one pack holds (1 file,
        # 500 sheets). The base SKU's own data can describe the multipack: 24565714's says 3
        # files, which wrote "3 Pack, 9 Files" for a 3-file pack.
        if known_upp:
            upp = known_upp
        # the per-pack count must be ours, not Claude's: 1 (a single item) or a number in our data
        elif upp != 1 and upp not in src_numbers | small_numbers:
            notes.append(f"units per pack {upp:g} isn't in the product data, so totals are left out")
            upp = 0
        unit_s, unit_p = t.get("unit_singular") or "", t.get("unit_plural") or ""
        to_pack, bad = ({v: v for v in values}, []) if packs else _packs_from(values)
        if bad and attempt == 1:
            notes.append(f"options {', '.join(map(str, bad))} aren't a whole number of the smallest "
                         f"option ({min(values)}), left out")
        if not to_pack:
            notes.append("no option is a whole number of packs of this product; nothing written")
            break
        box = (t.get("container_singular") or "pack", t.get("container_plural") or "packs")
        filled = {}
        for p in sorted(set(to_pack.values())):
            total = p * upp if upp and upp != 1 else None   # "3 Pack, 3 Files" says it twice
            what = _contents(p, upp, unit_s, unit_p, *box, t.get("item_singular") or "", t.get("item_plural") or "")
            filled[p] = {"title": _fill(t.get("title_template", ""), p, total, unit_s, unit_p, *box),
                         "item_highlights": _fill(t.get("highlight_template", ""), p, total, unit_s, unit_p,
                                                  *box, lower=True, contents=what),
                         "bullets": [_fill(t.get("bullet1_template", ""), p, total, unit_s, unit_p, *box,
                                           lower=True, contents=what)]
                         + list(base["copy"]["bullets"][1:5]),
                         "contents": what, "total": total, "unit": unit_p if total != 1 else unit_s,
                         "search_terms_add": [f"{p} pack"] + ([f"{total:,.0f} {unit_p.lower()}"] if total else [])
                         + (["bulk"] if p >= 6 else [])}
        problems = _problems(filled, base, t)
        if not problems:
            break
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Fix these and reply with the whole JSON again:\n- "
                      + "\n- ".join(problems)}]
    kids = {to_pack.get(c["pack"], c["pack"]): c for c in kids_ok}
    for p, c in filled.items():
        c["asin"] = kids.get(p, {}).get("asin", "")
        c["live_title"] = kids.get(p, {}).get("title", "")
    res = {"sku": sku, "version": VERSION, "base_title": base["copy"]["title"], "base_copy_from": base["copy"]["from"],
           "packs_asked": values, "template": t, "packs": {str(p): c for p, c in filled.items()},
           "problems": problems, "notes": notes, "attempts": attempt,
           "brand": base["details"].get("brand", ""),
           "check_source": al._source_text(base["details"], base["title"])[:8000],
           "made": datetime.datetime.now().isoformat(timespec="seconds")}
    f.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


# ---------------------------------------------------------------- review

def load(sku: str) -> dict | None:
    f = OUT / f"{sku}.json"
    return json.loads(f.read_text()) if f.exists() else None


def load_all() -> list[dict]:
    out = []
    for f in sorted(OUT.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if d.get("packs"):
            out.append(d)
    return out


def status(res: dict) -> str:
    return (res.get("review") or {}).get("status") or "undecided"


def _states_count(title: str, total, unit: str) -> bool:
    if not total:
        return True
    n = f"{total:,.0f}".replace(",", ",?")
    return bool(re.search(rf"(?i)\b{n}\b\s*[-/]?\s*({re.escape((unit or '').split()[-1][:4]) if unit else 'x'}|count|ct|pack|pk|"
                          r"box|carton|case|sheets?|pcs|pieces)", title))


def one_pack_title(res: dict) -> tuple[str, str]:
    """(title, why) for the single-item listing. It keeps its live title by default
    (2026-11-16): it has its own sales history and ranks on its current words; the family
    format dropped words on 338 of 390, and none of 26 competitor families on Amazon put
    "1 Pack" on the single. The count is added when the live title lacks it and it fits in 75."""
    from pipeline.copy import amazon_listing as al
    c = res["packs"].get("1") or {}
    live = (c.get("live_title") or "").strip()
    if (res.get("review") or {}).get("one_pack") == "family" or not live:
        return c.get("title", ""), "family format" if live else "family format (no live title on file)"
    total, unit = c.get("total"), c.get("unit") or ""
    if _states_count(live, total, unit):
        return live, "current title kept"
    add = f", {total:,.0f} {unit}"
    if len(live) + len(add) <= al.TITLE_MAX_CHARS:
        return live + add, "current title kept, count added"
    return live, f"current title kept (no room to add '{add[2:]}')"


def final_pack(res: dict, pack: str) -> dict:
    """The copy to hand off for one pack size: the reviewer's edit over the generated text.
    The 1-pack keeps its live title unless the reviewer chose the family format (one_pack_title)."""
    c = res["packs"][str(pack)]
    e = ((res.get("review") or {}).get("edits") or {}).get(str(pack)) or {}
    bullets = list(c["bullets"])
    if e.get("bullet1"):
        bullets[0] = e["bullet1"]
    title, why = (one_pack_title(res) if str(pack) == "1" else (c["title"], ""))
    return {"title": e.get("title") or title, "title_why": "edited" if e.get("title") else why, "item_highlights": e.get("item_highlights") or c["item_highlights"],
            "bullets": bullets, "edited": bool(e), "asin": c.get("asin", ""), "live_title": c.get("live_title", ""),
            "search_terms_add": c.get("search_terms_add") or []}


def check_pack(res: dict, pack: int | str, title: str, highlight: str, bullet1: str) -> list[str]:
    """The free checks on one pack's (edited) copy: limits, "N Pack", style, restricted claims."""
    from pipeline.copy import amazon_listing as al
    out = []
    if len(title) > al.TITLE_MAX_CHARS:
        out.append(f"Title is {len(title)} characters, over {al.TITLE_MAX_CHARS}.")
    if str(pack) != "1" and not re.search(rf"\b{pack} Pack\b", title):   # the single keeps its own title
        out.append(f"Title should say '{pack} Pack'.")
    if re.search(r"(?i)\bpack of\b", title):
        out.append('Write "N Pack", not "Pack of N" (shoppers rarely search "pack of").')
    if len(highlight) > al.ITEM_HIGHLIGHTS_MAX_CHARS:
        out.append(f"Item Highlight is {len(highlight)} characters, over {al.ITEM_HIGHLIGHTS_MAX_CHARS}.")
    if len(bullet1) > al.BULLET_HARD_LIMIT_CHARS:
        out.append(f"Bullet 1 is {len(bullet1)} characters, over {al.BULLET_HARD_LIMIT_CHARS}.")
    brand = res.get("brand", "")
    for v in al.check_bullet_style([title, highlight, bullet1], brand):
        out.append(f'Style: {v["rule"]} ("{v["found"]}").')
    source = res.get("check_source") or " ".join([res.get("base_title", "")] + list(
        next(iter(res["packs"].values()))["bullets"][1:]))
    for v in al.check_restricted_claims({"Title": title, "Item Highlight": highlight, "Bullet 1": bullet1},
                                        {}, source, brand):
        out.append(f'{v["where"]}: "{v["found"]}", {v["rule"]}.')
    return out


def save_review(sku: str, decision: str | None, reviewer: str = "", feedback: str = "",
                edits: dict | None = None, one_pack: str | None = None) -> dict:
    """Record a reviewer's edits and decision on the family's file. `decision` None keeps the status.
    An edit equal to the generated text is dropped, so 'edited' means a real change."""
    res = load(sku)
    rv = res.setdefault("review", {})
    if one_pack in ("keep", "family"):
        rv["one_pack"] = one_pack
    if edits is not None:
        kept = {}
        for p, e in edits.items():
            c = res["packs"][str(p)]
            gen = {"title": one_pack_title(res)[0] if str(p) == "1" else c["title"], "item_highlights": c["item_highlights"], "bullet1": c["bullets"][0]}
            diff = {k: v.strip() for k, v in e.items() if v is not None and v.strip() != gen.get(k, "")}
            if diff:
                kept[str(p)] = diff
        rv["edits"] = kept
        if kept:
            rv["edited_by"] = reviewer
    if decision:
        rv.update(status=decision, by=reviewer, at=datetime.datetime.now().isoformat(timespec="seconds"))
    rv["feedback"] = feedback
    (OUT / f"{sku}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def handoff_rows(results: list[dict] | None = None) -> list[dict]:
    """One row per pack size, final copy, for the hand-off sheet."""
    rows = []
    for r in results if results is not None else load_all():
        rv = r.get("review") or {}
        for p in sorted(r["packs"], key=int):
            f = final_pack(r, p)
            rows.append({
                "Status": status(r), "Base SKU": r["sku"], "Pack": int(p), "Child ASIN": f["asin"],
                "Title": f["title"], "Title chars": len(f["title"]), "Title from": f["title_why"] or "family format", "Item Highlights": f["item_highlights"],
                **{f"Bullet {i + 1}": (f["bullets"][i] if i < len(f["bullets"]) else "") for i in range(5)},
                "Add to search terms": ", ".join(f["search_terms_add"]),
                "Edited": "yes" if f["edited"] else "", "Live title now": f["live_title"],
                "Reviewed by": rv.get("by", ""), "Reviewed at": rv.get("at", ""),
                "Reviewer notes": rv.get("feedback", ""), "Base copy from": r.get("base_copy_from", ""),
                "Problems left": "; ".join(r.get("problems") or []), "Notes": "; ".join(r.get("notes") or []),
            })
    return rows


# ---------------------------------------------------------------- spreadsheet

def write_xlsx(results: list[dict], path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "Pack copy"
    head = ["Base SKU", "Pack", "Child ASIN", "Live title now", "New title", "Chars",
            "Item Highlight", "Bullet 1 (bullets 2-5 = the base product's)", "Add to search terms",
            "Base copy from", "Problems left", "Notes", "Review"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True)
    warn = PatternFill("solid", fgColor="FFF2CC")
    for r in results:
        for p in sorted(r["packs"], key=int):
            c = final_pack(r, p)
            ws.append([r["sku"], int(p), c["asin"], c["live_title"], c["title"],
                       len(c["title"]), c["item_highlights"], c["bullets"][0],
                       ", ".join(c["search_terms_add"]), r["base_copy_from"],
                       "; ".join(r["problems"]), "; ".join(r["notes"]),
                       status(r) + (", edited" if c["edited"] else "")])
            if r["problems"]:
                ws.cell(ws.max_row, 11).fill = warn
    for col, w in zip("ABCDEFGHIJKLM", (10, 6, 12, 50, 50, 6, 50, 60, 26, 14, 40, 30, 14)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    REPORTS.mkdir(exist_ok=True)
    wb.save(path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("skus", nargs="*")
    ap.add_argument("--packs", default="", help="pack sizes, e.g. 2,3,6 (default: the family's live sizes)")
    ap.add_argument("--families", type=int, default=0, help="this many own-brand families from the multipack pull")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="families written at once (each is its own file)")
    args = ap.parse_args(argv)
    from pipeline.images import batch_runner
    batch_runner._load_env()
    fams = {f["base_sku"]: f for f in families()}
    todo = []
    for s in args.skus:
        fam = fams.get(s)
        packs = ([int(x) for x in args.packs.split(",") if x.strip()] if args.packs
                 else [k["pack"] for k in (fam or {}).get("children", [])])
        if not packs:
            raise SystemExit(f"{s}: not a multipack family on file; give --packs")
        todo.append((s, packs if args.packs else None, (fam or {}).get("children")))
    if args.families:
        own = [f for f in fams.values()
               if re.match(r"(?i)(northwind|Northwind|coastwide|union & scale|perk|pick me up|nxt)", f["parent_title"])]
        todo += [(f["base_sku"], None, f["children"])
                 for f in own[:args.families] if f["base_sku"] not in args.skus]
    results = []

    def one(job):
        s, packs, kids = job
        try:
            return s, write_family(s, packs, kids, force=args.force)
        except Exception as e:
            return s, e
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        done = list(pool.map(one, todo)) if args.workers > 1 else map(one, todo)
        for s, r in done:
            if isinstance(r, Exception):
                print(f"{s}: failed ({r.__class__.__name__}: {r})", flush=True)
                continue
            results.append(r)
        flag = f"  PROBLEMS: {'; '.join(r['problems'])}" if r["problems"] else ""
        print(f"{s} ({r['base_copy_from']}): " + " | ".join(
            c["title"] for _, c in sorted(r["packs"].items(), key=lambda kv: int(kv[0]))) + flag, flush=True)
    if results:  # every family written so far, not only this run's
        everything = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
        print("wrote", write_xlsx([r for r in everything if r.get("packs")],
                                  REPORTS / f"multipack_copy_{datetime.date.today():%Y%m%d}.xlsx"))


if __name__ == "__main__":
    main()
