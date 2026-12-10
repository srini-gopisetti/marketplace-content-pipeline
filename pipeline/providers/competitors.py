"""Competitors for a product, keyed by its OWN ASIN.

Replaces a hand-written keyword query per CATEGORY. That older method
(`fetch_keepa_competitors.py`) asked Keepa's Product Finder for titles
matching a phrase someone typed, and the phrase was the weak point:
written from ONE sample title per category, it picked the minority
variant three times out of four on 2026-10-14 -- "hard floor" chair mats
(2 of our 8, against 6 carpet), "wide ruled" notebooks (2 of 6), "mesh"
task chairs (1 of 3). A query is a guess about the market; an ASIN is a
fact about the product.

SmartScout's `get_relevant_products(asin)` answers it directly: products
that compete for the SAME customer searches, derived from shared organic
keyword rankings. On a real chair mat it returned both carpet AND
hardwood competitors -- the breadth the keyword query missed -- with a
brand field and an overlap count that is a usable relevance weight.

HOW THE DATA GETS HERE, and why this module only reads it
---------------------------------------------------------
SmartScout is reachable through its MCP server, which is authorised in
an interactive session -- not from a script. Its REST API would let a
script fetch directly, but minting the key needs an account admin and
was refused (403) on 2026-10-13. So:

  * an interactive session fetches and calls `save()`;
  * everything else -- the batch, the generator, the app -- calls
    `titles_for()` and never needs the network.

If the API key is ever issued, `fetch_via_rest()` is the one function to
fill in, and nothing else changes.

Keepa's keyword search stays as the FALLBACK, because coverage is not
universal: a real task-chair ASIN returned no competitors at all.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
BY_ASIN = ROOT / "competitor_data" / "by_asin"
LEGACY = ROOT / "competitor_data"


def path_for(asin: str) -> Path:
    return BY_ASIN / f"{asin}.json"


def save(asin: str, rows: list[dict], *, source: str = "smartscout_relevant_products",
         product_title: str = "") -> Path:
    """Store one ASIN's competitors.

    `rows` are normalised to {asin, title, brand, overlap, avg_rank};
    the response's own column names vary (a scissors ASIN came back with
    no brand field while a chair mat had one), so every field is read
    defensively rather than assumed present.
    """
    BY_ASIN.mkdir(parents=True, exist_ok=True)
    out = []
    for r in rows or []:
        out.append({
            "asin": r.get("ASIN") or r.get("asin") or "",
            "title": r.get("Product Title") or r.get("title") or "",
            "brand": (r.get("Brand Name") or r.get("Brand")
                      or r.get("brand") or ""),
            # The response's count column has come back under three
            # different names (KeywordOrganicRank Count, Keyword For
            # Ranks Count, overlap), so take whichever is present.
            "overlap": (r.get("KeywordOrganicRank Count")
                        or r.get("Keyword For Ranks Count")
                        or r.get("overlap")),
            "avg_rank": r.get("Average Organic Rank") or r.get("avg_rank"),
        })
    out = [r for r in out if r["title"]]
    doc = {"asin": asin, "product_title": product_title, "source": source,
           "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "count": len(out), "competitors": out}
    p = path_for(asin)
    p.write_text(json.dumps(doc, indent=2))
    return p


def load(asin: str) -> dict | None:
    p = path_for(asin)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


_NOISE_STOP = {"the","and","for","with","inch","inches","pack","count","set","pcs",
               "home","office","school","heavy","duty","all","purpose","black","white",
               "clear","blue","red","gray","grey","green","large","small","size","use",
               "professional","premium","sharp","steel","stainless","plastic","paper"}


def _topic_words(text: str) -> set[str]:
    """Content words that say WHAT a product is, not how nice it is."""
    import re
    return {w for w in re.findall(r"[a-z]+", (text or "").lower())
            if len(w) > 3 and w not in _NOISE_STOP}


def _on_topic(title: str, topic: set[str]) -> bool:
    """Does this competitor share a defining word with our product?

    SmartScout ranks by shared organic keywords, which is right most of
    the time and lets a genuinely different product in when the two
    happen to share a term. A real 8-sheet shredder ASIN came back with
    herb scissors, letter openers and pastel craft scissors among the
    actual shredders on 2026-10-14 -- they share "shredder scissors" and
    similar. Overlap count does not separate them (good and bad rows
    both sit at 1), so the test is whether the title names the same kind
    of thing at all.
    """
    if not topic:
        return True
    return bool(_topic_words(title) & topic)


def _own_brand_tokens(details: dict) -> set[str]:
    b = (details or {}).get("brand") or ""
    return {w for w in b.lower().split() if len(w) > 2}


def product_asins(details: dict) -> list[str]:
    """This product's Amazon ASINs: its own, then the listing a workbook
    product was matched to by UPC (copy_enrich's `amazon_match_asin`).
    Reading `amazon_asins` alone left every UPC-matched workbook product
    with no competitors at all (2026-11-06)."""
    d = details or {}
    own = d.get("amazon_asins") or []
    if isinstance(own, str):
        own = [own]
    out = []
    for a in [*own, d.get("amazon_match_asin") or ""]:
        a = str(a).strip().upper()
        if a and a not in out:
            out.append(a)
    return out


def _siblings_in_category(details: dict, exclude: set | None = None) -> list[str]:
    """ASINs we HAVE fetched, belonging to products in the same category.

    Workbook products count too (curated_listings/enriched/): of the 13
    phone chargers in Missing content.xlsx, 9 have no Amazon listing of
    their own and are served by a sibling's fetch."""
    cat = ((details or {}).get("category") or "").strip().lower()
    if not cat:
        return []
    have = {p.stem for p in BY_ASIN.glob("*.json")} if BY_ASIN.exists() else set()
    if not have:
        return []
    out = []
    for folder in (ROOT / "product_data", ROOT / "curated_listings" / "enriched"):
        for f in folder.glob("*.json"):
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            det = d.get("details") or {}
            if (det.get("category") or "").strip().lower() != cat:
                continue
            for a in product_asins(det):
                if a in have and a not in (exclude or ()) and a not in out:
                    out.append(a)
    return out


def titles_for(details: dict, limit: int = 15, title: str = "") -> tuple[list[str], str]:
    """(competitor titles, where they came from) for one product."""
    rows, src = rows_for(details, limit, title)
    return [r["title"] for r in rows], src


def rows_for(details: dict, limit: int = 15, title: str = "") -> tuple[list[dict], str]:
    """(competitor rows, where they came from) for one product.

    Prefers this product's OWN ASIN. Drops rows whose brand is ours --
    our other packs rank for the same terms and are not competitors, and
    feeding them to the title generator would have it imitate itself.
    Sorted by overlap, so the strongest competitors come first; a Keepa
    category fetch has no overlap and keeps its sales-rank order.
    """
    # The product's own title matters to the category checks below: a
    # workbook product's details can say no more than "Mobile Phone
    # Chargers" while its title says "RC40 Trident Portable Power".
    details = {**(details or {}), "_product_title": title}
    asins = product_asins(details)
    # Then any ASIN already fetched for a product in the SAME category.
    # Breadth-first is the cheap way to cover the catalog: one fetch
    # per category serves every product in it, and a sibling's
    # competitive set is far closer than the category CSV's keyword
    # query was. Exact-ASIN always wins when it exists.
    sib = _siblings_in_category(details, exclude=set(asins))
    # A sibling's fetch whose Amazon category best matches THIS product
    # first: 13 phone chargers share one ProductHub category, and the power
    # banks among them took the first sibling's Wireless Chargers list.
    sib.sort(key=lambda a: -_category_score(details, load(a) or {}))
    asins += sib
    mine = _own_brand_tokens(details)
    for a in asins:
        doc = load(a)
        if not doc or not doc.get("competitors"):
            continue
        if doc.get("source") == "keepa_category" and not category_fits(details, doc):
            continue
        topic = _topic_words((details or {}).get("category") or "") | \
                _topic_words(doc.get("product_title") or "")
        rows = []
        leaf = _leaf_words(doc) if doc.get("source") == "keepa_category" else set()
        for r in doc["competitors"]:
            brand = (r.get("brand") or "").lower()
            title = r.get("title") or ""
            # Keepa ranks a category's members by their sales rank in the
            # whole DEPARTMENT, so a product loosely tagged with the leaf
            # tops it: an ice maker among Deodorant best sellers, toilet
            # paper among Coffee Filters, an iPhone among Power Banks
            # (2026-11-06). A best seller must name the category.
            if leaf and not (leaf & set(_ads()._words(title))):
                continue
            if mine and (any(t in brand for t in mine)
                         or any(title.lower().startswith(t) for t in mine)):
                continue
            # A Keepa category fetch is on topic by construction: every
            # row is in the product's own Amazon category.
            if doc.get("source") != "keepa_category" and not _on_topic(title, topic):
                continue
            rows.append(r)
        rows.sort(key=lambda r: -(r.get("overlap") or 0))
        # Two Amazon categories are both "Portable Power Banks"; one is
        # mostly phone cases, and the title filter leaves 1 of its 15. A
        # list that thin is not the category's best sellers -- try the
        # next candidate.
        if leaf and len(rows) < 3:
            continue
        if rows:
            return rows[:limit], f"asin:{a}"
    return [], "none"


def _ads():
    from pipeline.keywords import ad_search_terms
    return ad_search_terms


def _generic() -> set[str]:
    a = _ads()
    return a._GENERIC_CATEGORY | a._FILLER | {"electronics", "accessory"}


def _category_path(doc: dict) -> str:
    try:
        cat = json.loads((BY_CATEGORY / f"{doc.get('category_id')}.json").read_text())
        return cat.get("category_path") or doc.get("category_name") or ""
    except Exception:
        return doc.get("category_name") or ""


def _leaf_words(doc: dict) -> set[str]:
    """Words of the leaf category's own name ("Portable Power Banks")."""
    return {w for w in _ads()._words(doc.get("category_name") or "")
            if w not in _generic() and len(w) > 2}


def _have(details: dict) -> set[str]:
    d = details or {}
    return set(_ads()._words(_ads().product_text(
        {"title": d.get("_product_title") or "", "details": d})))


def _category_overlap(details: dict, doc: dict) -> int:
    if doc.get("source") != "keepa_category":
        return 0
    words = {w for w in _ads()._words(_category_path(doc))
             if w not in _generic() and len(w) > 2}
    have = _have(details)
    return len(words & have)


def _category_score(details: dict, doc: dict) -> int:
    """How well a fetched category matches this product: its leaf name
    counts ten times its path, so "RC40 Trident Portable Power" prefers
    Portable Power Banks to Wireless Chargers, which share the path."""
    if doc.get("source") != "keepa_category":
        return 0
    have = _have(details)
    return 10 * len(_leaf_words(doc) & have) + _category_overlap(details, doc)


def category_fits(details: dict, doc: dict) -> bool:
    """Does the Amazon category a Keepa fetch came from describe THIS
    product? At least one word of its path must be in the product's own
    data.

    Amazon's own category for a listing can be wrong. Measured
    2026-11-06: three Rush Charge "Trident" power banks sit in Chewing &
    Bubble Gum, Goggles and Octopuses (Trident is also a gum), and two
    in Diving & Snorkeling > Communication Devices; their best sellers
    are gum and dive gear. Of 21 fetches, these 5 share no word with the
    product and every correct one shares at least one, except a Lenovo
    ThinkBook whose data never says "laptop" -- left without
    competitors, the safe way to be wrong.
    """
    # The leaf and its parent, not the whole path: a sibling's
    # "Sports & Outdoors > ... > Diving & Snorkeling > Octopuses" shared
    # "water" with a camo power bank's text.
    names = [p.strip() for p in _category_path(doc).split(">")][-2:] \
        or [doc.get("category_name") or ""]
    words = {w for w in _ads()._words(" ".join(names))
             if w not in _generic() and len(w) > 2}
    have = _have(details)
    return bool(words & have)


def describe(src: str) -> str:
    """Where a `rows_for` result came from, in words for the Review page."""
    if not (src or "").startswith("asin:"):
        return src or ""
    doc = load(src[5:]) or {}
    if doc.get("source") == "keepa_category":
        return (f"Amazon best sellers in {doc.get('category_name') or 'its category'} "
                f"(Keepa, category of {src[5:]})")
    return f"products competing for the same searches as {src[5:]} (SmartScout)"


def bullets_for(src: str, limit: int = 5) -> list[dict]:
    """Competitor bullets stored with an ASIN's competitors (Keepa
    category fetch only; SmartScout returns titles alone)."""
    if not (src or "").startswith("asin:"):
        return []
    doc = load(src[5:]) or {}
    return [{"asin": r.get("asin"), "title": r.get("title"), "brand": r.get("brand"),
             "bullets": r["bullets"]}
            for r in doc.get("competitors") or [] if r.get("bullets")][:limit]


# --- Keepa: the best sellers in this product's own Amazon category -------
#
# For a product with an Amazon listing but no SmartScout fetch -- which
# is every workbook product. Keepa's /product gives the listing's leaf
# category (B09BP5PXVZ, the Retrobox -> 7073956011 "Portable Bluetooth
# Speakers"), and Product Finder ranks that category by current sales
# rank. Nobody types a search phrase, which is what went wrong with
# fetch_keepa_competitors.py's per-category queries (see the docstring
# at the top). One fetch per Amazon category, shared by every product
# in it. Cost, measured 2026-11-06: 1 token for our listing, 11 for the
# query, 1 per competitor -- about 27 for a new category, 1 for a
# category already on file. The key refills 15 tokens a minute.

BY_CATEGORY = ROOT / "competitor_data" / "by_category"
KEEPA_TOP = 15
KEEPA_MAX_AGE_DAYS = 30
_KEEPA_NEW_CATEGORY_COST = 1 + 11 + KEEPA_TOP


def _keepa_call(path: str, params: dict, body: dict | None = None) -> dict:
    from pipeline.providers import fetch_keepa_competitors as k
    k.KEEPA_KEY = os.environ.get("KEEPA_API_KEY", "")
    params = {"key": k.KEEPA_KEY, **params}
    return k._post(path, params, body) if body is not None else k._get(path, params)


def _wait_for_tokens(need: int, max_wait: int = 150) -> int:
    """Tokens left after waiting, at most max_wait seconds in all, for
    `need` of them. A run that cannot get them moves on without
    competitors rather than stalling."""
    import time
    deadline = time.time() + max_wait
    while True:
        t = _keepa_call("/token", {})
        left = int(t.get("tokensLeft") or 0)
        if left >= need:
            return left
        short = (need - left) / max(float(t.get("refillRate") or 15), 1) * 60 + 5
        if time.time() + short > deadline:
            return left
        time.sleep(short)


def _fresh(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text())
        age = datetime.now(timezone.utc) - datetime.fromisoformat(doc["fetched"])
        return doc if age.days < KEEPA_MAX_AGE_DAYS else None
    except Exception:
        return None


def fetch_keepa_category(asin: str, *, product_title: str = "") -> str:
    """Store the best sellers in `asin`'s Amazon category as its
    competitors. Returns a one-line outcome and never raises."""
    asin = asin.strip().upper()
    if not os.environ.get("KEEPA_API_KEY"):
        return "Keepa: no KEEPA_API_KEY, competitors not fetched."
    try:
        if _wait_for_tokens(1) < 1:
            return "Keepa: out of tokens, competitors not fetched."
        me = (_keepa_call("/product", {"domain": 1, "asin": asin, "history": 0})
              .get("products") or [{}])[0]
        cats = me.get("categories") or []
        tree = me.get("categoryTree") or []
        if not cats:
            return f"Keepa: {asin} has no category on Amazon, competitors not fetched."
        cat = int(cats[-1])
        name = next((c.get("name") for c in tree if c.get("catId") == cat),
                    tree[-1].get("name") if tree else str(cat))
        cpath = BY_CATEGORY / f"{cat}.json"
        cdoc = _fresh(cpath)
        if not cdoc:
            left = _wait_for_tokens(_KEEPA_NEW_CATEGORY_COST - 1)
            if left < _KEEPA_NEW_CATEGORY_COST - 1:
                return (f"Keepa: {left} tokens left, {_KEEPA_NEW_CATEGORY_COST - 1} "
                        f"needed for {name}; competitors not fetched this time.")
            q = _keepa_call("/query", {"domain": 1}, {
                "categories_include": [cat], "singleVariation": True,
                "current_SALES_gte": 1, "sort": [["current_SALES", "asc"]],
                "perPage": 50, "page": 0})
            top = [a for a in q.get("asinList") or [] if a != asin][:KEEPA_TOP]
            prods = (_keepa_call("/product", {"domain": 1, "asin": ",".join(top),
                                              "history": 0}).get("products") or []) if top else []
            by = {p.get("asin"): p for p in prods}
            rows = []
            for rank, a in enumerate(top, 1):
                p = by.get(a) or {}
                if not p.get("title"):
                    continue
                rows.append({"asin": a, "title": p["title"],
                             "brand": p.get("brand") or p.get("manufacturer") or "",
                             "overlap": None, "avg_rank": rank,
                             "bullets": [b for b in (p.get("features") or []) if b]})
            cdoc = {"category_id": cat, "category_name": name,
                    "category_path": " > ".join(c.get("name", "") for c in tree),
                    "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "in_category": q.get("totalResults"), "products": rows}
            BY_CATEGORY.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(cdoc, indent=2))
        rows = [r for r in cdoc.get("products") or [] if r.get("asin") != asin]
        BY_ASIN.mkdir(parents=True, exist_ok=True)
        path_for(asin).write_text(json.dumps({
            "asin": asin, "product_title": product_title or me.get("title") or "",
            "source": "keepa_category", "category_id": cat, "category_name": name,
            "fetched": cdoc["fetched"], "count": len(rows), "competitors": rows},
            indent=2))
        return f"Keepa: {len(rows)} best sellers in {name} for {asin}."
    except Exception as e:
        return f"Keepa: competitor fetch failed ({type(e).__name__}: {str(e)[:100]})."


def ensure(details: dict, title: str = "") -> str:
    """Fetch Keepa competitors when this product has an Amazon ASIN and
    nothing is on file for it yet. Returns "" when nothing was needed."""
    asins = product_asins(details)
    if not asins:
        return ""
    for a in asins:
        doc = load(a)
        if doc and (doc.get("source") != "keepa_category" or _fresh(path_for(a))):
            return ""
    return fetch_keepa_category(asins[0], product_title=(details or {}).get("amazon_match_title") or title)


def coverage() -> dict:
    """How much of the catalog has per-ASIN competitors yet."""
    have = {p.stem for p in BY_ASIN.glob("*.json")} if BY_ASIN.exists() else set()
    total = covered = 0
    for f in (ROOT / "product_data").glob("*.json"):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        a = ((d.get("details") or {}).get("amazon_asins") or [None])[0]
        if not a:
            continue
        total += 1
        if a in have:
            covered += 1
    return {"with_asin": total, "fetched": covered, "missing": total - covered}


def fetch_via_rest(asin: str):            # pragma: no cover - needs a key
    """Not available: minting a SmartScout REST key needs an account
    admin and was refused (403) on 2026-10-13. Fill this in if one is
    ever issued; `save()` already normalises whatever shape comes back."""
    raise NotImplementedError(
        "SmartScout REST needs an X-Api-Key this account cannot mint. "
        "Fetch through the MCP server in an interactive session and call "
        "competitors.save(asin, rows).")
