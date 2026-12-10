"""Build a product for listing copy from live sources, the sheet only one of them.

Asked for on 2026-10-22 for Missing_content.xlsx: "connect to ProductHub,
Snowflake, Keepa and SmartScout and get relevant info ... I don't want
you to use what is there in the excel. It can be one of the inputs."

Order, and why:

1. PRODUCTHUB -- the base record. Live, so it is current where the sheet is
   an export.
2. THE SHEET ROW -- fills fields ProductHub left empty, never overrides it.
3. KEEPA -- the product's Amazon listing: by the ASIN ProductHub records, else
   by UPC. Measured on 8 real rows from the file: 0 had an ASIN in either
   source, 4 of 8 matched by UPC, each with a real Amazon title and 5
   bullets. A UPC match can be the SAME product under another seller's
   brand (our Partners Brand box 553 is "Aviditi 553" on Amazon), so its
   facts are used and its brand never is -- the prompt says so, and the
   brand is recorded separately so nothing mistakes it for ours.
4. Keywords are chosen downstream by app._keyword_evidence. Snowflake SQP
   and SmartScout were checked for this file and cover NONE of it: the SQP
   table holds only Northwind' own 4,130 ASINs, and SmartScout returned no
   organic ranks for the matched listings. The matched listing's own
   title is the best search vocabulary available for these products.

Each product is cached to curated_listings/enriched/<sku>.json with its
sources listed, so a re-run costs no Keepa tokens.
"""
from __future__ import annotations

import json
import os
import re

import requests

from pipeline.paths import REPO_ROOT
from pipeline.shared import claude_call

ROOT = REPO_ROOT
CACHE = ROOT / "curated_listings" / "enriched"

DEAD_ROW = re.compile(r"\bdo not use\b|\bduplicate of\b|\bdiscontinued\b", re.I)


def is_dead(title: str) -> bool:
    """Rows the catalog itself marks as not for use
    ("DO NOT USE duplicate of 827928")."""
    return bool(DEAD_ROW.search(title or ""))


def _keepa(params: dict) -> list[dict]:
    key = os.environ.get("KEEPA_API_KEY")
    if not key:
        return []
    r = requests.get("https://api.keepa.com/product",
                     params={"key": key, "domain": 1, "history": 0, **params}, timeout=40)
    return (r.json() or {}).get("products") or []


def _mm_to_in(v):
    try:
        v = float(v)
        return round(v / 25.4, 2) if v > 0 else None
    except (TypeError, ValueError):
        return None


def enrich(sku: str, row: dict | None = None, *, use_cache: bool = True) -> dict:
    """{"title", "details", "sources": [...]} for one product."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / f"{sku}.json"
    if use_cache and cf.exists():
        try:
            return json.loads(cf.read_text())
        except Exception:
            pass

    sources = []
    title, d = "", {}
    # 1. ProductHub
    try:
        from pipeline.providers import product_api
        m = product_api.NorthwindPIMBackend().get_product(sku)
        title, d = m.get("title") or "", dict(m.get("details") or {})
        sources.append("producthub")
    except Exception as e:
        sources.append(f"producthub unavailable ({type(e).__name__})")

    # 2. the sheet row, gaps only
    if row:
        from pipeline.copy import copy_sheet
        sp = copy_sheet.product_from_row(row)
        title = title or sp["title"]
        filled = []
        for k, v in sp["details"].items():
            if v and not d.get(k):
                d[k] = v
                filled.append(k)
        if filled:
            sources.append("sheet (" + ", ".join(filled) + ")")
        upc = str(row.get("UPC") or "").strip()
        if upc and not d.get("upc"):
            d["upc"] = upc

    # 3. Keepa, by ASIN else UPC
    asins = d.get("amazon_asins") or []
    if isinstance(asins, str):
        asins = [asins]
    prods, how = [], ""
    try:
        if asins:
            prods, how = _keepa({"asin": asins[0]}), "same listing (ASIN from ProductHub)"
        elif d.get("upc"):
            prods, how = _keepa({"code": re.sub(r"\D", "", str(d["upc"]))}), "same UPC"
    except Exception as e:
        sources.append(f"keepa unavailable ({type(e).__name__})")
    prods = [p for p in prods if p.get("title")]
    if prods:
        p = prods[0]
        d["amazon_match_asin"] = p.get("asin", "")
        d["amazon_match_relation"] = how
        d["amazon_match_title"] = p.get("title", "")
        d["amazon_match_bullets"] = list(p.get("features") or [])
        if p.get("description"):
            d["amazon_match_description"] = re.sub(r"<[^>]+>", " ", p["description"])[:1500]
        d["amazon_match_brand"] = p.get("brand", "")
        for k_src, k_dst in (("color", "color"), ("material", "material")):
            if p.get(k_src) and not d.get(k_dst):
                d[k_dst] = p[k_src]
        if not d.get("real_dimensions"):
            dims = {k: _mm_to_in(p.get(f"item{K}")) for k, K in
                    (("length", "Length"), ("width", "Width"), ("height", "Height"))}
            dims = {k: v for k, v in dims.items() if v}
            if dims:
                d["real_dimensions"] = dims
                d["real_dimensions_source"] = f"amazon listing {p.get('asin')}"
        sources.append(f"keepa: {p.get('asin')} ({how})")
    else:
        sources.append("keepa: no Amazon listing found")

    d["item_number"] = d.get("item_number") or sku
    out = {"title": title, "details": d, "sources": sources}
    cf.write_text(json.dumps(out, indent=1))
    return out


_RESEARCH_PROMPT = (
    "Find real product facts for this item. Search by UPC and model number "
    "first, then by brand plus the decoded name.\n{about}\n"
    "Return ONLY JSON: {{\"matched\": true|false, \"match_basis\": \"UPC\"|\"model\"|"
    "\"name, size, color and count\"|\"none\", \"facts\": [{{\"fact\": \"...\", "
    "\"url\": \"...\"}}], \"notes\": \"...\"}}. Only include facts stated on a page "
    "about THIS exact product -- same UPC or model, or the same size, color and "
    "count on the brand's or a retailer's page. Every fact needs the URL it came "
    "from. No guesses, no general statements about the category. If nothing "
    "matches, return matched false and no facts."
)


def web_research(product: dict, *, max_searches: int = 3) -> dict:
    """Facts about the product from the open web, each with its URL.

    Measured on 1029936 (a LUX coin envelope whose record is one line):
    found the brand's own page and returned 15 specs -- paper weight,
    seal, printer compatibility, metric size -- each citable. It matched
    on name/size/color/count, NOT the UPC, which is why `match_basis` is
    kept: a reviewer must confirm the match before trusting the facts.
    About $0.25-0.30 a product (searches plus the pages read), so it is
    opt-in. Uses Anthropic's server-side web_search tool.
    """
    import anthropic
    d = product.get("details") or {}
    about = (f"Name: {product.get('title', '')}\nBrand: {d.get('brand', '')}\n"
             f"Category: {d.get('category', '')}\nModel: {d.get('model_number', '')}\n"
             f"UPC: {d.get('upc', '')}")
    c = anthropic.Anthropic(timeout=180.0, max_retries=2)
    r = claude_call.create(c, 
        model=os.environ.get("RESEARCH_MODEL", "claude-sonnet-5-5"), max_tokens=2000,
        tools=[{"type": "web_search_20250305", "name": "web_search",
                "max_uses": max_searches}],
        messages=[{"role": "user", "content": _RESEARCH_PROMPT.format(about=about)}])
    txt = "".join(getattr(x, "text", "") for x in r.content if x.type == "text")
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except Exception:
        out = {}
    facts = [f for f in (out.get("facts") or [])
             if isinstance(f, dict) and f.get("fact") and str(f.get("url", "")).startswith("http")]
    return {"matched": bool(out.get("matched")) and bool(facts),
            "match_basis": out.get("match_basis", ""), "facts": facts,
            "notes": out.get("notes", "")}


def add_web_research(sku: str, en: dict) -> dict:
    """Run web_research once for an enriched product and keep the result
    in its cache. Facts go into `web_facts`, which the prompt shows with
    their sources and the claim check counts as real source."""
    d = en["details"]
    if "web_facts" in d:
        return en
    try:
        wr = web_research(en)
    except Exception as e:
        en.setdefault("sources", []).append(f"web search failed ({type(e).__name__})")
        return en
    d["web_facts"] = wr["facts"]
    d["web_match_basis"] = wr["match_basis"]
    en.setdefault("sources", []).append(
        f"web: {len(wr['facts'])} facts (matched on {wr['match_basis'] or 'nothing'})"
        if wr["matched"] else "web: no matching page found")
    (CACHE / f"{sku}.json").write_text(json.dumps(en, indent=1))
    return en
