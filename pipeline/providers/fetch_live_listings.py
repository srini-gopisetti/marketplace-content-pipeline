"""Fetch each catalog product's CURRENTLY LIVE Amazon listing content.

WHY THIS EXISTS
---------------
141 of 143 catalog products already have an Amazon ASIN, so for almost
everything this pipeline generates the real job is UPDATING a live
listing, not drafting a new one (confirmed with the user 2026-10-13).
That makes "live vs proposed" the question the approval screen has to
answer, and it needs the live side on file.

Keepa's /product carries it: `title`, `features` (the live bullets),
`itemHighlights` (the live Item Highlights field), plus `brand`,
`model`, `color`, `material`, `monthlySold`, `salesRanks` and Amazon's
own `type`/`itemTypeKeyword` classification. Verified field-by-field
against a real ASIN before relying on any of it. 1 Keepa token per
ASIN.

Amazon's own `type` is worth reading as evidence in its own right:
B081P16HMY comes back as BINDER_DIVIDER while both our stored title and
the live title call it an "Index File Guide" -- which corroborates,
from a completely independent direction, the SmartScout finding that
"dividers" is the vocabulary this product is actually searched and
classified under.
"""
from __future__ import annotations

import json
import os
import sys

OUT_DIR = "live_listings"


def fetch(skus: list[str], products: dict) -> dict:
    from pipeline.providers import fetch_keepa_competitors as K
    asin_of, want = {}, []
    for sku in skus:
        det = (products.get(sku) or {}).get("details") or {}
        a = det.get("amazon_asins") or []
        if isinstance(a, str):
            a = [a]
        if a:
            asin_of[sku] = a[0]
            want.append(a[0])
    if not want:
        return {}
    by_asin = {}
    # Keepa takes a comma-separated batch; chunk to stay well inside the
    # URL limit rather than sending 141 in one request.
    for i in range(0, len(want), 20):
        for p in K.fetch_products(want[i:i + 20]):
            if p.get("asin"):
                by_asin[p["asin"]] = p
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {}
    for sku, asin in asin_of.items():
        p = by_asin.get(asin)
        if not p:
            continue
        rec = {
            "sku": sku, "asin": asin,
            "title": p.get("title") or "",
            "item_highlights": p.get("itemHighlights") or "",
            "bullets": list(p.get("features") or []),
            "brand": p.get("brand") or "",
            "model": p.get("model") or "",
            "color": p.get("color") or "",
            "material": p.get("material") or "",
            "amazon_type": p.get("type") or "",
            "amazon_type_keyword": p.get("itemTypeKeyword") or "",
            "monthly_sold": p.get("monthlySold"),
            "parent_asin": p.get("parentAsin") or "",
            "number_of_items": p.get("numberOfItems"),
        }
        out[sku] = rec
        with open(os.path.join(OUT_DIR, f"{sku}.json"), "w") as f:
            json.dump(rec, f, indent=1)
    return out


def load(sku: str) -> dict | None:
    try:
        with open(os.path.join(OUT_DIR, f"{sku}.json")) as f:
            return json.load(f)
    except Exception:
        return None


if __name__ == "__main__":
    from pipeline import app
    prods = app.load_all_products()
    if len(sys.argv) > 1:
        skus = sys.argv[1:]
    else:
        skus = [s["sku"] for s in
                json.load(open("curated_listings/priority_skus.json"))["skus"]]
    got = fetch(skus, prods)
    print(f"\nfetched {len(got)} of {len(skus)}")
    for sku, r in got.items():
        print(f"  {sku:24s} {len(r['title']):3d}ch  {r['title'][:64]}")
