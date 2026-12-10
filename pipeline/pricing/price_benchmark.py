"""Amazon price benchmark for the pricing team (the pricing engineer, the pricing lead, ops).

Input: an Excel or CSV of Northwind SKUs (a SKU column, and optionally a
column of competitor ASINs), or the existing match file (tab "in": Northwind
SKU -> matched Amazon ASIN, GPT score, rationale, and per-class attribute
ranks). Titles, classes and attributes come from ProductHub. Matching follows
per-class attribute rules kept in reports/_benchmark/class_rules.json:
seeded from the match file, drafted by Claude for any other class, and
correctable on the app's Price benchmark page. Builds a workbook for the
pricing team:

1. Competitors from four sources, per Northwind SKU:
     ds         the existing match file (already scored)
     input      competitor ASINs given in the SKU list
     bungee     Bungee's daily Amazon price feed (exact / equivalent)
     dataweave  DataWeave's daily Amazon price feed (similar)
     search     Keepa Product Finder, for SKUs with fewer than TARGET
                candidates; the query is written by Claude from the title
2. Every competitor priced from Keepa: Buy Box now (with shipping, and
   who holds it), Amazon's price, lowest new, list, 30/90-day average,
   90-day low/high, sellers, coupon, sold last month, rating. Bungee's
   own reading (price, Subscribe & Save, in-cart, coupon) sits beside it.
3. Claude scores each candidate the data science team didn't, with their
   method: same core product, then the class's attribute ranks (rank 5
   must match, "==" exact). It also reads the unit count of the Northwind
   product and every candidate in the SAME unit (sheets, not reams), so
   price per unit compares like with like.
4. Northwind price from PRODUCT.PRODUCT_CURATED.PRODUCT_PRICE (regular
   price; it equals our Amazon offer where we list), and our Amazon
   listing from the Snowflake listing snapshot.
5. Costs from the marketplace cost table (D_COST_STAGING, daily; see
   `costs`): product cost before rebates and promos, and the cost to
   serve for how we fulfill the SKU (SFP, non-SFP or FBA, from our
   buyable offers' fulfillment channel). The floor price uses both.

Writes reports/Amazon price benchmark - <name> - <date>.xlsx (see
write_pricing). Keepa products, searches and Claude scores
are cached under reports/_benchmark/, so a rerun spends nothing twice.

    python price_benchmark.py <skus.xlsx|match file> [--no-search] [--target 8] [--name N] [--out F]

Keepa: 1 token an ASIN for details and 90-day stats, 2 more for the Buy
Box (matched competitors without a fresh Bungee/DataWeave price only),
about 11 a search. Our key
refills 15 tokens a minute, and the run waits when it runs out.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import os
import re
import statistics
import time
from pathlib import Path

from pipeline.paths import REPO_ROOT
from pipeline.shared import claude_call

ROOT = REPO_ROOT
OUT_DIR = ROOT / "reports"
CACHE = OUT_DIR / "_benchmark"
L = "MKTPLACE_DEV.LANDING.AMAZON_LISTING_ITEMS"
PRICE = "PRODUCT.PRODUCT_CURATED.PRODUCT_PRICE"
BUNGEE = "INBOUND_BUNGEE.PUBLIC.PRICE_FEEDS"
DATAWEAVE = "INBOUND_DATAWEAVE.PI.PRICE_FEED"
TARGET = 8                      # candidates wanted per SKU before review
KEEPA_MAX_AGE_H = 24

# Keepa csv / stats indexes (keepa.com/api-docs product.html)
AMAZON, NEW, LISTPRICE, COUNT_NEW, RATING, REVIEWS, BUY_BOX = 0, 1, 4, 11, 16, 17, 18
KEEPA_EPOCH_MIN = 21564000          # Keepa minutes start 2011-01-01

SOURCE_LABEL = {"ds": "Existing match file", "input": "Your list", "bungee": "Bungee", "dataweave": "DataWeave",
                "search": "New (Keepa search)"}


# ---------------------------------------------------------------- inputs

_MOJIBAKE = [("â€“", "–"), ("â€”", "—"), ("â€™", "’"), ("â€˜", "‘"), ("â€œ", "“"),
             ("â€‘", "‑"), ("â€", "”"), ("â„¢", "™"), ("Â®", "®"), ("Â", "")]


def _unmangle(s):
    """The workbook's Northwind titles are UTF-8 read as cp1252 ("Provisionsâ„¢").

    A right double quote's third byte (0x9d) has no cp1252 character, so
    those titles can't round-trip and get the common pairs replaced.
    """
    if not isinstance(s, str):
        return s
    try:
        return s.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        for bad, good in _MOJIBAKE:
            s = s.replace(bad, good)
        return s


def load_matches(path: str) -> list[dict]:
    import pandas as pd
    d = pd.read_excel(path, "in").dropna(subset=["match_sku"])
    rows = []
    for r in d.to_dict("records"):
        r["anchor_sku"] = str(int(r["anchor_sku"]))
        r["match_sku"] = str(r["match_sku"]).strip().upper()
        r["anchor_title_or_desc"] = _unmangle(r.get("anchor_title_or_desc"))
        rows.append(r)
    return rows


def read_input(path: str) -> dict:
    """The SKUs to benchmark. The existing match file (tab "in" with anchor_sku/match_sku)
    is read as matches; anything else as a list: the column whose header says SKU (else the
    first), plus an optional column whose header says ASIN or competitor (comma-separated
    ASINs allowed)."""
    import pandas as pd
    if str(path).lower().endswith(".csv"):
        sheets = {"csv": pd.read_csv(path, dtype=str)}
    else:
        sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    d = sheets.get("in")
    if d is not None and {"anchor_sku", "match_sku"} <= set(d.columns):
        m = load_matches(path)
        return {"kind": "match file", "matches": m, "pairs": [],
                "skus": sorted({x["anchor_sku"] for x in m})}
    d = next(iter(sheets.values())).dropna(how="all")
    heads = {c: str(c).strip().lower() for c in d.columns}
    sku_col = next((c for c, h in heads.items() if "sku" in h and not
                    any(w in h for w in ("asin", "match", "seller", "competitor"))), d.columns[0])
    asin_col = next((c for c, h in heads.items() if c != sku_col and
                     ("asin" in h or "competitor" in h)), None)
    skus, pairs = [], []
    for _, r in d.iterrows():
        s = re.sub(r"\.0$", "", str(r[sku_col] or "").strip())
        if not re.fullmatch(r"[0-9A-Za-z]{3,20}", s):
            continue
        if s not in skus:
            skus.append(s)
        if asin_col is not None and isinstance(r[asin_col], str):
            pairs += [(s, a.upper()) for a in re.findall(r"\bB0[0-9A-Z]{8}\b", r[asin_col].upper())]
    return {"kind": "sku list", "matches": [], "pairs": pairs, "skus": skus,
            "sku_column": str(sku_col), "asin_column": str(asin_col) if asin_col is not None else ""}


def _text(v) -> str:
    """A workbook cell as text; empty cells come through pandas as NaN floats."""
    return v if isinstance(v, str) else ""


def anchors_from(matches: list[dict]) -> dict[str, dict]:
    out = {}
    for m in matches:
        a = out.setdefault(m["anchor_sku"], {
            "sku": m["anchor_sku"], "title": _text(m["anchor_title_or_desc"]),
            "class": _text(m.get("CLASS_NM")), "attrs": _text(m.get("anchor_sku_attrs")),
            "rules": _text(m.get("attribute_importance_rules")) or "{}",
            "image": _text(m.get("anchor_image_url"))})
        for k, col in (("attrs", "anchor_sku_attrs"), ("class", "CLASS_NM")):
            if not a[k]:
                a[k] = _text(m.get(col))
    return out


def _sf():
    from pipeline.providers import sqp_snowflake
    con = sqp_snowflake.connect()
    cur = con.cursor()
    cur.execute("alter session set statement_timeout_in_seconds=300")
    return con, cur


_IN = "(select value::string from table(flatten(input => parse_json(%s))))"


def northwind_prices(cur, skus: list[str]) -> dict[str, dict]:
    cur.execute(f"""select product_id, price_regular_amt, price_list_retail_amt, row_update_tms
        from {PRICE} where product_source_cd = 'CORP' and row_status_cd = 'ACTIVE'
          and product_id in {_IN}""", (json.dumps(skus),))
    return {s: {"price": float(p) if p is not None else None,
                "list": float(lp) if lp is not None else None, "updated": str(t)[:10]}
            for s, p, lp, t in cur.fetchall()}


def our_listings(cur, skus: list[str]) -> dict[str, dict]:
    """{northwind sku: {seller_sku, asin, status, price}} from the newest daily load.

    A seller SKU belongs to a Northwind SKU when its first 6-9 digit run is
    that SKU (24323959_24323959_FBA, 24462267NAVAA, 1680097). Each listing
    has two offer rows a day; the higher one is the shopper price, the
    lower the business price (as in amazon_snapshot).
    """
    cur.execute(f"""
        select regexp_substr(sku, '[0-9]{{6,9}}') northwind_sku, sku, asin,
               any_value(status) status, max(offer_price_amount) price
        from {L}
        where report_date = (select max(report_date) from {L})
          and regexp_substr(sku, '[0-9]{{6,9}}') in {_IN}
        group by 1, 2, 3""", (json.dumps(skus),))
    out: dict[str, dict] = {}
    for northwind_sku, sku, asin, status, price in cur.fetchall():
        best = out.get(northwind_sku)
        if best is None or (status == "BUYABLE" and best["status"] != "BUYABLE"):
            out[northwind_sku] = {"seller_sku": sku, "asin": asin, "status": status, "price": price}
    return out


COST_STAGING = "MKTPLACE_DEV.CURATED.D_COST_STAGING"   # EDH.MKTPLACE.D_COST_STAGING is a view over this
COST_PRODUCTION = "MKTPLACE_DEV.CURATED.D_COST_PRODUCTION"  # the totals sent on; no breakdown
CTS_DIFF = 0.05  # flag product cost vs ProductHub PO cost beyond this


def _channel(fc: str | None) -> str:
    """Our listing's fulfillment from AMAZON_LISTING_ITEMS.fulfillment_channel: DEFAULT is
    merchant fulfilled (stocked, no Prime), AMAZON_NA is FBA, and a supply-source id
    (a UUID) is Seller Fulfilled Prime."""
    fc = fc or ""
    return "FBA" if fc == "AMAZON_NA" else "SFP" if fc.count("-") == 4 else "Non-SFP" if fc == "DEFAULT" else ""


def costs(cur, skus: list[str]) -> dict[str, dict]:
    """{northwind sku: cost to serve and product cost} from the marketplace cost table, which
    applies the Cost to Serve page's formulas (Confluence EDA "Cost to Serve (CTS)") per seller
    SKU, every day. Live, eligible, non-virtual rows only.

    Fulfillment is ours to work out (the table holds every category side by side): our BUYABLE
    offers' fulfillment channel; we ship (SFP / non-SFP) wins over FBA, since the Northwind price
    is the one we ship at; no buyable offer -> non-SFP. Rows that disagree -> the higher cost.
    Product cost is BEFORE rebates and vendor coupons (the pricing lead, 2026-11-17: leave them out for now);
    they're reported beside it. The table's own total cost isn't used: it adds a referral fee at
    the Northwind.com price, and the workbook applies the fee to the price being tested."""
    cur.execute(f"""
        select northwind_sku, seller_sku, seller_account, product_cost, adjusted_product_cost,
               vendor_rebates, vendor_funded_coupon, inventory_source_type_cd, is_fba,
               cost_to_serve_sfp, cost_to_serve_non_sfp, cost_to_serve_ds,
               fba_fulfillment_fees, fba_inbound_fees, fba_storage_fees,
               total_cost_sfp, total_cost_non_sfp, total_cost_fba, referral_fee_percent, last_update_ts,
               coalesce(is_eligible, true) as eligible
        from {COST_STAGING}
        where marketplace = 'AMAZON' and internal_record_delete_ts is null
          and seller_sku not ilike '%%VIRTUAL%%'
          and northwind_sku in {_IN}""", (json.dumps(skus),))
    cols = [d[0].lower() for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    # A SKU whose only rows are marked not eligible (1618004 on 2026-11-20: its eligible rows were
    # deleted that morning) still has real costs; use them, with a caveat, rather than none.
    elig = {r["northwind_sku"] for r in rows if r["eligible"]}
    ineligible_only = {r["northwind_sku"] for r in rows} - elig
    rows = [r for r in rows if r["eligible"] or r["northwind_sku"] in ineligible_only]
    sellers = sorted({r["seller_sku"] for r in rows})
    chan: dict[str, set] = {}
    prod: dict[tuple, list] = {}
    if sellers:
        cur.execute(f"""select sku, fulfillment_channel from {L}
            where report_date = (select max(report_date) from {L}) and status = 'BUYABLE'
              and sku in {_IN}""", (json.dumps(sellers),))
        for sku, fc in cur.fetchall():
            chan.setdefault(sku, set()).add(_channel(fc))
        cur.execute(f"""select seller_sku, seller_account, total_cost_sfp, total_cost_non_sfp, total_cost_fba
            from {COST_PRODUCTION} where marketplace = 'AMAZON' and seller_sku in {_IN}""",
                    (json.dumps(sellers),))
        for ss, acct, *t in cur.fetchall():
            prod.setdefault((ss, acct), []).append(t)
    f = lambda v: float(v) if v is not None else None
    out: dict[str, dict] = {}
    for sku in skus:
        live = [r for r in rows if r["northwind_sku"] == sku]
        if not live:
            continue
        have = set().union(*(chan.get(r["seller_sku"], set()) for r in live)) - {""}
        ful = ("SFP" if "SFP" in have else "Non-SFP" if "Non-SFP" in have else "FBA" if "FBA" in have
               else "Non-SFP")
        why = ("our buyable offer" + ("s: " + ", ".join(sorted(have)) if len(have) > 1 else "")
               if have else "no buyable offer of ours; assumed non-SFP")
        key = {"SFP": "cost_to_serve_sfp", "Non-SFP": "cost_to_serve_non_sfp"}.get(ful)
        if key:
            serve = [f(r[key]) for r in live if f(r[key]) is not None]
        else:  # FBA: Amazon's fees in place of our distribution and delivery
            serve = [sum(f(r[k]) or 0 for k in ("fba_fulfillment_fees", "fba_inbound_fees", "fba_storage_fees"))
                     for r in live if r["is_fba"]]
            serve = [v for v in serve if v] or []
        notes = []
        if not serve:
            # The table often has only one column for a SKU: drop-ship items carry cost_to_serve_ds (an
            # allowance, can be negative), and an SFP offer's SKU may have only the non-SFP figure
            # (24421558 on 2026-11-30). Use what it has, and say which, rather than no cost to serve.
            ds = [f(r["cost_to_serve_ds"]) for r in live if f(r["cost_to_serve_ds"]) is not None
                  and str(r.get("inventory_source_type_cd") or "").lower().startswith("drop")]
            alt_key = "cost_to_serve_non_sfp" if ful == "SFP" else "cost_to_serve_sfp"
            alt = [f(r[alt_key]) for r in live if f(r[alt_key]) is not None]
            if ds:
                serve, ful, why = ds, "Drop ship", "drop-ship item in the cost table"
            elif alt and ful != "FBA":
                notes.append(f"no {ful} cost to serve in the cost table; used its "
                             f"{'non-SFP' if ful == 'SFP' else 'SFP'} figure")
                serve = alt
            else:
                notes.append(f"no {ful} cost to serve in the cost table")
        pc = [f(r["product_cost"]) for r in live if f(r["product_cost"])]
        if not any(r["eligible"] for r in live):
            notes.append("the cost table marks this SKU not eligible for Amazon; costs are from those rows")
        if len({round(v, 2) for v in serve}) > 1:
            notes.append(f"cost rows disagree on cost to serve (${min(serve):.2f} to ${max(serve):.2f}); used the higher")
        if len({round(v, 2) for v in pc}) > 1:
            notes.append(f"cost rows disagree on product cost (${min(pc):.2f} to ${max(pc):.2f}); used the higher")
        tkey = {"SFP": 0, "Non-SFP": 1, "FBA": 2}.get(ful)   # no total-cost column for drop ship
        for r in (live if tkey is not None else []):
            sent = [t[tkey] for t in prod.get((r["seller_sku"], r["seller_account"]), []) if t[tkey] is not None]
            mine = f(r[("total_cost_sfp", "total_cost_non_sfp", "total_cost_fba")[tkey]])
            if sent and mine is not None and all(abs(float(x) - mine) > 0.01 for x in sent):
                notes.append(f"{r['seller_sku']} ({r['seller_account']}): staging total ${mine:.2f}, "
                             f"production ${float(sent[0]):.2f}")
                break
        reb = max((f(r["vendor_rebates"]) or 0) + (f(r["vendor_funded_coupon"]) or 0) for r in live)
        refs = sorted({f(r["referral_fee_percent"]) for r in live if f(r["referral_fee_percent"])})
        out[sku] = {
            "fulfillment": ful, "fulfillment_why": why,
            "cost_to_serve": max(serve) if serve else None,
            "product_cost": max(pc) if pc else None,
            "rebates": reb or 0.0,
            "referral_pct": max(refs) if refs else None,
            "source": "Snowflake: marketplace cost table",
            "updated": str(max(r["last_update_ts"] for r in live))[:10],
            "seller_skus": sorted({r["seller_sku"] for r in live}),
            "notes": notes,
        }
    return out


def feed_candidates(cur, skus: list[str]) -> list[dict]:
    """The newest Amazon reading per (SKU, ASIN) from Bungee and DataWeave, last 30 days."""
    since = (datetime.date.today() - datetime.timedelta(days=30)).isoformat()
    cur.execute(f"""
        select sku, upper(part_number) asin, match_type, name, price, list_price,
               subscription_price, in_cart_price, coupon, special_offers, seller,
               comp_brandtype, offerdate
        from {BUNGEE}
        where competitor = 'amazon' and offerdate >= %s and sku in {_IN}
          and price is not null
        qualify row_number() over (partition by sku, upper(part_number) order by offerdate desc) = 1
        """, (since, json.dumps(skus)))
    cols = [c[0].lower() for c in cur.description]
    out = [dict(zip(cols, r), source="bungee") for r in cur.fetchall()]
    cur.execute(f"""
        select sku, upper(part_number) asin, match_type, name, price, list_price,
               promo_name, seller, offerdate
        from {DATAWEAVE}
        where competitor = 'AMAZON' and offerdate >= %s and sku in {_IN}
          and price is not null
        qualify row_number() over (partition by sku, upper(part_number) order by offerdate desc) = 1
        """, (since, json.dumps(skus)))
    cols = [c[0].lower() for c in cur.description]
    out += [dict(zip(cols, r), source="dataweave") for r in cur.fetchall()]
    for r in out:
        r["offerdate"] = str(r["offerdate"])[:16].replace("T", " ")
        for k in ("price", "list_price", "subscription_price", "in_cart_price"):
            try:
                r[k] = float(r[k]) if r.get(k) not in (None, "", "nan") else None
            except (TypeError, ValueError):
                r[k] = None
    return out


def feeds_by_asin(cur, asins: list[str]) -> dict[str, dict[str, dict]]:
    """{asin: {"bungee": reading, "dataweave": reading}}: the newest reading of
    each ASIN in the last 30 days, whichever Northwind SKU the feed matched it to."""
    since = (datetime.date.today() - datetime.timedelta(days=30)).isoformat()
    out: dict[str, dict[str, dict]] = {}
    for src, table, comp, extra in (
            ("bungee", BUNGEE, "amazon", "subscription_price, in_cart_price, coupon,"),
            ("dataweave", DATAWEAVE, "AMAZON", "promo_name,")):
        cur.execute(f"""
            select upper(part_number) asin, match_type, name, price, list_price, {extra}
                   seller, offerdate
            from {table}
            where competitor = %s and offerdate >= %s and price is not null
              and upper(part_number) in {_IN}
            qualify row_number() over (partition by upper(part_number) order by offerdate desc) = 1
            """, (comp, since, json.dumps(sorted(asins))))
        cols = [c[0].lower() for c in cur.description]
        for r in cur.fetchall():
            r = dict(zip(cols, r), source=src)
            r["offerdate"] = str(r["offerdate"])[:16].replace("T", " ")
            for k in ("price", "list_price", "subscription_price", "in_cart_price"):
                try:
                    r[k] = float(r[k]) if r.get(k) not in (None, "", "nan") else None
                except (TypeError, ValueError):
                    r[k] = None
            out.setdefault(r["asin"], {})[src] = r
    return out


PRODUCTHUB_SKIP = {"msrp", "listPriceNad", "searchTerm", "vendorName", "vendorNmbr", "dropShipInd",
               "bopisEndDate", "bopisStartDate", "bopisPercent", "bopisQuantity",
               "bopisEligibleFlag", "itsHiTouch", "discontinued", "cntryOfOrigin",
               "presentationBrandCd", "headLiner", "shortDscr"}


def producthub(skus: list[str]) -> dict[str, dict]:
    """Northwind.com price, PO cost, unit of measure and class from ProductHub (needs VPN), cached a day."""
    import requests

    from pipeline.providers import product_api
    d = CACHE / "producthub"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for sku in skus:
        f = d / f"{sku}.json"
        if f.exists() and time.time() - f.stat().st_mtime < 24 * 3600:
            raw = json.loads(f.read_text())
        else:
            try:
                resp = requests.get(f"{product_api.NorthwindPIMBackend.BASE_URL}/{sku}", timeout=30)
                resp.raise_for_status()
                raw = resp.json()
            except Exception as e:
                print(f"  ProductHub {sku}: {e.__class__.__name__}", flush=True)
                continue
            f.write_text(json.dumps(raw))
        at = raw.get("attributes") or {}
        facts = {k: v for k, v in at.items() if isinstance(v, str) and v.strip()
                 and k not in PRODUCTHUB_SKIP}
        if raw.get("trueColor"):
            facts["trueColor"] = raw["trueColor"]
        uom, qty = (raw.get("uom") or "").split(":")[-1].strip(), _num(raw.get("uomQty"))
        if uom and qty:  # the only pack count some SKUs have ("6 X 3 X 3 CORRUGATED BOXES")
            facts["sellingUnit"] = f"{uom} of {qty:g}"
        out[sku] = {"title": raw.get("skuName") or raw.get("description") or "",
                    "brand": raw.get("brandName") or "",
                    "attrs": json.dumps({"bullets": at.get("bullets") or [], **facts},
                                        ensure_ascii=False)[:3000],
                    "price": _num(raw.get("dotcomChainPrice")),
                    "cost": _num(raw.get("poCostNad")),
                    "uom": (raw.get("uom") or "").split(":")[-1].strip(),
                    "uom_qty": _num(raw.get("uomQty")),
                    "category": raw.get("merchantCategory") or ""}
    return out


# ---------------------------------------------------------------- Keepa

def _keepa():
    from pipeline.providers import fetch_keepa_competitors as k
    k.KEEPA_KEY = os.environ.get("KEEPA_API_KEY", "")
    k._require_key()
    return k


def _keepa_call(fn):
    """Call Keepa, waiting for the token bucket to refill when it's empty."""
    import urllib.error
    while True:
        try:
            res = fn()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            import gzip
            raw = e.read() or b"{}"
            res = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        if res.get("products") is not None or res.get("asinList") is not None:
            return res
        if "error" in res and res.get("tokensLeft", 0) > 0:
            raise RuntimeError(f"Keepa error: {res['error']}")
        wait = max(int(res.get("refillIn", 60000)) / 1000, 5) + 60 * max(0, -res.get("tokensLeft", 0)) / 15
        print(f"  Keepa: {res.get('tokensLeft')} tokens left, waiting {wait:.0f}s", flush=True)
        time.sleep(min(wait, 900))


def _has_buybox(p: dict) -> bool:
    # buyBoxPrice is always present (-2 = not requested); buyBoxStats only with buybox=1
    return "buyBoxStats" in (p.get("stats") or {})


def keepa_products(asins, buybox: bool, refresh_hours=None) -> dict[str, dict]:
    """Keepa products with 90-day stats, cached for KEEPA_MAX_AGE_H hours.

    1 token an ASIN; `buybox` adds the Buy Box (2 tokens more), so it is
    asked for only on matched competitors with no fresh feed price. A
    cached Buy Box reading also serves a plain request.
    """
    d = CACHE / "keepa"
    d.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    now = time.time()
    for a in sorted(set(asins)):
        f = d / f"{a}.json"
        p = (json.loads(f.read_text())
             if f.exists() and now - f.stat().st_mtime < KEEPA_MAX_AGE_H * 3600 else None)
        if p and (_has_buybox(p) or not buybox):
            out[a] = p
        else:
            todo.append(a)
    if not todo:
        return out
    k = _keepa()
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        params = {"key": k.KEEPA_KEY, "domain": k.DOMAIN, "asin": ",".join(chunk),
                  "stats": 90, "history": 0}
        if buybox:
            params["buybox"] = 1
        if refresh_hours is not None:
            params["update"] = refresh_hours
        res = _keepa_call(lambda: k._get("/product", params))
        print(f"  Keepa: {len(chunk)} products, {res.get('tokensConsumed')} tokens, "
              f"{res.get('tokensLeft')} left", flush=True)
        for p in res["products"]:
            (d / f"{p['asin']}.json").write_text(json.dumps(p))
            out[p["asin"]] = p
    return out


def keepa_tokens() -> int | None:
    """Tokens left on our Keepa key (the call itself is free)."""
    try:
        k = _keepa()
        return int(k._get("/token", {"key": k.KEEPA_KEY}).get("tokensLeft"))
    except Exception:
        return None


def estimate_tokens(skus: list[str], target: int) -> int:
    """Rough Keepa cost of a run: about 11 to search for a SKU we haven't scored before, and
    about 1.5 per candidate (details, plus the Buy Box for matched ones without a fresh feed)."""
    new = sum(1 for s in skus if not (CACHE / "scores" / f"{s}.json").exists())
    return int(new * 11 + len(skus) * target * 1.5)


def keepa_search(query: str, n: int) -> list[str]:
    d = CACHE / "search"
    d.mkdir(parents=True, exist_ok=True)
    f = d / (query.replace("/", " ")[:120] + ".json")
    if f.exists():
        return json.loads(f.read_text())[:n]
    k = _keepa()
    selection = {"title": query, "singleVariation": True,
                 "sort": [["current_SALES", "asc"]], "perPage": 50, "page": 0}
    res = _keepa_call(lambda: k._post("/query", {"key": k.KEEPA_KEY, "domain": k.DOMAIN}, selection))
    found = res.get("asinList") or []
    print(f"  Keepa search '{query}': {res.get('totalResults')} results, "
          f"{res.get('tokensConsumed')} tokens, {res.get('tokensLeft')} left", flush=True)
    f.write_text(json.dumps(found))
    return found[:n]


def _cents(v) -> float | None:
    return None if v is None or v < 0 else round(v / 100, 2)


def _at(arr, i):
    """Value i of a Keepa stats array; min/max entries are [keepa minute, value]."""
    if not arr or len(arr) <= i or arr[i] is None:
        return None
    v = arr[i]
    return v[1] if isinstance(v, list) else v


def _when(km) -> str:
    if not km or km < 0:
        return ""
    t = datetime.datetime.fromtimestamp((km + KEEPA_EPOCH_MIN) * 60)
    return t.strftime("%Y-%m-%d %H:%M")


def prices(p: dict | None) -> dict:
    """The prices and signals the pricing team compares, from one Keepa product.

    Keepa's stats.min/max are all-time; the 90-day window is
    minInInterval/maxInInterval.
    """
    if not p:
        return {"found": False}
    s = p.get("stats") or {}
    cur = s.get("current")
    bb = _cents(_at(cur, BUY_BOX))
    if bb is None and (s.get("buyBoxPrice") or -1) >= 0:
        bb = _cents(s["buyBoxPrice"] + max(s.get("buyBoxShipping") or 0, 0))
    rating = _at(cur, RATING)
    reviews = _at(cur, REVIEWS)
    coupon = p.get("coupon")
    return {
        "found": True,
        "title": p.get("title") or "",
        "brand": p.get("brand") or "",
        "buy_box": bb,
        "buy_box_holder": ("Amazon" if s.get("buyBoxIsAmazon") else
                           "FBA seller" if s.get("buyBoxIsFBA") else
                           "seller ships" if bb is not None else "no Buy Box"),
        "amazon_price": _cents(_at(cur, AMAZON)),
        "lowest_new": _cents(_at(cur, NEW)),
        "list_price": _cents(_at(cur, LISTPRICE)),
        "avg30": _cents(_at(s.get("avg30"), BUY_BOX)),
        "avg90": _cents(_at(s.get("avg90"), BUY_BOX)),
        "low90": _cents(_at(s.get("minInInterval"), BUY_BOX)),
        "high90": _cents(_at(s.get("maxInInterval"), BUY_BOX)),
        "sellers": _at(cur, COUNT_NEW),
        "coupon": "" if not coupon else ", ".join(str(c) for c in coupon),
        "monthly_sold": p.get("monthlySold") if (p.get("monthlySold") or 0) > 0 else None,
        "rating": None if rating is None or rating < 0 else rating / 10,
        "reviews": reviews if reviews is not None and reviews >= 0 else None,
        "keepa_checked": _when(p.get("lastUpdate")),
    }


def _facts(p: dict | None, fallback_title: str = "") -> dict:
    """What Claude sees of a competitor: the listing's own words and fields."""
    if not p:
        return {"title": fallback_title}
    uc = p.get("unitCount") or {}
    f = {"title": p.get("title") or fallback_title, "brand": p.get("brand"),
         "color": p.get("color"), "size": p.get("size"), "model": p.get("model"),
         "package_quantity": p.get("packageQuantity"),
         "number_of_items": p.get("numberOfItems"),
         "amazon_unit_count": f"{uc.get('unitValue')} {uc.get('unitType')}" if uc else None,
         "item_weight_g": p.get("itemWeight"),
         "bullets": [b[:300] for b in (p.get("features") or [])[:6]]}
    return {k: v for k, v in f.items() if v not in (None, "", -1, [], 0)}


# ---------------------------------------------------------------- Claude

def _claude(system: str, user: str, max_tokens: int = 8000) -> dict:
    import anthropic

    from pipeline.images import ai_validate
    client = anthropic.Anthropic(timeout=240.0, max_retries=3)
    resp = claude_call.create(client, model=ai_validate.MODEL_CHECK, max_tokens=max_tokens,
                                  system=system, messages=[{"role": "user", "content": user}])
    return ai_validate._extract_json(resp.content[0].text)


_QUERY_PROMPT = """You write Amazon search phrases for finding competing
products. For each Northwind product, give the phrase a shopper would type
to find the same kind of product from other brands: the core product
noun plus the one or two qualifiers that define it (size, capacity,
type). 2 to 5 words, lower case, no brand names, no pack counts, no
punctuation. Examples: "center pull paper towels", "wooden coffee
stirrers", "8 oz paper hot cups", "1/3 cut manila file folders",
"letter size copy paper".

Reply with ONLY JSON: {"<sku>": "<phrase>", ...}"""


def search_queries(anchors: dict[str, dict]) -> dict[str, str]:
    f = CACHE / "queries.json"
    have = json.loads(f.read_text()) if f.exists() else {}
    todo = [a for s, a in anchors.items() if s not in have]
    if todo:
        lines = "\n".join(f'{a["sku"]}: {a["title"]} (class: {a["class"]})' for a in todo)
        have.update(_claude(_QUERY_PROMPT, lines, 4000))
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(have, indent=1))
    return have


_SCORE_PROMPT = """You match a Northwind product to competing Amazon
products for a price benchmark, using the method of the existing
match file:

1. Core identity. Is it the same kind of product doing the same job?
   Same core noun AND no conflicting functional qualifier (center-pull
   towels are not kitchen roll towels; hot cups are not cold cups; a
   refill is not a dispenser; a pallet or case IS still the same product,
   pack size is handled by price per unit). A different core identity
   scores below 50 and is not a match.
2. Attributes. The class's attribute ranks are given: rank 5 must match
   (a rank-5 conflict means not a match), rank 4 and 3 matter, rank 2
   and below barely count. "==" means exact. A missing value on the
   Amazon side is not a conflict. Same meaning in different words is
   agreement (Decaf = Decaffeinated, Manila = Natural).
   COLOR IS NEVER A CONFLICT (the pricing team: color doesn't change
   the price): a red binder benchmarks a white one, whatever color's
   rank. Put a color difference in "differences", never in
   rank5_conflicts, and never set match to false or lower the score
   because of it: if color (or ink color) is the only difference, it
   IS a match, scored 85 or more. The one exception is paper, where
   white vs colored paper or cardstock is a different product.
   QUANTITY IS NEVER A CONFLICT, whatever its rank: pack quantity,
   number of reams, sheet quantity, count, selling quantity, pack size,
   cases per pallet. The benchmark compares price per unit, so a 1-ream
   pack is a valid benchmark for a 10-ream carton.
3. Score 0-100. 90-95: same product, all ranked attributes agree. 80-89:
   minor differences on rank 3-4. 77-79: a numeric difference other than
   pack size (brightness 92 vs 96, 7 inch vs 5.5 inch). Below 75: not a
   usable benchmark. Pack size or count alone never lowers the score.

Also give the UNIT COUNT for the Northwind product and each candidate, in
the SAME unit, the thing a shopper pays for: sheets for paper (a ream
is 500 sheets, a carton of 10 reams is 5000), count for cups, stirrers,
folders, labels, pens, pods; fluid ounces for bottled water (24 x 16.9
fl oz = 405.6); ounces for coffee and candy. Read it from the title,
bullets and fields. If the total can't be worked out, use null.

Past reviewer decisions in this class, when given, show what the
pricing team counts as the same product: follow them for similar
candidates.

Reply with ONLY JSON:
{"northwind_units": {"value": <number|null>, "unit": "<unit>"},
 "candidates": [{"asin": "...", "score": <0-100>, "match": <true|false>,
   "rank5_conflicts": ["<attribute: northwind vs amazon>", ...],
   "differences": "<short list of what differs>",
   "rationale": "<one or two sentences>",
   "units": {"value": <number|null>, "unit": "<same unit as northwind>"}}]}
Return every candidate given, in order."""


RULES = CACHE / "class_rules.json"


def load_rules() -> dict:
    """{class: {"rules": {attribute: {"rank": 0-5, "threshold": "==" | "None"}},
    "source": "existing match file" | "drafted by Claude" | "edited", "updated": iso}}."""
    try:
        return json.loads(RULES.read_text())
    except Exception:
        return {}


def save_rules(lib: dict) -> None:
    RULES.parent.mkdir(parents=True, exist_ok=True)
    RULES.write_text(json.dumps(lib, indent=1, sort_keys=True))


def seed_rules(anchors: dict[str, dict]) -> dict:
    """Classes the match file covers take its rules, unless someone has edited them since."""
    lib = load_rules()
    for a in anchors.values():
        try:
            rules = json.loads(a.get("rules") or "{}")
        except Exception:
            rules = {}
        cls = a.get("class") and _class_key(lib, a["class"])
        if cls and rules and lib.get(cls, {}).get("source") != "edited":
            lib[cls] = {"rules": rules, "source": "existing match file",
                        "updated": datetime.date.today().isoformat()}
    save_rules(lib)
    return lib


_RULES_PROMPT = """You set attribute-matching rules for one product class,
for a PRICE benchmark: which attributes a competing Amazon product must
share with the Northwind product to be a fair price comparison.

Give 5 to 12 attributes that matter in this class, each with a rank:
5 = must match (a different value is a different product, e.g. ring
type on binders, cups vs cups-with-lids, letter vs legal size, K-Cup vs
ground coffee); 4 and 3 = matters; 2 = minor; 0 = ignore. Threshold "=="
when the values must be identical, else "None". Never rank pack size,
count or quantity above 0: prices are compared per unit. Color is rank
0 (it doesn't change the price), except for paper, where white vs
colored paper is a different product. Use attribute names a shopper
would recognise ("Paper Size", "Ring Type", "Capacity (in ounces)").

Reply with ONLY JSON: {"<attribute>": {"rank": <0-5>, "threshold": "==" | "None"}, ...}"""


def _class_key(lib: dict, cls: str) -> str:
    """The library's spelling of a class: ProductHub says "BETTER BINDERS" where the match file
    says "Better Binders"."""
    cls = cls or "(no class)"
    return next((k for k in lib if k.casefold() == cls.casefold()), cls)


def rules_for(anchors: dict[str, dict]) -> dict:
    """Every anchor's rules from the library; Claude drafts any class that has none."""
    lib = load_rules()
    missing = {}
    for a in anchors.values():
        a["class"] = _class_key(lib, a.get("class"))
        if a["class"] not in lib:
            missing.setdefault(a["class"], []).append(a)
    for cls, group in missing.items():
        sample = [{"title": a["title"], "attributes": str(a["attrs"])[:1500]} for a in group[:3]]
        rules = None
        for attempt in range(2):
            try:
                rules = _claude(_RULES_PROMPT, json.dumps({"class": cls, "examples": sample},
                                                          ensure_ascii=False), 2000)
                break
            except Exception as e:
                print(f"  rules for {cls}, try {attempt + 1}: {e.__class__.__name__}", flush=True)
        if isinstance(rules, dict) and rules:
            lib[cls] = {"rules": rules, "source": "drafted by Claude",
                        "updated": datetime.date.today().isoformat()}
            print(f"  drafted matching rules for {cls}", flush=True)
    save_rules(lib)
    for a in anchors.values():
        e = lib.get(a["class"])
        if e:
            a["rules"] = json.dumps(e["rules"])
            a["rules_source"] = e["source"]
    return lib


COLOR_ATTR = re.compile(r"colou?r", re.I)
# pack size never makes a product different: prices are compared per unit
QTY_ATTR = re.compile(r"\b(qty|quantity|count|reams|pack|pack size|number of (sheets|plates))\b", re.I)


def _color_counts(cls: str) -> bool:
    """Color is left out of the rules (pricing team: it doesn't change the price), except for
    paper, where white vs colored or cardstock is a different product."""
    return "pape" in (cls or "").lower()  # the class name is cut off: "White Commodity Cut Sheet Pape"


def score_anchor(a: dict, cands: list[dict]) -> dict:
    """Claude's score and unit count for every candidate of one Northwind SKU (cached), then a
    check that no match contradicts its own differences."""
    d = CACHE / "scores"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{a['sku']}.json"
    have = json.loads(f.read_text()) if f.exists() else {}
    want = {c["asin"] for c in cands}
    rules_hash = hashlib.sha1("|".join(str(a.get(k) or "") for k in ("rules", "title", "attrs"))
                              .encode()).hexdigest()[:12]  # rules or product facts changed: re-score
    if have and "rules_hash" not in have:  # scored before hashes were kept: with these rules
        have["rules_hash"] = rules_hash
        f.write_text(json.dumps(have, indent=1))
    try:
        rules = {k: v for k, v in json.loads(a["rules"]).items() if v.get("rank", 0) >= 2
                 and (_color_counts(a["class"]) or not COLOR_ATTR.search(k))}
    except Exception:
        rules = {}
    if have and want <= set(have.get("by_asin", {})) and have.get("rules_hash") == rules_hash:
        return verify_verdicts(a, have, rules, f)
    user = json.dumps({
        "northwind_product": {"sku": a["sku"], "title": a["title"], "class": a["class"],
                            "attributes": str(a["attrs"])[:3000]},
        "attribute_ranks": rules,
        "reviewer_decisions_in_this_class": reviewer_examples(a["class"]),
        "candidates": [{"asin": c["asin"], **c["facts"]} for c in cands],
    }, ensure_ascii=False)
    out = _claude(_SCORE_PROMPT, user)
    by = {c.get("asin", "").upper(): c for c in out.get("candidates", [])}
    res = {"northwind_units": out.get("northwind_units") or {}, "by_asin": by, "rules_hash": rules_hash}
    f.write_text(json.dumps(res, indent=1))
    return verify_verdicts(a, res, rules, f)


_VERIFY_PROMPT = """You check a price-benchmark matcher's work. You get a
Northwind product's must-match attributes and the candidates the matcher
called a match, each with the differences and rationale it wrote. For
each candidate, say whether those notes show a DIFFERENT value on a
must-match attribute, in any wording: "slant rings vs D-ring" is a Ring
Type conflict, "1 inch vs 3 inch" is a Ring Size conflict, "round rings
vs D-ring" is a Ring Type conflict. A value missing on one side is not a
conflict. Color and pack size, count or quantity never count.

Reply with ONLY JSON: {"<asin>": "<attribute: northwind value vs amazon value>" or null, ...}"""


def verify_verdicts(a: dict, res: dict, rules: dict, f: Path) -> dict:
    """The scorer sometimes writes down a must-match conflict and still says "match" (the pricing lead,
    2026-11-13: slant ring vs D-ring). A second, short pass reads each match's own notes for a
    conflict on a rank-5 attribute; rows_for_review turns a hit into "no match". Cached."""
    must = sorted(k for k, v in rules.items() if (v.get("rank") or 0) >= 5 and not QTY_ATTR.search(k))
    matched = {k: v for k, v in res.get("by_asin", {}).items() if v.get("match")}
    key = hashlib.sha1(json.dumps([must, sorted(matched), res.get("rules_hash")]).encode()).hexdigest()[:12]
    if (res.get("verify") or {}).get("key") == key:
        return res
    found = {}
    if must and matched:
        user = json.dumps({"northwind_product": a["title"], "must_match": must,
                           "candidates": [{"asin": k, "differences": v.get("differences") or "",
                                           "rationale": v.get("rationale") or ""}
                                          for k, v in matched.items()]}, ensure_ascii=False)
        try:
            out = _claude(_VERIFY_PROMPT, user, 2000)
            found = {k.upper(): v for k, v in out.items() if isinstance(v, str) and v.strip()}
        except Exception as e:
            print(f"  verdict check for {a['sku']} failed: {e.__class__.__name__}", flush=True)
            return res
    res["verify"] = {"key": key, "by_asin": found}
    f.write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- reviewer decisions

CALLS = CACHE / "reviewer_calls.json"
_YES_NO = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def _use_db() -> bool:
    # The team's calls move to Postgres behind SSO (stamped with the person
    # who imported the workbook); off -> the JSON file (laptop / offline).
    try:
        from pipeline.data import datastore
        return datastore.enabled()
    except Exception:
        return False


def load_calls() -> dict:
    """{sku: {asin: {"use": "Yes"|"No", "why", "notes", "class", "northwind_title", "c_title",
    "from", "date"}}}: the pricing team's calls, kept until someone changes them."""
    if _use_db():
        from pipeline.data import datastore
        return datastore.all_pricing_calls()
    try:
        return json.loads(CALLS.read_text())
    except Exception:
        return {}


def _cell(v) -> str:
    """A cell typed by a person: numbers and text alike, "1004951.0" as "1004951"."""
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def import_reviewed(path: str) -> dict:
    """Read 'Use as benchmark?' Yes/No, why and notes back from a reviewed workbook. A Yes or No
    is saved for that SKU and competitor; a blank clears an earlier call (the workbook shows
    earlier calls filled in, so a blank means someone removed it)."""
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    if "Competitors" not in wb.sheetnames:
        raise ValueError("no 'Competitors' tab: is this a price benchmark workbook?")
    cls_of = {}
    if "Suggested price" in wb.sheetnames:
        rows = wb["Suggested price"].iter_rows(values_only=True)
        h = [str(x or "") for x in next(rows)]
        for r in rows:
            if r[h.index("Northwind SKU")]:
                cls_of[_cell(r[h.index("Northwind SKU")])] = r[h.index("Class")] or ""
    rows = wb["Competitors"].iter_rows(values_only=True)
    h = [str(x or "") for x in next(rows)]
    col = {k: h.index(k) for k in ("Use as benchmark? (Yes / No)", "If no, why", "Notes", "Northwind SKU",
                                   "Northwind product", "Competitor ASIN", "Competitor product")}
    db = _use_db()
    calls = {} if db else load_calls()  # file mode mutates this dict in place
    if db:
        from pipeline.data import datastore
    n = {"yes": 0, "no": 0, "cleared": 0}
    for r in rows:
        sku, asin = _cell(r[col["Northwind SKU"]]), _cell(r[col["Competitor ASIN"]]).upper()
        if not sku or not asin:
            continue
        use = _YES_NO.get(_cell(r[col["Use as benchmark? (Yes / No)"]]).lower())
        if not use:
            if db:
                if datastore.clear_pricing_call(sku, asin):
                    n["cleared"] += 1
            elif calls.get(sku, {}).pop(asin, None):
                n["cleared"] += 1
            continue
        call = {
            "use": use, "why": _cell(r[col["If no, why"]]), "notes": _cell(r[col["Notes"]]),
            "class": cls_of.get(sku, ""), "northwind_title": _cell(r[col["Northwind product"]]),
            "c_title": _cell(r[col["Competitor product"]]), "from": Path(path).name,
            "date": datetime.date.today().isoformat()}
        if db:
            datastore.set_pricing_call(sku, asin, call)
        else:
            calls.setdefault(sku, {})[asin] = call
        n[use.lower()] += 1
    if not db:
        CALLS.parent.mkdir(parents=True, exist_ok=True)
        CALLS.write_text(json.dumps({k: v for k, v in calls.items() if v}, indent=1, sort_keys=True))
    return n


def reviewer_examples(cls: str, limit: int = 12) -> list[dict]:
    """The team's calls in this class, rejections first, as examples for the scorer."""
    out = [{"northwind": c["northwind_title"][:120], "amazon": c["c_title"][:160], "reviewer": c["use"],
            "why": c.get("why") or "", "notes": c.get("notes") or ""}
           for calls in load_calls().values() for c in calls.values()
           if (c.get("class") or "").casefold() == (cls or "").casefold()]
    return sorted(out, key=lambda x: x["reviewer"] != "No")[:limit]


# ---------------------------------------------------------------- build

def gather(workbook: str, search: bool, target: int) -> dict:
    from pipeline.images import batch_runner
    batch_runner._load_env()
    inp = read_input(workbook)
    matches = inp["matches"]
    anchors = anchors_from(matches)
    skus = inp["skus"]
    print(f"{len(skus)} Northwind SKUs ({inp['kind']}); {len(matches)} matches in the file, "
          f"{len(inp['pairs'])} competitor ASINs given", flush=True)
    mc = producthub(skus)
    for s in skus:
        m = mc.get(s, {})
        a = anchors.setdefault(s, {"sku": s, "title": "", "class": "", "attrs": "",
                                   "rules": "{}", "image": ""})
        a["title"] = a["title"] or m.get("title", "")
        a["class"] = a["class"] or m.get("category", "")
        a["attrs"] = a["attrs"] or m.get("attrs", "")
    gone = [s for s in skus if not anchors[s]["title"]]
    if gone:
        print(f"  {len(gone)} SKUs not found in ProductHub, skipped: {', '.join(gone[:20])}", flush=True)
        skus = [s for s in skus if s not in gone]
        for s in gone:
            anchors.pop(s)
    if not skus:
        raise SystemExit("None of the SKUs were found in ProductHub. Is the VPN on?")
    seed_rules(anchors)
    rules_for(anchors)

    con, cur = _sf()
    sp = northwind_prices(cur, skus)
    ours = our_listings(cur, skus)
    cts = costs(cur, skus)
    print(f"Cost to serve for {len(cts)} of {len(skus)} SKUs", flush=True)
    feeds = feed_candidates(cur, skus)
    print(f"Northwind price: ProductHub {sum(1 for m in mc.values() if m['price'])}, "
          f"Snowflake {sum(1 for p in sp.values() if p.get('price'))}; our Amazon listing for "
          f"{len(ours)}; {len(feeds)} Bungee/DataWeave readings", flush=True)

    our_asins = {o["asin"] for o in ours.values()}
    cands: dict[str, dict[str, dict]] = {s: {} for s in skus}

    def add(sku, asin, source, **kw):
        asin = asin.upper()
        if asin in our_asins or not asin.startswith("B"):
            return
        c = cands[sku].setdefault(asin, {"asin": asin, "sources": [], "feeds": {}})
        if source not in c["sources"]:
            c["sources"].append(source)
        c.update({k: v for k, v in kw.items() if k not in ("feed",)})
        if kw.get("feed"):
            c["feeds"][source] = kw["feed"]

    for m in matches:
        add(m["anchor_sku"], m["match_sku"], "ds", ds=m)
    for s, asin in inp["pairs"]:
        if s in cands:
            add(s, asin, "input")
    for r in feeds:
        add(r["sku"], r["asin"], r["source"], feed=r)

    if search:
        short = [s for s in skus if len(cands[s]) < target]
        print(f"{len(short)} SKUs have fewer than {target} candidates; searching Keepa", flush=True)
        queries = search_queries({s: anchors[s] for s in short})
        for s in short:
            q = queries.get(s)
            if not q:
                continue
            for asin in keepa_search(q, 50):
                if len(cands[s]) >= target:
                    break
                if asin.upper() not in cands[s]:
                    add(s, asin, "search", query=q)

    all_asins = {a for c in cands.values() for a in c} | our_asins
    by_asin = feeds_by_asin(cur, list(all_asins))
    con.close()
    added = 0
    for c in (c for cs in cands.values() for c in cs.values()):
        for src, reading in by_asin.get(c["asin"], {}).items():
            if src not in c["feeds"]:
                c["feeds"][src] = reading
                added += 1
    print(f"{added} more Bungee/DataWeave readings found by ASIN", flush=True)
    kp = keepa_products(all_asins, buybox=False)

    # drop our own products from every source: Northwind isn't its own competitor
    dropped, own = 0, []
    for s in skus:
        for asin in list(cands[s]):
            c = cands[s][asin]
            if _own_brand(kp.get(asin)):
                if c.get("ds"):
                    own.append({"sku": s, "title": anchors[s]["title"], "asin": asin,
                                "c_title": kp[asin].get("title") or "", "brand": kp[asin].get("brand") or "",
                                "ds_score": _num(c["ds"].get("gpt_score"))})
                del cands[s][asin]
                dropped += 1
            else:
                c["facts"] = _facts(kp.get(asin), (c.get("ds") or {}).get("match_product_title")
                                    or next((f.get("name") for f in c["feeds"].values()), ""))

    print(f"dropped {dropped} Northwind own-brand listings; scoring "
          f"{sum(len(c) for c in cands.values())} candidates with Claude", flush=True)
    scores = {}
    with cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(score_anchor, anchors[s], list(cands[s].values())): s
                for s in skus if cands[s]}
        for fu in cf.as_completed(futs):
            s = futs[fu]
            try:
                scores[s] = fu.result()
            except Exception as e:
                print(f"  scoring {s} failed: {e}", flush=True)
                scores[s] = {"northwind_units": {}, "by_asin": {}}

    # Buy Box only where it's used: matched competitors that Bungee or
    # DataWeave haven't read in the last FEED_FRESH_DAYS days
    need = set(our_asins)
    for s in skus:
        for asin, c in cands[s].items():
            ds = c.get("ds")
            ai = scores.get(s, {}).get("by_asin", {}).get(asin, {})
            matched = (ds.get("gpt_false_positive_flag", 0) == 0) if ds else bool(ai.get("match"))
            if matched and not _fresh_feed(c):
                need.add(asin)
    print(f"Buy Box from Keepa for {len(need)} matched products without a fresh feed price",
          flush=True)
    kp.update(keepa_products(need, buybox=True))
    return {"anchors": anchors, "sp": sp, "mc": mc, "ours": ours, "cts": cts, "cands": cands,
            "kp": kp, "scores": scores, "own": own, "input": inp}


FEED_FRESH_DAYS = 2


def _fresh_feed(c: dict) -> dict | None:
    """The newest Bungee/DataWeave reading of a candidate, if recent enough to price from."""
    cut = (datetime.datetime.now() - datetime.timedelta(days=FEED_FRESH_DAYS)).strftime("%Y-%m-%d %H:%M")
    best = None
    for src in ("bungee", "dataweave"):
        f = c["feeds"].get(src)
        if f and f.get("price") and f.get("offerdate", "") >= cut:
            if best is None or f["offerdate"] > best["offerdate"]:
                best = {**f, "source": src}
    return best


OWN_BRANDS = re.compile(r"^(northwind\b|north essentials\b|bluecrest\b|"
                        r"worktide\b|cedarline\b|truewrite\b)")


def _own_brand(p: dict | None) -> bool:
    """A Northwind own-brand listing, by Keepa brand ("NORTHWIND" is how it comes) or title."""
    if not p:
        return False
    brand = (p.get("brand") or "").lower()
    title = (p.get("title") or "").lower()
    return bool(OWN_BRANDS.match(brand) or OWN_BRANDS.match(title) or " by northwind" in title)


def _num(v):
    try:
        v = float(v)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _margin(price, cost):
    """Gross margin before Amazon fees, as a %."""
    return round((price - cost) / price * 100, 1) if price and cost else None


_PACK = re.compile(r"\b(?:pack|set|box|case) of (\d+)\b|\b(\d+)\s*[- ]?(?:pack|pk)\b|\b(\d+)\s*/\s*pack\b", re.I)
_MEASURE = re.compile(r"sheet|ream|oz|ounce|lb|pound|gram|ml|lit|fl", re.I)


def title_pack(title: str) -> int | None:
    """The pack count a listing's title states ("4 Pack", "Pack of 4", "4/Pack"), when it states
    one clearly. Keepa's unit count said 1 for the SUNEE "4 Pack" binders (the pricing lead, 2026-11-13)."""
    found = {int(next(g for g in m.groups() if g)) for m in _PACK.finditer(title or "")}
    found.discard(1)
    return found.pop() if len(found) == 1 else None


# a value the listing doesn't state is not a different value
_UNSTATED = re.compile(r"not (explicitly )?(stated|mentioned|listed|specified)|implied|unknown|unspecified|"
                       r"no .{0,30} mentioned", re.I)


def _counts_conflict(x: str, cls: str) -> bool:
    """A must-match conflict that really is one. Never: pack size; color, except white vs
    colored paper (blue vs canary is the same paper at the same price); brightness, which the
    method scores as a near match (92 vs 96 is 77-79, still usable); a value the listing
    doesn't state."""
    if QTY_ATTR.search(x) or re.search(r"brightness", x, re.I) or _UNSTATED.search(x):
        return False
    if COLOR_ATTR.search(x):
        return _color_counts(cls) and "white" in x.lower()
    return True


def rows_for_review(g: dict) -> tuple[list[dict], list[dict]]:
    detail, summary = [], []
    calls = load_calls()
    for s, a in sorted(g["anchors"].items(), key=lambda x: (x[1]["class"] or "", x[0])):
        sp = g["sp"].get(s, {})
        mc = g["mc"].get(s, {})
        lst = g["ours"].get(s) or {}
        sc = g["scores"].get(s, {"northwind_units": {}, "by_asin": {}})
        su = sc.get("northwind_units") or {}
        s_units, s_unit = _num(su.get("value")), (su.get("unit") or "").lower()
        if mc.get("price"):
            s_price, s_price_src = mc["price"], "ProductHub (Northwind.com)"
        elif sp.get("price"):
            s_price, s_price_src = sp["price"], "Product master"
        elif lst.get("price"):
            s_price, s_price_src = float(lst["price"]), "Our Amazon offer"
        else:
            s_price, s_price_src = None, ""
        conflict = ""
        if mc.get("price") and sp.get("price") and abs(mc["price"] - sp["price"]) > 0.005:
            conflict = f"ProductHub ${mc['price']:.2f} vs product master ${sp['price']:.2f}"
        producthub_uom = (f"{mc['uom']} of {mc['uom_qty']:g}" if mc.get("uom") and mc.get("uom_qty")
                      else mc.get("uom") or "")
        s_pu = s_price / s_units if s_price and s_units else None
        rows = []
        for asin, c in g["cands"][s].items():
            k = prices(g["kp"].get(asin))
            ai = sc["by_asin"].get(asin, {})
            ds = c.get("ds") or {}
            b = c["feeds"].get("bungee") or {}
            dw = c["feeds"].get("dataweave") or {}
            cu = ai.get("units") or {}
            c_units, c_unit = _num(cu.get("value")), (cu.get("unit") or "").lower()
            c_title = k.get("title") or c["facts"].get("title") or ""
            checks = []
            tp = title_pack(c_title)
            if tp and c_units == 1 and not _MEASURE.search(c_unit or s_unit):
                c_units, c_unit = float(tp), c_unit or s_unit
                checks.append(f"pack of {tp} taken from the title (Amazon's data says 1)")
            fresh = _fresh_feed(c)
            if k.get("buy_box"):
                price, price_src = k["buy_box"], "Keepa Buy Box"
            elif fresh:
                price, price_src = fresh["price"], f"{SOURCE_LABEL[fresh['source']]} {fresh['offerdate'][:10]}"
            elif k.get("lowest_new"):
                price, price_src = k["lowest_new"], "Keepa lowest new"
            else:
                price, price_src = b.get("price") or dw.get("price"), "old feed reading"
            if not price:
                price_src = ""
            same = bool(s_units and c_units and c_unit == s_unit)
            pu = price / c_units if price and c_units else None
            ds_match = (ds.get("gpt_false_positive_flag", 0) == 0) if ds else None
            ai_match = bool(ai.get("match")) if ai else None
            conflicts = [x for x in ai.get("rank5_conflicts") or [] if _counts_conflict(x, a["class"])]
            found = ((sc.get("verify") or {}).get("by_asin") or {}).get(asin)
            if found and _counts_conflict(found, a["class"]) and found not in conflicts:
                conflicts.append(found)
            if conflicts and ai_match:
                ai_match = False
                checks.append("the AI noted a must-match conflict but said match; changed to no match")
            match = False if conflicts else (ds_match if ds else bool(ai_match))
            if conflicts and ds_match:
                checks.append("the existing file says match, but a must-match attribute differs")
            auto_match = match
            call = calls.get(s, {}).get(asin)
            if call:
                match = call["use"] == "Yes"
            why = ai.get("rationale") or ""
            if ds:
                why = f"AI: {why}  |  Existing match file: {ds.get('gpt_rationale') or ''}"
            r = {
                "sku": s, "title": a["title"], "class": a["class"], "s_price": s_price,
                "s_price_src": s_price_src, "producthub_uom": producthub_uom,
                "s_units": s_units, "s_unit": s_unit, "s_pu": s_pu,
                "our_asin": lst.get("asin"), "our_status": lst.get("status"),
                "asin": asin, "c_title": c_title,
                "brand": k.get("brand") or "", "sources": c["sources"],
                "source": " + ".join(SOURCE_LABEL[x] for x in c["sources"]),
                "feed_match": b.get("match_type") or dw.get("match_type") or "",
                "match": match, "auto_match": auto_match, "call": call, "checks": checks,
                "ds_score": ds.get("gpt_score"),
                "ai_score": ai.get("score"), "ai_match": ai_match,
                "disagree": ds_match is not None and ai_match is not None and ds_match != ai_match,
                "conflicts": "; ".join(conflicts),
                "differences": ai.get("differences") or "",
                "rationale": why,
                "k": k, "price": price, "price_src": price_src, "bungee": b, "dataweave": dw,
                "c_units": c_units, "c_unit": c_unit, "pu": pu, "same_unit": same,
                "gap": round((s_pu - pu) / pu * 100, 1) if same and s_pu and pu else None,
                "query": c.get("query") or "",
            }
            rows.append(r)
        rows.sort(key=lambda r: (not r["match"], -(r["ds_score"] or r["ai_score"] or 0)))
        detail += rows
        good = [r for r in rows if r["match"] and r["same_unit"] and r["pu"]]
        pus = [r["pu"] for r in good]
        med = statistics.median(pus) if pus else None
        summary.append({
            "sku": s, "title": a["title"], "class": a["class"], "s_price": s_price,
            "s_price_src": s_price_src, "price_conflict": conflict,
            "s_units": s_units, "s_unit": s_unit, "s_pu": s_pu,
            "our_asin": lst.get("asin"), "our_status": lst.get("status"),
            "n": len(rows), "n_match": sum(r["match"] for r in rows), "n_good": len(good),
            "brands": ", ".join(sorted({r["brand"] for r in good if r["brand"]})),
            "med": med, "min": min(pus) if pus else None, "max": max(pus) if pus else None,
            "gap": round((s_pu - med) / med * 100, 1) if s_pu and med else None,
            "bench": med * s_units if med and s_units else None,
            "cost": mc.get("cost"),
            "cts": (g.get("cts") or {}).get(s),
            "margin": _margin(s_price, mc.get("cost")),
            "bench_margin": _margin(med * s_units if med and s_units else None, mc.get("cost")),
            "low_margin": _margin(min(pus) * s_units if pus and s_units else None, mc.get("cost")),
        })
    return detail, summary


def _coupon_text(r) -> str:
    """Keepa's [one-time, Subscribe & Save] coupon: negative = % off, positive = cents off."""
    def one(v, label):
        v = int(float(v))
        return "" if not v else f"{-v}% off{label}" if v < 0 else f"${v / 100:.2f} off{label}"
    k = r["k"].get("coupon") or ""
    parts = [x.strip() for x in k.split(",")] if k else []
    out = [s for s in (one(parts[0], "") if parts else "",
                       one(parts[1], " with Subscribe & Save") if len(parts) > 1 else "") if s]
    if not out and r["bungee"].get("coupon"):
        out = [f"${float(r['bungee']['coupon']):.2f} off (Bungee)"]
    return "; ".join(out)


M, U, P = '"$"#,##0.00', '"$"#,##0.0000', '0.0"%"'


def _review_cols():
    """(header, width, number format, value) for each Review column."""
    ai_word = {True: "match", False: "no match"}
    return [  # header, width, number format, value
        ("Use for benchmark? (Yes / No)", 12, None, lambda r: None),
        ("If no, why", 18, None, lambda r: None),
        ("Reviewer notes", 24, None, lambda r: None),
        ("Northwind SKU", 10, None, lambda r: r["sku"]),
        ("Northwind product", 40, None, lambda r: r["title"]),
        ("Class", 18, None, lambda r: r["class"]),
        ("Northwind price", 9, M, lambda r: r["s_price"]),
        ("Northwind units", 8, None, lambda r: r["s_units"]),
        ("Unit", 7, None, lambda r: r["s_unit"]),
        ("ProductHub unit of measure", 12, None, lambda r: r["producthub_uom"]),
        ("Northwind price per unit", 10, U, lambda r: r["s_pu"]),
        ("Competitor ASIN (opens Amazon)", 12, None, lambda r: r["asin"]),
        ("Competitor title", 45, None, lambda r: r["c_title"]),
        ("Brand", 14, None, lambda r: r["brand"]),
        ("Competitor found by", 14, None, lambda r: r["source"]),
        ("Feed's own match type (Bungee/DataWeave)", 11, None, lambda r: (r["feed_match"] or "").lower()),
        ("Existing match file score", 8, None, lambda r: r["ds_score"]),
        ("AI score", 7, None, lambda r: r["ai_score"]),
        ("AI verdict", 8, None, lambda r: ai_word.get(r["ai_match"], "")),
        ("Check: existing match file and AI disagree", 11, None, lambda r: "CHECK" if r["disagree"] else ""),
        ("Must-match (rank 5) attribute conflicts", 26, None, lambda r: r["conflicts"]),
        ("Other differences", 30, None, lambda r: r["differences"]),
        ("Why (AI, then existing match file)", 60, None, lambda r: r["rationale"]),
        ("Competitor price used", 9, M, lambda r: r["price"]),
        ("Competitor price from", 16, None, lambda r: r["price_src"]),
        ("Competitor units", 9, None, lambda r: r["c_units"]),
        ("Competitor price per unit", 10, U, lambda r: r["pu"]),
        ("Northwind vs this competitor, per unit (+ = we cost more)", 11, P, lambda r: r["gap"]),
        ("Keepa: Buy Box now (incl. shipping)", 10, M, lambda r: r["k"].get("buy_box")),
        ("Keepa: Buy Box held by", 11, None,
         lambda r: r["k"].get("buy_box_holder") if r["k"].get("found") else "not in Keepa"),
        ("Keepa: price when sold by Amazon", 9, M, lambda r: r["k"].get("amazon_price")),
        ("Keepa: lowest new", 9, M, lambda r: r["k"].get("lowest_new")),
        ("Keepa: list price (Amazon's strikethrough \"List\")", 10, M, lambda r: r["k"].get("list_price")),
        ("Keepa: 30-day avg", 9, M, lambda r: r["k"].get("avg30")),
        ("Keepa: 90-day avg", 9, M, lambda r: r["k"].get("avg90")),
        ("Keepa: 90-day low", 9, M, lambda r: r["k"].get("low90")),
        ("Keepa: 90-day high", 9, M, lambda r: r["k"].get("high90")),
        ("Coupon (not taken off)", 14, None, lambda r: _coupon_text(r)),
        ("Keepa last checked", 15, None, lambda r: r["k"].get("keepa_checked")),
        ("Bungee price", 9, M, lambda r: r["bungee"].get("price")),
        ("Bungee Subscribe & Save", 9, M, lambda r: r["bungee"].get("subscription_price")),
        ("Bungee read on", 15, None, lambda r: r["bungee"].get("offerdate")),
        ("DataWeave price", 9, M, lambda r: r["dataweave"].get("price")),
        ("DataWeave promo", 12, None,
         lambda r: (r["dataweave"].get("promo_name") or "").strip("[]").replace("'", "")),
        ("DataWeave read on", 15, None, lambda r: r["dataweave"].get("offerdate")),
        ("Keepa: sellers with a new offer", 8, None, lambda r: r["k"].get("sellers") if (r["k"].get("sellers") or -1) >= 0 else None),
        ("Keepa: bought last month (Amazon's estimate)", 9, None, lambda r: r["k"].get("monthly_sold")),
    ]


def write(detail, summary, path: Path, base=None, review_title="Review", intro=()) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = base or Workbook()
    bold = Font(bold=True)
    head_fill = PatternFill("solid", fgColor="DDE4EE")
    you_fill = PatternFill("solid", fgColor="FFF2CC")
    no_fill = PatternFill("solid", fgColor="F2F2F2")
    top = Border(top=Side(style="medium", color="7F7F7F"))

    def setup(ws, header, widths, fmt):
        ws.append(header)
        for c in ws[1]:
            c.font, c.fill = bold, head_fill
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[1].height = 45
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        return lambda: [setattr(c, "number_format", fmt[c.column])
                        for row in ws.iter_rows(min_row=2) for c in row if c.column in fmt]

    # --- Review: one row per Northwind SKU x competitor
    if base is None:
        ws = wb.active
        ws.title = "Review"
    else:
        ws = wb.create_sheet(review_title)
    cols = _review_cols()
    head = [c[0] for c in cols]
    col_of = {h: n for n, h in enumerate(head, 1)}
    apply = setup(ws, head, [c[1] for c in cols],
                  {n: c[2] for n, c in enumerate(cols, 1) if c[2]})
    prev = None
    for r in detail:
        ws.append([c[3](r) for c in cols])
        row = ws.max_row
        for col in (1, 2, 3):
            ws.cell(row, col).fill = you_fill
        if not r["match"] and not r["ai_match"]:
            for col in range(4, len(head) + 1):
                ws.cell(row, col).fill = no_fill
        if r["disagree"]:
            ws.cell(row, col_of["Check: existing match file and AI disagree"]).fill = you_fill
        if prev is not None and r["sku"] != prev:
            for col in range(1, len(head) + 1):
                ws.cell(row, col).border = top
        ws.cell(row, col_of["Competitor ASIN (opens Amazon)"]).hyperlink = f"https://www.amazon.com/dp/{r['asin']}"
        prev = r["sku"]
    apply()
    n = ws.max_row
    dv = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
    dv2 = DataValidation(type="list", allow_blank=True, formula1='"Different product,'
                         'Different size or capacity,Different attribute (color/material/type),'
                         'Not a credible listing,Bundle or variety mismatch,Other"')
    ws.add_data_validation(dv)
    ws.add_data_validation(dv2)
    dv.add(f"A2:A{n}")
    dv2.add(f"B2:B{n}")
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = ws.dimensions

    # --- Summary: one row per Northwind SKU
    ws = wb.create_sheet("By Northwind SKU")
    head = ["Northwind SKU", "Northwind product", "Class", "Northwind price", "Northwind price from",
            "Northwind units", "Unit", "Northwind price per unit", "Our Amazon ASIN", "Our Amazon status",
            "Competitors found", "Matched (existing match file, else AI)", "Usable benchmarks (matched, same unit, priced)",
            "Their brands", "Median per unit", "Lowest per unit", "Highest per unit",
            "Northwind vs median, per unit (+ = we cost more)", "Benchmark price for our pack (median per unit x our units)",
            "PO cost (ProductHub)", "Margin at Northwind price", "Margin at benchmark price",
            "Margin at lowest competitor price", "Note"]
    widths = [10, 45, 20, 9, 14, 8, 7, 10, 12, 12, 9, 9, 10, 40, 10, 10, 10, 9, 11,
              10, 9, 9, 9, 40]
    fmt = {4: M, 8: U, 15: U, 16: U, 17: U, 18: P, 19: M, 20: M, 21: P, 22: P, 23: P}
    apply = setup(ws, head, widths, fmt)
    for s in summary:
        note = []
        if s["n_good"] < 3:
            note.append(f"only {s['n_good']} usable benchmark(s); the team wants 3-5")
        if not s["s_units"]:
            note.append("Northwind unit count unknown")
        if s.get("price_conflict"):
            note.append(s["price_conflict"])
        if s["s_price_src"] == "Our Amazon offer" and s.get("cost"):
            note.append("margin uses our Amazon offer price; check it is the same pack as the ProductHub cost")
        if s.get("bench_margin") is not None and s["bench_margin"] < 0:
            note.append("benchmark price is below PO cost")
        ws.append([s["sku"], s["title"], s["class"], s["s_price"], s["s_price_src"],
                   s["s_units"], s["s_unit"],
                   s["s_pu"], s["our_asin"], s["our_status"], s["n"], s["n_match"],
                   s["n_good"], s["brands"], s["med"], s["min"], s["max"], s["gap"],
                   s["bench"], s.get("cost"), s.get("margin"), s.get("bench_margin"),
                   s.get("low_margin"), "; ".join(note)])
    apply()
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions

    ws = wb.create_sheet("Read me")
    for line in [
        "Amazon price benchmark: review copy, built " + datetime.date.today().isoformat(),
        "",
        *intro,
        "REVIEW TAB: one row per Northwind SKU and competing Amazon product, best match first.",
        "Please fill the three yellow columns: Use for benchmark? (Yes/No), why not, and notes.",
        "Gray rows: neither the existing match file nor the AI calls it a match; kept so you can overrule.",
        "CHECK: the existing match file called it a match and the AI didn't, or the other way round.",
        "These are the rows most worth your eye.",
        "",
        "Competitor found by (where the competitor came from, not its price): Existing match file = the matches in the existing match file; Bungee and DataWeave = the",
        "daily competitor price feeds Northwind already buys; New (Keepa search) = products found",
        "by searching Amazon (via Keepa) for SKUs that had fewer than 8 candidates.",
        "Score in the existing match file: the gpt_score from the existing match file. AI score: Claude's, on every row, using",
        "the same method and the existing match file's attribute ranks (rank 5 must match; pack size never counts).",
        "The benchmark (By Northwind SKU tab) uses the existing match file's verdict where there is one,",
        "otherwise the AI's. Your Yes/No overrides both.",
        "",
        "Prices are from Keepa (an Amazon price tracker) and are current as of 'Keepa last checked'.",
        "Buy Box now includes shipping. Coupons are shown separately and not taken off any price.",
        "Competitor price used (for price per unit): Keepa's Buy Box where it was read; otherwise a",
        "Bungee/DataWeave reading from the last 2 days; otherwise Keepa's lowest new price.",
        "To save Keepa tokens the Buy Box is read only for matched products without a fresh",
        "feed reading, so unmatched (gray) rows may show no Buy Box.",
        "30/90-day averages and the 90-day low/high are the Buy Box price over that window.",
        "Bungee columns are Bungee's own reading of the same listing, with its date.",
        "",
        "Our Amazon status: BUYABLE = live and for sale; DISCOVERABLE = listed but not buyable.",
        "Northwind price: the Northwind.com price in ProductHub; if ProductHub has none, the regular price in",
        "the product master (Snowflake); if neither, our own Amazon offer price. 'Northwind price from'",
        "says which. The By Northwind SKU tab notes any SKU where ProductHub and Snowflake disagree.",
        "Bungee and DataWeave prices are shown for every competitor either feed tracks, even when",
        "the feed matched it to a different Northwind SKU (it is the same Amazon listing).",
        "Units: the total a shopper pays for, in the same unit on both sides (sheets, count,",
        "fluid ounces, ounces), read from each listing by Claude. Price per unit compares them.",
        "Northwind vs this competitor: positive % = Northwind costs more per unit; negative = cheaper.",
        "",
        "BY NORTHWIND SKU TAB: median, lowest and highest price per unit over the matched,",
        "comparable competitors, and what the median would mean for our pack size.",
        "PO cost is ProductHub's purchase-order cost for the same selling unit as the Northwind price.",
        "Margins are gross: (price - PO cost) / price, BEFORE Amazon referral and FBA fees",
        "(referral is about 15% in office products), so the margin left on Amazon is lower.",
        "Margin at benchmark / lowest: the margin if we priced our pack at the competitor",
        "median / lowest price per unit. Cost data is confidential; share this copy internally only.",
    ]:
        ws.append([line])
    ws["A1"].font = Font(bold=True, size=13)
    ws.column_dimensions["A"].width = 110

    wb.move_sheet("Read me", offset=-(len(wb.sheetnames) - 1))
    if base is not None and "Sheet1" in wb.sheetnames:  # their coverage scratch tab goes last
        wb.move_sheet("Sheet1", offset=len(wb.sheetnames) - 1 - wb.sheetnames.index("Sheet1"))
    wb.active = 0  # open on the Read me sheet
    OUT_DIR.mkdir(exist_ok=True)
    wb.save(path)
    return path


GROCERY = {"Candy", "Coffee", "Coffee Condiments", "KCups & Pods", "Water"}
MIN_MARGIN = {"Own brand": 0.25, "National brand": 0.10}  # suggested defaults, editable in the sheet


def _fee(cls: str, price) -> float:
    """Amazon referral fee: 8% for grocery at $15 or less, else 15% (office, home, grocery over $15)."""
    return 0.08 if cls in GROCERY and price and price <= 15 else 0.15


def write_pricing(detail, summary, own, path: Path, unpriced: list[dict] | None = None) -> Path:
    """The workbook for the pricing team: Suggested price (one row per SKU, with editable cost
    inputs and formulas), Competitors (one row per SKU x competitor, to review, with every price we have)."""
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter as L_
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.worksheet.formula import ArrayFormula

    wb = Workbook()
    bold = Font(bold=True)
    head_fill = PatternFill("solid", fgColor="DDE4EE")
    you_fill = PatternFill("solid", fgColor="FFF2CC")
    calc_fill = PatternFill("solid", fgColor="E2EFDA")
    no_fill = PatternFill("solid", fgColor="F2F2F2")
    top = Border(top=Side(style="medium", color="7F7F7F"))
    PCT, PCT1 = "0%", "0.0%"

    def sheet(ws, cols):
        """cols: (header, width, number format, note). Returns {header: column letter}."""
        for i, (h, w, _, note) in enumerate(cols, 1):
            c = ws.cell(1, i, h)
            c.font, c.fill = bold, head_fill
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.column_dimensions[L_(i)].width = w
            if note:
                c.comment = Comment(note, "Price benchmark", width=320, height=140)
        ws.row_dimensions[1].height = 48
        return {h: L_(i) for i, (h, *_) in enumerate(cols, 1)}

    def put(ws, row, col_of, cols, values):
        for (h, _, fmt, _), v in zip(cols, values):
            c = ws[f"{col_of[h]}{row}"]
            c.value = v
            if fmt:
                c.number_format = fmt

    # --- Competitors' columns and rows first: the Suggested price numbers are formulas over them
    ai_word = {True: "match", False: "no match"}
    cm_cols = [
        ("Use as benchmark? (Yes / No)", 11, None, "Your call. Overrides both the existing match file and the AI, "
         "and is kept for the next run (bring the file back on the app's Price benchmark page). "
         "Filled in where someone already decided."),
        ("If no, why", 18, None, None),
        ("Notes", 22, None, None),
        ("Counts in benchmark", 10, None, "Yes when it is used on the Suggested price tab: matched (or you said "
         "Yes) and it has a price per unit in our unit. Recalculates when you change column A or the units."),
        ("Northwind SKU", 10, None, None),
        ("Northwind product", 36, None, None),
        ("Competitor ASIN", 12, None, "Click to open the Amazon page."),
        ("Competitor product", 42, None, None),
        ("Brand", 13, None, None),
        ("Found by", 13, None, "Existing match file; Bungee or DataWeave (the daily Amazon price feeds Northwind buys); or Keepa search (we searched Amazon for more)."),
        ("Existing match file score", 9, None, "The gpt_score in the existing match file (77 to 95)."),
        ("AI verdict", 9, None, "Claude's independent check, using the class's attribute rules. Color never counts as a mismatch. Hover a cell for its reasoning."),
        ("CHECK", 26, None, "Why this row is worth a look first: the existing file and the AI disagree, the verdict was "
         "changed because a must-match attribute differs, or the pack count came from the title."),
        ("Key differences", 34, None, "Must-match conflicts first, then other differences. Pack size never counts: prices are compared per unit."),
        ("Competitor units", 9, None, "EDIT ME if wrong. Units in their pack, in our unit (next column). Blank when "
         "we couldn't work it out in our unit. The price per unit and the Suggested price tab recalculate."),
        ("Unit", 7, None, None),
        ("Competitor price", 9, M, "The Buy Box from Keepa, else a Bungee/DataWeave reading from the last 2 days, else Keepa's lowest new price. Every price we have is in the columns to the right (Keepa, Bungee, DataWeave)."),
        ("Price from", 14, None, None),
        ("Competitor price per unit", 10, U, None),
        ("Northwind price per unit", 10, U, "From the Suggested price tab."),
        ("Northwind vs competitor (+ = we cost more)", 10, PCT1, None),
    ]
    # Every price we have for the competitor, to the right of the review columns (was its own
    # 'Price details' tab; merged 2026-11-20 so one row has the match and all its prices).
    PD = ["Keepa: Buy Box now (incl. shipping)", "Keepa: Buy Box held by",
          "Keepa: price when sold by Amazon", "Keepa: lowest new",
          "Keepa: list price (Amazon's strikethrough \"List\")", "Keepa: 30-day avg",
          "Keepa: 90-day avg", "Keepa: 90-day low", "Keepa: 90-day high",
          "Coupon (not taken off)", "Keepa last checked", "Bungee price",
          "Bungee Subscribe & Save", "Bungee read on", "DataWeave price", "DataWeave promo",
          "DataWeave read on", "Keepa: sellers with a new offer",
          "Keepa: bought last month (Amazon's estimate)"]
    pd_by = {h: (w, f, g) for h, w, f, g in _review_cols()}
    pd_notes = {"Keepa: Buy Box now (incl. shipping)": "Keepa (an Amazon price tracker): the Buy Box price now.",
                "Bungee price": "Bungee's own daily reading of the same Amazon listing.",
                "DataWeave price": "DataWeave's own daily reading of the same Amazon listing."}
    cm_cols += [(h, pd_by[h][0], pd_by[h][1], pd_notes.get(h)) for h in PD]
    SP_PU = "G"   # 'Northwind price per unit' on the Suggested price tab (checked when that tab is built)
    CL = {h: L_(i) for i, (h, *_) in enumerate(cm_cols, 1)}
    own_by = {}
    for o in own:
        own_by.setdefault(o["sku"], []).append(o)
    cm_rows = []
    for sku in dict.fromkeys(r["sku"] for r in detail):
        cm_rows += [r for r in detail if r["sku"] == sku] + [dict(o, own=True) for o in own_by.get(sku, [])]
    last = max(len(cm_rows) + 1, 2)
    rng = lambda h: f"Competitors!${CL[h]}$2:${CL[h]}${last}"
    SKU_R, IN_R, PU_R = rng("Northwind SKU"), rng("Counts in benchmark"), rng("Competitor price per unit")

    # --- Suggested price: one row per Northwind SKU
    ws = wb.active
    ws.title = "Suggested price"
    sp_cols = [
        ("Northwind SKU", 10, None, None),
        ("Northwind product", 42, None, None),
        ("Class", 18, None, None),
        ("Northwind price", 9, M, "Northwind.com price in ProductHub; if none, the product master; if none, our Amazon offer (the Caveats say so)."),
        ("Northwind units", 8, None, "Units in our pack, in the same unit as the competitors (sheets, count, fl oz, oz)."),
        ("Unit", 7, None, None),
        ("Northwind price per unit", 10, U, None),
        ("Usable competitors", 9, None, "Rows with 'Counts in benchmark' = Yes on the Competitors tab. The team "
         "wants 3 to 5. This and the lowest/median/highest recalculate when you change a Yes/No there."),
        ("Lowest per unit", 10, U, None),
        ("Median per unit", 10, U, None),
        ("Highest per unit", 10, U, None),
        ("Northwind vs median (+ = we cost more)", 10, PCT1, None),
        ("Fulfillment", 9, None, "How we fulfill this SKU on Amazon, from our buyable offers' fulfillment channel: "
         "Non-SFP (we ship, no Prime), SFP (Seller Fulfilled Prime: we ship with the Prime badge) or FBA "
         "(Amazon ships). We-ship wins over FBA, since the Northwind price is the one we ship at. No buyable "
         "offer: non-SFP. Sets which cost to serve is used."),
        ("Product cost", 9, M, "EDIT ME if wrong. From the marketplace cost table (Snowflake, daily), BEFORE vendor "
         "rebates and promos, which are left out for now. ProductHub's purchase-order cost when the table has none "
         "(Product cost from says which). Confidential."),
        ("Product cost from", 10, None, None),
        ("Rebates and promos (not counted)", 9, M, "Vendor rebates and vendor-funded coupons per unit in the cost "
         "table. NOT taken off the product cost for now (pricing team, 2026-11-17). Taking them off would lower the floor."),
        ("Cost to serve $", 9, M, "EDIT ME if wrong. Distribution plus delivery, less any drop-ship allowance, for the "
         "fulfillment in the Fulfillment column, from the marketplace cost table (Cost to Serve, Confluence EDA). "
         "For FBA, Amazon's fulfillment, inbound and storage fees."),
        ("Amazon fee %", 8, PCT, "EDIT ME. Amazon referral fee: the SKU's rate in the cost table; if none, 15% (office, home), 8% for grocery at $15 or less. Change it and the green columns recalculate."),
        ("Other cost per pack $", 9, M, "EDIT ME. Anything the cost to serve leaves out. Default 0."),
        ("Minimum margin after fees %", 9, PCT, "EDIT ME. Suggested default: 25% for own brands, 10% for national brands (from the brand in the product name). It may differ by category; change it per SKU."),
        ("Floor price", 9, M, "Lowest price that still leaves the minimum margin: (product cost + cost to serve + other cost) / (1 - fee - minimum margin)."),
        ("Suggested price: low", 9, M, "The lowest competitor's price per unit x our units, or the floor if that is higher."),
        ("Suggested price: high", 9, M, "The competitor median per unit x our units, or the floor if that is higher."),
        ("Margin after fees at Northwind price", 10, PCT1, "(price x (1 - fee) - product cost - cost to serve - other cost) / price."),
        ("Margin after fees at suggested low", 10, PCT1, None),
        ("Margin after fees at suggested high", 10, PCT1, None),
        ("Suggestion", 46, None, "Where we stand and what to do, from the columns to the left. Recalculates when you edit the yellow cells."),
        ("Caveats", 34, None, None),
        ("Your notes", 30, None, None),
    ]
    c = sheet(ws, sp_cols)
    assert c["Northwind price per unit"] == SP_PU, "the Competitors tab's INDEX formula points at the wrong column"
    for row, s in enumerate(summary, 2):
        brand = "Own brand" if OWN_BRANDS.match((s["title"] or "").lower()) else "National brand"
        units = s["s_units"]
        caveat = []
        if not units:
            caveat.append("our unit count is unknown")
        if s["s_price_src"] == "Our Amazon offer":
            caveat.append("price is our Amazon offer; check it is the same pack as the product cost")
        if s.get("price_conflict"):
            caveat.append(s["price_conflict"])
        ct = s.get("cts") or {}
        po = s.get("cost")
        pcost = ct.get("product_cost") or po
        pcost_from = ("Cost table" if ct.get("product_cost") else "ProductHub PO cost" if po else "")
        if not ct:
            caveat.append("no live, eligible row in the marketplace cost table: no cost to serve, so the floor is too low")
        caveat += ct.get("notes") or []
        if ct.get("product_cost") and po and abs(ct["product_cost"] - po) / po > CTS_DIFF:
            caveat.append(f"ProductHub PO cost ${po:,.2f} vs cost table ${ct['product_cost']:,.2f} "
                          f"({(ct['product_cost'] - po) / po:+.0%}); check which is current")
        r = row
        E_, O_, P_, Q_, R_, S_, T_, U_ = (f"{c[h]}{r}" for h in (
            "Northwind price", "Product cost", "Amazon fee %", "Other cost per pack $",
            "Minimum margin after fees %", "Floor price", "Suggested price: low", "Suggested price: high"))
        V_ = f"{c['Cost to serve $']}{r}"
        G_, K_, L2 = (f"{c[h]}{r}" for h in ("Northwind units", "Lowest per unit", "Median per unit"))
        A_, I_, J_ = (f"{c[h]}{r}" for h in ("Northwind SKU", "Northwind price per unit", "Usable competitors"))
        pu = f'=IF(OR({E_}="",{G_}=""),"",{E_}/{G_})'
        n_use = f'=COUNTIFS({SKU_R},{A_},{IN_R},"Yes")'
        lo = f'=IF({J_}=0,"",_xlfn.MINIFS({PU_R},{SKU_R},{A_},{IN_R},"Yes"))'
        hi = f'=IF({J_}=0,"",_xlfn.MAXIFS({PU_R},{SKU_R},{A_},{IN_R},"Yes"))'
        med = ArrayFormula(L2, f'=IF({J_}=0,"",MEDIAN(IF(({SKU_R}={A_})*({IN_R}="Yes"),{PU_R})))')
        gap = f'=IF(OR({I_}="",{L2}=""),"",{I_}/{L2}-1)'
        floor = f'=IF({O_}="","",({O_}+N({V_})+{Q_})/(1-{P_}-{R_}))'
        low = f'=IF(OR({K_}="",{G_}=""),"",MAX({K_}*{G_},N({S_})))'
        high = f'=IF(OR({L2}="",{G_}=""),"",MAX({L2}*{G_},N({S_})))'
        mg = lambda pr: f'=IF(OR({pr}="",{O_}=""),"",({pr}*(1-{P_})-{O_}-N({V_})-{Q_})/{pr})'
        sug = (f'=IF(OR({T_}="",{U_}=""),"Not enough comparable competitors to suggest a price",'
               f'IF(AND({S_}<>"",{S_}>={L2}*{G_}),"The competitor median is below our floor: hold at "&TEXT({S_},"$0.00")&" or don\'t chase it",'
               f'IF({E_}>{U_},"Above the range: we cost "&TEXT({E_}/{U_}-1,"0%")&" more than the median. Suggest "&TEXT({T_},"$0.00")&" to "&TEXT({U_},"$0.00"),'
               f'IF({E_}<{T_},"Below the lowest competitor: room to raise to "&TEXT({T_},"$0.00")&" to "&TEXT({U_},"$0.00"),'
               f'"Within the range: hold"))))&IF(AND({J_}>0,{J_}<3)," (only "&{J_}&" competitor"&IF({J_}=1,"","s")&")","")')
        put(ws, r, c, sp_cols, [
            s["sku"], s["title"], s["class"], s["s_price"], units, s["s_unit"],
            pu, n_use, lo, med, hi, gap,
            ct.get("fulfillment") or "", pcost, pcost_from, ct.get("rebates") if ct else None,
            ct.get("cost_to_serve"),
            ct.get("referral_pct") or _fee(s["class"], s["s_price"]), 0, MIN_MARGIN[brand],
            floor, low, high, mg(E_), mg(T_), mg(U_), sug, "; ".join(caveat), None])
        if ct.get("fulfillment_why"):
            ws[f"{c['Fulfillment']}{r}"].comment = Comment(ct["fulfillment_why"], "Price benchmark", width=240, height=60)
        for h in ("Product cost", "Cost to serve $", "Amazon fee %", "Other cost per pack $",
                  "Minimum margin after fees %", "Your notes"):
            ws[f"{c[h]}{r}"].fill = you_fill
        for h in ("Floor price", "Suggested price: low", "Suggested price: high",
                  "Margin after fees at Northwind price", "Margin after fees at suggested low",
                  "Margin after fees at suggested high", "Suggestion"):
            ws[f"{c[h]}{r}"].fill = calc_fill
        ws[f"{c['Suggestion']}{r}"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions

    # --- Competitors: one row per Northwind SKU x competitor
    ws = wb.create_sheet("Competitors")
    c = sheet(ws, cm_cols)
    prev = None
    for row, r in enumerate(cm_rows, 2):
        if r.get("own"):
            put(ws, row, c, cm_cols, [None, None, None, "No", r["sku"], r["title"], r["asin"], r["c_title"],
                                      r["brand"], SOURCE_LABEL["ds"], r["ds_score"],
                                      "Our own listing (excluded)"])
            for i in range(4, len(cm_cols) + 1):
                ws.cell(row, i).fill = no_fill
        else:
            A_, P_, U_, S_ = (f"{c[h]}{row}" for h in ("Use as benchmark? (Yes / No)", "Competitor price",
                                                        "Competitor units", "Competitor price per unit"))
            counts = (f'=IF(OR({A_}="No",{S_}=""),"No",IF({A_}="Yes","Yes",'
                      f'"{"Yes" if r["auto_match"] else "No"}"))')
            ours = (f'=IFERROR(INDEX(\'Suggested price\'!${SP_PU}:${SP_PU},MATCH({c["Northwind SKU"]}{row},'
                    f'\'Suggested price\'!$A:$A,0)),"")')
            gap = f'=IF(OR({c["Northwind price per unit"]}{row}="",{S_}=""),"",{c["Northwind price per unit"]}{row}/{S_}-1)'
            diff = "; ".join(x for x in (r["conflicts"], r["differences"]) if x)
            check = ["the existing file and the AI disagree"] if r["disagree"] else []
            check += [x for x in r.get("checks") or [] if x not in check]
            call = r.get("call") or {}
            put(ws, row, c, cm_cols, [
                call.get("use"), call.get("why") or None, call.get("notes") or None, counts,
                r["sku"], r["title"], r["asin"], r["c_title"], r["brand"],
                r["source"], r["ds_score"], ai_word.get(r["ai_match"], ""),
                "; ".join(check) or None, diff,
                r["c_units"] if r["same_unit"] or (r["c_units"] and not r["s_units"]) else None,
                r["s_unit"] or r["c_unit"] or None,
                r["price"], r["price_src"], f'=IF(OR({P_}="",{U_}="",{U_}=0),"",{P_}/{U_})', ours, gap])
            if r["rationale"]:
                ws[f"{c['AI verdict']}{row}"].comment = Comment(r["rationale"][:1500], "AI", width=420, height=200)
            if call:
                ws[f"{c['Use as benchmark? (Yes / No)']}{row}"].comment = Comment(
                    f"From {call.get('from', 'an earlier review')}, {call.get('date', '')}", "Reviewer", width=240, height=60)
            if not r["auto_match"] and not r["ai_match"]:
                for i in range(5, len(cm_cols) + 1):
                    ws.cell(row, i).fill = no_fill
            if check:
                ws[f"{c['CHECK']}{row}"].fill = you_fill
            ws[f"{c['Competitor units']}{row}"].fill = you_fill
            ws[f"{c['CHECK']}{row}"].alignment = Alignment(wrap_text=True, vertical="top")
        for h in PD:
            try:
                v = pd_by[h][2](r)
            except Exception:
                v = None
            if v not in (None, ""):
                cell = ws[f"{c[h]}{row}"]
                cell.value = v
                if pd_by[h][1]:
                    cell.number_format = pd_by[h][1]
        for i in (1, 2, 3):
            ws.cell(row, i).fill = you_fill
        ws[f"{c['Competitor ASIN']}{row}"].hyperlink = f"https://www.amazon.com/dp/{r['asin']}"
        if prev is not None and r["sku"] != prev:
            for i in range(1, len(cm_cols) + 1):
                ws.cell(row, i).border = top
        prev = r["sku"]
    n = ws.max_row
    dv = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
    dv2 = DataValidation(type="list", allow_blank=True, formula1='"Different product,'
                         'Different size or capacity,Different attribute (material/type),'
                         'Color matters for this SKU,Not a credible listing,Bundle or variety mismatch,Other"')
    ws.add_data_validation(dv)
    ws.add_data_validation(dv2)
    dv.add(f"A2:A{n}")
    dv2.add(f"B2:B{n}")
    ws.freeze_panes = "G2"
    ws.auto_filter.ref = ws.dimensions

    # --- Matching rules: what must match, per class
    ws = wb.create_sheet("Matching rules")
    mr_cols = [
        ("Class", 26, None, None),
        ("Attribute", 30, None, None),
        ("Rank (5 = must match)", 9, None, "5 = must match; 4 and 3 = matters; 2 = minor. Only the rules "
         "that count are listed: color (except for paper), pack size and rank 0-1 are ignored."),
        ("Exact value needed", 9, None, None),
        ("Rules from", 18, None, "Existing match file; drafted by Claude (please check); or edited on the app's "
         "Price benchmark page. Tell us what to change and the next run re-scores that class."),
        ("SKUs in this file", 8, None, None),
    ]
    c = sheet(ws, mr_cols)
    lib = load_rules()
    per = {}
    for s in summary:
        per[s["class"] or "(no class)"] = per.get(s["class"] or "(no class)", 0) + 1
    row = 2
    for cls in sorted(per):
        e = lib.get(cls) or {}
        items = sorted(((k, v) for k, v in (e.get("rules") or {}).items()  # only rules that count
                        if (v.get("rank") or 0) >= 2 and (_color_counts(cls) or not COLOR_ATTR.search(k))),
                       key=lambda kv: -(kv[1].get("rank") or 0))
        for i, (attr, v) in enumerate(items or [("(no rules)", {})]):
            put(ws, row, c, mr_cols, [cls, attr, v.get("rank"),
                                      "yes" if v.get("threshold") == "==" else "",
                                      e.get("source", ""), per[cls]])
            if e.get("source") == "drafted by Claude":
                ws[f"{c['Rules from']}{row}"].fill = you_fill
            if i == 0 and row > 2:
                for col in range(1, len(mr_cols) + 1):
                    ws.cell(row, col).border = top
            row += 1
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions

    if unpriced:
        ws = wb.create_sheet("Listings with a price alert")
        up_cols = [
            ("Seller SKU", 16, None, None), ("Northwind SKU", 10, None, None), ("ASIN", 12, None, None),
            ("Product", 40, None, None), ("Brand", 14, None, None),
            ("Own brand", 7, None, "Yes for our own brands (product master, else the brand in the name). Own brands are listed first."),
            ("Fulfillment", 8, None, "The repricer's fulfillment mode: DS = drop ship (the vendor ships), FBM = we ship."),
            ("Alert", 34, None, "Today's listing alert (the same seller SKU is on listing ops' alert sheet, without "
             "floors or costs). 13043 = sent at $0.00."),
            ("Our price", 9, M, "Our offer's price on Amazon (landed), from the repricer's record of the Buy Box."),
            ("Target price", 9, M, "What would clear the alert: Amazon's competitive price threshold, or the Buy Box "
             "price (a cent under it when a Prime offer wins at the same price). Blank for $0.00 listings: "
             "see Suggested price."),
            ("Target from", 18, None, None),
            ("Floor allows it?", 14, None, "Yes when the target is at or above our minimum price (floor or MAP). n/a: we are already at or below the target, so price is not the cause. No: "
             "moving to it would sell below the floor; a pricing decision."),
            ("What the repricer did", 46, None, "From the repricer's own log (ProductHub pricing engine). "
             "CTS_..._DELIVERY_COST_MISSING: the cost to serve has no delivery cost for this mode, so it "
             "can't work out a landed cost, floor or price. DO_NOT_PUBLISH: it has a price but didn't send it."),
            ("Northwind.com price", 9, M, None), ("MAP", 9, M, "Minimum advertised price, where the brand sets one."),
            ("Product cost", 9, M, "The repricer's product cost. Confidential."),
            ("Vendor rebates", 8, M, "The repricer takes these off the product cost; so does this floor, "
             "to match it (the benchmark tabs leave rebates out)."),
            ("Drop-ship allowance", 8, M, "Taken off the landed cost by the repricer."),
            ("Delivery cost", 9, M, "The repricer's delivery cost when it has one; otherwise an estimate (next column)."),
            ("Delivery cost from", 26, None, "Estimates: the median Amazon drop-ship delivery cost of items in the "
             "same class and weight band, from the cost to serve (checked on 101k items: within 3% at the "
             "median, 86% within 25%). An estimate until the cost to serve has the real figure."),
            ("Referral %", 7, PCT, None), ("Dept floor factor", 7, None, None),
            ("Floor", 9, M, "(product cost - rebates + delivery - drop-ship allowance + referral % x (Buy Box, else "
             "Northwind.com price)) x department floor factor: the repricer's own formula, which this matches "
             "exactly on its 20,000 drop-ship decisions of 2026-11-17."),
            ("Minimum price", 9, M, "The higher of the floor and MAP, as the repricer sets it."),
            ("Ceiling", 9, M, "3 x the floor, the repricer's MULTIPLIER ceiling."),
            ("Range from", 16, None, "repricer = its own numbers; estimate = its formula with the estimated delivery cost."),
            ("Market price on this ASIN", 9, M, "Other sellers on the same ASIN: a Bungee/DataWeave reading from the "
             "last 2 days, else Keepa's Buy Box or lowest new."),
            ("Market price from", 14, None, None),
            ("Suggested price", 9, M, "With a target: the target if the floor allows it, else the minimum. "
             "$0.00 listings: the market price (else the Northwind.com price), kept between the minimum and the ceiling."),
            ("Note", 40, None, None),
        ]
        c = sheet(ws, up_cols)
        keys = ["seller_sku", "item", "asin", "product", "brand", "own", "fulfillment", "alert", "our_price", "target",
                "target_from", "floor_allows", "why", "northwind_price", "map",
                "product_cost", "rebates", "ds_allowance", "delivery", "delivery_from", "referral",
                "dept_floor", "floor", "minimum",
                "ceiling", "range_from", "market", "market_from", "suggested", "note"]
        for row, r in enumerate(sorted(unpriced, key=lambda r: (r.get("own") != "Yes", not r.get("target"),
                                                                 r.get("alert", ""),
                                                                 r["range_from"] != "repricer",
                                                                 r["floor"] is None, r["seller_sku"])), 2):
            put(ws, row, c, up_cols, [r.get(k) for k in keys])
            if r["range_from"].startswith("estimate"):
                for h in ("Delivery cost", "Floor", "Minimum price", "Ceiling", "Suggested price"):
                    ws[f"{c[h]}{row}"].fill = you_fill
            for h in ("Alert", "What the repricer did"):
                ws[f"{c[h]}{row}"].alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions

    ws = wb.create_sheet("Read me", 0)
    for line in [
        "Amazon price benchmark, built " + datetime.date.today().isoformat(),
        "",
        "Suggested price: one row per Northwind SKU. Where we stand against matched competitors (per unit),",
        "   and a suggested price range: lowest competitor to median, never below our floor.",
        "   Yellow cells (product cost, cost to serve, Amazon fee, other cost, minimum margin) are editable: change them and",
        "   the green columns recalculate.",
        "Competitors: one row per competitor. Mark 'Use as benchmark?' Yes or No. Start with the CHECK rows.",
        "   Every price we have for the competitor (Keepa, Bungee, DataWeave) is in the columns to the right.",
        "Matching rules: what must match in each class. Rules marked 'drafted by Claude' need a check.",
        "Listings with a price alert: our Amazon listings with a price problem in today's listing alerts:",
        "   sent at $0.00, above Amazon's price threshold, or Amazon / a cheaper seller holding the Buy Box.",
        "   The target price that would clear it, whether our floor allows it, and the repricer's floor /",
        "   minimum / ceiling (yellow = estimated delivery cost, because the cost to serve has none yet).",
        "   Listing ops sees the same seller SKUs on their alert sheet, without floors or costs.",
        "",
        "Hover a column header for what it means. Color never counts as a mismatch, except for paper.",
        "Costs: product cost (before rebates and promos, which are left out for now) plus cost to serve",
        "   (distribution and delivery for how we fulfill the SKU) from the marketplace cost table in Snowflake,",
        "   refreshed daily. Margins are after the Amazon fee and cost to serve.",
        "Contains product cost, cost to serve and margins: keep within the pricing team.",
        "Applying a price: through ProductHub (a price override, or the floor rules). ProductHub reprices on every",
        "   offer change and overwrites a price changed in Seller Central within minutes.",
    ]:
        ws.append([line])
    ws["A1"].font = Font(bold=True, size=13)
    ws.column_dimensions["A"].width = 100
    wb.active = 0  # open on the Read me sheet
    OUT_DIR.mkdir(exist_ok=True)
    wb.save(path)
    return path


# ---------------------------------------------------------------- listings with no price
# Amazon rejects a $0.00 price (listing issue 13043). The repricer (ProductHub pricing engine,
# decisions in PRICING_LOG) leaves a listing unpriced when the cost to serve has no delivery
# cost for its fulfillment mode (CTS_DS_DELIVERY_COST_MISSING: no landed cost, so no floor,
# ceiling or price), and sometimes has a price but doesn't publish it (DO_NOT_PUBLISH,
# PRICE_UNCHANGED, while Amazon shows $0.00). For each, the range the repricer would set,
# with the missing delivery cost estimated when it has to be.

PRICING_LOG = "MKTPLACE_DEV.LANDING.SC_PRODUCTHUB_PRICING_DATA"
PIM_MASTER = "PRODUCT.PRODUCT_CURATED.PRODUCT_MASTER"
CTS_RAW = "FINANCE.CURATED.HITOUCH_CTS_PREDICTIVE_METRICS_T"
CEILING_MULTIPLIER = 3.0   # the repricer's MULTIPLIER ceiling: 3 x the floor (seen 2026-11-17)
WEIGHT_BANDS = [0, 1, 2, 5, 10, 20, 35, 50, 75, 100, 150]
DS_MODEL = CACHE / "ds_delivery_model.json"


def _band(w: float) -> int:
    return max(i for i, b in enumerate(WEIGHT_BANDS) if w >= b)


def ds_delivery_model(cur) -> dict:
    """Median drop-ship delivery cost on Amazon by weight band, and by class + weight band
    (5+ items), from the cost to serve's own predictions. Held-out check 2026-11-17 on
    101k items: class + weight within 3% at the median, 86% within 25%. Cached a week."""
    if DS_MODEL.exists() and time.time() - DS_MODEL.stat().st_mtime < 7 * 86400:
        return json.loads(DS_MODEL.read_text())
    cur.execute(f"""
        with c as (select sku_num, max(predicted_delivery) pd from {CTS_RAW}
                   where latest_load_indicator = 'Y' and marketplace = 'AMAZON'
                     and category not in ('SFP', 'STOCKED MARKETPLACE', 'INACTIVE SKUs')
                     and predicted_delivery is not null group by 1)
        select c.pd, p.sell_unit_weight_amt, to_varchar(p.hierarchy_corp_class_id)
        from c join {PIM_MASTER} p on p.product_source_cd = 'CORP' and to_varchar(p.sku_num) = c.sku_num
        where p.sell_unit_weight_amt > 0""")
    by_band: dict[int, list] = {}
    by_cb: dict[str, list] = {}
    for pd_, w, cls in cur.fetchall():
        b = _band(float(w))
        by_band.setdefault(b, []).append(float(pd_))
        by_cb.setdefault(f"{cls}|{b}", []).append(float(pd_))
    model = {"band": {str(b): statistics.median(v) for b, v in by_band.items()},
             "class_band": {k: statistics.median(v) for k, v in by_cb.items() if len(v) >= 5},
             "made": datetime.date.today().isoformat()}
    DS_MODEL.write_text(json.dumps(model))
    return model


def unpriced_listings(cur, seller_skus: list[str], alerts: dict | None = None) -> list[dict]:
    """One row per listing: why it has no price, and floor / minimum / ceiling (the
    repricer's when it worked them out, else estimated the repricer's way:
    floor = (product cost - vendor rebates + delivery - drop-ship allowance
             + referral % x (Buy Box, else Northwind.com price)) x department floor,
    minimum = the higher of MAP and the floor, ceiling = 3 x the floor), plus the market
    price on the same ASIN and a suggested price inside the range."""
    if not seller_skus:
        return []
    alerts = alerts or {}
    cur.execute(f"""
        select seller_sku, marketplace_item_id, rc_product_sku, rc_fulfillment_method,
               has_exception, exception_code, exception_message, publish_decision, publish_reason,
               rc_product_dotcom_price, coalesce(rc_policy_map_price, rc_costreq_map_price) map_price,
               rc_costreq_product_cost, rc_costreq_dd_cost_ds, rc_costreq_dd_cost_fbm,
               rc_costreq_referral_fee_percent, rc_policy_dept_floor_fbm_b2c,
               rc_costreq_vendor_rebates, rc_costreq_drop_ship_allowances, rc_costreq_buy_box_price,
               pd_b2c_floor_floor, pd_b2c_min_result_effective_min, pd_b2c_max_result_max,
               pd_b2c_final_price, modified_on
        from {PRICING_LOG} where seller_sku in {_IN}
        qualify row_number() over (partition by seller_sku order by modified_on desc) = 1""",
                (json.dumps(sorted(set(seller_skus))),))
    cols = [d[0].lower() for d in cur.description]
    eng = {r[0]: dict(zip(cols, r)) for r in cur.fetchall()}
    items = sorted({str(e["rc_product_sku"]) for e in eng.values() if e["rc_product_sku"]})
    pm, cts_own = {}, {}
    if items:
        cur.execute(f"""select to_varchar(sku_num), sell_unit_weight_amt, to_varchar(hierarchy_corp_class_id)
            from {PIM_MASTER} where product_source_cd = 'CORP' and to_varchar(sku_num) in {_IN}""",
                    (json.dumps(items),))
        pm = {s: (float(w) if w is not None else None, c) for s, w, c in cur.fetchall()}
        cur.execute(f"""select sku_num, max(predicted_delivery) from {CTS_RAW}
            where latest_load_indicator = 'Y' and marketplace = 'AMAZON' and predicted_delivery is not null
              and sku_num in {_IN} group by 1""", (json.dumps(items),))
        cts_own = {s: float(v) for s, v in cur.fetchall()}
    model = ds_delivery_model(cur)
    asins = sorted({e["marketplace_item_id"] for e in eng.values() if e["marketplace_item_id"]})
    feeds = feeds_by_asin(cur, asins) if asins else {}
    no_feed = [a for a in asins if not _fresh_feed({"feeds": feeds.get(a, {})})]
    no_weight = [e["marketplace_item_id"] for e in eng.values() if e["marketplace_item_id"]
                 and not (pm.get(str(e["rc_product_sku"] or "")) or (None,))[0]
                 and str(e["rc_product_sku"] or "") not in cts_own and not e["pd_b2c_floor_floor"]]
    want = sorted(set(no_feed) | set(no_weight))
    kp = keepa_products(want, buybox=False) if want else {}
    f = lambda v: float(v) if v not in (None, "") else None
    out = []
    for ss in seller_skus:
        e = eng.get(ss)
        a = alerts.get(ss, {})
        row = {"seller_sku": ss, "asin": a.get("asin") or (e or {}).get("marketplace_item_id") or "",
               "product": a.get("product", ""), "brand": a.get("brand", ""), "item": "",
               "own": "Yes" if a.get("own_brand") else "",
               "fulfillment": "", "why": "", "northwind_price": None, "map": None, "product_cost": None,
               "delivery": None, "delivery_from": "", "referral": None, "dept_floor": None,
               "rebates": 0.0, "ds_allowance": 0.0,
               "floor": None, "minimum": None, "ceiling": None, "range_from": "",
               "market": None, "market_from": "", "suggested": None, "note": "",
               "alert": "; ".join(dict.fromkeys(a.get("alert_names") or [])) or "no price",
               "our_price": None, "target": None, "target_from": "", "floor_allows": ""}
        zero = not a or a.get("kind") == "no_price" or any(str(c).startswith("13043") for c in a.get("codes") or [])
        pf = a.get("price_facts") or {}
        row["zero"] = zero
        if not e:
            row["why"] = "not in the repricer's log: it has never priced this listing"
            out.append(row)
            continue
        item = str(e["rc_product_sku"] or "")
        mode = e["rc_fulfillment_method"] or ""
        row.update(item=item, fulfillment=mode, northwind_price=f(e["rc_product_dotcom_price"]),
                   map=f(e["map_price"]), product_cost=f(e["rc_costreq_product_cost"]),
                   referral=f(e["rc_costreq_referral_fee_percent"]) or 0.15,
                   dept_floor=f(e["rc_policy_dept_floor_fbm_b2c"]) or 1.0,
                   rebates=f(e["rc_costreq_vendor_rebates"]) or 0.0,
                   ds_allowance=f(e["rc_costreq_drop_ship_allowances"]) or 0.0)
        if e["has_exception"]:
            row["why"] = f"{e['exception_code']}: {e['exception_message'] or ''}".strip()
        elif e["publish_decision"] == "DO_NOT_PUBLISH":
            row["why"] = (f"the repricer has a price (${f(e['pd_b2c_final_price']) or 0:,.2f}) but didn't send it "
                          f"({e['publish_reason']}), while the listing shows $0.00")
        elif e["publish_decision"] == "PUBLISH":
            row["why"] = ("the repricer is sending a price; check the next load" if zero else
                          f"the repricer is publishing ${f(e['pd_b2c_final_price']) or 0:,.2f}")
        elif not zero and e["publish_decision"]:
            row["why"] = (f"{e['publish_decision']}" + (f" ({e['publish_reason']})" if e["publish_reason"] else "")
                          + (f", at ${f(e['pd_b2c_final_price']):,.2f}" if f(e["pd_b2c_final_price"]) else ""))
        else:
            row["why"] = "no price decision in the repricer's log"
        eng_deliv = f(e["rc_costreq_dd_cost_ds"] if mode == "DS" else e["rc_costreq_dd_cost_fbm"])
        if f(e["pd_b2c_floor_floor"]):
            row.update(floor=f(e["pd_b2c_floor_floor"]), minimum=f(e["pd_b2c_min_result_effective_min"]),
                       ceiling=f(e["pd_b2c_max_result_max"]), delivery=eng_deliv,
                       delivery_from="repricer", range_from="repricer")
        else:
            w, cls = pm.get(item, (None, None))
            if not w:
                kw = (kp.get(row["asin"]) or {}).get("packageWeight") or (kp.get(row["asin"]) or {}).get("itemWeight")
                w = kw / 453.6 if kw and kw > 0 else None   # Keepa weights are grams
                wfrom = "Keepa weight"
            else:
                wfrom = "product master weight"
            if item in cts_own:
                d, dfrom = cts_own[item], "cost to serve (another category for this SKU)"
            elif w and w < WEIGHT_BANDS[-1] and model["class_band"].get(f"{cls}|{_band(w)}"):
                d, dfrom = model["class_band"][f"{cls}|{_band(w)}"], f"estimate: class + {w:.1f} lb ({wfrom})"
            elif w and w < WEIGHT_BANDS[-1]:
                d, dfrom = model["band"].get(str(_band(w))), f"estimate: {w:.1f} lb ({wfrom})"
            else:
                d, dfrom = None, ("no weight on file: can't estimate delivery" if not w
                                  else f"{w:.0f} lb: too heavy to estimate from the data")
            row.update(delivery=d, delivery_from=dfrom)
            pc, sp = row["product_cost"], row["northwind_price"]
            if pc and d is not None and sp:
                # the repricer's drop-ship landed cost, matched exactly on 20,000 of its decisions
                # (2026-11-17): product cost - vendor rebates + delivery - drop-ship allowance
                # + referral % x (Buy Box, else Northwind.com price); floor = landed x dept floor
                fl = (pc - row["rebates"] + d - row["ds_allowance"]
                      + row["referral"] * (f(e["rc_costreq_buy_box_price"]) or sp)) * row["dept_floor"]
                row.update(floor=fl, minimum=max(fl, row["map"] or 0), ceiling=fl * CEILING_MULTIPLIER,
                           range_from="estimate (the repricer's formula)")
        fr = _fresh_feed({"feeds": feeds.get(row["asin"], {})})
        k = prices(kp.get(row["asin"])) if row["asin"] in kp else {}
        if fr:
            row.update(market=fr["price"], market_from=f"{SOURCE_LABEL[fr['source']]} {fr['offerdate'][:10]}")
        elif k.get("buy_box"):
            row.update(market=k["buy_box"], market_from="Keepa Buy Box")
        elif k.get("lowest_new"):
            row.update(market=k["lowest_new"], market_from="Keepa lowest new")
        our, bb, th = f(pf.get("our")), f(pf.get("bb")), f(pf.get("threshold"))
        codes = " ".join(a.get("codes") or [])
        row["our_price"] = our if our else (None if zero else f(e["pd_b2c_final_price"]))
        if "threshold" in codes or (th and any(c in codes for c in ("18555", "18701"))):
            row.update(target=th, target_from="Amazon's competitive price threshold")
        elif bb and any(c in codes for c in ("Amazon sells it itself", "Buy Box winner is cheaper",
                                              "Prime offer wins at the same price")):
            row.update(target=round(bb - 0.01, 2) if "same price" in codes else bb,
                       target_from="Buy Box (Amazon itself)" if pf.get("bb_by") == "amazon" else "Buy Box")
        if row["target"] and our and row["target"] >= our - 0.005:
            # already at or under it: price isn't what loses it (Amazon 1P wins ties and near-ties)
            row.update(floor_allows="n/a: we're already at or below it",
                       note=f"our price {our:,.2f} is at or below the target: lowering it won't clear this. "
                            "Amazon wins on its own offer (or delivery speed); leave the price, or accept it.")
            out.append(row)
            continue
        if row["target"]:
            if row["minimum"]:
                ok = row["target"] >= row["minimum"] - 0.005
                row["floor_allows"] = "Yes" if ok else f"No: {1 - row['target'] / row['minimum']:.0%} below the minimum"
                row["suggested"] = row["target"] if ok else row["minimum"]
                row["note"] = ("" if ok else "the target is below our minimum: at the minimum we stay above it, so "
                               "it stays unbuyable (or lower the floor, a pricing decision)")
            else:
                row["floor_allows"] = "unknown: no floor"
            out.append(row)
            continue
        base = row["market"] or row["northwind_price"]
        if base and row["minimum"]:
            row["suggested"] = min(max(base, row["minimum"]), row["ceiling"] or base)
            if row["minimum"] > (row["market"] or 0) and row["market"]:
                row["note"] = "our minimum is above the market price on this ASIN: we won't win the Buy Box at a profit"
        elif base and not row["minimum"]:
            row["note"] = "no range: needs a delivery cost before a floor can be set"
        out.append(row)
    return out


# Amazon's own messages are long; these say the same in a few words (2026-11-20: "...may be an er").
ALERT_NAMES = {
    "13043": "sent at $0.00",
    "18555": "price higher than expected, may be an error",
    "18701": "flagged as a potential high-pricing error",
    "18155": "price below the offer's minimum price",
}


def _short(msg: str, n: int = 80) -> str:
    msg = " ".join(msg.split())
    return msg if len(msg) <= n else msg[:n].rsplit(" ", 1)[0] + "..."


def unpriced_from_alerts() -> tuple[list[str], dict]:
    """Seller SKUs in the latest listing alerts that the pricing team fixes: $0.00 (13043), a lost
    price, above Amazon's threshold, Amazon or a cheaper seller holding the Buy Box, price
    errors 18555/18701. One entry per seller SKU; its alerts' names joined."""
    from pipeline.alerts import listing_alerts as la
    p = la.latest()
    if not p:
        return [], {}
    by: dict[str, dict] = {}
    for a in json.loads(p.read_text())["alerts"]:
        if la.fix_area(a) != "price":
            continue
        code = la.action(a)[0]
        e = by.setdefault(a["sku"], {**a, "alert_names": [], "codes": []})
        e["alert_names"].append(code if not code[:5].isdigit() or ":" in code
                                else f"{code}: {ALERT_NAMES[code]}" if code in ALERT_NAMES
                                else f"{code}: {_short((a.get('detail') or '').split(':', 1)[-1])}")
        e["codes"].append(code)
        if a.get("price_facts") and not e.get("price_facts"):
            e["price_facts"] = a["price_facts"]
    return list(by), by


# ---------------------------------------------------------------- daily set
# Matching is done once per SKU; prices are refreshed every day. Drop a SKU list (any input
# read_input takes) in DAILY/inbox: the next daily run matches it (a full gather) and moves it
# to DAILY/added. Every run after that only re-reads prices.

DAILY = CACHE / "daily"
DAILY_SET = DAILY / "set.gathered.json"


def _merge(base: dict | None, new: dict) -> dict:
    if not base:
        return new
    for k in ("anchors", "sp", "mc", "ours", "cts", "cands", "kp", "scores"):
        base.setdefault(k, {}).update(new.get(k) or {})
    seen = {(o["sku"], o["asin"]) for o in base.get("own", [])}
    base["own"] = base.get("own", []) + [o for o in new.get("own", []) if (o["sku"], o["asin"]) not in seen]
    bi, ni = base.setdefault("input", {}), new.get("input") or {}
    bi["skus"] = list(dict.fromkeys((bi.get("skus") or []) + (ni.get("skus") or [])))
    bi["pairs"] = [list(p) for p in dict.fromkeys(tuple(p) for p in (bi.get("pairs") or []) + (ni.get("pairs") or []))]
    bi["kind"], bi["matches"] = "daily set", []
    return base


def daily_add(path: str, search: bool = True, target: int = TARGET) -> int:
    """Match a new SKU list (full gather) and add it to the daily set. Returns SKUs added."""
    g = gather(path, search, target)
    DAILY.mkdir(parents=True, exist_ok=True)
    base = json.loads(DAILY_SET.read_text()) if DAILY_SET.exists() else None
    DAILY_SET.write_text(json.dumps(_merge(base, g), default=str))
    return len(g["anchors"])


def daily_refresh() -> tuple[Path | None, list[str]]:
    """Add whatever is in the inbox, then refresh every matched SKU's prices and costs, and
    write today's workbook. (workbook, summary lines); (None, [...]) when the set is empty."""
    import shutil

    from pipeline.images import batch_runner
    batch_runner._load_env()
    lines = []
    inbox, added = DAILY / "inbox", DAILY / "added"
    inbox.mkdir(parents=True, exist_ok=True)
    added.mkdir(parents=True, exist_ok=True)
    for f in sorted(p for p in inbox.iterdir() if p.suffix.lower() in (".xlsx", ".xls", ".csv")):
        try:
            n = daily_add(str(f))
            shutil.move(str(f), added / f"{datetime.date.today():%Y%m%d} {f.name}")
            lines.append(f"  New list {f.name}: {n} SKUs matched and added")
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            lines.append(f"  New list {f.name}: FAILED ({e.__class__.__name__}: {str(e)[:200]}); left in the inbox")
    if not DAILY_SET.exists():
        return None, lines + ["  No SKUs in the daily set yet: drop a SKU list in " + str(inbox)]
    g = json.loads(DAILY_SET.read_text())
    skus = list(g["anchors"])
    g["mc"].update(producthub(skus))
    con, cur = _sf()
    g["sp"] = northwind_prices(cur, skus)
    g["ours"] = our_listings(cur, skus)
    g["cts"] = costs(cur, skus)
    our_asins = {o["asin"] for o in g["ours"].values()}
    all_asins = {a for cs in g["cands"].values() for a in cs} | our_asins
    for asin, feeds in feeds_by_asin(cur, sorted(all_asins)).items():
        for c in (cs[asin] for cs in g["cands"].values() if asin in cs):
            c["feeds"].update(feeds)
    con.close()
    # Keepa for matched competitors only (a cached Buy Box would beat a fresh feed price, so
    # these must be current); the Buy Box only where no feed read them in FEED_FRESH_DAYS.
    detail, _ = rows_for_review(g)
    matched = {(r["sku"], r["asin"]) for r in detail if r["match"]}
    g["kp"].update(keepa_products({a for _, a in matched} | our_asins, buybox=False))
    need = {a for s, a in matched if not _fresh_feed(g["cands"][s][a])}
    g["kp"].update(keepa_products(need, buybox=True))
    DAILY_SET.write_text(json.dumps(g, default=str))
    detail, summary = rows_for_review(g)
    path = OUT_DIR / f"Amazon price benchmark - daily - {datetime.date.today():%Y%m%d}.xlsx"
    path.with_suffix(".json").write_text(json.dumps(
        {"detail": detail, "summary": summary, "own": g["own"],
         "input": {k: v for k, v in g["input"].items() if k != "matches"}}, default=str))
    con, cur = _sf()
    try:
        zero, by_sku = unpriced_from_alerts()
        unpriced = unpriced_listings(cur, zero, by_sku)
    finally:
        con.close()
    write_pricing(detail, summary, g["own"], path, unpriced)
    return path, daily_lines(summary, len(matched), len(need)) + unpriced_lines(unpriced) + lines


def unpriced_lines(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    import collections
    zero = [r for r in rows if r.get("zero")]
    tgt = [r for r in rows if r.get("target")]
    other = [r for r in rows if not r.get("zero") and not r.get("target")]
    why = collections.Counter(("delivery cost missing in the cost to serve" if "DELIVERY_COST_MISSING" in r["why"]
                               else "repricer has a price but didn't send it" if "didn't send" in r["why"]
                               else r["why"].split(":")[0]) for r in zero)
    rng = collections.Counter(r["range_from"] or "no range" for r in zero)
    out = [f"Listings with a price alert: {len(rows)}. See the 'Listings with a price alert' tab."]
    if tgt:
        ok = sum(r["floor_allows"] == "Yes" for r in tgt)
        out.append(f"  {len(tgt)} with a target (threshold or Buy Box): {ok} can move to it within the floor, "
                   f"{sum(r['floor_allows'].startswith('No') for r in tgt)} can't, "
                   f"{sum(r['floor_allows'].startswith('n/a') for r in tgt)} are already at or below it "
                   f"(price isn't the cause), {sum(r['floor_allows'].startswith('unknown') for r in tgt)} have no floor.")
    if zero:
        out += [f"  {len(zero)} with no price (" + "; ".join(f"{n} {k}" for k, n in why.most_common()) + ")",
                "    Range: " + "; ".join(f"{n} {k}" for k, n in rng.most_common()) + "."]
    if other:
        out.append(f"  {len(other)} other price errors with no threshold or Buy Box on file to aim at.")
    return out


def daily_lines(summary: list[dict], n_matched: int, n_buybox: int) -> list[str]:
    """The email's few numbers, computed as the workbook's formulas do with the default inputs."""
    above = below = under_floor = thin = 0
    for s in summary:
        units, price, med, lo = s.get("s_units"), s.get("s_price"), s.get("med"), s.get("min")
        if (s.get("n_good") or 0) < 3:
            thin += 1
        ct = s.get("cts") or {}
        pc = ct.get("product_cost") or s.get("cost")
        if pc and price:
            brand = "Own brand" if OWN_BRANDS.match((s["title"] or "").lower()) else "National brand"
            fee = ct.get("referral_pct") or _fee(s["class"], price)
            floor = (pc + (ct.get("cost_to_serve") or 0)) / (1 - fee - MIN_MARGIN[brand])
            under_floor += price < floor
        if units and price and med and lo:
            above += price > med * units
            below += price < lo * units
    return [f"Price benchmark: {len(summary)} SKUs, {n_matched} matched competitors "
            f"({n_buybox} priced from Keepa's Buy Box, the rest from the daily feeds)",
            f"  Above the competitor median: {above}; below the lowest competitor: {below}",
            f"  Northwind price under our floor (default margins, with cost to serve): {under_floor}",
            f"  Fewer than 3 usable competitors: {thin}"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("workbook", nargs="?")
    ap.add_argument("--daily-add", action="store_true",
                    help="match the workbook's SKUs once and add them to the daily price refresh")
    ap.add_argument("--daily-refresh", action="store_true",
                    help="refresh prices and costs for the daily set and write today's workbook")
    ap.add_argument("--no-search", action="store_true", help="skip the Keepa search for more candidates")
    ap.add_argument("--target", type=int, default=TARGET, help="candidates wanted per SKU")
    ap.add_argument("--out", default=None)
    ap.add_argument("--name", default=None, help="name in the output file (default: the input's)")
    ap.add_argument("--full-review", action="store_true",
                    help="also write the older all-columns review workbook")
    ap.add_argument("--import-review", default=None,
                    help="read the team's Yes/No calls from a reviewed workbook first")
    ap.add_argument("--rebuild", action="store_true",
                    help="workbook is a previous run's .gathered.json: rewrite its Excel with the "
                         "current calls, without fetching anything")
    args = ap.parse_args()
    if args.daily_refresh:
        path, lines = daily_refresh()
        print("\n".join(lines))
        print("wrote", path)
        return
    if not args.workbook:
        ap.error("a workbook is needed (or --daily-refresh)")
    if args.daily_add:
        print(daily_add(args.workbook, not args.no_search, args.target), "SKUs added to the daily set")
        return
    if args.import_review:
        print("imported", import_reviewed(args.import_review), flush=True)
    if args.rebuild:
        g = json.loads(Path(args.workbook).read_text())
        # Back-compat: runs cached before the fulfilment -> fulfillment rename
        # (2026-12) stored the British keys; map them so a rebuild still fills
        # the Fulfillment column rather than blanking it.
        for _ct in (g.get("cts") or {}).values():
            if isinstance(_ct, dict) and "fulfilment" in _ct:
                _ct.setdefault("fulfillment", _ct.get("fulfilment"))
                _ct.setdefault("fulfillment_why", _ct.get("fulfilment_why"))
    else:
        g = gather(args.workbook, not args.no_search, args.target)
    if "cts" not in g:  # a run gathered before cost to serve was added
        con, cur = _sf()
        g["cts"] = costs(cur, list(g["anchors"]))
        con.close()
    detail, summary = rows_for_review(g)
    name = args.name or Path(args.workbook).stem.replace(".gathered", "")
    path = Path(args.out) if args.out else OUT_DIR / f"Amazon price benchmark - {name} - {datetime.date.today():%Y%m%d}.xlsx"
    if not args.rebuild:  # what was fetched, so the team's calls can be applied without fetching again
        path.with_suffix(".gathered.json").write_text(json.dumps(g, default=str))
    run = json.dumps({"detail": detail, "summary": summary, "own": g["own"],
                      "input": {k: v for k, v in g["input"].items() if k != "matches"}}, default=str)
    (CACHE / "last_run.json").write_text(run)
    path.with_suffix(".json").write_text(run)
    print("wrote", write_pricing(detail, summary, g["own"], path), flush=True)
    if args.full_review:
        p2 = OUT_DIR / f"price_benchmark_review_{datetime.date.today():%Y%m%d}.xlsx"
        print("wrote", write(detail, summary, p2), flush=True)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- one SKU's latest result (Listing alerts card)
def latest_for(sku: str) -> dict | None:
    """The newest saved benchmark that covers this Northwind SKU: {'when', 'name', 'row'} from the run's
    summary (the daily runs in reports/ and the page's runs in reports/_benchmark/runs/), else None."""
    files = list(OUT_DIR.glob("Amazon price benchmark - *.json")) + list((CACHE / "runs").glob("*/Amazon price benchmark - *.json"))
    for f in sorted((f for f in files if not f.name.endswith(".gathered.json")), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            rows = json.loads(f.read_text()).get("summary") or []
        except Exception:
            continue
        row = next((r for r in rows if str(r.get("sku")) == str(sku)), None)
        if row:
            name = f.stem.replace("Amazon price benchmark - ", "").rsplit(" - ", 1)[0]
            when = datetime.datetime.fromtimestamp(f.stat().st_mtime).strftime("%b %-d")
            return {"when": when, "name": name, "row": row}
    return None


def card_line(found: dict, own_brand: bool) -> str:
    """One line for the alert card: competitors' range and median, our floor, the suggested range
    (lowest competitor to the median, never below the floor), when and how it was made."""
    r, units = found["row"], found["row"].get("s_units") or 1
    head = (f"Benchmark from {found['when']} ({'daily run' if found['name'] == 'daily' else found['name']}, "
            f"{r.get('n_good') or 0} matched Amazon competitor{'' if r.get('n_good') == 1 else 's'}, prices from Keepa "
            "and the price feeds)")
    if not r.get("med"):
        return head + ": no usable competitor prices, so no suggestion."
    lo, med, hi = (r["min"] or 0) * units, r["med"] * units, (r["max"] or 0) * units
    out = f"{head}: lowest ${lo:,.2f} · median ${med:,.2f} · highest ${hi:,.2f}"
    ct = r.get("cts") or {}
    pc = ct.get("product_cost") or r.get("cost")
    if pc:
        brand = "Own brand" if own_brand else "National brand"
        fee = ct.get("referral_pct") or 0.15
        floor = (pc + (ct.get("cost_to_serve") or 0)) / (1 - fee - MIN_MARGIN[brand])
        a, b = max(lo, floor), max(med, floor)
        out += (f". Our floor ${floor:,.2f} ({MIN_MARGIN[brand]:.0%} margin after costs and the {fee:.0%} fee). "
                + (f"Suggested ${a:,.2f} to ${b:,.2f}" if b > a else f"Suggested ${a:,.2f}: our floor is above the median")
                + ("" if ct.get("cost_to_serve") is not None else ". Cost to serve is missing, so the real floor is higher"))
    return out + "."
