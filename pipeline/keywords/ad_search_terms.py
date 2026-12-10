"""What shoppers typed when a Northwind Sponsored Products ad showed.

Keyword evidence for products SQP cannot cover. SQP is per ASIN, and a
new product has no traffic yet: measured 2026-11-04, 0 of the 26
workbook products with an Amazon ASIN had a single SQP row. This report
is not per product. It is every search that showed any Northwind ad
(about 389,000 distinct terms), with impressions, clicks and purchases,
so it can be matched to a product by what the product IS.

    MKTPLACE_DEV.LANDING.AMAZON_SP_SEARCH_ITEM_DATA
      SEARCHTERM, IMPRESSIONS, CLICKS, PURCHASES14D, REPORT_DATE, ...

The live feed, loaded daily. Until 2026-11-06 this read
STAGING.DS_AMAZON_SP_SEARCH_ITEM_DATA, a copy of the same rows that
stopped on 2026-06-16 (a June week sums to the same 2,366,391
impressions in both; no duplicate rows in the live table).

What it is not: a market-wide demand figure. It only sees searches
where Northwind advertised, so it is strong for office supplies
("paper shredder", 11,745 impressions, 107 purchases) and empty for
what Northwind does not advertise (nothing for "bluetooth speaker" or
"lenovo laptop"). Impressions are Northwind' own, not search volume, and
are labeled that way everywhere they are shown.

Pulled from Snowflake into sqp_data/ad_search_terms.json, then matched
locally (free, no network) by `for_product`.
"""
from __future__ import annotations

import datetime
import json
import re

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
CACHE = ROOT / "sqp_data" / "ad_search_terms.json"
TABLE = "MKTPLACE_DEV.LANDING.AMAZON_SP_SEARCH_ITEM_DATA"
MIN_IMPRESSIONS = 20     # 2026-11-04: ~28,000 terms over the last 12 months of data
PER_PRODUCT = 25
STALE_DAYS = 7

SQL = """
SELECT LOWER(TRIM(SEARCHTERM))           AS TERM,
       SUM(COALESCE(IMPRESSIONS,0))      AS IMPRESSIONS,
       SUM(COALESCE(CLICKS,0))           AS CLICKS,
       SUM(COALESCE(PURCHASES14D,0))     AS PURCHASES
  FROM {table}
 WHERE REPORT_DATE >= DATEADD(month, -12, (SELECT MAX(REPORT_DATE) FROM {table}))
   AND SEARCHTERM IS NOT NULL
   AND NOT REGEXP_LIKE(SEARCHTERM, '^b0[a-z0-9]{{8}}$', 'i')
 GROUP BY 1
HAVING SUM(COALESCE(IMPRESSIONS,0)) >= {min_impr}
"""


def pull() -> dict:
    """Fetch from Snowflake and write the cache. Returns its meta."""
    from pipeline.providers import sqp_snowflake
    con = sqp_snowflake.connect()
    cur = con.cursor()
    cur.execute("ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS=600")
    cur.execute(SQL.format(table=TABLE, min_impr=MIN_IMPRESSIONS))
    terms = {t: [int(i), int(c), int(p)] for t, i, c, p in cur.fetchall()
             if t and len(t) >= 3}
    cur.execute(f"SELECT MIN(REPORT_DATE), MAX(REPORT_DATE) FROM {TABLE} "
                f"WHERE REPORT_DATE >= DATEADD(month, -12, (SELECT MAX(REPORT_DATE) FROM {TABLE}))")
    first, last = cur.fetchone()
    con.close()
    meta = {"table": TABLE, "data_from": str(first), "data_to": str(last),
            "terms": len(terms), "fetched": datetime.date.today().isoformat()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"meta": meta, "terms": terms}))
    _load.cache_clear()
    return meta


def refresh_if_stale(max_age: int = STALE_DAYS) -> str:
    """Same contract as sqp_snowflake.refresh_if_stale: never raises."""
    meta = load_meta()
    try:
        age = (datetime.date.today() - datetime.date.fromisoformat(meta["fetched"])).days
    except Exception:
        age = None
    if age is not None and age < max_age:
        return f"Ad search terms: last pulled {age} day(s) ago, kept."
    try:
        m = pull()
        return (f"Ad search terms: pulled {m['terms']:,} terms from Snowflake "
                f"(data {m['data_from']} to {m['data_to']}).")
    except Exception as e:
        was = f"from {age} day(s) ago" if age is not None else "(none on file)"
        return (f"Ad search terms: pull failed ({type(e).__name__}: {str(e)[:120]}); "
                f"using the previous pull {was}.")


from functools import lru_cache


@lru_cache(maxsize=1)
def _load() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except Exception:
        return {}


def load_meta() -> dict:
    return _load().get("meta") or {}


# Words that say nothing about what a product is, so they can neither
# make a term match nor stop one. "for", "with" etc. let "envelopes for
# mailing" match an envelope; a term whose only real word is one of
# these ("best", "cheap") never matches anything.
_FILLER = {"a", "an", "and", "the", "for", "with", "of", "in", "on", "to", "by",
           "best", "cheap", "new", "pack", "pk", "count", "ct", "set",
           "bulk", "size", "inch", "in.", "x", "&"}

# Category words that do not name a product type, so they cannot be the
# word a term must share with the product ("Business Document
# Envelopes" -> envelope; "Cell Phone Accessories" -> cell, phone).
_GENERIC_CATEGORY = {"business", "document", "accessory", "supply", "supplies",
                     "equipment", "product", "general", "misc", "other", "office",
                     "home", "personal", "specialty", "retail", "industrial"}


_IRREGULAR = {"mice": "mouse", "knives": "knife", "shelves": "shelf", "leaves": "leaf"}


def _stem(w: str) -> str:
    """Plural to singular, the only inflection that matters here."""
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _words(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", (text or "").lower())]


def product_text(data: dict) -> str:
    """Everything that says what the product is, from its own record and
    the Amazon listing it was matched to. ProductHub's short title alone
    ("614X614SQ 70LB BR WHT BX500") matches nothing."""
    d = (data or {}).get("details") or {}
    feats = []
    for f in d.get("features") or []:
        feats.append(f.get("text", "") if isinstance(f, dict) else str(f))
    web = [str(x.get("fact", "")) for x in d.get("web_facts") or [] if isinstance(x, dict)]
    return " ".join([data.get("title") or "", str(d.get("category") or ""),
                     str(d.get("color") or ""), str(d.get("amazon_match_title") or ""),
                     " ".join(d.get("amazon_match_bullets") or []), *feats, *web])


def for_product(data: dict, limit: int = PER_PRODUCT) -> list[dict]:
    """Ad search terms that describe this product, best first.

    A term matches when every one of its real words is in the product's
    own text. That keeps out other brands ("hp envelopes" on a Northwind
    envelope) and other uses ("shredders for home office heavy duty"
    on a shredder that says nothing about heavy duty). Ranked like the
    Snowflake SQP rows: purchases, then clicks, then impressions.
    """
    terms = _load().get("terms") or {}
    have = set(_words(product_text(data)))
    # The term must also name what the product IS, by a word of its
    # category. Without this, any word anywhere in the bullets matched:
    # "batteries" for a speaker whose bullets mention its battery,
    # "paper clips" and "blue paper" for a paper shredder (2026-11-04).
    cat = str(((data or {}).get("details") or {}).get("category") or "")
    kind = {w for w in _words(cat) if w not in _GENERIC_CATEGORY | _FILLER}
    if not terms or not have or not kind:
        return []
    out, seen = [], set()
    for term, (impr, clicks, purch) in terms.items():
        term = term.strip(" '\"\\`.,")       # "paper shredder'" in the raw report
        ws = [w for w in _words(term) if w not in _FILLER]
        if not ws or not all(w in have for w in ws):
            continue
        # The product type has to be the term's HEAD noun: its last real
        # word before any "for"/"with". "paper shredder" and "shredders
        # for home" are shredders; "shredder bags" is bags.
        head = [w for w in _words(re.split(r"\b(?:for|with)\b", term)[0])
                if w not in _FILLER]
        if not head or head[-1] not in kind:
            continue
        out.append({"term": term, "impressions": impr, "clicks": clicks,
                    "purchases": purch, "match": "ad search term", "_key": tuple(ws)})
    out.sort(key=lambda k: (-k["purchases"], -k["clicks"], -k["impressions"]))
    # One row per wording: "envelopes" and "envelope", "paper shredder"
    # and "paper shredder'" are the same search. The best-ranked one stays.
    kept = []
    for k in out:
        if k["_key"] not in seen:
            seen.add(k.pop("_key"))
            kept.append(k)
    return kept[:limit]


if __name__ == "__main__":
    print(json.dumps(pull(), indent=1))
