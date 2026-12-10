"""Amazon Brand Analytics search terms, matched by the products shoppers clicked.

Keyword evidence for products with no SQP of their own -- every new
product. Amazon's Search Terms report covers ALL of Amazon, not just the
searches where Northwind advertised, and for each term it names the three
products shoppers clicked most. So a term can be tied to real products:
this product's own listing when it is popular enough to be among the
three, else the best sellers in its Amazon category (competitors.py's
Keepa fetch). The ad report can only match by product type and has
nothing where Northwind does not advertise (speakers, laptops).

    MKTPLACE_DEV.LANDING.AMAZON_BRAND_SEARCH_TERMS   (weekly, ~8.5M rows a week)
      REPORT_DATE, DEPARTMENT, SEARCH_TERM, SEARCH_FREQ_RANK,
      CLICKED_ASIN, CLICKED_ITEM_NAME, CLICK_SHARE_RANK, CLICKSHARE,
      CONVERSION_SHARE

Measured 2026-11-06: 49 weekly reports, 2025-12-10 to 2026-11-04. For one
week, the 15 Keepa best sellers in Portable Bluetooth Speakers were among
the top three clicked products on 181 terms, led by "bluetooth speaker"
(search frequency rank 537); 35 of the 145 catalog ASINs appear.

SEARCH_FREQ_RANK is a rank (1 = most searched on Amazon), not a volume,
and is labeled that way wherever it is shown. (STAGING.VM_BRAND_
ANALYTICS_SEARCH_TERMS_REPORT is a different, empty table.)

Pulled into sqp_data/brand_analytics.json for every ASIN we have on file
(our listings plus every competitor fetched), then matched locally.
"""
from __future__ import annotations

import datetime
import glob
import json
import re
from functools import lru_cache
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
CACHE = ROOT / "sqp_data" / "brand_analytics.json"
TABLE = "MKTPLACE_DEV.LANDING.AMAZON_BRAND_SEARCH_TERMS"
WEEKS = 4            # a month: steadier than one week, still current
PER_ASIN = 40
PER_PRODUCT = 25
STALE_DAYS = 7       # the report loads weekly

SQL = """
WITH weeks AS (
  SELECT DISTINCT REPORT_DATE FROM {table}
   WHERE REPORT_DATE >= DATEADD(day, -60, CURRENT_DATE())
   ORDER BY REPORT_DATE DESC LIMIT {weeks})
SELECT CLICKED_ASIN,
       LOWER(TRIM(SEARCH_TERM))   AS TERM,
       MIN(SEARCH_FREQ_RANK)      AS BEST_RANK,
       MAX(CLICKSHARE)            AS CLICK_SHARE,
       MAX(CONVERSION_SHARE)      AS CONVERSION_SHARE,
       COUNT(DISTINCT REPORT_DATE) AS WEEKS
  FROM {table}
 WHERE REPORT_DATE IN (SELECT REPORT_DATE FROM weeks)
   AND CLICKED_ASIN IN ({asins})
 GROUP BY 1, 2
QUALIFY ROW_NUMBER() OVER (PARTITION BY CLICKED_ASIN ORDER BY MIN(SEARCH_FREQ_RANK)) <= {per_asin}
"""


def asins_wanted() -> set[str]:
    """Our listings (catalog and workbook) and every competitor on file."""
    from pipeline.providers import competitors
    out: set[str] = set()
    for folder in (ROOT / "product_data", ROOT / "curated_listings" / "enriched"):
        for f in folder.glob("*.json"):
            try:
                out.update(competitors.product_asins(json.loads(f.read_text()).get("details") or {}))
            except Exception:
                pass
    for f in glob.glob(str(ROOT / "competitor_data" / "by_asin" / "*.json")):
        try:
            d = json.loads(Path(f).read_text())
            out.add(d.get("asin", "").upper())
            out.update(str(r.get("asin", "")).upper() for r in d.get("competitors") or [])
        except Exception:
            pass
    return {a for a in out if len(a) == 10 and a.startswith("B")}


def pull(asins: set[str] | None = None) -> dict:
    """Fetch from Snowflake and write the cache. Returns its meta."""
    from pipeline.providers import sqp_snowflake
    asins = sorted(asins or asins_wanted())
    con = sqp_snowflake.connect()
    cur = con.cursor()
    cur.execute("ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS=600")
    by: dict[str, list] = {}
    for i in range(0, len(asins), 500):
        chunk = asins[i:i + 500]
        cur.execute(SQL.format(table=TABLE, weeks=WEEKS, per_asin=PER_ASIN,
                               asins=",".join(f"'{a}'" for a in chunk)))
        for asin, term, rank, click, conv, weeks in cur.fetchall():
            if term and len(term) >= 3:
                by.setdefault(asin, []).append(
                    [term, int(rank), float(click or 0), float(conv or 0), int(weeks)])
    cur.execute(f"SELECT MIN(REPORT_DATE), MAX(REPORT_DATE) FROM "
                f"(SELECT DISTINCT REPORT_DATE FROM {TABLE} "
                f"WHERE REPORT_DATE >= DATEADD(day, -60, CURRENT_DATE()) "
                f"ORDER BY REPORT_DATE DESC LIMIT {WEEKS})")
    first, last = cur.fetchone()
    con.close()
    meta = {"table": TABLE, "weeks": WEEKS, "data_from": str(first), "data_to": str(last),
            "asins_asked": len(asins), "asins_found": len(by),
            "terms": sum(len(v) for v in by.values()),
            "fetched": datetime.date.today().isoformat()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"meta": meta, "asked": asins, "by_asin": by}))
    _load.cache_clear()
    return meta


def refresh_if_stale(max_age: int = STALE_DAYS) -> str:
    """Pull again when the last pull is a week old, or when ASINs have
    been added since (a new Keepa competitor fetch). Never raises."""
    doc = _load()
    meta = doc.get("meta") or {}
    try:
        age = (datetime.date.today() - datetime.date.fromisoformat(meta["fetched"])).days
    except Exception:
        age = None
    new = asins_wanted() - set(doc.get("asked") or [])
    if age is not None and age < max_age and not new:
        return f"Brand Analytics: last pulled {age} day(s) ago, kept."
    try:
        m = pull()
        return (f"Brand Analytics: pulled {m['terms']:,} terms for {m['asins_found']} "
                f"of {m['asins_asked']} ASINs (weeks {m['data_from']} to {m['data_to']}).")
    except Exception as e:
        was = f"from {age} day(s) ago" if age is not None else "(none on file)"
        return (f"Brand Analytics: pull failed ({type(e).__name__}: {str(e)[:120]}); "
                f"using the previous pull {was}.")


@lru_cache(maxsize=1)
def _load() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except Exception:
        return {}


def load_meta() -> dict:
    return _load().get("meta") or {}


def for_product(data: dict, limit: int = PER_PRODUCT) -> list[dict]:
    """Search terms on which this product, or the best sellers in its
    category, are among the three most-clicked products. Most-searched
    first.

    Every real word of a term must be in the product's own text, the same
    rule as the ad terms. That drops other brands ("bose speaker", "jbl go
    5"), other languages ("bocinas bluetooth") and attributes this product
    lacks ("waterproof bluetooth speaker"), all of which the speaker best
    sellers are clicked on.
    """
    from pipeline.keywords import ad_search_terms as ads
    from pipeline.providers import competitors
    by = _load().get("by_asin") or {}
    if not by:
        return []
    details = (data or {}).get("details") or {}
    own = competitors.product_asins(details)
    comp_rows, _src = competitors.rows_for(details, title=(data or {}).get("title") or "")
    comp = [str(r.get("asin", "")).upper() for r in comp_rows if r.get("asin")]
    text = ads.product_text(data)
    have = set(ads._words(text))
    if not have:
        return []
    raw_have = set(re.findall(r"[a-z0-9]+", text.lower()))
    rivals = _rival_brands(details, comp_rows)
    terms: dict[tuple, dict] = {}
    for kind, asins in (("own listing", own), ("category best sellers", comp)):
        for a in asins:
            for term, rank, click, conv, weeks in by.get(a) or []:
                # Shoppers' raw input: "\ufffcspeaker" (an object
                # replacement character) is in the report as typed.
                term = " ".join(re.sub(r"[^\w\s&'.#/-]", " ", term).split())
                ws = [w for w in ads._words(term) if w not in ads._FILLER]
                if not ws or not all(w in have for w in ws):
                    continue
                raw = re.findall(r"[a-z0-9]+", term.lower())
                # "boxs" stems to "box" but is a misspelling; a title
                # must not repeat it. Each word must be in our text as
                # typed, or be a correct singular/plural of a word that is.
                if not all(w in raw_have or _proper_form(w, raw_have) for w in raw):
                    continue
                # Another company's name: "box usa", "apple power bank",
                # "amazon mouse". Our charger data names the iPhone, so
                # the word filter alone lets "apple" through.
                joined = " ".join(raw)
                if rivals & set(raw) or any(" " in r and f" {r} " in f" {joined} "
                                            for r in rivals):
                    continue
                # Same words in another order is the same keyword for a
                # title ("portable speaker bluetooth", "bluetooth speaker
                # portable"); the most-searched wording stays.
                key = frozenset(ws)
                k = terms.get(key)
                if k is None:
                    k = terms[key] = {"term": term, "search_rank": rank,
                                      "click_share": click, "conversion_share": conv,
                                      "clicked": 0, "own_listing": False,
                                      "match": kind}
                if rank < k["search_rank"]:
                    k.update(term=term, search_rank=rank, click_share=click,
                             conversion_share=conv)
                k["clicked"] += 1
                if kind == "own listing":
                    k["own_listing"] = True
                    k["match"] = kind
    out = sorted(terms.values(), key=lambda k: (not k["own_listing"], k["search_rank"]))
    for k in out:
        # A demand weight for score_candidate, from the rank: searches
        # fall off steeply down the ranking, so rank 280 ("bluetooth
        # speaker") outweighs rank 2.7M by about 1,000 to 1. A relative
        # figure, never shown as a volume.
        k["weight"] = round(1e6 / (k["search_rank"] + 1000), 3)
    return out[:limit]


def _proper_form(w: str, have: set[str]) -> bool:
    """Is `w` a correctly spelled singular or plural of a word we have?"""
    for base in have:
        if w == base:
            return True
        if base.endswith(("s", "x", "z", "ch", "sh")):
            plurals = {base + "es"}
        elif base.endswith("y") and len(base) > 2 and base[-2] not in "aeiou":
            plurals = {base[:-1] + "ies"}
        else:
            plurals = {base + "s"}
        if w in plurals or base in _plurals_of(w):
            return True
    return False


def _plurals_of(w: str) -> set[str]:
    if w.endswith(("s", "x", "z", "ch", "sh")):
        return {w + "es"}
    if w.endswith("y") and len(w) > 2 and w[-2] not in "aeiou":
        return {w[:-1] + "ies"}
    return {w + "s"}


def _rival_brands(details: dict, comp_rows: list[dict]) -> set[str]:
    """First words of other companies' brand names, from the category's
    best sellers (all of them, before any filtering) plus the makers
    whose names shoppers most often type with a product type. A word
    that names the category itself ("box" in BOX USA) or our own brand
    is never one."""
    from pipeline.providers import competitors
    words: set[str] = set(_COMMON_RIVALS)
    asins = competitors.product_asins(details)
    docs = [competitors.load(a) or {} for a in asins]
    brands = [str(r.get("brand") or "") for d in docs for r in d.get("competitors") or []]
    brands += [str(r.get("brand") or "") for r in comp_rows]
    for b in brands:
        first = re.findall(r"[a-z0-9]+", b.lower())[:1]
        words.update(first)
    from pipeline.keywords import ad_search_terms as ads
    leaf = set()
    for d in docs:
        leaf |= {w for w in re.findall(r"[a-z0-9]+", (d.get("category_name") or "").lower())}
    leaf |= set(re.findall(r"[a-z0-9]+", str(details.get("category") or "").lower()))
    ours = set(re.findall(r"[a-z0-9]+", str(details.get("brand") or "").lower()))
    ours |= set(re.findall(r"[a-z0-9]+", str(details.get("amazon_match_brand") or "").lower()))
    stems = {ads._stem(w) for w in leaf}
    out = {w for w in words if len(w) > 2 and w not in ours and w not in leaf
           and ads._stem(w) not in stems}
    # A whole brand name too, as a phrase: BOX USA starts with a word
    # that names the category, so its first word cannot stand for it.
    for b in brands:
        name = " ".join(re.findall(r"[a-z0-9]+", b.lower()))
        if " " in name and not (set(name.split()) <= ours):
            out.add(name)
    return out


# Makers whose names shoppers type with a product type, so they show up
# in Brand Analytics even when they are not among the 15 best sellers.
_COMMON_RIVALS = {"apple", "amazon", "samsung", "anker", "belkin", "logitech",
                  "microsoft", "dell", "hp", "lenovo", "sony", "bose", "jbl",
                  "avery", "bic", "sharpie", "post", "scotch", "uline",
                  "northwind", "office", "depot", "walmart", "target", "costco"}


if __name__ == "__main__":
    print(json.dumps(pull(), indent=1))
