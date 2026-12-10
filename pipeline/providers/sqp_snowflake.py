"""Real Search Query Performance, straight from Snowflake.

Replaces the manual Seller Central export, and with it the attribution
guesswork that export forced. The UI export is the BRAND view, which has
no ASIN column at all -- measured on the real file, 52 of 74 attributable
queries matched more than one product and one matched five, because
"wall file holder" legitimately applies to three different Northwind wall
files and the data cannot say which. Snowflake carries the ASIN view, so
every row attaches to exactly one product and there is nothing to guess.

    MKTPLACE_DEV.LANDING.AMAZON_AD_SQP
      ASIN, WEEK_START_DATE, WEEK_END_DATE, SEARCH_QUERY,
      SEARCH_QUERY_VOLUME, IMPRESSION_CNT, CLICK_CNT, CART_ADD_CNT,
      PURCHASE_CNT  (+ the share/rate/median columns)

Measured 2026-10-20: 4.1M rows, 4,128 distinct ASINs, weeks
2025-08-17..2026-09-26, and 133 of this catalog's 145 ASINs present.

Writes the SAME sqp_data/keyword_mapping.json that `sqp_import` writes
and `app._sqp_keywords` reads, so the title generator, the keyword
evidence panel and the audit trail pick it up with no other change.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT

# Load .env BEFORE the os.environ.get defaults below run. This module
# reads its settings at import, and a script run outside the Streamlit
# app has no .env loaded -- a trap this project has hit three times,
# where a missing key reads exactly like a broken lookup.
try:
    from pipeline.images import batch_runner as _br
    _br._load_env()
except Exception:
    pass

MAPPING = ROOT / "sqp_data" / "keyword_mapping.json"
META = ROOT / "sqp_data" / "_snowflake_meta.json"

ACCOUNT = os.environ.get("SNOWFLAKE_ACCOUNT", "yi30433-northwind-azure-eastus2")
USER = os.environ.get("SNOWFLAKE_USER", "")
ROLE = os.environ.get("SNOWFLAKE_ROLE", "MKTPLACE_DEV_RW_RL")
WAREHOUSE = os.environ.get("SNOWFLAKE_WAREHOUSE", "INTERACTIVE_WH")
TABLE = os.environ.get("SQP_TABLE", "MKTPLACE_DEV.LANDING.AMAZON_AD_SQP")

WEEKS = 12          # a quarter: enough to be stable, recent enough to be true
PER_SKU = 25        # what the title/bullet prompt can actually use


def connect(**kw):
    """Connect to Snowflake. On a laptop this is Azure AD via the browser
    (`externalbrowser`), with the token cached in the keychain. A hosted
    instance sets a service account instead, with no browser:

      - key-pair:  SNOWFLAKE_PRIVATE_KEY_FILE (PEM path), optional
                   SNOWFLAKE_PRIVATE_KEY_PWD. Authenticator defaults to
                   `snowflake_jwt` when a key file is given.
      - password:  SNOWFLAKE_PASSWORD, with SNOWFLAKE_AUTH=snowflake.

    SNOWFLAKE_AUTH overrides the authenticator in every case.

    The account identifier uses HYPHENS where the console URL shows
    underscores (`northwind_azure_eastus2` -> `northwind-azure-eastus2`).
    That is not cosmetic: an underscore makes TLS hostname validation
    fail against Snowflake's wildcard certificate, which looks exactly
    like a PrivateLink/VPN problem and is not one.
    """
    # DEMO_MODE: serve local fixtures, no warehouse / VPN / credentials.
    # Every warehouse query in the app funnels through this one function,
    # so this single branch takes the whole system offline for the demo.
    try:
        from pipeline.providers import warehouse_demo
        if warehouse_demo.enabled():
            return warehouse_demo.FixtureConnection()
    except Exception:
        pass

    import snowflake.connector as sc
    if not USER:
        raise RuntimeError("set SNOWFLAKE_USER (the Snowflake login name)")

    key_file = os.environ.get("SNOWFLAKE_PRIVATE_KEY_FILE")
    password = os.environ.get("SNOWFLAKE_PASSWORD")
    if key_file:
        auth = os.environ.get("SNOWFLAKE_AUTH", "snowflake_jwt")
        kw.setdefault("private_key_file", key_file)
        if os.environ.get("SNOWFLAKE_PRIVATE_KEY_PWD"):
            kw.setdefault("private_key_file_pwd", os.environ["SNOWFLAKE_PRIVATE_KEY_PWD"])
    elif password:
        auth = os.environ.get("SNOWFLAKE_AUTH", "snowflake")
        kw.setdefault("password", password)
    else:
        auth = os.environ.get("SNOWFLAKE_AUTH", "externalbrowser")
        # Only the browser flow caches a token; a service account doesn't need it.
        kw.setdefault("client_store_temporary_credential", True)

    return sc.connect(account=ACCOUNT, user=USER, role=ROLE, warehouse=WAREHOUSE,
                      authenticator=auth, login_timeout=120, **kw)


def catalog_asins(products: dict | None = None) -> dict[str, list[str]]:
    """{asin: [sku, ...]} for everything in product_data.

    A LIST, because one ASIN legitimately belongs to more than one sku:
    the two Northwind scissors color variants are a single black/white
    assorted 2-pack and share B08512NSMW. Keeping only the first sku
    (setdefault) silently left `8in_scissors` with no keywords at all
    while its twin had them -- caught because the scissors were the one
    product whose terms I had already seen in the raw query.
    """
    if products is None:
        import glob
        products = {}
        for f in glob.glob(str(ROOT / "product_data" / "*.json")):
            products[Path(f).stem] = json.load(open(f))
    out: dict[str, list[str]] = {}
    for sku, d in products.items():
        for a in ((d.get("details") or {}).get("amazon_asins") or []):
            out.setdefault(str(a).strip().upper(), []).append(sku)
    return out


# Ranked by what the ASIN ITSELF does on the query, not by the query's
# raw volume -- measured, and the difference is the whole point. For the
# Northwind scissors, raw volume puts "scissors" first (286,920 volume,
# 292 impressions, ONE click: a generic term it does not compete on),
# while its own clicks put "Northwind scissors", "Northwind stainless steel
# scissors" and "true red scissors" first -- the terms it actually
# converts on. Purchases outrank clicks outrank impressions, and the
# query's real volume is kept as the headline figure because that is
# what a human reviewing the keyword evidence wants to see.
SQL = """
SELECT ASIN,
       LOWER(TRIM(SEARCH_QUERY))        AS TERM,
       MAX(SEARCH_QUERY_VOLUME)         AS VOLUME,
       SUM(COALESCE(IMPRESSION_CNT,0))  AS IMPRESSIONS,
       SUM(COALESCE(CLICK_CNT,0))       AS CLICKS,
       SUM(COALESCE(CART_ADD_CNT,0))    AS CART_ADDS,
       SUM(COALESCE(PURCHASE_CNT,0))    AS PURCHASES
  FROM {table}
 WHERE ASIN IN ({asins})
   AND WEEK_START_DATE >= DATEADD(week, -{weeks}, CURRENT_DATE())
   AND SEARCH_QUERY IS NOT NULL
   AND LENGTH(TRIM(SEARCH_QUERY)) >= 3
 GROUP BY 1, 2
HAVING SUM(COALESCE(IMPRESSION_CNT,0)) > 0
QUALIFY ROW_NUMBER() OVER (
          PARTITION BY ASIN
          ORDER BY SUM(COALESCE(PURCHASE_CNT,0)) DESC,
                   SUM(COALESCE(CLICK_CNT,0))    DESC,
                   SUM(COALESCE(IMPRESSION_CNT,0)) DESC,
                   MAX(SEARCH_QUERY_VOLUME)      DESC) <= {per_sku}
"""


def fetch(products: dict | None = None, weeks: int = WEEKS,
          per_sku: int = PER_SKU) -> tuple[dict, dict]:
    """(mapping, meta). Mapping is {sku: [{term, weekly_volume, ...}]}."""
    asins = catalog_asins(products)
    if not asins:
        return {}, {"error": "no ASINs in product_data"}
    con = connect()
    cur = con.cursor()
    cur.execute(SQL.format(table=TABLE, weeks=weeks, per_sku=per_sku,
                           asins=",".join(f"'{a}'" for a in asins)))
    rows = cur.fetchall()
    cur.execute(f"SELECT MIN(WEEK_START_DATE), MAX(WEEK_END_DATE) FROM {TABLE}")
    first, last = cur.fetchone()
    con.close()

    mapping: dict[str, list] = {}
    for asin, term, vol, impr, clicks, carts, purch in rows:
        for sku in asins.get(asin) or ():
            mapping.setdefault(sku, []).append({
                "term": term,
                # The name every existing consumer reads. It IS weekly:
                # the table's grain is a week and VOLUME is that week's
                # figure.
                "weekly_volume": int(vol or 0),
                "asin": asin,
                "impressions": int(impr or 0),
                "clicks": int(clicks or 0),
                "cart_adds": int(carts or 0),
                "purchases": int(purch or 0),
                "match": "asin",    # exact, never ambiguous
            })
    meta = {"source": "snowflake", "table": TABLE, "weeks": weeks,
            "data_from": str(first), "data_to": str(last),
            "skus": len(mapping), "terms": sum(len(v) for v in mapping.values()),
            "asins_requested": len(asins), "fetched": datetime.date.today().isoformat()}
    return mapping, meta


def write(mapping: dict, meta: dict) -> None:
    """Replace wholesale, because this source covers the whole catalog.

    `sqp_import.write_mapping` merges, because a brand-filtered UI export
    only ever covers one brand and replacing would wipe the others. This
    query asks for every catalog ASIN at once, so a merge would instead
    preserve stale hand-built rows for products the real data now covers.
    """
    MAPPING.parent.mkdir(parents=True, exist_ok=True)
    MAPPING.write_text(json.dumps(mapping, indent=1))
    META.write_text(json.dumps(meta, indent=1))


STALE_DAYS = 7     # the table loads weekly


def load_meta() -> dict:
    try:
        return json.loads(META.read_text())
    except Exception:
        return {}


def age_days() -> int | None:
    """Days since the last pull, or None if there has not been one."""
    try:
        return (datetime.date.today()
                - datetime.date.fromisoformat(load_meta()["fetched"])).days
    except Exception:
        return None


def refresh_if_stale(max_age: int = STALE_DAYS) -> str:
    """Pull again when the last pull is max_age days old or more.

    Returns a one-line outcome and never raises: a failed pull (VPN off,
    sign-in not approved) must not stop a copy run, which then uses the
    previous pull and says how old it is.
    """
    age = age_days()
    if age is not None and age < max_age:
        return f"SQP: last pulled {age} day(s) ago, kept."
    try:
        mapping, meta = fetch()
        if not mapping:
            return f"SQP: Snowflake returned nothing ({meta.get('error', 'no rows')}); kept the previous pull."
        write(mapping, meta)
        return (f"SQP: pulled from Snowflake, {meta['terms']:,} terms for "
                f"{meta['skus']} products (data to {meta['data_to']}).")
    except Exception as e:
        was = f"from {age} day(s) ago" if age is not None else "(none on file)"
        return f"SQP: pull failed ({type(e).__name__}: {str(e)[:120]}); using the previous pull {was}."


if __name__ == "__main__":
    import sys
    m, meta = fetch(weeks=int(sys.argv[1]) if sys.argv[1:] else WEEKS)
    print(json.dumps(meta, indent=1))
    if "--dry-run" not in sys.argv:
        write(m, meta)
        print(f"wrote {MAPPING}")
