"""Walmart / Target readiness for EVERY Northwind SKU live on Amazon.

`syndication.py` checks readiness from the PIM, one ProductHub call per
product, which was fine for the 143-product catalog and is not for the
~62,000 items Northwind has live on Amazon. Everything it reads is also in
Snowflake, so this pulls it in three queries and runs the SAME
`syndication.listing_row` over it -- one set of rules, two data sources.

    Amazon   MKTPLACE_DEV.STAGING.AMAZON_ACTIVE_LISTINGS_TGT  (daily load)
    PIM      PRODUCT.PRODUCT_CURATED.PRODUCT_MASTER           (one row per SKU)
    Walmart  MKTPLACE_DEV.STAGING.WALMART_ITEMS_TGT           (daily load)

The PRODUCT_MASTER columns were matched to ProductHub's fields by MEASUREMENT
against the 143-product PIM snapshot, not by name (2026-10-27):

    ProductHub field        PRODUCT_MASTER column        agreement
    upc                 UPC_RETAIL_CD                142/142
    uom, uomQty         SELL_UOM_DELIVERY_CD/_QTY    142/142
    unspscCode          UNSPSC_CD                    142/142
    sellUnitlngth etc.  SELL_UNIT_LENGTH/WIDTH/
                        HEIGHT/WEIGHT_AMT            142/142
    manufacturerPartNo  MODEL_DELIVERY_NUM           141/142
    skuName             PRODUCT_NM                   141/142
    merchantCategory    (none -- PPH class is the
                        nearest, 48/142, so it is
                        reported under its own name)

UPC_DELIVERY_CD agreed on only 129, and the retail/delivery UOM columns
on 60 -- picking by name would have been wrong.

Two things the 143-product version had that this cannot have at scale:
* the live Amazon numberOfItems, which settled most "which unit do we
  list" questions. Without it every non-EA unit is flagged for a human.
* ProductHub's color. Not in PRODUCT_MASTER.

What it adds: Walmart's own feed carries the GTIN Walmart already
accepted for an item, used (after validation) where the PIM has none or
has only a case-level code -- the same role the live Amazon UPC played.

    python syndication_snowflake.py            # pull + write the workbook
    python syndication_snowflake.py --cached   # rebuild from the parquet
"""
from __future__ import annotations

import argparse
import datetime
import re
from pathlib import Path

import pandas as pd

from pipeline.alerts import syndication as syn
from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
DATA = ROOT / "marketplace_data"

AMAZON = "MKTPLACE_DEV.STAGING.AMAZON_ACTIVE_LISTINGS_TGT"
PIM = "PRODUCT.PRODUCT_CURATED.PRODUCT_MASTER"
WALMART = "MKTPLACE_DEV.STAGING.WALMART_ITEMS_TGT"

# Seller SKUs start with the Northwind item number ("24469378NAVNS_..."); the
# ~1,800 "amzn.gr..." SKUs are Amazon-generated and carry none, so they
# cannot be joined to the PIM and are counted rather than silently lost.
_ITEM = r"^[0-9]+"

AMAZON_SQL = f"""
WITH d AS (SELECT MAX(TO_DATE(ROW_INSRT_TMS)) d FROM {AMAZON})
SELECT REGEXP_SUBSTR(SELLER_SKU, '{_ITEM}')                      AS ITEM,
       LISTAGG(DISTINCT ASIN1, ' ')                              AS ASINS,
       LISTAGG(DISTINCT SPLIT_PART(SPLIT_PART(SRC_FILE_NM,'/',-1),'-',1), ' ')
                                                                 AS ACCOUNTS,
       MAX(QUANTITY)                                             AS AMAZON_QTY,
       MAX(ITEM_NAME)                                            AS AMAZON_TITLE,
       MAX(PRICE)                                                AS AMAZON_PRICE,
       MAX(IFF(FULFILLMENT_CHANNEL ILIKE 'AMAZON%', 1, 0))       AS FBA,
       MAX(d.d)                                                  AS SNAPSHOT
  FROM {AMAZON}, d
 WHERE TO_DATE(ROW_INSRT_TMS) = d.d
 GROUP BY 1
"""

PIM_COLS = ["SKU_NUM", "PRODUCT_NM", "BRAND_NM", "MANUFACTURER_NM",
            "MODEL_DELIVERY_NUM", "UPC_RETAIL_CD", "UPC_MASTER_CASE_PACK_CD",
            "SELL_UOM_DELIVERY_CD", "SELL_UOM_DELIVERY_QTY", "UNSPSC_CD",
            "HIERARCHY_PPH_SUPERCATEGORY_NM", "HIERARCHY_PPH_CATEGORY_NM",
            "HIERARCHY_PPH_CLASS_NM", "SELL_UNIT_LENGTH_AMT",
            "SELL_UNIT_WIDTH_AMT", "SELL_UNIT_HEIGHT_AMT",
            "SELL_UNIT_WEIGHT_AMT", "IMAGE_URL", "IMAGE_SECONDARY_1_URL",
            "IMAGE_SECONDARY_2_URL", "IMAGE_SECONDARY_3_URL",
            "IMAGE_SECONDARY_4_URL", "PRODUCT_WEB_DSCR", "OWN_BRAND_IND",
            "INTENT_TO_SELL_MARKETPLACE_IND", "HAZMAT_CD",
            "PURCHASE_STATUS_CD", "DISCONTINUED_BY_MANUFACTURER_IND",
            "COUNTRY_OF_ORIGIN_NM", "ROW_STATUS_CD"]

# Two keys, because the Amazon seller SKU carries one of two numbering
# schemes. Most start with the Northwind SKU (SKU_NUM); 19,736 are 7-digit
# NAV item numbers starting 3 (NAV_INT_ITEM_NUM) -- measured 2026-10-27,
# 17,824 of those resolve to exactly one Northwind SKU and 64 to two, which
# are reported rather than guessed. Only CORP rows carry a SKU_NUM; the
# AZ/SR/US/IM/PW rows are wholesaler records of the same product.
_AMZ_ITEMS = f"""
        SELECT DISTINCT REGEXP_SUBSTR(SELLER_SKU, '{_ITEM}') i
          FROM {AMAZON}
         WHERE TO_DATE(ROW_INSRT_TMS) =
               (SELECT MAX(TO_DATE(ROW_INSRT_TMS)) FROM {AMAZON})"""

PIM_SQL = f"""
SELECT 'sku' AS MATCHED_BY, TO_VARCHAR(SKU_NUM) AS KEY, {", ".join(PIM_COLS)}
  FROM {PIM}
 WHERE PRODUCT_SOURCE_CD = 'CORP'
   AND TO_VARCHAR(SKU_NUM) IN ({_AMZ_ITEMS})
UNION ALL
SELECT 'nav' AS MATCHED_BY, NAV_INT_ITEM_NUM AS KEY, {", ".join(PIM_COLS)}
  FROM {PIM}
 WHERE PRODUCT_SOURCE_CD = 'CORP' AND SKU_NUM IS NOT NULL
   AND NAV_INT_ITEM_NUM IN ({_AMZ_ITEMS})
"""

# The Walmart table is HOURLY reports from several Walmart seller accounts
# (one load holds ~30 rows per SKU), and one item can be published in one
# account and archived in another. So: each account's latest report, then
# live if ANY account has it published and active. Taking MAX() over the
# status text instead -- which an earlier ad-hoc count did -- picks
# 'UNPUBLISHED' over 'PUBLISHED' alphabetically and undercounted live
# items roughly sixfold (5,980 vs 35,915).
WALMART_SQL = f"""
WITH d AS (SELECT MAX(TO_DATE(ROW_INSRT_TMS)) d FROM {WALMART}),
r AS (
  SELECT REGEXP_SUBSTR(SKU, '{_ITEM}') AS ITEM,
         SPLIT_PART(SPLIT_PART(SRC_FILE_NM, '/', -1), '-', 1) AS ACCT,
         GTIN, PUBLISH_STATUS, LIFECYCLE_STATUS, PRODUCT_CATEGORY
    FROM {WALMART}, d
   WHERE TO_DATE(ROW_INSRT_TMS) = d.d
     AND REGEXP_SUBSTR(SKU, '{_ITEM}') IS NOT NULL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY SKU, ACCT
                             ORDER BY SRC_FILE_NM DESC, SRC_ROW_NMB DESC) = 1)
SELECT ITEM,
       MAX(IFF(PUBLISH_STATUS = 'PUBLISHED' AND LIFECYCLE_STATUS = 'ACTIVE', 1, 0))
                                                         AS WALMART_LIVE,
       LISTAGG(DISTINCT ACCT, ' ')                       AS WALMART_ACCOUNTS,
       LISTAGG(DISTINCT IFF(PUBLISH_STATUS = 'PUBLISHED'
               AND LIFECYCLE_STATUS = 'ACTIVE', ACCT, NULL), ' ')
                                                         AS WALMART_LIVE_ACCOUNTS,
       LISTAGG(DISTINCT PUBLISH_STATUS || '/' || LIFECYCLE_STATUS, ' ')
                                                         AS WALMART_STATUSES,
       MAX_BY(GTIN, IFF(PUBLISH_STATUS = 'PUBLISHED', 1, 0)) AS WALMART_GTIN,
       MAX(PRODUCT_CATEGORY)                             AS WALMART_CATEGORY
  FROM r
 GROUP BY 1
"""


def _frame(cur, sql: str) -> pd.DataFrame:
    cur.execute(sql)
    cols = [c[0] for c in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=cols)


def fetch(stamp: str | None = None) -> dict[str, Path]:
    """Pull all three sources into marketplace_data/ as parquet."""
    from pipeline.providers import sqp_snowflake
    stamp = stamp or f"{datetime.date.today():%Y%m%d}"
    DATA.mkdir(exist_ok=True)
    con = sqp_snowflake.connect()
    cur = con.cursor()
    out = {}
    for name, sql in (("amazon", AMAZON_SQL), ("pim", PIM_SQL),
                      ("walmart", WALMART_SQL)):
        df = _frame(cur, sql)
        p = DATA / f"syn_{name}_{stamp}.parquet"
        # Identifiers as TEXT: a numeric column drops the leading zero
        # of 0718103... -- the exact field both marketplaces validate.
        df = df.astype({c: str for c in df.columns if df[c].dtype == object})
        df.to_parquet(p)
        out[name] = p
        print(f"{name}: {len(df):,} rows -> {p.name}")
    con.close()
    return out


def latest(name: str) -> Path:
    files = sorted(DATA.glob(f"syn_{name}_*.parquet"))
    if not files:
        raise SystemExit(f"no cached {name} pull -- run without --cached")
    return files[-1]


def _s(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip()
    return "" if s.lower() in ("nan", "none") else s


def to_pim(r: dict) -> dict:
    """One PRODUCT_MASTER row in the shape `syndication` reads from ProductHub."""
    imgs = [_s(r.get(c)) for c in ("IMAGE_URL", "IMAGE_SECONDARY_1_URL",
                                   "IMAGE_SECONDARY_2_URL", "IMAGE_SECONDARY_3_URL",
                                   "IMAGE_SECONDARY_4_URL")]
    imgs = [i for i in imgs if i]
    return {
        "sku": _s(r.get("SKU_NUM")),
        "skuName": _s(r.get("PRODUCT_NM")),
        "brandName": _s(r.get("BRAND_NM")),
        "manufacturerName": _s(r.get("MANUFACTURER_NM")),
        "manufacturerPartNumber": _s(r.get("MODEL_DELIVERY_NUM")),
        "upc": _s(r.get("UPC_RETAIL_CD")),
        "uom": _s(r.get("SELL_UOM_DELIVERY_CD")),
        "uomQty": _s(r.get("SELL_UOM_DELIVERY_QTY")),
        "unspscCode": _s(r.get("UNSPSC_CD")),
        # Not ProductHub's merchantCategory (no such column here); the PPH class
        # is the nearest and is labeled as what it is in the sheet.
        "merchantCategory": _s(r.get("HIERARCHY_PPH_CLASS_NM")),
        "description": _s(r.get("PRODUCT_WEB_DSCR")),
        "primaryImage": imgs[0] if imgs else "",
        "imageIdToUrl": {str(i): u for i, u in enumerate(imgs)},
        "attributes": {"sellUnitlngth": r.get("SELL_UNIT_LENGTH_AMT"),
                       "pkgWidth": r.get("SELL_UNIT_WIDTH_AMT"),
                       "pkgHeight": r.get("SELL_UNIT_HEIGHT_AMT"),
                       "pkgweight": r.get("SELL_UNIT_WEIGHT_AMT")},
    }


_STOP = {"the", "and", "for", "with", "pack", "inch", "count", "each"}


def _overlap(a, b) -> float:
    """Share of the shorter title's words found in the other one."""
    wa = set(re.findall(r"[a-z0-9]{3,}", _s(a).lower())) - _STOP
    wb = set(re.findall(r"[a-z0-9]{3,}", _s(b).lower())) - _STOP
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


def build(amazon: pd.DataFrame, pim: pd.DataFrame,
          walmart: pd.DataFrame) -> pd.DataFrame:
    amazon = amazon[amazon["ITEM"].map(_s) != ""].copy()
    by_sku = pim[pim.MATCHED_BY == "sku"].drop_duplicates("KEY")
    nav = pim[pim.MATCHED_BY == "nav"]
    nsku = nav.groupby("KEY")["SKU_NUM"].nunique()
    ambiguous = set(nsku[nsku > 1].index)
    nav = nav[~nav.KEY.isin(ambiguous)].drop_duplicates("KEY")
    # An item number can match BOTH ways: 1,570 NAV-looking numbers also hit
    # a SKU_NUM, usually an empty shell row with no product name (measured
    # 2026-10-27). Pick whichever match's name agrees with the Amazon title;
    # a tie keeps the SKU match.
    title = dict(zip(amazon.ITEM, amazon.AMAZON_TITLE))
    sku_by = by_sku.set_index("KEY")
    both = set(nav.KEY) & set(sku_by.index)
    use_nav = {k for k in both
               if _overlap(title.get(k), nav.loc[nav.KEY == k, "PRODUCT_NM"].iloc[0])
               > _overlap(title.get(k), sku_by.at[k, "PRODUCT_NM"])}
    by_sku = by_sku[~by_sku.KEY.isin(use_nav)]
    nav = nav[~nav.KEY.isin(set(by_sku.KEY))]
    pim = pd.concat([by_sku, nav]).rename(columns={"KEY": "ITEM"})
    df = amazon.merge(pim, on="ITEM", how="left")
    # Walmart's seller SKUs use the SAME numbering as Amazon's: measured,
    # 17,445 of 17,824 NAV-matched items are on Walmart under the NAV
    # number and only 92 under the resolved Northwind SKU. So the Amazon item
    # number is tried first, the resolved SKU only as a fallback.
    wm_keys = set(walmart["ITEM"])
    df["WM_KEY"] = [i if i in wm_keys else (_s(s).split(".")[0] or i)
                    for i, s in zip(df.ITEM, df.SKU_NUM)]
    df = df.merge(walmart.rename(columns={"ITEM": "WM_KEY"}), on="WM_KEY", how="left")

    rows = []
    for r in df.to_dict("records"):
        item = r["ITEM"]
        in_pim = bool(_s(r.get("SKU_NUM")))
        pim_d = to_pim(r) if in_pim else {"sku": item}
        asins = _s(r.get("ASINS")).split()
        pim_d["asins"] = asins
        # Walmart's accepted GTIN stands in for the live Amazon UPC that
        # listing_row falls back to: used only if the PIM has none or a
        # case code, and only if it validates as a consumer-level code.
        live = {"upc": _s(r.get("WALMART_GTIN")).lstrip("0").zfill(12)
                if _s(r.get("WALMART_GTIN")) else "",
                "title": _s(r.get("AMAZON_TITLE"))}
        row = syn.listing_row(item, pim_d, live)
        if row["gtin_kind"] == "item (from the Amazon listing)":
            row["gtin_kind"] = "item (from Walmart's feed)"
            row["gtin_note"] = row["gtin_note"].replace("Amazon supplies",
                                                        "Walmart's feed has")
        if not in_pim:
            why = ("NAV number matches two Northwind SKUs" if item in ambiguous
                   else "not in PRODUCT_MASTER")
            for mp in syn.MARKETPLACE_ID_RULES:
                row[f"{mp}_ready"] = False
                row[f"{mp}_blockers"] = why
        live_wm = _s(r.get("WALMART_LIVE")) in ("1", "1.0")
        row.update({
            "in_pim": in_pim,
            "matched_by": _s(r.get("MATCHED_BY")),
            "northwind_sku": _s(r.get("SKU_NUM")).split(".")[0],
            "walmart_accounts": _s(r.get("WALMART_ACCOUNTS")),
            "walmart_live_accounts": _s(r.get("WALMART_LIVE_ACCOUNTS")),
            "walmart_statuses": _s(r.get("WALMART_STATUSES")),
            "own_brand": _s(r.get("OWN_BRAND_IND")) == "Y",
            "intent_to_sell_marketplace": _s(r.get("INTENT_TO_SELL_MARKETPLACE_IND")),
            "hazmat": _s(r.get("HAZMAT_CD")),
            "purchase_status": _s(r.get("PURCHASE_STATUS_CD")),
            "discontinued_by_mfr": _s(r.get("DISCONTINUED_BY_MANUFACTURER_IND")),
            "pph_supercategory": _s(r.get("HIERARCHY_PPH_SUPERCATEGORY_NM")),
            "pph_category": _s(r.get("HIERARCHY_PPH_CATEGORY_NM")),
            "amazon_asin": " ".join(asins),
            "amazon_accounts": _s(r.get("ACCOUNTS")),
            "amazon_qty": _s(r.get("AMAZON_QTY")),
            "amazon_price": _s(r.get("AMAZON_PRICE")),
            "walmart_status": (
                "live" if live_wm else
                "set up, not published" if _s(r.get("WALMART_ACCOUNTS")) else
                "never on Walmart"),
            "walmart_category": _s(r.get("WALMART_CATEGORY")),
        })
        rows.append(row)
    return pd.DataFrame(rows)


SHEET_EXTRA = [
    ("in_pim", "found in PRODUCT_MASTER"),
    ("own_brand", "PRODUCT_MASTER OWN_BRAND_IND"),
    ("walmart_status", "live / set up, not published / never on Walmart"),
    ("walmart_live_accounts", "Walmart seller accounts where it is published + active"),
    ("walmart_accounts", "every Walmart seller account that has it set up"),
    ("walmart_statuses", "each account's latest PUBLISH/LIFECYCLE status"),
    ("northwind_sku", "the Northwind SKU this item resolved to"),
    ("matched_by", "sku = item number IS the SKU; nav = NAV item number"),
    ("walmart_category", "Walmart's own product category"),
    ("amazon_accounts", "Amazon seller account(s): fap / sbs / moi / hit"),
    ("amazon_qty", "Amazon listed quantity"),
    ("amazon_price", "Amazon price"),
    ("pph_supercategory", "Northwind PPH super-category"),
    ("pph_category", "Northwind PPH category"),
    ("intent_to_sell_marketplace", "PRODUCT_MASTER INTENT_TO_SELL_MARKETPLACE_IND"),
    ("hazmat", "PRODUCT_MASTER HAZMAT_CD -- Walmart/Target restrict hazmat"),
    ("purchase_status", "PRODUCT_MASTER PURCHASE_STATUS_CD"),
    ("discontinued_by_mfr", "PRODUCT_MASTER DISCONTINUED_BY_MANUFACTURER_IND"),
]
_RENAMED = {"merch_category": "PPH class (NOT ProductHub merchantCategory)",
            "item": "PRODUCT_MASTER SKU_NUM", "title": "PRODUCT_NM",
            "brand": "BRAND_NM", "manufacturer": "MANUFACTURER_NM",
            "mpn": "MODEL_DELIVERY_NUM", "unit_count": "SELL_UOM_DELIVERY_QTY",
            "uom": "SELL_UOM_DELIVERY_CD", "ship_length_in": "SELL_UNIT_LENGTH_AMT",
            "ship_width_in": "SELL_UNIT_WIDTH_AMT",
            "ship_height_in": "SELL_UNIT_HEIGHT_AMT",
            "ship_weight_lb": "SELL_UNIT_WEIGHT_AMT",
            "description": "PRODUCT_WEB_DSCR",
            "amazon_title": "Amazon listing title"}
_DROP = {"item_width_in", "item_height_in", "color",
         "unit_count_agrees_with_amazon"}   # no source at this scale


def summary(df: pd.DataFrame) -> pd.DataFrame:
    def n(mask):
        return int(mask.sum())
    ob = df["own_brand"]
    lines = [
        ("Northwind items live on Amazon", len(df), n(ob)),
        ("  found in PRODUCT_MASTER", n(df["in_pim"]), n(df["in_pim"] & ob)),
        ("    via a NAV item number", n(df.matched_by == "nav"), n((df.matched_by == "nav") & ob)),
        ("Already live on Walmart", n(df.walmart_status == "live"),
         n((df.walmart_status == "live") & ob)),
        ("Set up on Walmart, not published", n(df.walmart_status == "set up, not published"),
         n((df.walmart_status == "set up, not published") & ob)),
        ("Never on Walmart", n(df.walmart_status == "never on Walmart"),
         n((df.walmart_status == "never on Walmart") & ob)),
        ("Walmart: no blockers", n(df.walmart_ready), n(df.walmart_ready & ob)),
        ("Walmart: no blockers AND not live there yet",
         n(df.walmart_ready & (df.walmart_status != "live")),
         n(df.walmart_ready & (df.walmart_status != "live") & ob)),
        ("Target: no blockers", n(df.target_ready), n(df.target_ready & ob)),
        ("Usable item GTIN from PIM", n(df.gtin_kind == "item"), n((df.gtin_kind == "item") & ob)),
        ("  ... recovered from Walmart's feed", n(df.gtin_kind.str.contains("Walmart")),
         n(df.gtin_kind.str.contains("Walmart") & ob)),
        ("Pack/case GTIN-14 only (Walmart OK, Target not)", n(df.gtin_kind == "case"),
         n((df.gtin_kind == "case") & ob)),
        ("No usable GTIN", n(df.gtin_kind == "missing"), n((df.gtin_kind == "missing") & ob)),
        ("Sold as a pack/box/case -- unit decision", n(df.list_as_decision_needed),
         n(df.list_as_decision_needed & ob)),
        ("Hazmat flagged", n(df.hazmat == "Y"), n((df.hazmat == "Y") & ob)),
    ]
    return pd.DataFrame(lines, columns=["", "all items", "own brand"])


def write(df: pd.DataFrame, path: Path) -> Path:
    cols = [c for c, _ in syn.SHEET_COLUMNS if c not in _DROP] + \
           [c for c, _ in SHEET_EXTRA if c not in [x for x, _ in syn.SHEET_COLUMNS]]
    out = df[[c for c in cols if c in df.columns]].copy()
    for c in ("walmart_id", "target_id", "unspsc", "mpn", "sku", "item",
              "unit_count", "amazon_asin"):
        if c in out:
            out[c] = out[c].map(lambda v: "" if v is None or v != v else str(v))
    legend = [(c, _RENAMED.get(c, w)) for c, w in syn.SHEET_COLUMNS if c not in _DROP] \
        + SHEET_EXTRA
    gtin_fix = out[~out.walmart_ready & out.walmart_blockers.str.startswith("identifier")]
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        summary(df).to_excel(w, sheet_name="summary", index=False)
        out.to_excel(w, sheet_name="all Amazon items", index=False)
        out[out.own_brand & (out.walmart_status != "live")].to_excel(
            w, sheet_name="own brand not on Walmart", index=False)
        gtin_fix.to_excel(w, sheet_name="blocked on GTIN", index=False)
        pd.DataFrame(legend, columns=["column", "where it comes from"]).to_excel(
            w, sheet_name="where each value came from", index=False)
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cached", action="store_true",
                    help="rebuild from the latest parquet pulls, no Snowflake")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if not a.cached:
        fetch()
    am, pm, wm = (pd.read_parquet(latest(n)) for n in ("amazon", "pim", "walmart"))
    df = build(am, pm, wm)
    stamp = re.search(r"(\d{8})", latest("amazon").name).group(1)
    df.to_parquet(DATA / f"syn_readiness_{stamp}.parquet")
    out = a.out or DATA / f"marketplace_readiness_{stamp}.xlsx"
    write(df, out)
    print(summary(df).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
