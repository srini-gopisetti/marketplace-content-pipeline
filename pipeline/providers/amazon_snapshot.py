"""Amazon's own record of our listings, read from Snowflake instead of Keepa.

Northwind already lands its SP-API output in Snowflake, so this is
Amazon's data, a day or a few days old, with no Keepa tokens:

    MKTPLACE_DEV.LANDING.AMAZON_PRE_LANDING_CATALOG_ITEMS
        Amazon's catalog record (what a shopper sees): title, bullets,
        description, brand, color, model and part number, pack fields.
        Refreshed about every 3-4 days.
    MKTPLACE_DEV.LANDING.AMAZON_LISTING_ITEMS
        Our listing as Amazon holds it: status, price, stock and every
        issue Amazon raised. A full snapshot every day.

Item Highlights is NOT in either table, so the discrepancy report no
longer compares it.

`pull()` takes the ASINs recorded in product_data and writes
reports/_amazon_content_<date>.json; `load()` reads the newest one.
"""
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
OUT_DIR = ROOT / "reports"
L = "MKTPLACE_DEV.LANDING.AMAZON_LISTING_ITEMS"
C = "MKTPLACE_DEV.LANDING.AMAZON_PRE_LANDING_CATALOG_ITEMS"

_SQL = f"""
with want as (select value::string asin from table(flatten(input => parse_json(%s)))),
cat as (
  select * from {C}
  where report_date >= dateadd(day, -21, (select max(report_date) from {C}))
    and asin in (select asin from want)
  qualify row_number() over (partition by asin order by report_date desc) = 1),
lst as (
  select asin,
    listagg(distinct sku, ', ') within group (order by sku) skus,
    max(iff(status = 'BUYABLE', 1, 0)) buyable,
    any_value(status) status,
    max(offer_price_amount) price,
    max(report_date) listing_date,
    listagg(distinct iff(issue_severity = 'ERROR',
            issue_code || ': ' || left(issue_message, 600), null), ' || ') errors
  from {L}
  where report_date = (select max(report_date) from {L}) and asin in (select asin from want)
  group by asin)
select w.asin, c.report_date catalog_date,
  c.attributes_item_name[0]:value::string title,
  c.attributes_bullet_point::string bullets,
  c.attributes_product_description[0]:value::string description,
  c.attributes_brand[0]:value::string brand,
  c.attributes_color[0]:value::string color,
  c.attributes_model_number[0]:value::string model,
  c.attributes_part_number[0]:value::string part_number,
  c.attributes_item_package_quantity[0]:value::float package_qty,
  c.attributes_unit_count[0]:value::float unit_count,
  l.skus, l.buyable, l.status, l.price, l.listing_date, l.errors
from want w left join cat c on c.asin = w.asin left join lst l on l.asin = w.asin
"""


def product_asins(product_dir: Path | None = None) -> dict[str, list[str]]:
    """{sku: [asin, ...]} from product_data, in recorded order."""
    out = {}
    for p in sorted((product_dir or ROOT / "product_data").glob("*.json")):
        try:
            d = json.loads(p.read_text()).get("details", {})
        except Exception:
            continue
        a = [str(x).strip().upper() for x in d.get("amazon_asins") or [] if str(x).strip()]
        if a:
            out[p.stem] = a
    return out


def _bullets(raw) -> list[str]:
    if not raw:
        return []
    try:
        return [str(b.get("value", "")).strip() for b in json.loads(raw) if b.get("value")]
    except (ValueError, AttributeError):
        return []


def pull(asins: list[str] | None = None, path: Path | None = None) -> Path:
    from pipeline.images import batch_runner
    batch_runner._load_env()
    from pipeline.providers import sqp_snowflake
    want = sorted(set(asins or [a for v in product_asins().values() for a in v]))
    con = sqp_snowflake.connect()
    cur = con.cursor()
    cur.execute(_SQL, (json.dumps(want),))
    cols = [d[0].lower() for d in cur.description]
    rows = {}
    for r in cur.fetchall():
        r = dict(zip(cols, r))
        r["bullets"] = _bullets(r["bullets"])
        rows[r["asin"]] = r
    con.close()
    OUT_DIR.mkdir(exist_ok=True)
    path = path or OUT_DIR / f"_amazon_content_{datetime.date.today():%Y%m%d}.json"
    path.write_text(json.dumps({"pulled": datetime.datetime.now().isoformat(timespec="seconds"),
                                "asins": rows}, default=str, indent=1))
    return path


def latest() -> Path | None:
    files = sorted(OUT_DIR.glob("_amazon_content_*.json"))
    return files[-1] if files else None


_CACHE: dict = {}


def load(path: Path | None = None) -> dict:
    """{"pulled": ..., "asins": {asin: row}}, or an empty one if never pulled."""
    path = path or latest()
    if not path:
        return {"pulled": "", "asins": {}}
    key = (str(path), path.stat().st_mtime)
    if _CACHE.get("key") != key:
        _CACHE.update(key=key, data=json.loads(path.read_text()))
    return _CACHE["data"]


def for_sku(sku: str, details: dict, data: dict | None = None) -> dict | None:
    """Amazon's record for one of our products: the first recorded ASIN
    that Amazon's catalog has, else the first that is at least listed."""
    data = data or load()
    rows = [data["asins"].get(str(a).upper()) for a in details.get("amazon_asins") or []]
    rows = [r for r in rows if r]
    for r in rows:
        if r.get("catalog_date"):
            return r
    return rows[0] if rows else None


# "...conflict with Amazon catalog value(s): 'manufacturer' (Merchant [en_US: X] /
#  Amazon [en_US: Y, ...])"
_CONFLICT = re.compile(r"'([a-z_]+)'\s*\(Merchant \[(?:en_US: )?([^\]]*?)\]\s*/\s*Amazon \[(?:en_US: )?([^,\]]*)")


def catalog_conflicts(errors: str | None) -> list[tuple[str, str, str]]:
    """(attribute, our value, Amazon's value) from Amazon's own error 8541,
    'listing data is different from what's already in the Amazon catalog'."""
    out = []
    for e in (errors or "").split(" || "):
        if e.startswith("8541"):
            out += [(a, m.strip(), z.strip()) for a, m, z in _CONFLICT.findall(e)]
    return out


if __name__ == "__main__":
    p = pull()
    d = load(p)
    n = len(d["asins"])
    print(f"{p}: {n} ASINs, {sum(1 for r in d['asins'].values() if r.get('catalog_date'))} "
          f"in the catalog, {sum(1 for r in d['asins'].values() if r.get('status'))} listed")
