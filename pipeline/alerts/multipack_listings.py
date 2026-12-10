"""Multipack listing checks: why a pack variation is missing, unbuyable,
or shows no price per unit on Amazon.

Asked for in the 2026-11-02 meeting with the content lead. The problems she
listed, and the data each is checked against:

* the variation doesn't show on the product page
    -> the child is not attached to a parent, or its parent's list of
       children doesn't include it ("Not attached"); or the listing has
       no live offer ("Not buyable": DISCOVERABLE, no price, no stock)
* "2 pack" / "2 PACK" / "2 pk" as separate options
    -> two siblings whose variation values mean the same pack once
       normalised ("Duplicate pack name")
* no price per unit
    -> unit count or its unit type missing ("No unit count")
* legacy unit of measure
    -> siblings in one family use different unit types, e.g. Count and
       Fluid Ounces ("Mixed unit types")
* pack count in the title disagrees with Amazon's package quantity
    ("Pack count mismatch")
* Amazon's own error-level listing issues ("Listing error")

What this CANNOT see: whether Amazon actually renders the variation or
the price per unit on the page. These are the data problems that cause
them to go missing; a listing whose data is all correct and still does
not show needs Amazon (a case or a BSK).

Sources (Snowflake, both refreshed daily, no Keepa tokens):
    MKTPLACE_DEV.LANDING.AMAZON_LISTING_ITEMS            our listings
    MKTPLACE_DEV.LANDING.AMAZON_PRE_LANDING_CATALOG_ITEMS Amazon's catalog

The pull takes about a minute and is saved to reports/, so the app and
re-runs read the file and need no Snowflake login.

Usage:
    python multipack_listings.py --pull     # refresh from Snowflake
    python multipack_listings.py            # report from the last pull
    python multipack_listings.py --asins asins.txt   # only these
Writes reports/multipack_listings_<date>.xlsx.
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
from collections import defaultdict
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
OUT_DIR = ROOT / "reports"
L = "MKTPLACE_DEV.LANDING.AMAZON_LISTING_ITEMS"
C = "MKTPLACE_DEV.LANDING.AMAZON_PRE_LANDING_CATALOG_ITEMS"


# ------------------------------------------------------------------ pull

# The last LOADS daily loads, not just the latest. One load is not a
# reliable picture (measured 2026-11-04): 1,306 seller SKUs were in the
# 11/3 load and missing from 11/4, 2,021 the reverse, and the catalog-wide
# BUYABLE count fell 28,680 -> 25,253 overnight. Read from one day, "Not
# attached" went 43 -> 14 and "Not buyable" 232 -> 314 with nothing
# changed on Amazon. So a listing is present if it is in ANY of these
# loads, and buyable if it was buyable on ANY of them; status, name and
# errors come from the latest load it appears in.
LOADS = 3

_SQL_OURS = f"""
with dts as (select distinct report_date dt from {L} order by dt desc limit {LOADS}),
d as (select max(dt) dt from dts),
raw as (select * from {L} where report_date in (select dt from dts) and asin is not null),
last as (select asin, max(report_date) ld from raw group by asin),
lst as (
  select r.asin,
         listagg(distinct r.sku, ', ') within group (order by r.sku) skus,
         max(iff(r.status='BUYABLE',1,0)) buyable,
         count(distinct r.report_date) days_seen,
         count(distinct iff(r.status='BUYABLE', r.report_date, null)) buyable_days,
         max(iff(r.report_date=l.ld, r.status, null)) status,
         max(r.offer_price_amount) price,
         max(r.fulfillable_quantity) qty,
         max(iff(r.fulfillment_channel='DEFAULT',1,0)) merchant,
         max(iff(r.report_date=l.ld, r.item_name, null)) listing_name,
         listagg(distinct iff(r.report_date=l.ld and r.issue_severity='ERROR',
                 r.issue_code || ': ' || left(r.issue_message, 160), null), ' | ') errors
  from raw r join last l on l.asin=r.asin
  group by r.asin),
cat as (
  select * from {C}
  where report_date >= dateadd(day,-14,(select max(report_date) from {C}))
    and asin in (select asin from lst)
  qualify row_number() over (partition by asin order by report_date desc)=1)
select l.*, (select dt from d) listing_date,
  c.report_date catalog_date,
  c.attributes_item_name[0]:value::string title,
  c.attributes_unit_count[0]:value::float unit_count,
  c.attributes_unit_count[0]:type:value::string unit_type,
  c.attributes_item_package_quantity[0]:value::float package_qty,
  c.attributes_number_of_items[0]:value::float number_of_items,
  c.attributes_size[0]:value::string size_name,
  c.attributes_style[0]:value::string style_name,
  c.attributes_package_size_name[0]:value::string package_size_name,
  c.attributes_color[0]:value::string color_name,
  c.relationships::string rel
from lst l left join cat c on c.asin=l.asin
"""

_SQL_PARENTS = f"""
select asin, relationships::string rel, attributes_item_name[0]:value::string title
from {C}
where report_date >= dateadd(day,-14,(select max(report_date) from {C}))
  and asin in ({{asins}})
qualify row_number() over (partition by asin order by report_date desc)=1
"""


def _rel(raw: str | None) -> dict:
    """{parent, theme, attrs, children} from a RELATIONSHIPS value."""
    out = {"parents": [], "theme": None, "attrs": [], "children": []}
    if not raw:
        return out
    try:
        js = json.loads(raw)
    except ValueError:
        return out
    for mk in js or []:
        for r in mk.get("relationships") or []:
            out["parents"] += r.get("parentAsins") or []
            out["children"] += r.get("childAsins") or []
            vt = r.get("variationTheme") or {}
            out["theme"] = out["theme"] or vt.get("theme")
            out["attrs"] = out["attrs"] or vt.get("attributes") or []
    return out


def pull(path: Path | None = None) -> Path:
    from pipeline.images import batch_runner
    batch_runner._load_env()
    from pipeline.providers import sqp_snowflake
    con = sqp_snowflake.connect()
    cur = con.cursor()
    cur.execute(_SQL_OURS)
    cols = [d[0].lower() for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    parents = set()
    for r in rows:
        parents.update(_rel(r.get("rel"))["parents"])
    prow = []
    ps = sorted(parents)
    for i in range(0, len(ps), 5000):
        chunk = ",".join("'" + a + "'" for a in ps[i:i + 5000])
        cur.execute(_SQL_PARENTS.format(asins=chunk))
        prow += [{"asin": a, "rel": r, "title": t} for a, r, t in cur.fetchall()]
    con.close()
    OUT_DIR.mkdir(exist_ok=True)
    path = path or OUT_DIR / f"_multipack_pull_{datetime.date.today():%Y%m%d}.json"
    path.write_text(json.dumps({"pulled": datetime.datetime.now().isoformat(timespec="seconds"),
                                "listings": rows, "parents": prow}, default=str))
    return path


def latest_pull() -> Path | None:
    files = sorted(OUT_DIR.glob("_multipack_pull_*.json"))
    return files[-1] if files else None


# ---------------------------------------------------------------- checks

PRIORITY = {"Not attached": "high", "Not buyable": "high", "Duplicate pack name": "high",
            "One option live": "high", "No unit count": "medium",
            "Mixed unit types": "medium", "Pack count mismatch": "medium",
            "Price per unit": "low", "Listing error": "low", "Not ours": "low"}
_PRIO_ORDER = {"high": 0, "medium": 1, "low": 2}

# "2 pack", "2-PACK", "2pk", "pack of 2", "2/pack", "2 ct", "2 count"
_PACK_RE = re.compile(
    r"\b(\d{1,3})\s*[-/]?\s*(?:pack|pk|pck|pks|ct|count)s?\b"
    r"|\bpack\s+of\s+(\d{1,3})\b", re.I)


def pack_in(text: str | None) -> int | None:
    if not text:
        return None
    m = _PACK_RE.search(text.replace("‑", "-").replace("–", "-"))
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def norm_value(v: str | None) -> str:
    """The pack a variation value means, ignoring how it's written.

    "2 Pack", "2-PACK", "2pk", "Pack of 2" -> "pack:2". Anything else is
    lowercased with punctuation and spacing collapsed, so "22 Inch" and
    "22-inch" also match.
    """
    if v is None:
        return ""
    n = pack_in(str(v))
    rest = _PACK_RE.sub(" ", str(v))
    rest = re.sub(r"[^a-z0-9]+", " ", rest.lower()).strip()
    return (f"pack:{n} " + rest).strip() if n else rest


_ATTR_FIELD = {"number_of_items": "number_of_items", "size": "size_name",
               "size_name": "size_name", "style": "style_name", "style_name": "style_name",
               "item_package_quantity": "package_qty", "package_size_name": "package_size_name",
               "color": "color_name", "color_name": "color_name"}


def _variation_values(r: dict, attrs: list[str]) -> dict[str, str]:
    out = {}
    for a in attrs:
        f = _ATTR_FIELD.get(a.lower())
        if f and r.get(f) not in (None, ""):
            v = r[f]
            out[a] = str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
    return out


def load(path: Path | None = None) -> dict:
    path = path or latest_pull()
    if not path:
        raise FileNotFoundError("no pull yet: run `python multipack_listings.py --pull`")
    return json.loads(Path(path).read_text())


def _restrict(asins_filter) -> set[str] | None:
    if not asins_filter:
        return None
    return {a.strip().upper() for a in asins_filter if a and a.strip()}


def _n(x) -> str:
    return "-" if x in (None, "") else f"{float(x):g}"


_PARENT_SKU = re.compile(r"^VIRTUALSKUSET_(.+)_PARENT$", re.I)


def build(data: dict, asins_filter=None) -> tuple[list[dict], list[dict]]:
    """(findings, checked). One finding per problem per child ASIN.

    A multipack family is one of OUR virtual variation parents: a
    listing whose seller SKU is VIRTUALSKUSET_<sku>_PARENT (413 families
    on 2026-11-03). Ordinary variation parents are SKUSet_<n>_PARENT and
    are left out. With asins_filter, only families containing one of
    those ASINs are checked, plus any listed ASIN that is in no family.
    """
    only = _restrict(asins_filter)
    ours = {r["asin"]: r for r in data["listings"]}
    by_sku = {}
    for r in data["listings"]:
        r["_rel"] = _rel(r.get("rel"))
        for s in (r.get("skus") or "").split(", "):
            by_sku[s] = r
    parent_cat = {p["asin"]: _rel(p["rel"]) for p in data["parents"]}

    families = []                          # (parent row, rel, named child sku)
    for r in data["listings"]:
        for s in (r.get("skus") or "").split(", "):
            m = _PARENT_SKU.match(s)
            if m:
                rel = r["_rel"] if r["_rel"]["children"] else parent_cat.get(r["asin"], r["_rel"])
                families.append((r, rel, m.group(1)))
                break

    findings, checked = [], []

    def add(r, fam, check, detail):
        findings.append({"asin": r["asin"], "skus": r.get("skus") or "",
                         "title": r.get("title") or r.get("listing_name") or "",
                         "parent": fam["asin"], "parent_title": fam.get("title") or "",
                         "theme": fam["_theme"] or "", "check": check,
                         "priority": PRIORITY[check], "detail": detail})

    claimed = defaultdict(list)            # parent -> our children that point at it
    for a, r in ours.items():
        for p in r["_rel"]["parents"]:
            claimed[p].append(a)

    in_family = set()
    for prow, rel, named in families:
        par = prow["asin"]
        prow["_theme"] = rel["theme"]
        attrs = rel["attrs"]
        listed = list(rel["children"])
        members = list(dict.fromkeys(listed + claimed.get(par, [])
                                     + ([by_sku[named]["asin"]] if named in by_sku else [])))
        if only is not None and not (set(members) & only):
            continue
        in_family.update(members)
        kids = [ours[k] for k in members if k in ours]
        checked += kids
        if named not in by_sku:
            findings.append({"asin": "", "skus": named, "title": prow.get("title") or "",
                             "parent": par, "parent_title": prow.get("title") or "",
                             "theme": rel["theme"] or "", "check": "Not attached",
                             "priority": PRIORITY["Not attached"],
                             "detail": f"The family is named after seller SKU {named}, "
                             "but no live listing has that SKU."})
        for k in members:
            if k not in ours:
                findings.append({"asin": k, "skus": "", "title": "", "parent": par,
                                 "parent_title": prow.get("title") or "",
                                 "theme": rel["theme"] or "", "check": "Not ours",
                                 "priority": PRIORITY["Not ours"],
                                 "detail": "Listed as a child of our parent but not one of "
                                 "our listings (another seller's ASIN, or since closed)."})
        for r in kids:
            a = r["asin"]
            if a not in listed:
                add(r, prow, "Not attached", f"Points at parent {par}, but the parent's "
                    "list of children doesn't include it, so it won't show as an option.")
            elif par not in r["_rel"]["parents"]:
                own = r["_rel"]["parents"]
                add(r, prow, "Not attached", f"In {par}'s list of children, but its own "
                    "catalog record " + (f"names parent {', '.join(own)}." if own
                                         else "has no parent."))
            why = []
            if not r.get("buyable"):
                n = r.get("days_seen")
                why.append(f"not buyable in any of the last {n} daily loads (status "
                           f"{r.get('status') or 'missing'})" if n else
                           f"status {r.get('status') or 'missing'}")
            if r.get("price") in (None, 0, 0.0):
                why.append("no offer price")
            if r.get("merchant") == 0 and not r.get("qty"):
                why.append("no stock")
            if why:
                add(r, prow, "Not buyable", "; ".join(why).capitalize() + ". A variation "
                    "with no live offer is hidden from the selector.")
            if r.get("catalog_date") is None:
                add(r, prow, "No unit count", "Not in Amazon's catalog report, so unit "
                    "count can't be checked.")
            elif not r.get("unit_count"):
                add(r, prow, "No unit count", "Unit count is empty, so Amazon can't show "
                    "a price per unit.")
            elif not r.get("unit_type"):
                add(r, prow, "No unit count", f"Unit count {r['unit_count']:g} has no unit "
                    "type, so Amazon can't show a price per unit.")
            vals = _variation_values(r, attrs)
            vp = next((pack_in(v) for v in vals.values() if pack_in(v)), None)
            tp = pack_in(r.get("title")) or pack_in(r.get("listing_name"))
            nums = {int(x) for x in (r.get("unit_count"), r.get("package_qty"))
                    if x and float(x).is_integer()}
            if vp and nums and vp not in nums:
                add(r, prow, "Pack count mismatch", f"The selector says {vp} pack; unit "
                    f"count is {_n(r.get('unit_count'))} and package quantity "
                    f"{_n(r.get('package_qty'))}.")
            if r.get("errors"):
                add(r, prow, "Listing error", r["errors"])

        if not kids:
            continue
        types = {r.get("unit_type") for r in kids if r.get("unit_type")}
        if len(types) > 1:
            by = ", ".join(f"{r['asin']}: {r.get('unit_type')}" for r in kids if r.get("unit_type"))
            for r in kids:
                add(r, prow, "Mixed unit types", f"Siblings use different unit types ({by}); "
                    "price per unit can't be compared across them.")
        live = [r for r in kids if r.get("buyable") and r.get("price")]
        if len(kids) > 1 and len(live) < 2:
            for r in kids:
                add(r, prow, "One option live", f"Only {len(live)} of {len(kids)} options "
                    "can be bought, so the pack selector shows no choice.")
        groups = defaultdict(list)
        for r in kids:
            vals = _variation_values(r, attrs)
            if vals:
                key = tuple(sorted((x, norm_value(v)) for x, v in vals.items()))
                groups[key].append((r, vals))
        for key, mem in groups.items():
            if len(mem) > 1:
                shown = "; ".join(f"{r['asin']} = " + ", ".join(v.values()) for r, v in mem)
                for r, _ in mem:
                    add(r, prow, "Duplicate pack name", "Siblings with the same option "
                        f"written differently or twice: {shown}.")
        pu = sorted(((r["unit_count"], r["price"] / r["unit_count"], r) for r in live
                     if r.get("unit_count")), key=lambda t: t[0])
        for (n1, u1, r1), (n2, u2, r2) in zip(pu, pu[1:]):
            if n2 > n1 and u2 > u1 * 1.01:
                add(r2, prow, "Price per unit", f"{n2:g} units cost ${u2:.2f} each, more "
                    f"than ${u1:.2f} each in the {n1:g}-unit option ({r1['asin']}).")

    if only is not None:
        for a in sorted(only - in_family):
            r = ours.get(a)
            if r is None:
                findings.append({"asin": a, "skus": "", "title": "", "parent": "",
                                 "parent_title": "", "theme": "", "check": "Not ours",
                                 "priority": PRIORITY["Not ours"],
                                 "detail": "Not in our listings report."})
                continue
            checked.append(r)
            findings.append({"asin": a, "skus": r.get("skus") or "",
                             "title": r.get("title") or r.get("listing_name") or "",
                             "parent": ", ".join(r["_rel"]["parents"]), "parent_title": "",
                             "theme": "", "check": "Not attached",
                             "priority": PRIORITY["Not attached"],
                             "detail": "Not in any of our multipack families"
                             + (f" (its parent {', '.join(r['_rel']['parents'])} is not one "
                                "of ours)." if r["_rel"]["parents"] else "; it has no parent.")})

    findings.sort(key=lambda f: (_PRIO_ORDER[f["priority"]], f["check"], f["parent"], f["asin"]))
    for f in findings:
        f["id"] = f"{f['asin'] or f['skus']}|{f['parent']}|{f['check']}"
    return findings, checked


# ------------------------------------------------------------- decisions

DECISIONS = ["", "Fixed", "Fix in ProductHub", "Needs Amazon case", "Not a problem"]


def decisions_path() -> Path:
    from pipeline.review import review
    return review._review_dir() / "multipack_listing_decisions.json"


def load_decisions() -> dict:
    p = decisions_path()
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        return {}


def save_decision(rid: str, decision: str, notes: str, by: str) -> None:
    d = load_decisions()
    d[rid] = {"decision": decision, "notes": notes, "by": by,
              "at": datetime.datetime.now().isoformat(timespec="seconds")}
    p = decisions_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1))


# ---------------------------------------------------------------- output

def write_xlsx(findings: list[dict], checked: list[dict], path: Path,
               decisions: dict | None = None, pulled: str = "") -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    decisions = decisions or {}
    wb = Workbook()
    ws = wb.active
    ws.title = "Findings"
    head = ["Priority", "Check", "ASIN", "Seller SKU", "Title", "Parent ASIN",
            "Family", "Variation theme", "Detail", "Decision", "Notes", "Decided by"]
    ws.append(head)
    fill = {"high": "F8D7DA", "medium": "FFF3CD", "low": "E2E3E5"}
    for f in findings:
        d = decisions.get(f["id"], {})
        ws.append([f["priority"], f["check"], f["asin"], f["skus"], f["title"], f["parent"],
                   f["parent_title"], f["theme"], f["detail"], d.get("decision", ""), d.get("notes", ""),
                   d.get("by", "")])
        ws.cell(ws.max_row, 1).fill = PatternFill("solid", fgColor=fill[f["priority"]])
    for c in ws[1]:
        c.font = Font(bold=True)
    for col, w in zip("ABCDEFGHIJKL", (9, 20, 13, 16, 50, 13, 34, 18, 70, 18, 30, 14)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    s = wb.create_sheet("Summary")
    s.append(["Multipack ASINs checked", len(checked)])
    s.append(["With at least one finding", len({f["asin"] or f["skus"] for f in findings})])
    s.append(["Data pulled", pulled])
    s.append([])
    s.append(["Check", "Priority", "ASINs"])
    counts = defaultdict(set)
    for f in findings:
        counts[f["check"]].add(f["asin"] or f["skus"])
    for chk, pr in PRIORITY.items():
        s.append([chk, pr, len(counts.get(chk, ()))])
    s.append([])
    s.append(["Not visible in this data: whether Amazon actually displays the variation "
              "or the price per unit. These are the data problems that cause it."])
    s.column_dimensions["A"].width = 32
    wb.save(path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", action="store_true", help="refresh from Snowflake first")
    ap.add_argument("--asins", help="file with one ASIN per line (else: detect multipacks)")
    a = ap.parse_args(argv)
    if a.pull:
        print("pulled", pull())
    data = load()
    only = Path(a.asins).read_text().split() if a.asins else None
    findings, checked = build(data, only)
    OUT_DIR.mkdir(exist_ok=True)
    out = write_xlsx(findings, checked, OUT_DIR /
                     f"multipack_listings_{datetime.date.today():%Y%m%d}.xlsx",
                     load_decisions(), data.get("pulled", ""))
    print(f"{len(checked)} multipack ASINs, {len(findings)} findings -> {out}")


if __name__ == "__main__":
    main()
