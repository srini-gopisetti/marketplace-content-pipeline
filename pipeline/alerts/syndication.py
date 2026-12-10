"""Readiness to list a Northwind Amazon product on Walmart and Target.

Deliberately NOT a feed generator yet. Both marketplaces define their
required attributes PER PRODUCT TYPE, in spec files that live behind
their partner portals -- Walmart's bulk template makes you pick the
Spec Product Type before it will even show you the rest of the columns,
and Target's per-category attribute lists come from its own approved
value lists. So a hardcoded required-field list would be invention, and
this module checks only what can be checked from real data plus rules
with a named source.

The source of record is the PIM, not Amazon. Measured across 40 real
products: the PIM carries `upc` (80%), `uom`/`uomQty` and `unspscCode`
(100%); Amazon gives back none of the first and nothing like the third.
Amazon's own classification is also unsafe to map from -- this project
has two office chairs typed PAPER_TOWEL and staple removers browse-noded
under Business Envelopes -- so category mapping starts from UNSPSC.

CONFIDENCE: the identifier rules below are from third-party seller
guides, not the partner portals, and are marked as such per rule. They
are good enough to sort a catalog into "ready / needs a decision /
blocked" and NOT good enough to submit against. Verify each against
Seller Center and the Target Plus partner portal before a real feed.
"""
from __future__ import annotations

import json
import re

# Northwind' own GS1 company prefix, read off the real data rather than
# looked up: all 32 valid GTINs in the 40-product sample normalise to a
# 13-digit form starting 0718103, and the two case-level GTIN-14s are
# indicator 5 + that same prefix. It matters because a prefix we own
# means a missing GTIN can be MINTED rather than exempted.
GS1_PREFIX = "0718103"

MARKETPLACE_ID_RULES: dict[str, dict] = {
    "walmart": {
        "label": "Walmart Marketplace",
        "accepts": (12, 13, 14),
        # Walmart's WFS item spec 5.0 reduced setup to Product ID GTIN
        # plus dimensions and removed the separate Each/Case/Inner Pack/
        # Pallet/Orderable GTIN fields. SOURCE: Walmart developer
        # changelog, dated 2025 -- re-check the current spec version.
        "note": "Accepts GTIN/UPC/ISBN/EAN under its Product ID policy.",
        "confidence": "medium -- developer changelog plus seller guides",
        "exemption": ("disputed: one source says there is no general GTIN "
                      "exemption program, another says eligible items may "
                      "qualify. Confirm in Seller Center."),
    },
    "target": {
        "label": "Target Plus",
        "accepts": (12,),
        # Tighter than Walmart on every axis found: 12-digit UPC only,
        # GS1-issued (reseller codes rejected), no "00" prefix, and the
        # value LOCKS after approval so a mistake needs a support case.
        # SOURCE: ChannelEngine, SunriseQR, Podean, Shopify connector
        # docs -- consistent with each other, none of them Target's own.
        "note": "12-digit GS1 UPC only; locks after approval.",
        "confidence": "medium -- four independent seller guides agree",
        "exemption": "none found; assume a GTIN is mandatory.",
    },
}

# A unit of measure that is not a single consumer item needs a human to
# say what gets listed. EA is the only one that needs nothing.
UOM_NEEDS_DECISION = {
    "EA": None,                      # Each -- list it as-is
    "ST": "set",                     # Set
    "PK": "pack",                    # Pack
    "BX": "box",                     # Box
    "DZ": "dozen",                   # Dozen
    "CT": "carton",                  # Carton
    "CS": "case",
    "PL": "pallet",                  # not a marketplace item in any normal sense
    "RL": "roll",
    "BG": "bag",
}
# Above this count, listing the outer unit as a single marketplace item
# is the unusual choice rather than the default, so it is surfaced even
# when the UOM alone would not have raised it.
BULK_QTY = 24


def gtin_check_digit_ok(gtin: str) -> bool:
    """GS1 mod-10. Weights alternate 3/1 from the right of the body."""
    if not re.fullmatch(r"\d{8,14}", gtin or ""):
        return False
    body, cd = gtin[:-1], int(gtin[-1])
    total = sum(int(c) * (3 if i % 2 == 0 else 1)
                for i, c in enumerate(reversed(body)))
    return (10 - total % 10) % 10 == cd


def normalise_gtin(raw) -> dict:
    """Classify one PIM `upc` value.

    Returns {"raw", "gtin12", "gtin13", "kind", "ok", "why"}. `kind` is
    "item" for a consumer-level code and "case" for a GTIN-14, which is
    an outer-pack code and is NOT interchangeable with the item's own --
    submitting one as the item identifier is a real error, not a format
    difference, and two of 32 sampled PIM values are case codes.
    """
    s = str(raw or "").strip()
    out = {"raw": s, "gtin12": None, "gtin13": None, "gtin14": None, "kind": None,
           "ok": False, "why": ""}
    if not s or s.upper() in ("N/A", "NA", "NONE", "NULL"):
        out["why"] = "no UPC recorded in the PIM"
        return out
    if not re.fullmatch(r"\d+", s):
        out["why"] = f"not numeric: {s!r}"
        return out
    if not gtin_check_digit_ok(s):
        out["why"] = "check digit fails -- both marketplaces validate it"
        return out

    if len(s) == 14 and s.startswith("0"):
        # Indicator digit 0 is not a pack code: by GS1's definition a
        # GTIN-14 starting 0 IS the GTIN-13 (and, if that starts 0 too,
        # the UPC-12) padded out. Treating these as case codes blocked
        # 1,014 real items in the 2026-10-27 Snowflake pull.
        s = s[1:]
    if len(s) == 14:
        # Indicator 1-8: a pack/case code. It identifies the PACK, which is
        # exactly right when the pack is the item being listed and wrong
        # when the each is. Walmart takes GTIN-14 -- measured 2026-10-27,
        # 1,721 live Walmart listings carry the same GTIN-14 the PIM has --
        # so it is usable there; Target wants 12 digits and cannot take it.
        out.update(kind="case", gtin13=s[1:], gtin14=s, why=(
            "GTIN-14 pack/case code (indicator " + s[0] + "). It identifies "
            "the pack, so it is right only if the pack is the listed unit. "
            "Walmart accepts it; Target needs the each's own 12-digit UPC."))
        return out
    if len(s) == 13:
        out["gtin13"] = s
        out["gtin12"] = s[1:] if s.startswith("0") else None
        out["kind"] = "item"
        out["ok"] = True
        if out["gtin12"] is None:
            out["why"] = ("13-digit EAN with a non-zero first digit, so it has "
                          "no 12-digit form -- Target wants 12.")
        return out
    if len(s) == 12:
        out.update(gtin12=s, gtin13="0" + s, kind="item", ok=True)
        return out
    out["why"] = f"{len(s)} digits -- not a UPC-12, EAN-13 or GTIN-14"
    return out


def gtin_for(marketplace: str, norm: dict) -> tuple[str | None, str]:
    """The identifier to submit to one marketplace, or why we cannot."""
    rules = MARKETPLACE_ID_RULES[marketplace]
    if norm.get("gtin14") and 14 in rules["accepts"]:
        return norm["gtin14"], ""
    if not norm["ok"]:
        return None, norm["why"] or "no usable GTIN"
    if 12 in rules["accepts"] and len(rules["accepts"]) == 1:
        if norm["gtin12"]:
            if norm["gtin12"].startswith("00"):
                return None, 'starts "00", which Target rejects'
            return norm["gtin12"], ""
        return None, "no 12-digit form available"
    return norm["gtin13"] or norm["gtin12"], ""


def uom_decision(uom: str | None, qty) -> dict:
    """Whether a human has to say what unit gets listed."""
    code = (str(uom or "").split(":")[0].strip().upper() or "?")
    try:
        n = int(float(qty))
    except (TypeError, ValueError):
        n = None
    label = UOM_NEEDS_DECISION.get(code, code.lower() or "unknown")
    needed = label is not None or (n is not None and n > BULK_QTY)
    return {"uom": code, "qty": n, "unit": label,
            "needs_decision": bool(needed),
            "why": ("" if not needed else
                    (f"sold as a {label} of {n}" if label and n and n > 1 else
                     f"sold as a {label}" if label else
                     f"a single each that contains {n}")
                    + " -- someone has to say whether the marketplace item is "
                      "the outer unit or a single each")}


def readiness(sku: str, pim: dict) -> dict:
    """One product's readiness, per marketplace, from PIM data alone."""
    norm = normalise_gtin(pim.get("upc"))
    uom = uom_decision(pim.get("uom"), pim.get("uomQty"))
    row = {
        "sku": sku,
        "item": pim.get("sku") or sku,
        "title": (pim.get("skuName") or "")[:70],
        "brand": pim.get("brandName") or "",
        "unspsc": (pim.get("unspscCode") or "").strip(),
        "merch_category": pim.get("merchantCategory") or "",
        "gtin_kind": norm["kind"] or "missing",
        "gtin_note": norm["why"],
        "uom": uom["uom"], "uom_qty": uom["qty"],
        "unit_decision": uom["needs_decision"],
        "unit_note": uom["why"],
        "has_images": bool(pim.get("marketplaceImages") or pim.get("imageIdToUrl")),
        "has_description": bool((pim.get("description") or "").strip()),
        "mpn": pim.get("manufacturerPartNumber") or "",
    }
    for mp in MARKETPLACE_ID_RULES:
        gid, why = gtin_for(mp, norm)
        blockers = []
        if not gid:
            blockers.append(f"identifier: {why}")
        if not row["brand"]:
            blockers.append("no brand")
        if not row["has_images"]:
            blockers.append("no images")
        row[f"{mp}_id"] = gid or ""
        row[f"{mp}_blockers"] = "; ".join(blockers)
        row[f"{mp}_ready"] = not blockers
    return row


def load_pim_snapshot(path="syndication_data/pim_snapshot.json") -> dict:
    with open(path) as f:
        return json.load(f)


def report(snapshot: dict | None = None) -> list[dict]:
    snap = snapshot if snapshot is not None else load_pim_snapshot()
    return [readiness(sku, pim) for sku, pim in sorted(snap.items())]


# ------------------------------------------------------------------ listing data
# Everything a marketplace item setup needs that we can establish from
# real data. Each entry says WHERE the value came from, because the
# whole point of this sheet is that a human can audit it before upload.
#
# Measured coverage across the 143-product catalog:
#   shipping weight + L/W/H      143/143  (sellUnitlngth x pkgWidth x pkgHeight)
#   unit count                   143/143  (uomQty; Amazon agrees on 15 of 18
#                                          cross-checkable, and the 3 that
#                                          disagree are Amazon listings whose
#                                          own numberOfItems is unset)
#   brand, images, description,
#   UNSPSC, MPN                  143/143
#   consumer GTIN                127/143  (124 from PIM, 3 recovered from Amazon)
#
# `sellUnitlngth` is the sell unit's LENGTH, not a separate measure: it is
# the longest of the three in 97% of products, and for wall_file_holder it
# reproduces 13.0 x 3.69 x 7.16 exactly -- dimensions this project had
# already verified independently against the spec sheet.

def shipping_box(pim: dict) -> dict:
    """Shipping L/W/H and weight. 100% populated across the catalog.

    PIM has no `pkgLength` under any name; `sellUnitlngth` is it. Checked
    rather than assumed -- see the module note above.
    """
    a = pim.get("attributes") or {}
    def num(v):
        try:
            f = float(str(v or "").strip())
            return f if f > 0 else None
        except ValueError:
            return None
    return {"length_in": num(a.get("sellUnitlngth")),
            "width_in": num(a.get("pkgWidth")),
            "height_in": num(a.get("pkgHeight")),
            "weight_lb": num(a.get("pkgweight")),
            "source": "PIM attributes: sellUnitlngth / pkgWidth / pkgHeight / pkgweight"}


def unit_count(pim: dict, live: dict | None = None) -> dict:
    """How many consumer units are in the thing we would list.

    `uomQty` is populated for every product, so this is DERIVED and not a
    question for a human -- which corrects an earlier framing of mine that
    lumped it in with the genuinely commercial choice below. The live
    Amazon listing is used only as a cross-check: where its own
    numberOfItems disagrees, that is worth a look, and on this catalog
    it was Amazon's field that was unset rather than PIM being wrong.
    """
    try:
        n = int(float(pim.get("uomQty")))
    except (TypeError, ValueError):
        n = None
    amz = (live or {}).get("number_of_items")
    amz = amz if isinstance(amz, int) and amz > 0 else None
    # Amazon's numberOfItems defaults to 1 and is widely left unset. Where
    # PIM says a pack and Amazon says 1, that is a MISSING value, not a
    # contradiction -- confirmed on two listings whose own titles say
    # "2-Pack" and "3-Pack" while the field reads 1. Treating it as a
    # disagreement sent 17 products to a human for no reason.
    unset = amz == 1 and (n or 0) > 1
    if unset:
        amz = None
    return {"count": n, "amazon_count": amz, "amazon_unset": unset,
            "agrees": None if (n is None or amz is None) else n == amz,
            "source": "PIM uomQty" + ("" if amz is None else
                                      f"; Amazon numberOfItems={amz}")}


def listing_row(sku: str, pim: dict, live: dict | None = None) -> dict:
    """One product, assembled and validated, ready to map into a template."""
    r = readiness(sku, pim)
    # Where the PIM has no consumer GTIN, or only a case-level GTIN-14,
    # the live Amazon listing may carry the real one. Measured: recovers
    # 3 of the 19 PIM could not supply. Only accepted if it validates as
    # a consumer-level code, so a second case code cannot sneak in.
    if r["gtin_kind"] in ("missing", "case"):
        alt = normalise_gtin((live or {}).get("upc"))
        if alt["ok"] and alt["kind"] == "item":
            r["gtin_kind"] = "item (from the Amazon listing)"
            r["gtin_note"] = f"PIM had no usable GTIN; Amazon supplies {alt['raw']}"
            for mp in MARKETPLACE_ID_RULES:
                gid, why = gtin_for(mp, alt)
                blockers = [b for b in (r[f"{mp}_blockers"] or "").split("; ")
                            if b and not b.startswith("identifier:")]
                if not gid:
                    blockers.append(f"identifier: {why}")
                r[f"{mp}_id"] = gid or ""
                r[f"{mp}_blockers"] = "; ".join(blockers)
                r[f"{mp}_ready"] = not blockers
    box, cnt = shipping_box(pim), unit_count(pim, live)
    a = pim.get("attributes") or {}
    imgs = list((pim.get("marketplaceImages") or {}).values()) or \
           list((pim.get("imageIdToUrl") or {}).values())
    r.update({
        "unit_count": cnt["count"],
        "unit_count_agrees_with_amazon": cnt["agrees"],
        "ship_length_in": box["length_in"], "ship_width_in": box["width_in"],
        "ship_height_in": box["height_in"], "ship_weight_lb": box["weight_lb"],
        "item_width_in": a.get("itemWidth") or "", "item_height_in": a.get("itemHeight") or "",
        "color": pim.get("trueColor") or "",
        "manufacturer": pim.get("manufacturerName") or "",
        "description": (pim.get("description") or "").strip(),
        "primary_image": pim.get("primaryImage") or "",
        "image_count": len(imgs),
        "amazon_asin": (pim.get("asins") or [""])[0] if pim.get("asins") else "",
        "amazon_title": (live or {}).get("title") or "",
    })
    # The one thing still genuinely a human's call, now that count and
    # dimensions are derived: WHICH unit is the sellable item. The live
    # Amazon listing is a strong default -- that configuration has already
    # been chosen and is selling -- so this asks only where there is no
    # live listing to copy, or where Amazon and PIM disagree.
    needs = (r["unit_decision"] and
             (cnt["amazon_count"] is None or cnt["agrees"] is False))
    r["list_as_decision_needed"] = bool(needs)
    r["list_as_suggested"] = (
        "each" if r["uom"] == "EA" else
        f"{r['uom'].lower()} of {cnt['count']}" if cnt["count"] else r["uom"].lower())
    return r


# ------------------------------------------------------------------ the sheet
# Two deliberately separate things:
#
#  staging_sheet()  -- every value a marketplace needs, under OUR column
#                      names, validated, auditable. Complete today.
#  to_template()    -- the same values written into a marketplace's OWN
#                      downloaded template, which is the file that can
#                      actually be uploaded.
#
# They are separate because the uploadable file's column headers are
# defined per product type by Walmart and Target and live behind their
# partner portals. Inventing those headers would produce a file that
# fails validation on upload, which is worse than not producing one -- so
# to_template() reads the real template rather than guessing at it.

SHEET_COLUMNS = [
    ("sku", "Northwind SKU / item number"),
    ("item", "PIM sku"),
    ("title", "PIM skuName"),
    ("brand", "PIM brandName"),
    ("manufacturer", "PIM manufacturerName"),
    ("mpn", "PIM manufacturerPartNumber"),
    ("walmart_id", "GTIN-13 for Walmart"),
    ("target_id", "UPC-12 for Target"),
    ("gtin_kind", "item | case | missing"),
    ("gtin_note", "why, if it is not usable"),
    ("unit_count", "units per sellable item (PIM uomQty)"),
    ("uom", "PIM unit of measure"),
    ("unit_count_agrees_with_amazon", "cross-check vs the live listing"),
    ("list_as_suggested", "which unit to list"),
    ("list_as_decision_needed", "TRUE only where Amazon cannot settle it"),
    ("ship_length_in", "sellUnitlngth"),
    ("ship_width_in", "pkgWidth"),
    ("ship_height_in", "pkgHeight"),
    ("ship_weight_lb", "pkgweight"),
    ("item_width_in", "PIM itemWidth, sparse"),
    ("item_height_in", "PIM itemHeight, sparse"),
    ("color", "PIM trueColor"),
    ("unspsc", "UNSPSC code -- map categories from THIS, not Amazon"),
    ("merch_category", "Northwind merchantCategory"),
    ("description", "PIM description"),
    ("image_count", "images available"),
    ("primary_image", "primary image URL"),
    ("amazon_asin", "the live ASIN"),
    ("amazon_title", "the live Amazon title, for reference"),
    ("walmart_ready", "no blockers found"),
    ("walmart_blockers", ""),
    ("target_ready", "no blockers found"),
    ("target_blockers", ""),
]


def listing_rows(snapshot: dict | None = None,
                 live_dir: str = "live_listings") -> list[dict]:
    import os
    snap = snapshot if snapshot is not None else load_pim_snapshot()
    out = []
    for sku, pim in sorted(snap.items()):
        live = None
        p = os.path.join(live_dir, f"{sku}.json")
        if os.path.exists(p):
            try:
                with open(p) as f:
                    live = json.load(f)
            except Exception:
                live = None
        out.append(listing_row(sku, pim, live))
    return out


def staging_sheet(path: str, rows: list[dict] | None = None) -> str:
    """Write the staging workbook: data, a legend, and the open items."""
    import pandas as pd
    rows = rows if rows is not None else listing_rows()
    cols = [c for c, _ in SHEET_COLUMNS]
    df = pd.DataFrame([{c: r.get(c, "") for c in cols} for r in rows])
    # Identifiers MUST stay text. Left alone, pandas types an all-digit
    # column as numeric and Excel writes 0718103410762 as 718103410762.0
    # -- the leading zero silently gone and a float suffix added, on the
    # exact field both marketplaces validate. Found on the first sheet
    # written, 2026-10-19; a dropped zero would fail at upload with no
    # obvious cause. dtype=str is not enough on its own because the
    # values are built before the frame, so these are coerced here.
    for c in ("walmart_id", "target_id", "unspsc", "mpn", "sku", "item",
              "unit_count", "amazon_asin"):
        if c in df.columns:
            df[c] = df[c].apply(lambda v: "" if v in (None, "") else str(v))
    legend = pd.DataFrame([{"column": c, "where it comes from": w}
                           for c, w in SHEET_COLUMNS])
    blocked = pd.DataFrame([
        {"sku": r["sku"], "title": r["title"],
         "what is missing": r["target_blockers"] or r["walmart_blockers"]}
        for r in rows if not (r["walmart_ready"] and r["target_ready"])])
    decide = pd.DataFrame([
        {"sku": r["sku"], "title": r["title"], "uom": r["uom"],
         "unit_count": r["unit_count"], "suggested": r["list_as_suggested"],
         "why": r["unit_note"]}
        for r in rows if r["list_as_decision_needed"]])
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="listings", index=False)
        legend.to_excel(w, sheet_name="where each value came from", index=False)
        if len(blocked):
            blocked.to_excel(w, sheet_name="blocked - needs a GTIN", index=False)
        if len(decide):
            decide.to_excel(w, sheet_name="needs a unit decision", index=False)
    return path


def to_template(template_path: str, out_path: str, mapping: dict[str, str],
                rows: list[dict] | None = None, header_row: int = 1) -> dict:
    """Fill a marketplace's OWN template, so the result is uploadable.

    `mapping` is {their column header: our column name}. Their headers
    are per product type and come from the portal, so they are an INPUT
    here rather than something this module claims to know. Columns of
    theirs we have no value for are left empty and reported, which is the
    list of what still has to be sourced or decided.
    """
    import pandas as pd
    rows = rows if rows is not None else listing_rows()
    tpl = pd.read_excel(template_path, header=header_row - 1)
    their = list(tpl.columns)
    filled, empty = [], []
    data = {}
    for col in their:
        ours = mapping.get(col)
        if ours:
            data[col] = [r.get(ours, "") for r in rows]
            filled.append(col)
        else:
            data[col] = [""] * len(rows)
            empty.append(col)
    pd.DataFrame(data, columns=their).to_excel(out_path, index=False)
    return {"out": out_path, "their_columns": len(their),
            "filled": filled, "still_empty": empty}
