"""Listing copy from a ProductHub-style workbook: which tab needs what, which
rows, and a product record built from the row itself.

Built for "Missing_content.xlsx" (2026-10-22): one workbook, one tab per
gap -- "No Title", "No bullets", "No images" -- every row a full ProductHub
product export (SKU, SKU Name, Description, Brand Name, Merchant
Category, Bullet 1-5, dimensions, materials, Amazon ASIN, ...).

Two decisions worth knowing:

* The TAB NAME says what is missing, so it decides what the run is for.
  "title" -> titles, "bullet" -> bullets, "image" -> not copy at all (it
  belongs on the Generate Images page, and is reported, not run).
* The product comes from the ROW, not a live lookup. The sheet IS the
  ProductHub record, so reading it is free, needs no VPN, and is the only
  source that works for a product with no title yet. A product already
  in the local catalog still wins, because that record may carry
  curation the export does not.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
STAGED = ROOT / "curated_listings" / "sheet_products"

_ID_NAMES = ("sku", "item number", "item #", "northwind sku", "asin")


def tab_purpose(name: str) -> str:
    n = (name or "").lower()
    if "image" in n or "photo" in n:
        return "images"
    if "title" in n:
        return "titles"
    if "bullet" in n:
        return "bullets"
    return "copy"


PURPOSE_LABEL = {"titles": "needs titles", "bullets": "needs bullets",
                 "images": "needs images (use Generate Images)",
                 "copy": "titles and bullets"}


def check_complete(path: str) -> str | None:
    """A plain-English reason the file cannot be read, or None.

    An .xlsx is a zip, and a zip keeps its table of contents at the END.
    A download cut short loses it, and every reader then fails with a
    bare "File is not a zip file" -- which reads as a format problem
    rather than an incomplete file. Excel can sometimes repair one on
    open, so the file can look fine there while nothing else can read it.
    """
    p = Path(path)
    if p.suffix.lower() not in (".xlsx", ".xlsm"):
        return None
    data = p.read_bytes()
    if data[:2] == b"PK" and data.rfind(b"PK\x05\x06") < 0:
        return ("This file is incomplete: the end of it is missing, which usually "
                "means the download was cut short. If it opens in Excel, use "
                "File > Save As to save a fresh copy, then upload that.")
    return None


def read_tabs(path: str) -> list[dict]:
    """Every tab: name, purpose, identifier column, rows (as dicts)."""
    out = []
    xl = pd.ExcelFile(path) if not path.lower().endswith(".csv") else None
    names = xl.sheet_names if xl is not None else [Path(path).stem]
    for name in names:
        df = (pd.read_excel(xl, name, dtype=str) if xl is not None
              else pd.read_csv(path, dtype=str))
        df = df.fillna("")
        df.columns = [str(c).strip() for c in df.columns]
        idc = next((c for c in df.columns if c.lower() in _ID_NAMES), None)
        if idc is None and xl is not None and len(df.columns) and \
                re.fullmatch(r"\d{4,9}", str(df.columns[0]).strip()):
            # No header row at all (the "No images" tab): the first row
            # is data, so read it again without one rather than losing
            # that product as a header.
            df = pd.read_excel(xl, name, dtype=str, header=None).fillna("")
            df.columns = [f"col{i}" for i in range(len(df.columns))]
            idc = "col0"
        if idc is None:
            # A tab whose header row was lost or that has none: a column
            # whose values look like item numbers.
            for c in df.columns:
                vals = df[c].astype(str).str.strip()
                if len(vals) and (vals.str.fullmatch(r"\d{4,9}").mean() > 0.8):
                    idc = c
                    break
        rows = [r for r in df.to_dict("records")
                if idc and str(r.get(idc, "")).strip()]
        for r in rows:
            r["_id"] = re.sub(r"\.0$", "", str(r[idc]).strip())
        out.append({"tab": name, "purpose": tab_purpose(name), "id_column": idc,
                    "rows": rows})
    return out


def _num(v):
    try:
        f = float(str(v).strip())
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def product_from_row(row: dict) -> dict:
    """{"title", "details"} in the shape the copy generators read.

    Only real cells are used; an empty cell is left out rather than
    filled, because the claim checks treat whatever is here as the truth
    the copy may restate.
    """
    def g(k):
        # An empty cell can arrive as a float NaN, which str() turns into
        # the word "nan" -- and then into a product's title.
        v = row.get(k, "")
        if v is None or (isinstance(v, float) and v != v):
            return ""
        v = str(v).strip()
        return "" if v.lower() == "nan" else v
    title = (g("SKU Name") or g("Head Liner") or g("Short Description")
             or g("Description"))
    feats = [g(f"Bullet {i}") for i in range(1, 6)]
    feats += [b.strip() for b in g("Additional Bullets").split("|")]
    feats = [f for f in feats if f]
    d: dict = {"item_number": row.get("_id", "")}
    if g("Brand Name"):
        d["brand"] = g("Brand Name")
    if g("Merchant Category"):
        d["category"] = g("Merchant Category")
    model = g("Manufacturer Part Number") or g("Vendor Model Number NAD")
    if model:
        d["model_number"] = model
    color = g("True Color") or g("Color Family")
    if color:
        d["color"] = color
    mat = g("Material") or g("Material of Item") or g("Fabric or Material")
    if mat:
        d["material"] = mat
    desc = g("Full Description") or g("Extended Description")
    if desc:
        d["description"] = re.sub(r"<[^>]+>", " ", desc)
    dims = {k: _num(row.get(c)) for k, c in
            (("length", "Item Length"), ("width", "Item Width"),
             ("height", "Item Height"))}
    dims = {k: v for k, v in dims.items() if v}
    if dims:
        d["real_dimensions"] = dims
        d["real_dimensions_source"] = "producthub spreadsheet"
    w = _num(row.get("Item Weight"))
    if w:
        d["weight_lbs"] = w
    # ASINs: an "Amazon ASIN" column, and the ProductHub export's "Marketplace
    # Item IDs" (pipe-separated, mixed marketplaces). The export carries no
    # column named "Amazon ASIN", so its 247 listed SKUs' ASINs were never
    # read and the Amazon lookup fell back to UPC (2026-10-26).
    asins = []
    for raw in (g("Amazon ASIN"), g("Marketplace Item IDs")):
        for a in re.findall(r"\bB0[A-Z0-9]{8}\b", raw or ""):
            if a not in asins:
                asins.append(a)
    if asins:
        d["amazon_asins"] = asins
    if g("UPC"):
        d["upc"] = g("UPC")
    if feats:
        d["features"] = feats
    # The internal one-liner ("6 X 3 X 3 CORRUGATED BOXES") is often the
    # only name a no-title product has; keep it as a fact too.
    if g("Description") and g("Description") != title:
        d["internal_name"] = g("Description")
    return {"title": title, "details": d}


ROWS = ROOT / "curated_listings" / "sheet_rows"


def stage(rows: list[dict]) -> list[str]:
    """Write each row where batch_copy can read it: the raw row (input to
    copy_enrich, which builds the product from live sources) and the
    row-only product (the fallback if the live sources are unreachable)."""
    STAGED.mkdir(parents=True, exist_ok=True)
    ROWS.mkdir(parents=True, exist_ok=True)
    ids = []
    for r in rows:
        sku = r["_id"]
        (ROWS / f"{sku}.json").write_text(json.dumps(r, indent=1, default=str))
        (STAGED / f"{sku}.json").write_text(json.dumps(product_from_row(r), indent=1))
        ids.append(sku)
    return ids


def staged_row(sku: str) -> dict | None:
    f = ROWS / f"{sku}.json"
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except Exception:
        return None


def staged_product(sku: str) -> dict | None:
    f = STAGED / f"{sku}.json"
    if f.exists():
        try:
            return json.loads(f.read_text())
        except Exception:
            return None
    return None


def final_copy(res: dict) -> dict:
    """The copy to hand over for one product.

    The reviewer's hand edit where there is one (Review copy, "Edit the
    copy"), else the picked candidate, else the first when nobody has
    picked. The pick indexes the 75-character candidates AND the longer
    ones together, as the Review radio numbers them, so a picked long
    candidate is found rather than silently replaced by the first.
    """
    cands = res.get("candidates") or []
    pickable = list(cands) + list(res.get("long_candidates") or [])
    idx = res.get("selected_candidate_index")
    picked = isinstance(idx, int) and 0 <= idx < len(pickable)
    c = pickable[idx] if picked else (cands[0] if cands else {})
    ed = res.get("edited") or {}
    return {
        "title": ed.get("title") or c.get("title", ""),
        "item_highlights": (ed["item_highlights"] if "item_highlights" in ed
                            else c.get("item_highlights", "") or ""),
        "bullets": list(ed.get("bullets") or res.get("bullets") or []),
        "edited_by": (ed.get("by") or "reviewer") if ed else "",
        "picked": picked, "index": idx if picked else 0, "count": len(pickable),
    }


# --------------------------------------------------------------- dispatch
# Content-review decisions (which candidate was picked, the hand edit, the
# approve/reject) used to live INSIDE each llm_cache/<sku>.json file, next
# to the generated candidates, with no record of who decided. Behind SSO a
# hosted instance stamps every decision with the signed-in user and keeps
# history, so those decisions move to the datastore. The generated
# candidates STAY in the files (generated artifacts, like image pixels in
# object storage); only the decision overlay switches backends.
#
# USE_DATASTORE on  -> the pick/edit/decision read and write Postgres, and
#                      load_copy merges that overlay onto the file candidates.
# USE_DATASTORE off -> decisions stay embedded in the file, byte-identical
#                      to before (laptop / offline reviewer package).
# Routing here means the Review-copy page keeps calling these three.


def _cache_path(sku: str):
    from pipeline.copy import amazon_title_generator as atg
    return Path(atg._cache_path(sku))


def _file_read(sku: str) -> dict | None:
    p = _cache_path(sku)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _use_db() -> bool:
    try:
        from pipeline.data import datastore
        return datastore.enabled()
    except Exception:
        return False


def load_copy(sku: str) -> dict | None:
    """The copy cache for a SKU -- generated candidates from the file, with
    the reviewer's decision (pick, edit, approval) merged in. None when no
    candidates were ever written. With the datastore off the file already
    carries the decision, so this is just the file."""
    data = _file_read(sku)
    if data is None:
        return None
    if _use_db():
        from pipeline.data import datastore
        # The DB decision overrides any stale copy left in the file; a file
        # that predates the cutover may still hold old decision fields.
        for k in ("selected_candidate_index", "review_feedback", "approval_status",
                  "reviewed_by", "reviewed_at", "edited"):
            data.pop(k, None)
        data.update(datastore.content_overlay(sku))
    return data


def save_selection(sku: str, index: int, feedback: str, status: str | None = None,
                   reviewer: str = "") -> None:
    """Record the reviewer's pick (+ optional approve/reject). status None
    saves the pick and note without a decision."""
    if not _use_db():
        p = _cache_path(sku)
        data = json.loads(p.read_text())
        data["selected_candidate_index"] = index
        data["review_feedback"] = feedback
        if status is not None:
            data["approval_status"] = status
            data["reviewed_by"] = reviewer or ""
            from datetime import datetime
            data["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
        p.write_text(json.dumps(data, indent=2))
        return
    from pipeline.data import datastore
    # Resolve the chosen copy at this pick (honoring any existing edit) so
    # the DB keeps a durable, columnar snapshot of what was approved.
    res = _file_read(sku) or {}
    overlay = datastore.content_overlay(sku)
    fin = final_copy({**res, **overlay, "selected_candidate_index": index})
    longs = res.get("long_candidates") or []
    datastore.save_content_selection(
        sku, index, feedback, status, actor=(reviewer or None),
        copy_fields={"title_75": fin["title"], "highlights": fin["item_highlights"],
                     "title_200": longs[0].get("title", "") if longs else ""},
        bullets=fin["bullets"])


def save_edit(sku: str, edited: dict | None) -> None:
    """Store (or with None, clear) the reviewer's hand edit on the copy."""
    if not _use_db():
        p = _cache_path(sku)
        data = json.loads(p.read_text())
        if edited:
            data["edited"] = edited
        else:
            data.pop("edited", None)
        p.write_text(json.dumps(data, indent=2))
        return
    from pipeline.data import datastore
    picked_bullets = None
    if not edited:
        # Discarding: restore the snapshot to the picked candidate's copy.
        res = _file_read(sku) or {}
        overlay = datastore.content_overlay(sku)
        fin = final_copy({**res, **{k: v for k, v in overlay.items() if k != "edited"}})
        picked_bullets = fin["bullets"]
    datastore.save_content_edit(sku, edited, bullets=picked_bullets)


def claims_text(report_row: dict) -> str:
    """What the copy says that the product data does not, in words.

    From a batch_copy report row. A count ("10 (2 high)") told the
    reviewer nothing (2026-11-04); the claims themselves say what to
    check. Serious ones first and marked.
    """
    r = report_row or {}
    parts = []
    for bit in (r.get("claim_detail") or "").split(" | "):
        sev, _, phrase = bit.partition(":")
        if phrase.strip():
            parts.append(("⚠ " if sev == "high" else "") + phrase.strip())
    nums = [b for b in (r.get("numeric_detail") or "").split(" | ") if b.strip()]
    parts += [f"the number {b}" for b in nums]
    n = int(r.get("numeric_flags") or 0)
    if n and not nums:                  # reports written before numeric_detail
        parts.append(f"{n} number(s) not in the data")
    return "; ".join(parts)


def results_rows(skus: list[str], purpose: str) -> list[dict]:
    """One row per product with the chosen title and bullets, for the
    sheet handed back. Nobody has picked a candidate yet, so the first
    (highest measured coverage) is used and the column says so."""
    import csv

    from pipeline.copy import amazon_title_generator as atg
    # The claim flags live in each run's report, not the copy cache. The
    # newest report that mentions a product wins.
    flags: dict = {}
    runs = sorted((ROOT / "curated_listings" / "copy_runs").glob("*/report.csv"))
    for rep in runs:
        try:
            for r in csv.DictReader(open(rep)):
                if r.get("status") == "ok":
                    flags[r["sku"]] = r
        except Exception:
            pass
    out = []
    for sku in skus:
        row = {"SKU": sku, "Needed": PURPOSE_LABEL.get(purpose, purpose)}
        try:
            res = json.loads(Path(atg._cache_path(sku)).read_text())
        except Exception:
            row["Status"] = "not written yet"
            out.append(row)
            continue
        cands = res.get("candidates") or []
        fin = final_copy(res)
        row["Status"] = "written"
        row["Title (75 char)"] = fin["title"]
        row["Title chars"] = len(fin["title"])
        row["Edited by"] = fin["edited_by"]
        longs = res.get("long_candidates") or []
        row["Title (200 char, other marketplaces)"] = longs[0].get("title", "") if longs else ""
        row["Item highlights"] = fin["item_highlights"]
        for i, b in enumerate(fin["bullets"][:5], 1):
            row[f"Bullet {i}"] = b
        try:
            dpath = Path(atg._description_cache_path(sku))
            row["Description"] = json.loads(dpath.read_text()).get("description", "")
        except Exception:
            row["Description"] = ""
        row["Other title options"] = " || ".join(c.get("title", "") for c in cands[1:])
        f = flags.get(sku) or {}
        try:
            en = json.loads((ROOT / "curated_listings" / "enriched" / f"{sku}.json").read_text())
        except Exception:
            en = {}
        row["Sources used"] = "; ".join(en.get("sources") or [])
        wf = (en.get("details") or {}).get("web_facts") or []
        row["Web facts (with source)"] = "\n".join(
            f"{x.get('fact')} -- {x.get('url')}" for x in wf)[:3000]
        mb = ((en.get("details") or {}).get("amazon_match_brand") or "").strip()
        ours = ((en.get("details") or {}).get("brand") or "").strip()
        text = " ".join([fin["title"]] + fin["bullets"])
        row["Other brand used?"] = (
            f"YES: '{mb}'" if mb and mb.lower() != ours.lower()
            and re.search(rf"\b{re.escape(mb)}\b", text, re.I) else "")
        # First thing a reviewer needs on a thin product: what the copy
        # says that the product data does not. Measured on the first
        # "No Title" rows (one-line records like "6 X 3 X 3 CORRUGATED
        # BOXES"): 5-8 such claims each, e.g. "fold into shape without
        # tape" for a plain box.
        row["Not in product data"] = claims_text(f)
        row["Warnings"] = " | ".join(res.get("warnings") or [])[:500]
        out.append(row)
    return out
