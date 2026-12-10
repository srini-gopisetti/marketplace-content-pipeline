"""Read a real Amazon Brand Analytics Search Query Performance export.

Two shapes exist and they are NOT interchangeable, which is the whole
reason this module exists:

  BRAND VIEW   every metric column is "Impressions: Brand Count" /
               "Brand Share %" and there is NO ASIN column at all. It
               says "this query drove N impressions across the brand's
               ASINs" and cannot say which one. Verified against the
               real file this project already has on disk
               (sqp_data/northwind_sqp_2026-08-29.csv), whose first line
               is `Brand=["Northwind"],Reporting Range=["Weekly"],...`
               ahead of the real header row.

  ASIN VIEW    carries the ASIN per row, so a query attributes to one
               product deterministically. This is the shape to ask for,
               and the shape SP-API returns -- its
               GET_BRAND_ANALYTICS_SEARCH_QUERY_PERFORMANCE_REPORT
               takes `asin` as a REQUIRED reportOption and has no
               brand-level mode at all.

Why that matters here: the per-SKU keyword mapping was previously built
from a brand-view export by matching query text to a category, which is
a guess. It produced a real, documented bug -- "wall file" queries
landed on mesh_letter_holder because both share letter/mesh/file
vocabulary. An ASIN-view export removes the guess entirely.

Honest limit on the ASIN shape: there is no real ASIN-view export on
this machine to verify against, and a web search could not confirm the
exact CSV header strings. So the ASIN column is found BY VALUE (a
column whose cells look like ASINs) rather than by a header name that
would be a guess -- and many genuine ASIN-view columns contain the word
"ASIN" ("Impressions: ASIN Count"), so a name match would be wrong
even if the name were known. Everything else is matched on normalised
substrings. Re-check this against the first real ASIN-view file.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pipeline.copy import amazon_listing

MAPPING_PATH = os.path.join("sqp_data", "keyword_mapping.json")
META_PATH = os.path.join("sqp_data", "keyword_mapping_meta.json")

ASIN_RE = re.compile(r"^B0[A-Z0-9]{8}$")

# Two shared 4+ character content tokens before a brand-view query is
# attributed to a product. Measured against the real export: "wall file
# holder" shares {wall, file} with the wall file's own title (2 -> kept)
# and only {holder} with the mesh letter holder (1 -> rejected), which
# is exactly the cross-contamination that shipped last time.
MIN_TOKEN_OVERLAP = 2

_STOP = {
    "with", "from", "that", "this", "your", "they", "their", "have", "will",
    "pack", "inch", "inches", "black", "white", "size", "sheet", "sheets",
    "northwind", "true", "tru", "red", "perk", "coastwide", "professional",
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def _clean_cell(text: str) -> str:
    """Repair mojibake, in the order the two real failures need.

    The sprint-workbook damage is a full 3-byte sequence and reverses
    mechanically; the SQP damage is an orphaned byte with its
    continuation lost and does not, so it needs
    `amazon_listing.clean_keyword_term` afterwards. Running the
    reversible fix first is safe: it returns the input untouched when
    the round trip fails, which is every affected SQP term.
    """
    s = (text or "").strip()
    if not s:
        return ""
    try:
        s = s.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return amazon_listing.clean_keyword_term(s)


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) >= 4 and w not in _STOP}


@dataclass
class Export:
    shape: str                       # "asin" | "asin_multi" | "brand"
    brand: str | None = None
    period: str | None = None
    rows: list[dict] = field(default_factory=list)
    source_name: str = ""
    header_row: int = 0
    notes: list[str] = field(default_factory=list)
    # Only set for shape "asin_multi": the ASINs the file is summed over.
    covers_asins: list[str] = field(default_factory=list)


def _read_rows(path: str) -> list[list[str]]:
    """CSV or xlsx, decoded tolerantly. Excel exports are not reliably UTF-8."""
    if path.lower().endswith((".xlsx", ".xls")):
        import pandas as pd
        df = pd.read_excel(path, header=None, dtype=str)
        return [["" if v is None or str(v) == "nan" else str(v) for v in r]
                for r in df.values.tolist()]
    raw = open(path, "rb").read()
    text = None
    try:
        from charset_normalizer import from_bytes
        best = from_bytes(raw).best()
        if best:
            text = str(best)
    except Exception:
        pass
    if text is None:
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
    return list(csv.reader(io.StringIO(text or "")))


def _find_header(rows: list[list[str]]) -> int:
    """The row that holds the real column names.

    The brand-view export puts a metadata line above the header, the
    same "header is not row 1" shape this project has hit on three
    other real exports. Found precisely here rather than by the generic
    keyword-scoring approach: this file's header is identifiable by one
    exact column, so there is nothing to score.
    """
    for i, r in enumerate(rows[:15]):
        if any(_norm(c) == "searchquery" for c in r):
            return i
    return 0


def _meta_asin(line: list[str]) -> str | None:
    """The ASIN out of the metadata line.

    A real ASIN-view export carries the ASIN ONLY here -- as
    `ASIN=["B08512NSMW"]` on line 1 -- and NOT in any body column. That
    is the whole file's subject, so there is nothing per row to hold it.

    `_asin_column` cannot find what is not there, and without this the
    file silently falls through to the brand-view path and gets its
    queries attributed by token overlap, which is the 70%-ambiguous
    guessing the ASIN view exists to replace. The synthetic fixture this
    was first tested against had ASINs pasted into a body column and so
    never exercised the real shape -- found on the first genuine export,
    2026-10-14.
    """
    found = _meta_asins(line)
    return found[0] if len(found) == 1 else None


def _meta_asins(line: list[str]) -> list[str]:
    """EVERY ASIN in the metadata line's array, in order.

    The filter is written as a JSON array -- `ASIN=["B08512NSMW"]`, the
    same form the brand view uses for `Brand=["Northwind"]` -- so it can
    hold more than one if Seller Central lets you select more than one.
    An earlier regex required the closing `"]` immediately after a single
    ASIN, so a two-ASIN line matched NOTHING and the file fell through to
    the brand-view path. Reproduced 2026-10-19: a 2-ASIN scissors+wall-file
    export was attributed to `8in_scissors_white`, which is neither of
    them. Marked ambiguous, so it could not have reached a title -- but it
    would have shown as coverage for the wrong product.
    """
    # NOT quote-delimited: the metadata line goes through the CSV reader
    # first, and `ASIN=["A","B"]` (no space after the comma) comes back as
    # two fields with the second one's quotes consumed -- `B084RNLVZY]`.
    # Requiring quotes therefore found only the first ASIN and attributed
    # the whole file to it, which is the silent misattribution this
    # function exists to prevent. The `ASIN=[...]` span is the bound;
    # within it, anything ASIN-shaped counts. Caught by testing both
    # spacings, 2026-10-19 -- the spaced form alone had passed.
    return re.findall(r"\b(B0[A-Z0-9]{8})\b", _asin_array(line))


def _asin_array(line: list[str]) -> str:
    """Just the `ASIN=[...]` part, so other columns cannot contribute."""
    m = re.search(r'ASIN=\[([^\]]*)\]', ",".join(line))
    return m.group(0) if m else ""


def _meta_from(line: list[str]) -> tuple[str | None, str | None]:
    """Brand and reporting period out of the metadata line, if present."""
    blob = ",".join(line)
    brand = re.search(r'Brand=\["([^"]+)"\]', blob)
    week = re.search(r'Select week=\["([^"]+)"\]', blob)
    month = re.search(r'Select month=\["([^"]+)"\]', blob)
    quarter = re.search(r'Select quarter=\["([^"]+)"\]', blob)
    period = next((m.group(1) for m in (week, month, quarter) if m), None)
    return (brand.group(1) if brand else None), period


def _asin_column(header: list[str], body: list[list[str]]) -> int | None:
    """Which column holds the ASIN, decided by its VALUES.

    Header names are unverified for this shape and several real ASIN-view
    columns contain the word "ASIN" without holding one, so the content
    is the only trustworthy signal: the column where most non-empty
    cells match an ASIN.
    """
    best, best_hits = None, 0.0
    for c in range(len(header)):
        vals = [r[c].strip() for r in body[:200] if c < len(r) and r[c].strip()]
        if not vals:
            continue
        hits = sum(1 for v in vals if ASIN_RE.match(v.upper())) / len(vals)
        if hits > 0.8 and hits > best_hits:
            best, best_hits = c, hits
    return best


def read_export(path: str, name: str | None = None) -> Export:
    """Parse either export shape into normalised rows."""
    rows = _read_rows(path)
    if not rows:
        raise ValueError("That file has no rows in it.")

    hi = _find_header(rows)
    header = rows[hi]
    body = [r for r in rows[hi + 1:] if any((c or "").strip() for c in r)]
    if not body:
        raise ValueError("Found the header row but no data rows under it.")

    brand, period = _meta_from(rows[0]) if hi > 0 else (None, None)
    notes: list[str] = []

    idx = {_norm(c): i for i, c in enumerate(header)}
    i_q = idx.get("searchquery")
    if i_q is None:
        raise ValueError(
            "No 'Search Query' column -- this does not look like a Search "
            "Query Performance export.")
    i_v = idx.get("searchqueryvolume")
    if i_v is None:
        notes.append("No 'Search Query Volume' column; terms will rank unweighted.")

    # The metadata line first: a real ASIN-view export names its ASIN
    # there and nowhere else. A per-row column is still honored, for a
    # multi-ASIN export shape we have not seen yet.
    i_asin = _asin_column(header, body)
    meta_asins = _meta_asins(rows[0]) if rows else []
    file_asin = meta_asins[0] if len(meta_asins) == 1 else None
    covers = meta_asins if len(meta_asins) > 1 else []

    if i_asin is not None:
        # A per-row ASIN column is exact however many the file covers.
        shape = "asin"
    elif file_asin:
        shape = "asin"
        notes.append(f"ASIN-view export for {file_asin} "
                     f"(the ASIN is on the metadata line, not per row).")
    elif covers:
        # Several ASINs selected, and the rows carry no column to say
        # which one each query belongs to -- so the metrics are summed
        # across the selection and the file genuinely cannot be split.
        # Attributed to all of them and flagged ambiguous rather than
        # refused, so it still shows as what it is instead of vanishing.
        shape = "asin_multi"
        notes.append(
            f"This export covers {len(covers)} ASINs ({', '.join(covers)}) with no "
            f"per-row ASIN column, so every figure is summed across them and no "
            f"query can be tied to one product. Loaded as ambiguous, which means it "
            f"will not be used for copy. Export one ASIN at a time, or pick a view "
            f"that puts the ASIN on each row.")
    else:
        shape = "brand"

    # Our own slice of the funnel. Brand view names these "...Brand
    # Count", ASIN view "...ASIN Count"; matched on the suffix so either
    # works without hardcoding a header string.
    def ours(metric: str) -> int | None:
        for key, i in idx.items():
            if key.startswith(metric) and (key.endswith("brandcount")
                                           or key.endswith("asincount")):
                return i
        return None

    i_imp, i_clk, i_pur = ours("impressions"), ours("clicks"), ours("purchases")

    def num(r: list[str], i: int | None) -> int | None:
        if i is None or i >= len(r):
            return None
        try:
            return int(float((r[i] or "").replace(",", "").strip()))
        except ValueError:
            return None

    out: list[dict] = []
    for r in body:
        term = _clean_cell(r[i_q] if i_q < len(r) else "")
        if not term:
            continue
        out.append({
            "term": term,
            "weekly_volume": num(r, i_v) or 0,
            # A per-row column wins when one exists; otherwise the
            # file's own ASIN, which is where a real ASIN-view export
            # puts it. Without this every row carries None and
            # map_to_skus falls through to token-overlap guessing.
            "asin": ((r[i_asin].strip().upper()
                      if i_asin is not None and i_asin < len(r) else None)
                     or file_asin),
            "impressions": num(r, i_imp),
            "clicks": num(r, i_clk),
            "purchases": num(r, i_pur),
        })

    return Export(shape=shape, brand=brand, period=period, rows=out,
                  source_name=name or os.path.basename(path),
                  header_row=hi, notes=notes, covers_asins=covers)


def map_to_skus(export: Export, products: dict) -> tuple[dict, list[dict]]:
    """Attribute each query to a product.

    ASIN view attributes exactly, by the ASINs already recorded on each
    product. Brand view cannot -- it has no ASIN -- so it falls back to
    token overlap against the product's own title and category, with a
    real threshold and every assignment reported, because this is the
    step that has produced a wrong answer before.

    Returns ({sku: [term dicts]}, report rows).
    """
    by_asin: dict[str, list[str]] = {}
    for sku, d in products.items():
        det = d.get("details") or {}
        asins = det.get("amazon_asins") or []
        if isinstance(asins, str):
            asins = [asins]
        for a in asins:
            # EVERY sku that claims the ASIN, not just the first. Color
            # variants sold as one Amazon listing share it -- the black
            # and white scissors are one assorted 2-pack ASIN across two
            # skus -- and setdefault silently gave the terms to whichever
            # sorted first, leaving the other on stale brand-view data.
            by_asin.setdefault(str(a).strip().upper(), []).append(sku)

    mapping: dict[str, list[dict]] = {}
    report: list[dict] = []

    if export.shape == "asin":
        for row in export.rows:
            skus = by_asin.get(row["asin"] or "") or []
            report.append({"term": row["term"], "asin": row["asin"],
                           "sku": ", ".join(skus) or None,
                           "how": "asin" if skus else "unmatched-asin"})
            for sku in skus:
                mapping.setdefault(sku, []).append({**row, "match": "asin"})
    elif export.shape == "asin_multi":
        # Known ASIN set, no per-row column: every figure is summed over
        # the selection, so a query belongs to all of them equally and to
        # none of them in particular. Recorded against each with
        # ambiguous=True, which is the same flag the brand path sets and
        # which `app._keyword_evidence` now drops rather than trusts --
        # so this cannot displace a product's own rank data.
        skus = sorted({sku for a in export.covers_asins
                       for sku in (by_asin.get(a) or [])})
        for row in export.rows:
            report.append({"term": row["term"],
                           "asin": ", ".join(export.covers_asins),
                           "sku": ", ".join(skus) or None,
                           "how": "asin-multi" if skus else "unmatched-asin"})
            for sku in skus:
                mapping.setdefault(sku, []).append(
                    {**row, "match": "asin_multi", "ambiguous": True})
    else:
        # Only products of the exported brand are candidates; a brand
        # view is scoped to one brand by construction.
        cands = []
        for sku, d in products.items():
            det = d.get("details") or {}
            if export.brand and _norm(det.get("brand") or "") != _norm(export.brand):
                continue
            cands.append((sku, _tokens(f"{d.get('title','')} {det.get('category','')}")))

        for row in export.rows:
            qt = _tokens(row["term"])
            scored = sorted(((len(qt & toks), sku) for sku, toks in cands),
                            reverse=True)
            clearing = [sku for n, sku in scored if n >= MIN_TOKEN_OVERLAP]
            if not clearing:
                report.append({"term": row["term"], "asin": None, "sku": None,
                               "how": "unattributed", "alternatives": []})
                continue

            best_n, best = scored[0]
            # Several real products can legitimately answer one query --
            # this catalog has three Northwind plastic letter wall files
            # (Clear, Black, Smoke) and "wall file holder" applies to all
            # of them. No threshold resolves that, because the query
            # genuinely does not name a variant; only the ASIN view does.
            # So the pick is reported as ambiguous rather than presented
            # as a finding.
            others = clearing[1:]
            how = (f"token-overlap({best_n})" if not others
                   else f"ambiguous({best_n}, {len(clearing)} candidates)")
            mapping.setdefault(best, []).append(
                {**row, "match": "token-overlap", "overlap": best_n,
                 "ambiguous": bool(others)})
            report.append({"term": row["term"], "asin": None, "sku": best,
                           "how": how, "alternatives": others})

    for sku in mapping:
        mapping[sku].sort(key=lambda k: -(k.get("weekly_volume") or 0))
    return mapping, report


def write_mapping(mapping: dict, export: Export, report: list[dict],
                  merge: bool | None = None,
                  products: dict | None = None) -> dict:
    """Write the mapping `app._sqp_keywords()` already reads, plus provenance.

    Deliberately the same path and the same {sku: [{term, weekly_volume}]}
    shape, so the generator, the attribution panel and the audit trail
    all keep working untouched -- the extra keys are additive and every
    reader uses .get().
    """
    # Writing an export whole would delete every product it does not
    # cover, so the default is always to merge: a product in this export
    # is replaced, everything else is left alone.
    #
    # An earlier version replaced for the brand shape, on the reasoning
    # that a brand view covers its brand in one file. True for one brand
    # and wrong for a catalog of eight: importing Northwind after Northwind
    # left ONLY Northwind (reproduced 2026-10-16 before this change). The
    # part of that reasoning worth keeping is narrower -- a fresher week
    # for a brand should REPLACE that brand's stale terms, not union with
    # them -- so when `products` is supplied, a brand export first clears
    # the products belonging to its own brand, then merges. Without it,
    # plain merge: a stale term is a smaller fault than a wiped brand.
    if merge is None:
        merge = True
    written = dict(mapping)
    replaced, kept, refreshed = len(mapping), 0, 0
    if merge and os.path.exists(MAPPING_PATH):
        try:
            with open(MAPPING_PATH) as f:
                existing = json.load(f)
        except Exception:
            existing = {}
        if export.shape == "brand" and export.brand and products:
            want = _norm(export.brand)
            stale = [k for k in existing if k not in mapping and _norm(
                ((products.get(k) or {}).get("details") or {}).get("brand") or "")
                == want]
            for k in stale:
                existing.pop(k, None)
            refreshed = len(stale)
        kept = sum(1 for k in existing if k not in mapping)
        written = {**existing, **mapping}

    os.makedirs(os.path.dirname(MAPPING_PATH), exist_ok=True)
    with open(MAPPING_PATH, "w") as f:
        json.dump(written, f, indent=2)

    meta = {
        "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_name": export.source_name,
        "shape": export.shape,
        "brand": export.brand,
        "period": export.period,
        "queries_in_export": len(export.rows),
        "queries_attributed": sum(len(v) for v in mapping.values()),
        "products_covered": len(written),
        "products_in_this_import": replaced,
        "products_kept_from_before": kept,
        "products_dropped_as_stale_same_brand": refreshed,
        "merged": merge,
        "ambiguous": sum(1 for v in mapping.values() for k in v
                         if k.get("ambiguous")),
        "notes": export.notes,
        "unattributed": [r["term"] for r in report if not r["sku"]][:200],
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_meta() -> dict:
    try:
        with open(META_PATH) as f:
            return json.load(f)
    except Exception:
        return {}
