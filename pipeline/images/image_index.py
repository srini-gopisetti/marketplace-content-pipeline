"""
Every generated image, mapped to the product it belongs to.

Answers the questions a reviewer actually has -- "what has been made
for this ASIN?", "where is that file?", "give me the list" -- without
opening the app, and gives something to hand to anyone who needs the
set rather than the tool.

    python image_index.py                      # print a summary
    python image_index.py --csv images.csv     # the full list
    python image_index.py --asin B08512NSMW    # one product

Two things worth being clear about, because they came up as concerns:

* **Images are not held in browser state.** They are written to disk
  under `output/<sku>/` as they are made, and the app renders them from
  there; only a single in-progress preview is ever held in memory. A
  long session does not accumulate images in the browser.
* **Where they live is NOT yet configurable, despite what this file
  used to claim.** Only this index reads `OUTPUT_DIR`; `app.py` and
  `batch_runner.py` both hardcode `ROOT / "output"`, and roughly
  nineteen places store review paths as `relative_to(ROOT)`, so moving
  the folder outside the project would break every recorded path.
  Getting images to SharePoint is done by copying into a synced folder
  (the Dashboard's push), not by relocating the output directory.
  `REVIEW_DATA_DIR` is real and does work that way.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))

SLOTS = {
    "1_hero_unopened": "hero (closed)",
    "2_hero_opened": "hero (open)",
    "3_background_setting": "background scene",
    "4_dimensions": "dimensions",
    "5_features": "features",
    "6_in_use": "in use",
    "7_scale_comparison": "scale comparison",
    "8_features_secondary": "features (second view)",
}


def output_root() -> Path:
    """Where generated images live.

    `OUTPUT_DIR` is honored HERE only -- see the note at the top of this
    file. It is left in place because pointing the index at a copy of
    the images (on a share, say) is genuinely useful, but it does not
    move where anything is written.
    """
    override = os.environ.get("OUTPUT_DIR")
    return Path(override).expanduser() if override else ROOT / "output"


def _identifiers(sku: str) -> dict:
    """The names a person might look this product up by."""
    out = {"sku": sku, "item_number": "", "asins": "", "title": "", "brand": ""}
    f = ROOT / "product_data" / f"{sku}.json"
    if f.exists():
        try:
            doc = json.loads(f.read_text())
            det = doc.get("details", {})
            out["title"] = doc.get("title", "")
            out["brand"] = det.get("brand", "")
            out["item_number"] = str(det.get("item_number") or sku)
            asins = det.get("amazon_asins") or []
            out["asins"] = ";".join(asins) if isinstance(asins, list) else str(asins)
        except Exception:
            pass
    if not out["item_number"]:
        out["item_number"] = sku
    return out


def build(include_candidates: bool = False) -> list[dict]:
    """One row per image file, newest products first."""
    root = output_root()
    if not root.exists():
        return []
    try:
        from pipeline.review import review
        statuses = {r.file_path: r.status
                    for recs in review.load_all_records().values() for r in recs}
    except Exception:
        statuses = {}

    rows = []
    for sku_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        sku = sku_dir.name
        if sku.startswith("_"):
            continue
        ident = _identifiers(sku)
        for f in sorted(sku_dir.rglob("*.png")) + sorted(sku_dir.rglob("*.jpg")):
            parts = f.relative_to(sku_dir).parts
            is_cand = "candidates" in parts or "overlay_history" in parts
            if is_cand and not include_candidates:
                continue
            rel = str(f.relative_to(root.parent)) if root.parent in f.parents else str(f)
            rows.append({
                **ident,
                "slot": SLOTS.get(f.stem, ""),
                "kind": "candidate" if is_cand else "final",
                "file": f.name,
                "path": rel,
                "review_status": statuses.get(rel, ""),
                "size_kb": round(f.stat().st_size / 1024),
            })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--csv", help="write the full list to this file")
    ap.add_argument("--asin", help="only this ASIN, item number or sku")
    ap.add_argument("--include-candidates", action="store_true")
    a = ap.parse_args(argv)

    rows = build(a.include_candidates)
    if a.asin:
        q = a.asin.strip().lower()
        rows = [r for r in rows
                if q in (r["sku"].lower(), r["item_number"].lower())
                or q in r["asins"].lower()]

    print(f"images in {output_root()}\n")
    by_sku: dict = {}
    for r in rows:
        by_sku.setdefault(r["sku"], []).append(r)
    for sku, items in by_sku.items():
        first = items[0]
        label = (first["title"] or sku)[:54]
        ids = " / ".join(x for x in (first["item_number"], first["asins"]) if x)
        print(f"  {label}\n    {ids}  —  {len(items)} image(s)")
        for r in items:
            mark = {"approved": "✓", "rejected": "✗", "pending": "·"}.get(
                r["review_status"], " ")
            print(f"      {mark} {r['slot'] or r['file']:26s} {r['path']}")
    print(f"\n{len(rows)} image(s) across {len(by_sku)} product(s)")

    if a.csv:
        out = Path(a.csv)
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else
                               ["sku", "item_number", "asins", "title", "brand",
                                "slot", "kind", "file", "path", "review_status",
                                "size_kb"])
            w.writeheader()
            w.writerows(rows)
        print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
