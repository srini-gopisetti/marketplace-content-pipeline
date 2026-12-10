"""Generate a synthetic product catalog (and simple placeholder hero images)
for the demo. Fictional retailer: Northwind Office. No real data.

Writes product_data/<sku>.json in the shape the mock product backend and
the rest of the app read: a top-level title plus a details{} dict, with the
commonly-read fields mirrored at the top level too (different call sites read
one or the other). Also drops a plain placeholder hero PNG per product so the
image pages have a source to work from.

Idempotent: regenerates the same files from the fixed seed below.
"""
from __future__ import annotations

import datetime
import json
import sys
from collections import Counter
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
PRODUCT_DIR = ROOT / "product_data"
ALERTS_DIR = ROOT / "reports" / "alerts"
COPY_CACHE_DIR = ROOT / "curated_listings" / "llm_cache"
BENCH_RUNS = ROOT / "reports" / "_benchmark" / "runs"

BRAND = "Northwind"

# (sku, title, category, color, dims in inches L/W/H, price, features, bullets)
CATALOG = [
    ("nw_letter_tray", "Northwind Stackable Letter Tray, Black", "letter tray", "Black",
     (13.5, 10.0, 2.75), 11.99,
     ["Stackable design", "Holds letter-size paper", "Non-skid feet", "Steel mesh"],
     ["Stackable steel-mesh letter tray keeps the desk clear",
      "Holds letter-size documents, folders and mail",
      "Non-skid feet keep the tray in place",
      "Durable powder-coated steel construction"]),
    ("nw_wall_file", "Northwind Wall File Organizer, 5-Pocket", "wall file", "Black",
     (13.0, 4.0, 24.0), 29.99,
     ["5 pockets", "Wall-mountable", "Hardware included", "Letter-size"],
     ["Five-pocket wall file gets paper off the desk and onto the wall",
      "Mounts in minutes with the included hardware",
      "Each pocket holds letter-size files and folders",
      "Sturdy molded construction for daily use"]),
    ("nw_binder_2in", "Northwind Heavy-Duty View Binder, 2 Inch, Blue", "binder", "Blue",
     (11.5, 2.5, 11.0), 8.49,
     ["2 inch rings", "View cover", "Holds 375 sheets", "Locking D-rings"],
     ["Heavy-duty 2-inch view binder holds up to 375 sheets",
      "Clear overlay on the cover and spine for custom inserts",
      "Locking D-rings keep pages aligned and turn smoothly",
      "Built for daily use at the office or school"]),
    ("nw_marker_12pk", "Northwind Dry-Erase Markers, Chisel Tip, 12 Pack", "dry erase marker", "Assorted",
     (6.0, 4.0, 1.0), 12.99,
     ["12 markers", "Chisel tip", "Low odor", "Assorted colors"],
     ["Pack of 12 low-odor dry-erase markers in assorted colors",
      "Chisel tip draws both broad and fine lines",
      "Erases cleanly from whiteboards and glass",
      "Vivid, consistent ink from first use to last"]),
    ("nw_stapler", "Northwind Full-Strip Desk Stapler, Black", "stapler", "Black",
     (6.5, 1.5, 3.0), 9.99,
     ["Full strip", "20-sheet capacity", "Metal base", "Jam resistant"],
     ["Full-strip desk stapler fastens up to 20 sheets at once",
      "Weighted metal base stays put while you work",
      "Jam-resistant mechanism for smooth, reliable binding",
      "Loads a full strip of standard fasteners"]),
    ("nw_notebook_3pk", "Northwind Spiral Notebook, College Ruled, 3 Pack", "notebook", "Assorted",
     (10.5, 8.0, 1.2), 10.49,
     ["3 notebooks", "College ruled", "70 sheets each", "Perforated"],
     ["Three college-ruled spiral notebooks, 70 sheets each",
      "Perforated pages tear out cleanly",
      "Durable covers in assorted colors",
      "Spiral binding lays flat for easy writing"]),
    ("nw_tape_6pk", "Northwind Invisible Tape, 3/4 Inch, 6 Rolls", "tape", "Clear",
     (5.0, 5.0, 1.5), 7.99,
     ["6 rolls", "Invisible finish", "Writable", "3/4 inch wide"],
     ["Six rolls of invisible tape that disappears on paper",
      "Write on it with pen, pencil or marker",
      "Photo-safe and no yellowing over time",
      "3/4-inch width for everyday mending and sealing"]),
    ("nw_folder_100", "Northwind Manila File Folders, Letter Size, 100 Pack", "file folder", "Manila",
     (11.75, 9.5, 2.0), 14.99,
     ["100 folders", "1/3-cut tabs", "Letter size", "Reinforced"],
     ["One hundred letter-size manila folders for everyday filing",
      "Assorted 1/3-cut tabs make labeling easy",
      "Reinforced tabs stand up to repeated handling",
      "11-point stock holds its shape in the drawer"]),
    ("nw_pen_dozen", "Northwind Retractable Ballpoint Pens, Black, 12 Pack", "pen", "Black",
     (6.0, 4.0, 1.0), 6.49,
     ["12 pens", "Retractable", "Medium point", "Comfort grip"],
     ["A dozen retractable ballpoint pens with smooth black ink",
      "Cushioned grip stays comfortable through long notes",
      "Medium 1.0 mm point for clean, consistent lines",
      "Click mechanism rated for thousands of cycles"]),
    ("nw_scissors_8in", "Northwind Stainless Steel Scissors, 8 Inch", "scissors", "Black",
     (8.5, 3.5, 0.5), 5.99,
     ["8 inch", "Stainless blades", "Comfort handle", "All-purpose"],
     ["All-purpose 8-inch scissors with stainless-steel blades",
      "Soft-grip handles reduce hand fatigue",
      "Precision-ground edge cuts paper, card and fabric",
      "Balanced design for clean, controlled cuts"]),
]


def _hero(path: Path, title: str) -> None:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return
    img = Image.new("RGB", (1000, 1000), (245, 245, 245))
    d = ImageDraw.Draw(img)
    d.rectangle([(60, 60), (940, 940)], outline=(30, 30, 30), width=6)
    d.text((90, 90), f"[DEMO PHOTO]\n{title}", fill=(30, 30, 30))
    img.save(path)


# A fictional, delayed listing-alerts snapshot. Each alert carries its own
# why_code/fix/who so it renders fully without any warehouse lookup. KINDS
# the app knows: unbuyable/suppressed/no_price (high), new_error/listing_failed/
# no_asin (medium), buyable_again (low). Priority matches the app's KINDS map.
_ALERTS = [
    ("nw_binder_2in", "suppressed", "Suppressed: main image has a text overlay.",
     "suppressed: image", "Replace the main image with a plain white-background shot (no text), then resubmit.", "Images"),
    ("nw_letter_tray", "suppressed", "Suppressed: variation theme is invalid.",
     "100898", "Fix the variation theme in ProductHub to an allowed value and resubmit.", "Listing ops"),
    ("nw_wall_file", "unbuyable", "Was buyable for 6 loads, now unbuyable.",
     "13043", "Price is above Amazon's threshold; adjust the floor rules in ProductHub.", "Pricing"),
    ("nw_marker_12pk", "no_price", "Lost its Buy Box price on the last load.",
     "no_price", "Set a price in ProductHub (floor rules), not in Seller Central.", "Pricing"),
    ("nw_pen_dozen", "buyable_again", "Buyable again after 2 loads unbuyable.",
     "", "No action needed; recovered on its own.", "Pricing"),
    ("nw_stapler", "new_error", "90225: a bullet point exceeds the length limit.",
     "90225", "Shorten the bullet under 255 characters and resubmit.", "Content"),
    ("nw_notebook_3pk", "new_error", "100560: main image is not compliant.",
     "100560", "Replace the main image with a compliant one and resubmit.", "Images"),
    ("nw_folder_100", "new_error", "8541: an attribute value is not allowed.",
     "8541", "Set the attribute to one of Amazon's allowed values and resubmit.", "Listing ops"),
    ("nw_scissors_8in", "listing_failed", "Listing failed in ProductHub: missing a required attribute.",
     "listing_failed", "Correct it in ProductHub, then delete and re-create the listing.", "Listing ops"),
    ("nw_tape_6pk", "no_asin", "Offer never attached to an ASIN.",
     "no_asin", "Attach the offer to the right ASIN in ProductHub.", "Listing ops"),
]
_KIND_PRIORITY = {"unbuyable": "high", "suppressed": "high", "no_price": "high",
                  "new_error": "medium", "listing_failed": "medium", "no_asin": "medium",
                  "buyable_again": "low"}
_KIND_LABEL = {"unbuyable": "Stopped being buyable", "suppressed": "Newly suppressed",
               "no_price": "Lost its price", "new_error": "New error",
               "listing_failed": "Failed to list", "no_asin": "Never attached to an ASIN",
               "buyable_again": "Buyable again"}


def _write_alerts_snapshot() -> None:
    by_sku = {sku: (title, f"B0DEMO{i:04d}", f"100{i:04d}")
              for i, (sku, title, *_) in enumerate(CATALOG, 1)}
    alerts = []
    for sku, kind, detail, why, fix, who in _ALERTS:
        title, asin, item = by_sku.get(sku, (sku, "", ""))
        alerts.append({
            "kind": kind, "label": _KIND_LABEL[kind], "priority": _KIND_PRIORITY[kind],
            "sku": sku, "asin": asin, "product": title, "detail": detail,
            "own_brand": True, "brand": BRAND, "item": item,
            "why_code": why, "fix": fix, "who": who,
        })
    counts = Counter(a["kind"] for a in alerts)
    today = datetime.date.today() - datetime.timedelta(days=2)   # a couple days stale -> reads as delayed
    window = [str(today - datetime.timedelta(days=d)) for d in range(3, -1, -1)]
    res = {
        "today": str(today), "prev": str(today - datetime.timedelta(days=1)),
        "window": window, "listings_today": 1182, "listings_prev": 1176,
        "short_load": False, "gone_not_itemised": 0,
        "counts": dict(counts), "own_counts": dict(counts), "alerts": alerts,
        "made": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    out = ALERTS_DIR / f"listing_alerts_{str(today).replace('-', '')}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"[make_demo_data] wrote {len(alerts)} listing alerts to {out.name} (dated {today}, 'delayed')")


def _candidate(title, highlights, retained, dropped):
    return {"title": title, "item_highlights": highlights,
            "retained_terms": retained, "dropped_terms": dropped,
            "score_breakdown": {"keyword_coverage": 0.82, "readability": 0.9,
                                "length_fit": 1.0, "total": 0.88},
            "warnings": []}


def _write_copy_cache() -> None:
    """A completed copy-generation result per product (two 75-char and two
    200-char title candidates, bullets, description, backend terms), so the
    Review-copy page shows real content with no LLM key present."""
    COPY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now().isoformat(timespec="seconds")
    for sku, title, cat, color, dims, price, feats, bullets in CATALOG:
        kw = cat.split()
        terms = sorted({w.lower() for w in (cat + " " + " ".join(feats)).replace(",", " ").split()
                        if len(w) > 2 and w.lower() != BRAND.lower()})
        short = title if len(title) <= 75 else title[:72].rstrip() + "..."
        short_alt = f"{BRAND} {cat.title()}, {color}"[:75]
        long1 = f"{title} - {feats[0]}, {feats[1]}"[:200]
        long2 = f"{BRAND} {cat.title()} | {', '.join(feats[:3])} | {color}"[:200]
        hi = "; ".join(feats[:3])
        result = {
            "candidates": [
                _candidate(short, hi, kw, []),
                _candidate(short_alt, "; ".join(feats[1:4]), kw[:1], kw[1:]),
            ],
            "long_candidates": [
                _candidate(long1, hi, terms[:6], []),
                _candidate(long2, "; ".join(feats), terms[:4], terms[4:6]),
            ],
            "bullets": bullets,
            "description": bullets[0] + ". " + " ".join(bullets[1:]) + ".",
            "search_terms": " ".join(terms),
            "keyword_source": "Search Query Performance (demo)",
            "unsupported": [],
            "warnings": [],
            "cached": True,
            "audit": {"generated_at": now, "keyword_source": "SQP (demo)",
                      "num_candidates": 2, "priority_keywords": terms[:6]},
        }
        (COPY_CACHE_DIR / f"{sku}.json").write_text(json.dumps(result, indent=2))
    print(f"[make_demo_data] wrote copy candidates for {len(CATALOG)} products to {COPY_CACHE_DIR}")


# per product: (usable competitors, competitor-median factor vs our price)
_BENCH = {
    "nw_letter_tray": (5, 0.94), "nw_wall_file": (4, 1.07), "nw_binder_2in": (6, 0.88),
    "nw_marker_12pk": (5, 1.12), "nw_stapler": (3, 0.97), "nw_notebook_3pk": (4, 1.05),
    "nw_tape_6pk": (6, 0.91), "nw_folder_100": (3, 1.15), "nw_pen_dozen": (5, 0.96),
    "nw_scissors_8in": (4, 1.02),
}


def _write_pricing_run() -> None:
    """Seed one completed price-benchmark run so the Pricing page shows a
    results table and a downloadable workbook with no Keepa/warehouse access.
    The page reads the inline table from <out>.json's 'summary'."""
    stamp = (datetime.datetime.now() - datetime.timedelta(days=1)).strftime("%Y%m%d_%H%M%S")
    run = BENCH_RUNS / stamp
    run.mkdir(parents=True, exist_ok=True)
    date = (datetime.date.today() - datetime.timedelta(days=1)).strftime("%Y%m%d")
    out = run / f"Amazon price benchmark - demo - {date}.xlsx"

    summary = []
    for sku, title, cat, color, dims, price, feats, bullets in CATALOG:
        n_good, factor = _BENCH[sku]
        bench = round(price * factor, 2)
        gap = round((price - bench) / bench * 100, 1)
        summary.append({"sku": sku, "title": title, "s_price": price,
                        "n_good": n_good, "gap": gap, "bench": bench})

    # Minimal but real workbook for the download button.
    try:
        from openpyxl import Workbook
        wb = Workbook(); ws = wb.active; ws.title = "Benchmark"
        ws.append(["SKU", "Product", "Northwind price", "Usable competitors",
                   "Median-based price", "Northwind vs median %"])
        for x in summary:
            ws.append([x["sku"], x["title"], x["s_price"], x["n_good"], x["bench"], x["gap"]])
        note = wb.create_sheet("About")
        note.append(["Demo workbook for a fictional retailer (Northwind Office). Synthetic data."])
        wb.save(out)
    except Exception:
        out.write_bytes(b"demo")  # fallback: still downloadable

    out.with_suffix(".json").write_text(json.dumps({"summary": summary}, indent=1))
    (run / "meta.json").write_text(json.dumps({
        "name": "demo", "skus": len(summary), "kind": "sku_list",
        "started": (datetime.datetime.now() - datetime.timedelta(days=1)).isoformat(timespec="seconds"),
        "out": str(out),
    }, indent=1))
    (run / "log.txt").write_text("Demo run: benchmarked 10 Northwind SKUs against synthetic competitors.\n")
    print(f"[make_demo_data] wrote a completed price-benchmark run to {run.name}")


def main() -> int:
    PRODUCT_DIR.mkdir(parents=True, exist_ok=True)
    for i, (sku, title, cat, color, (lh, w, h), price, feats, bullets) in enumerate(CATALOG, 1):
        hero = PRODUCT_DIR / f"{sku}_hero.png"
        _hero(hero, title)
        details = {
            "brand": BRAND,
            "category": cat,
            "color": color,
            "item_number": f"100{i:04d}",
            "model_number": f"NW-{sku.split('_', 1)[1].upper()}",
            "asin": f"B0DEMO{i:04d}",
            "upc": f"8{i:011d}",
            "price": price,
            "dimensions": {"length": f"{lh} in", "width": f"{w} in", "height": f"{h} in"},
            "features": feats,
            "bullets": bullets,
            "description": bullets[0] + ". " + " ".join(bullets[1:]) + ".",
            "live_bullets": bullets,
            "live_item_highlights": "; ".join(feats),
        }
        record = {
            "sku": sku,
            "title": title,
            "hero_path": str(hero.relative_to(ROOT)),
            "photo": str(hero.relative_to(ROOT)),
            # mirror the common fields at top level (some call sites read here)
            "brand": BRAND, "category": cat, "color": color, "price": price,
            "model_number": details["model_number"], "item_number": details["item_number"],
            "asin": details["asin"], "features": feats, "bullets": bullets,
            "description": details["description"], "dimensions": details["dimensions"],
            "details": details,
        }
        (PRODUCT_DIR / f"{sku}.json").write_text(json.dumps(record, indent=2))
    print(f"[make_demo_data] wrote {len(CATALOG)} products to {PRODUCT_DIR}")
    _write_alerts_snapshot()
    _write_copy_cache()
    _write_pricing_run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
