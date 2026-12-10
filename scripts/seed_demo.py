"""Seed the review datastore with a small, synthetic decision history so
the Review pages and the audit trail have something to show in the demo.

Idempotent: re-running adds nothing new (each generation key is unique and
skipped if already present). Only does anything when the datastore is on
(USE_DATASTORE=true + DATABASE_URL); otherwise it exits quietly so the
file-backed laptop mode is untouched.

All data here is invented for a fictional retailer (Northwind Office).
"""
from __future__ import annotations

import os
import sys

# Make the repo root importable no matter how this script is launched
# (python scripts/seed_demo.py puts scripts/ on the path, not the root).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# A handful of fictional products and reviewers. Decisions are a realistic
# mix of approved / rejected / pending across two reviewers.
PRODUCTS = [
    ("nw_letter_tray", "Northwind Stackable Letter Tray, Black"),
    ("nw_wall_file", "Northwind Wall File Organizer, 5-Pocket"),
    ("nw_binder_2in", "Northwind Heavy-Duty View Binder, 2 inch"),
    ("nw_marker_12pk", "Northwind Dry-Erase Markers, 12 Pack"),
    ("nw_stapler", "Northwind Full-Strip Desk Stapler"),
]
REVIEWERS = ["alex@northwind.example", "priya@northwind.example"]
# (image_type, source, status, feedback, reviewer_index)
DECISIONS = [
    ("hero", "openai", "approved", "Clean background, logo legible.", 0),
    ("dimensions", "drawn", "approved", "Measurements match the spec sheet.", 0),
    ("features", "openai", "rejected", "Callout text garbled; regenerate.", 1),
    ("scale", "drawn", "pending", None, 0),
    ("in_use", "openai", "approved", "Good context shot.", 1),
]


def main() -> int:
    try:
        from pipeline.data import datastore
    except Exception as e:  # pragma: no cover
        print(f"[seed] datastore import failed: {e}")
        return 0
    if not datastore.enabled():
        print("[seed] USE_DATASTORE is off; nothing to seed (file mode).")
        return 0

    datastore.init_db()
    from pipeline.review import review

    seeded = 0
    for sku, title in PRODUCTS:
        for i, (itype, source, status, feedback, ri) in enumerate(DECISIONS):
            key = f"output/{sku}/candidates/{itype}_demo_{i}.png"
            if any(r.file_path == key for r in review.load_records(sku)):
                continue  # already seeded
            review.record_generation(
                sku, itype, source, f"demo prompt for {title} ({itype})", key,
                product_title=title, batch_id="demo_seed")
            if status != "pending":
                review.set_feedback(sku, key, status=status, feedback=feedback,
                                    actor=REVIEWERS[ri])
            seeded += 1
    print(f"[seed] seeded {seeded} generation(s) across {len(PRODUCTS)} products.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
