"""Bring a review package made on ANOTHER machine into this one.

A package (`Review.html` + `images/` + `review.xlsx`) built by someone else
holds images that were never generated here, so this project has no review
records for them and their reviewer's results CSV would import as
"unknown". This copies every image to the exact path in the package's own
`key` column and records it, so:

* the images appear in Review here, as their own batch;
* the reviewer's `review_results_*.csv` (or the filled-in review.xlsx)
  imports unchanged through `review_package.apply_results`, because the
  keys now match;
* Move and resize stamp works, because the unstamped frames and the
  automatic sticker positions travel in the package.

Reads the data embedded in `Review.html` rather than `review.xlsx`, because
only the page carries the sticker positions and the reference photo used
for each image.

What cannot be recovered, and is recorded as missing rather than invented:
the prompt (not in the package), and the full AI check -- only its one-line
verdict and reasons travel, which are parsed back into the fields Review
reads.

Dry run by default. `--apply` writes, after backing up review_data.
Re-running is safe: an image already recorded here is skipped.

    python import_review_package.py ~/Downloads/review_20261026_1956
    python import_review_package.py ~/Downloads/review_20261026_1956 --apply
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))

from pipeline.review import review  # noqa: E402

_DATA = re.compile(r'<script id="data" type="application/json">(.*?)</script>', re.S)
_PKG = re.compile(r"Package `([^`]+)`")
# Reasons are joined with "; " by app._package_rows, but a reason can itself
# contain "; ", so split only where the next piece starts a known label.
_SPLIT = re.compile(r"; (?=wrong number of units|missing: |wrong: |fabricated content: "
                    r"|worth checking by eye|color or material|arrows: |overlay text)")


def _rows(pkg: Path) -> list[dict]:
    html = (pkg / "Review.html").read_text(encoding="utf-8")
    m = _DATA.search(html)
    if not m:
        raise SystemExit(f"No row data in {pkg / 'Review.html'} -- not a review package?")
    data = json.loads(m.group(1))
    return data["rows"] if isinstance(data, dict) else data


def _package_id(pkg: Path) -> str:
    try:
        m = _PKG.search((pkg / "INSTRUCTIONS.md").read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    except OSError:
        pass
    return pkg.name


def _ai_review(row: dict) -> dict | None:
    """The package's verdict and reasons, parsed back into the fields
    app._ai_verdict reads, so the Review screens show them as they were."""
    verdict = row.get("ai_verdict")
    if verdict not in ("passed", "failed"):
        return None
    ar: dict = {"overall_passed": verdict == "passed",
                "imported": True,
                "summary": "Imported from another machine's review package; "
                           "only the verdict and its reasons were included."}
    bz: dict = {}
    for part in _SPLIT.split(row.get("ai_reasons") or ""):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"wrong number of units \(found (\d+)\)", part)
        if m:
            ar["unit_count_correct"] = False
            ar["unit_count_detected"] = int(m.group(1))
        elif part.startswith("worth checking by eye — printed text: "):
            bz.setdefault("incorrect_values", []).append(part.split(": ", 1)[1])
        elif part.startswith("worth checking by eye — lettering"):
            bz["font_matches_reference"] = False
        elif part.startswith("color or material"):
            ar["color_material_correct"] = False
        elif part.startswith("arrows: "):
            ar["arrows_correct"] = False
            ar["arrow_notes"] = part[len("arrows: "):]
        elif part.startswith("overlay text not legible"):
            ar["label_text_legible"] = False
            ar["label_text_notes"] = part.split(":", 1)[1].strip() if ":" in part else ""
        elif part.startswith("worth checking by eye"):
            continue  # a reason cut off by the package's 400-character limit
        else:
            key = {"missing": "missing_values", "wrong": "incorrect_values",
                   "fabricated content": "fabrication_issues"}
            label, _, text = part.partition(": ")
            field = key.get(label)
            ar.setdefault(field or "incorrect_values", []).append(text if field else part)
    if bz:
        ar["branding_zoom"] = bz
    return ar


def _copy(src: Path, dst: Path) -> bool:
    if dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def run(pkg: Path, *, apply: bool, batch_id: str | None = None) -> dict:
    pkg = pkg.expanduser().resolve()
    rows = _rows(pkg)
    pid = _package_id(pkg)
    batch_id = batch_id or f"imported_{pid}"
    ref_dir = Path("output") / "_imported_references" / pid

    known = {r.file_path for recs in review.load_all_records().values() for r in recs}
    out = {"rows": len(rows), "recorded": 0, "already": 0, "missing_image": 0,
           "clash": 0, "images": 0, "prestamps": 0, "references": 0,
           "batch_id": batch_id}
    for row in rows:
        key = row["key"]
        dst = ROOT / key
        src = pkg / row["image"] if row.get("image") else None
        if key in known:
            out["already"] += 1
            continue
        if not src or not src.exists():
            out["missing_image"] += 1
            continue
        if dst.exists():
            # Something else already lives at that path here. Never overwrite.
            out["clash"] += 1
            continue
        ref_rel = ""
        if row.get("reference") and (pkg / row["reference"]).exists():
            ref_rel = str(ref_dir / Path(row["reference"]).name)
        if apply:
            _copy(src, dst)
            out["images"] += 1
            if row.get("prestamp") and (pkg / row["prestamp"]).exists():
                pre = dst.with_name(dst.stem + "__prestamp.png")
                if _copy(pkg / row["prestamp"], pre):
                    out["prestamps"] += 1
                st = row.get("stamp") or {}
                if st.get("diam"):
                    side = dst.with_name(dst.stem + "__stamp.json")
                    if not side.exists():
                        side.write_text(json.dumps({
                            "quantity": st.get("quantity"), "brand": row.get("brand"),
                            "word": st.get("word") or "PACK",
                            "auto": {"cx": st["cx"], "cy": st["cy"], "diam": st["diam"]},
                        }, ensure_ascii=False))
            if ref_rel and _copy(pkg / row["reference"], ROOT / ref_rel):
                out["references"] += 1
            rec = review.record_generation(
                row.get("sku") or row.get("_sku") or Path(key).parts[1],
                row["image_type"], "openai",
                f"(Imported from review package {pid}. The prompt that made this "
                f"image was not included in the package.)",
                key, product_title=row.get("product") or "",
                batch_id=batch_id, reference_path=ref_rel)
            ar = _ai_review(row)
            if ar is not None:
                review.set_ai_review(rec.sku, key, ar)
        out["recorded"] += 1
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("package", type=Path, help="the unzipped package folder")
    ap.add_argument("--apply", action="store_true", help="write (default: dry run)")
    ap.add_argument("--batch-id", help="batch name shown in Review (default: imported_<package id>)")
    a = ap.parse_args(argv)
    if a.apply:
        src = review._review_dir()
        if src.exists():
            bk = ROOT / "review_data_backups" / f"review_data_{datetime.now():%Y%m%d_%H%M%S}"
            shutil.copytree(src, bk)
            print(f"Backed up review data to {bk}")
    res = run(a.package, apply=a.apply, batch_id=a.batch_id)
    print(json.dumps(res, indent=2))
    if not a.apply:
        print("Dry run -- nothing written. Re-run with --apply.")


if __name__ == "__main__":
    main()
