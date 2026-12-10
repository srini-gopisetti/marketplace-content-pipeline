"""
Build a self-contained reviewer package that runs the REAL Review page.

Why this exists alongside `review_package.py` (the offline HTML page):
the HTML page needs nothing installed, but it is a simplified copy of
Review -- it cannot show the zoom controls, the per-reason verdict
breakdown, the filters or the Excel report, and because a page opened
from `file://` cannot read its sibling files, its data has to be baked
in at build time. If the reviewers have Python, they can run the actual
page instead and get all of it.

What was MEASURED before building this, rather than assumed:

  * The real Review page renders in 2.2s with every outbound socket
    blocked, no API keys, and reviewer mode on -- zero exceptions. It
    makes no network call at all: the three controls that would
    (Redo, curation, the cut-out verdict) are what reviewer mode hides,
    and the reference photo comes from `_source_photo_for`, which is
    filesystem-only.
  * The install trims to 7 packages -- 307 MB, 51s -- because `openai`,
    `scipy`, `scikit-image`, `reportlab`, `boto3`, `xlrd` and `odfpy`
    are all either deferred or unused by Review.
  * It imports and runs on Python 3.9.6, which is this project's own
    baseline. Newer should be fine; 3.11/3.12 were not available here
    to confirm, so that is stated rather than claimed.

What the package deliberately does NOT contain:

  * `.env` -- no API keys travel. Nothing in reviewer mode can spend
    money, and shipping keys to an offshore machine to guarantee it
    would be the wrong way round.
  * The spreadsheet or any ProductHub access. Every product detail a
    reviewer sees is resolved HERE, at build time, and written into
    `product_data/`.
  * `batch_runs/`, candidates, overlay history, the preview cache.

The round trip is one small CSV (`key,status,note,reviewer`), parsed by
`review_package.read_results` and merged by `apply_results` -- the same
tested path the HTML page already uses, including its conflict
detection. Deliberately NOT "send `review_data/` back": that is a whole
snapshot, so copying it over would silently clobber any decision made
here while the package was out.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT

# Only what Review actually needs at import time. Checked with an AST
# pass over every module app.py imports, not guessed:
#   ai_validate -> anthropic | mask/validate/multipack_composite -> numpy
#   everything image -> PIL | the Excel export -> pandas + openpyxl
REQUIREMENTS = """\
# Just enough to run the Review page. Measured: 307 MB, ~51s to install.
streamlit==1.50.0
pillow==11.3.0
numpy==2.0.2
pandas==2.3.3
openpyxl==3.1.5
requests==2.32.5
anthropic==0.125.0
"""

# The whole `pipeline/` package tree ships (see build()), so there is no
# per-module list to keep in sync any more.

LAUNCH_SH = """#!/bin/bash
# Double-click this. First run installs into a local .venv (~300 MB,
# about a minute); after that it just starts.
cd "$(dirname "$0")"
PY=""
for c in python3 python; do command -v $c >/dev/null 2>&1 && PY=$c && break; done
if [ -z "$PY" ]; then
  echo "Python was not found. Install Python 3.9 or newer, then run this again."
  read -p "Press return to close." _; exit 1
fi
# Streamlit asks for an email on its first ever run and waits for an
# answer, which would strand this script before it starts. Write the same
# file Streamlit writes once that is answered -- never overwriting one
# that already exists.
if [ ! -f "$HOME/.streamlit/credentials.toml" ]; then
  mkdir -p "$HOME/.streamlit"
  printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"
fi
if [ ! -d .venv ]; then
  echo "First run: setting up (about a minute, ~300 MB)..."
  "$PY" -m venv .venv || { echo "Could not create .venv"; read -p "Press return." _; exit 1; }
  ./.venv/bin/python -m pip install --quiet --upgrade pip
  ./.venv/bin/python -m pip install --quiet -r requirements.txt || {
    echo "Install failed. If you are behind a proxy, your IT team can give you the pip settings."
    read -p "Press return to close." _; exit 1; }
fi
export REVIEWER_ONLY=1
echo "Starting. Your browser should open at http://localhost:8501"
echo "Leave this window open while you review. Close it when you are done."
export PYTHONPATH="$(pwd)"
./.venv/bin/python -m streamlit run pipeline/app.py --server.port 8501
"""

LAUNCH_BAT = """@echo off
REM Double-click this. First run installs into a local .venv (~300 MB,
REM about a minute); after that it just starts.
cd /d "%~dp0"
where python >nul 2>nul || (
  echo Python was not found. Install Python 3.9 or newer, then run this again.
  pause & exit /b 1
)
REM Streamlit asks for an email on its first ever run and waits for an
REM answer, which would strand this script before it starts.
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
  > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)
if not exist .venv (
  echo First run: setting up ^(about a minute, ~300 MB^)...
  python -m venv .venv || ( echo Could not create .venv & pause & exit /b 1 )
  .venv\\Scripts\\python -m pip install --quiet --upgrade pip
  .venv\\Scripts\\python -m pip install --quiet -r requirements.txt || (
    echo Install failed. If you are behind a proxy, your IT team can give you the pip settings.
    pause & exit /b 1 )
)
set REVIEWER_ONLY=1
echo Starting. Your browser should open at http://localhost:8501
echo Leave this window open while you review. Close it when you are done.
set PYTHONPATH=%cd%
.venv\Scripts\python -m streamlit run pipeline/app.py --server.port 8501
"""

CONFIG = """[server]
headless = false
runOnSave = false

[browser]
gatherUsageStats = false
"""


def _instructions(n_images: int, n_products: int, stamp: str, mb: float) -> str:
    return f"""# Reviewing images — {n_images} images across {n_products} product(s)

Package `{stamp}` · about {mb:,.0f} MB

## What you need

Python 3.9 or newer, and a browser. **No VPN, no logins, no API keys.**
Everything you need is already in this folder.

## Start it

* **Mac:** double-click `run_review.command`
  (if macOS blocks it: right-click → Open, then Open again)
* **Windows:** double-click `run_review.bat`

The first run sets itself up — about a minute, roughly 300 MB into a
`.venv` folder here. After that it starts straight away. Your browser
opens at <http://localhost:8501>. Leave the black terminal window open
while you work; closing it stops the app.

## Review

Put **your name** in the box at the top first — it is stamped on every
decision you send back, so a question about one can reach the right
person.

Then for each image: **Approve** or **Reject**, with a note where it
helps. Useful things to know:

* **Filters** at the top narrow the list — by image type, by what the
  automatic check said, and by the reason it failed. Working through one
  reason at a time is usually much faster than going top to bottom.
* **The automatic check already ran.** A ❌ row carries the reason;
  hover the ⓘ to read it. A ✅ is NOT a guarantee — it is weakest
  exactly on small printed text, so please still look.
* **⤢** opens an image beside the real product photo it was generated
  from — comparing those two is most of the job. **Hover either one to
  magnify it.** The lens reads the file's own pixels rather than the
  version fitted to your screen, so it shows detail that is not visible
  at any size; use − / + for more. That is the quickest way to settle
  whether printed text came out right.
* **Download buttons** under each image open it in Preview, Photoshop
  or anything else, if you would rather look there.
* You can tick several rows and Approve or Reject them together.

## Send your decisions back

Click **Send back decisions** (top right of the list). You get one small
CSV — send just that file back. That is everything.

Images you have not decided yet come back as `pending` and are left
alone, so stopping part-way and sending what you have is perfectly safe.
You can carry on later and send an updated file.

## If something goes wrong

* **"Python was not found"** — install Python 3.9+ and try again.
* **Install fails behind a proxy** — your IT team can give you the pip
  proxy settings; everything else works offline.
* **Pictures missing** — the folder was probably unzipped partially.
  Re-unzip the whole thing, keeping `app.py`, `output` and `review_data`
  together.
* **Port already in use** — something else is on 8501. Edit the last
  line of the launcher and change `8501` to `8502`.
"""


def build(out_dir: Path, *, status: str = "pending", image_types: list[str] | None = None,
          limit: int | None = None, dry_run: bool = False) -> dict:
    sys.path.insert(0, str(ROOT))
    from pipeline import app as the_app
    from pipeline.review import review

    records = review.load_all_records()
    chosen: list[tuple[str, object]] = []
    for sku, recs in records.items():
        for r in recs:
            if status != "any" and r.status != status:
                continue
            if image_types and the_app._image_family(r.image_type) not in image_types:
                continue
            if not (ROOT / r.file_path).exists():
                continue          # a record whose image is gone cannot be reviewed
            chosen.append((sku, r))
    chosen.sort(key=lambda t: getattr(t[1], "created_at", "") or "", reverse=True)
    if limit:
        chosen = chosen[:limit]

    skus = sorted({s for s, _ in chosen})
    total_mb = sum((ROOT / r.file_path).stat().st_size for _, r in chosen) / 1e6

    if dry_run:
        return {"images": len(chosen), "products": len(skus), "mb": total_mb, "dir": None}

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # Ship the whole package tree (the reviewer launcher runs
    # `pipeline/app.py` with the bundle root on PYTHONPATH). Copying the
    # tree wholesale replaces the old hand-maintained file list, which
    # drifted out of date whenever a module was added or renamed.
    shutil.copytree(
        ROOT / "pipeline", out_dir / "pipeline",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    # Records: only the chosen ones, so a reviewer's queue is their work
    # and not the whole 3,000-record history.
    rd = out_dir / "review_data"
    rd.mkdir()
    by_sku: dict[str, list] = {}
    for sku, r in chosen:
        by_sku.setdefault(sku, []).append(r.to_dict())
    for sku, rows in by_sku.items():
        (rd / f"{sku}.json").write_text(json.dumps(rows, indent=2))

    # The images themselves, at the paths the records already point at.
    for _, r in chosen:
        dest = out_dir / r.file_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / r.file_path, dest)

    # Each product's reference photo, so the side-by-side comparison works
    # offline. `_source_photo_for` is filesystem-only by design.
    refs = 0
    for sku in skus:
        ref = the_app._source_photo_for(sku)
        if ref and Path(ref).exists():
            dest = out_dir / Path(ref).relative_to(ROOT)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ref, dest)
                refs += 1

    # Titles, item numbers and specs -- resolved HERE, where the catalog
    # is reachable, so the reviewer's app never needs to look anything up.
    pd_dir = out_dir / "product_data"
    pd_dir.mkdir()
    for sku in skus:
        src = ROOT / "product_data" / f"{sku}.json"
        if src.exists():
            shutil.copy2(src, pd_dir / f"{sku}.json")

    (out_dir / "requirements.txt").write_text(REQUIREMENTS)
    (out_dir / "run_review.command").write_text(LAUNCH_SH)
    (out_dir / "run_review.command").chmod(0o755)
    (out_dir / "run_review.sh").write_text(LAUNCH_SH)
    (out_dir / "run_review.sh").chmod(0o755)
    (out_dir / "run_review.bat").write_text(LAUNCH_BAT)
    (out_dir / ".streamlit").mkdir()
    (out_dir / ".streamlit" / "config.toml").write_text(CONFIG)
    stamp = f"{datetime.now():%Y%m%d_%H%M}"
    (out_dir / "START_HERE.md").write_text(
        _instructions(len(chosen), len(skus), stamp, total_mb))

    return {"images": len(chosen), "products": len(skus), "mb": total_mb,
            "dir": out_dir, "refs": refs}


def zip_package(folder: Path) -> Path:
    """Zip the built folder into one file beside it.

    Stored, not deflated: the payload is already-compressed PNG/JPEG, so
    deflate buys a percent or two for a lot of CPU on a gigabyte. The
    point of the zip is that it is ONE file to upload and one thing for
    the recipient to unpack with everything still in the right places --
    not that it is smaller.
    """
    import zipfile
    out = folder.with_suffix(".zip")
    if out.exists():
        out.unlink()
    files = [f for f in folder.rglob("*") if f.is_file()]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f in files:
            # Keep the folder itself as the top level, so unzipping gives
            # one tidy directory rather than scattering files into
            # whatever the recipient had open.
            z.write(f, Path(folder.name) / f.relative_to(folder))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="output folder")
    ap.add_argument("--status", default="pending",
                    choices=["pending", "approved", "rejected", "any"])
    ap.add_argument("--types", default=None,
                    help="comma-separated image families, e.g. multipack_clean,dimensions")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--zip", action="store_true",
                    help="also produce one .zip to upload (recommended)")
    a = ap.parse_args()

    types = [t.strip() for t in a.types.split(",")] if a.types else None
    out = Path(a.out) if a.out else ROOT / f"reviewer_app_{datetime.now():%Y%m%d_%H%M}"
    r = build(out, status=a.status, image_types=types, limit=a.limit, dry_run=a.dry_run)
    if a.dry_run:
        print(f"would package {r['images']} images across {r['products']} products "
              f"(~{r['mb']:,.0f} MB of images)")
        return
    print(f"built {r['dir']}")
    print(f"  {r['images']} images across {r['products']} products, "
          f"{r['refs']} reference photos, ~{r['mb']:,.0f} MB")
    if a.zip:
        z = zip_package(r["dir"])
        print(f"  zipped -> {z}  ({z.stat().st_size/1e6:,.0f} MB)")
        print("  upload that one file and send the link; they unzip it and "
              "double-click run_review.command / .bat")
    else:
        print("  re-run with --zip to get one file to upload, or zip it yourself")


if __name__ == "__main__":
    main()
