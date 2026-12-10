"""
Offline review packages: Excel + full-scale images + a single
self-contained HTML reviewer, for reviewers who have no VPN and should
not have to install anything.

WHY A PACKAGE RATHER THAN A MODE IN THE MAIN APP
------------------------------------------------
The main app has a reviewer-only mode that hides the controls which
reach the network, but "won't call out" is a weaker guarantee than
"cannot". A package has no network path at all: the HTML is opened from
the filesystem, its data is embedded at build time, and the images sit
beside it. Nothing to configure, no VPN, no Python on the reviewer's
machine.

WHAT A BROWSER CAN AND CANNOT DO FROM file://
---------------------------------------------
This shaped the whole design, so it is worth stating:

  * `<img src="images/...">` with a RELATIVE path works.
  * `fetch()`/XHR to a local file does NOT (opaque origin). So the row
    data is embedded in the HTML as JSON at build time rather than read
    from the .xlsx -- which also means no spreadsheet library, and
    nothing to download from a CDN.
  * A browser cannot write back into the .xlsx. Decisions therefore
    come back as a results CSV via a Blob download, which Excel opens
    natively. The .xlsx in the package is the readable reference copy;
    the CSV is the return channel.
  * localStorage on file:// is unreliable (Chrome gives every local file
    an opaque origin), so it is best-effort only, wrapped in try/catch,
    and never the sole copy of anyone's work -- the Download button is
    always available and is the real save.

JOIN KEY
--------
Every row carries `key`, the image's path relative to the project root
-- the same `file_path` the main app stores. Import matches on that, so
a returned sheet cannot be misapplied to the wrong image. A package id
and export timestamp ride along too, so a stale or foreign sheet is
detected rather than silently merged.
"""
from __future__ import annotations

import csv
import io
import json
import shutil
from datetime import datetime
from pathlib import Path

from pipeline.paths import REPO_ROOT
from pipeline.shared.lens import LENS_CSS, LENS_JS

ROOT = REPO_ROOT
RESULT_COLUMNS = ["key", "status", "note", "reviewer", "decided_at",
                  "stamp_x", "stamp_y", "stamp_size"]


# --------------------------------------------------------------- building

def _rel_image_name(key: str) -> str:
    """Where an image lives inside the package: images/<sku>/<basename>.

    Basenames already carry a run id and a microsecond timestamp, so
    collisions within a sku are not a practical concern; keeping the sku
    folder makes the package browsable by hand.
    """
    p = Path(key)
    sku = p.parts[1] if len(p.parts) > 2 and p.parts[0] == "output" else "misc"
    return f"images/{sku}/{p.name}"


def build_package(rows: list[dict], dest: Path, *, title: str = "Review") -> dict:
    """Write a complete offline package to a FOLDER and return a summary.

    NOT used by the app any more: Review now exports a zip instead
    (`app._export_zip`), which streams the images straight into the
    archive rather than copying ~1.5 GB into a staging folder first.
    Kept because it is still the readable reference for the package's
    layout, and because `_html` / `_instructions` / `_rel_image_name` --
    which the zip export does use -- are documented by it.

    `rows` are dicts with at least:
        key, product, sku, image_type, workflow, status, note,
        ai_verdict, ai_reasons, specs, bullets, expected_units,
        src (absolute Path to the full-scale image),
        reference_src (absolute Path or None)
    """
    dest = Path(dest)
    (dest / "images").mkdir(parents=True, exist_ok=True)
    package_id = f"{datetime.now():%Y%m%d_%H%M%S}"

    copied = skipped = 0
    refs: dict[str, str] = {}
    for r in rows:
        src = r.get("src")
        if src and Path(src).exists():
            target = dest / _rel_image_name(r["key"])
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(src, target)
            r["image"] = _rel_image_name(r["key"])
            copied += 1
        else:
            r["image"] = ""
            skipped += 1

        ref = r.get("reference_src")
        if ref and Path(ref).exists():
            sku = r.get("sku") or "misc"
            if sku not in refs:
                rt = dest / f"images/_reference/{sku}{Path(ref).suffix.lower()}"
                rt.parent.mkdir(parents=True, exist_ok=True)
                if not rt.exists():
                    shutil.copy2(ref, rt)
                refs[sku] = str(rt.relative_to(dest)).replace("\\", "/")
            r["reference"] = refs[sku]
        else:
            r["reference"] = ""

    payload = [{k: v for k, v in r.items() if k not in ("src", "reference_src")}
               for r in rows]
    (dest / "Review.html").write_text(
        _html(payload, package_id=package_id, title=title), encoding="utf-8")
    (dest / "INSTRUCTIONS.md").write_text(
        _instructions(len(payload), package_id), encoding="utf-8")
    _write_xlsx(payload, dest / "review.xlsx")

    return {"package_id": package_id, "rows": len(payload),
            "images_copied": copied, "images_missing": skipped, "dir": dest}


def _write_xlsx(rows: list[dict], path: Path) -> None:
    """The readable reference copy. Not the return channel -- a browser
    cannot write into it, and asking anyone to keep a spreadsheet and an
    HTML page in step by hand is how double entry starts."""
    try:
        import pandas as pd
    except Exception:
        return
    cols = ["key", "product", "sku", "image_type", "workflow", "expected_units",
            "status", "note", "ai_verdict", "ai_reasons", "specs", "bullets", "image"]
    pd.DataFrame([{c: r.get(c, "") for c in cols} for r in rows]).to_excel(
        path, index=False, sheet_name="Review")


# ---------------------------------------------------------------- reading

# An .xlsx is a zip, so its first bytes are the zip magic. Checking the
# content rather than a filename means a renamed file still works.
_XLSX_MAGIC = b"PK\x03\x04"

# The sheet's own headings, mapped onto the CSV's field names. The two
# formats are the same four facts under different labels.
_SHEET_FIELDS = {
    "key": "key",
    "status": "status",
    "reviewer notes": "note",
    "note": "note",
    "reviewer": "reviewer",
    "image path": "_path",
}


def _rows_from_xlsx(data: bytes) -> list[dict]:
    """The review spreadsheet, read back after someone has filled it in.

    It ships with Status and Reviewer notes columns, so people fill it
    in whether or not Review.html was the intended route -- and a sheet
    you can complete but not return would be a trap.

    Identity comes from the hidden `key` column. Sheets built before
    that column existed fall back to matching the image path's
    filename, which carries a timestamp and is unique in practice.
    """
    import pandas as pd
    df = pd.read_excel(io.BytesIO(data), engine="openpyxl")
    rename = {c: _SHEET_FIELDS[str(c).strip().lower()]
              for c in df.columns if str(c).strip().lower() in _SHEET_FIELDS}
    df = df.rename(columns=rename)
    out = []
    for rec in df.to_dict("records"):
        def val(name):
            v = rec.get(name, "")
            return "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()
        key = val("key") or val("_path")
        status = val("status").lower()
        if not key or status not in ("approved", "rejected", "pending"):
            continue
        out.append({"key": key, "status": status,
                    "note": val("note"), "reviewer": val("reviewer")})
    return out


def read_results(data: bytes | str) -> list[dict]:
    """Parse returned decisions -- the page's CSV or the filled-in .xlsx.

    Tolerant of extra columns, of Excel having re-saved it, and of a
    UTF-8 BOM.
    """
    if isinstance(data, bytes) and data[:4] == _XLSX_MAGIC:
        try:
            return _rows_from_xlsx(data)
        except Exception:
            return []
    text = data.decode("utf-8-sig") if isinstance(data, bytes) else data
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        key = (row.get("key") or "").strip()
        status = (row.get("status") or "").strip().lower()
        if not key or status not in ("approved", "rejected", "pending"):
            continue
        out.append({"key": key, "status": status,
                    "note": (row.get("note") or "").strip(),
                    "reviewer": (row.get("reviewer") or "").strip(),
                    "stamp": _stamp_from(row)})
    return out


def _stamp_from(row: dict) -> dict | None:
    """A reviewer's moved sticker, from the CSV's three stamp columns:
    center x, center y and diameter, as fractions of the frame. None when
    they did not move it, or the values are not usable numbers."""
    try:
        x, y, d = (float(str(row.get(k) or "").strip())
                   for k in ("stamp_x", "stamp_y", "stamp_size"))
    except ValueError:
        return None
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < d < 0.5):
        return None
    return {"cx": x, "cy": y, "diam": d}


def _instructions(n: int, package_id: str) -> str:
    return f"""# Reviewing these images

Package `{package_id}` — {n} images.

## What you need

Nothing. No VPN, no Python, no install. Just a web browser.

## How to review

1. Download the whole folder from SharePoint and **unzip it**, keeping
   everything together. `Review.html` has to stay next to the `images`
   folder or the pictures will not appear.
2. Double-click **`Review.html`**. It opens in your browser.
3. Type your name in the **Your name** box at the top right. It is
   remembered after that, so you only do this once. It is what tells us
   whose decision each row was when several people share a package.
4. For each image, click **Approve** or **Reject**, and add a note if
   something is wrong. A note is especially useful on a reject.
   If the **N PACK** sticker is in the wrong place or the wrong size,
   click **Move and resize stamp**, click where it should go, set the size with the
   slider and click **Save stamp**. Your placement travels back in the
   results file and the final image is redrawn from it on our side.
5. When you are done — or any time you want to stop — click
   **Download results**. That saves a small `review_results_*.csv`.
6. Put that CSV back on SharePoint (or email it). That one file is all
   we need.

## Keyboard shortcuts

| key | does |
|---|---|
| `A` | approve and move to the next image |
| `R` | reject and move to the next image |
| `←` `→` | previous / next image |
| `N` | jump to the note box |

## What to look for

- **Multipack images:** the number of items shown must match the pack
  size, which is stated above each image. This is the single most common
  real problem.
- **Printed text and logos:** the product's own branding must be
  spelled correctly and legible — generated text is often subtly wrong
  ("NORTHWIMD" or "Nortwind" for "Northwind").
  **Hover an image to magnify it.** The lens reads the picture's own
  pixels rather than the shrunk-down version on screen, so it shows
  detail that is not visible at any size — it is the quickest way to
  settle whether a word is right. Use − / + under an image for more
  magnification. The reference photo sits beside the generated one, so
  you can magnify the same detail on both and compare.
- **To open an image in Preview or another tool:** use *Open full size*
  or *Save a copy* under it. The files are also already on your disk,
  in the `images` folder next to this page — the path is shown under
  each one.
- **Anything invented:** extra products, people or hands, made-up labels
  or badges that are not on the real product.

## Notes

- Your progress is remembered in the browser as you go, but that is a
  convenience, not a save. **The CSV download is the save.** If you are
  stopping for the day, download it.
- `review.xlsx` is the same information as a spreadsheet, for reference.
  You do not need to fill it in — the CSV from the HTML page is what
  comes back.
- Several people can split one package: each reviews some images and
  sends their own CSV. They merge cleanly on our side, and the name you
  typed is kept against each decision.
- Images you have not decided are sent back as `pending` and are simply
  ignored on our side, so it is safe to download part-way through.
"""


# ------------------------------------------------------------------- html

_HTML = r"""<!doctype html>
<meta charset="utf-8">
<title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  /* No web fonts, no CDN, nothing fetched: this page is opened from a
     folder with no network. System stack only. */
  :root{
    --ink:#1b1b1f; --dim:#5d5f66; --line:#dcdce2; --bg:#f6f6f8;
    --card:#fff; --ok:#1a7f45; --no:#ad2525; --accent:#2a4b8d;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
       font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
  header{position:sticky;top:0;z-index:5;background:var(--card);
         border-bottom:1px solid var(--line);padding:10px 16px;
         display:flex;gap:14px;align-items:center;flex-wrap:wrap}
  h1{font-size:15px;margin:0;font-weight:600;letter-spacing:.01em}
  .grow{flex:1}
  .pill{font-size:12px;color:var(--dim);background:var(--bg);
        border:1px solid var(--line);border-radius:99px;padding:2px 10px;
        font-variant-numeric:tabular-nums}
  button{font:inherit;border:1px solid var(--line);background:var(--card);
         color:var(--ink);border-radius:7px;padding:7px 13px;cursor:pointer}
  button:hover{border-color:#b9b9c2}
  button.primary{background:var(--ok);border-color:var(--ok);color:#fff;font-weight:600}
  button.danger{background:var(--no);border-color:var(--no);color:#fff;font-weight:600}
  button.on{border-color:var(--accent);color:var(--accent);font-weight:600}
  select,input,textarea{font:inherit;border:1px solid var(--line);
         border-radius:7px;padding:6px 9px;background:var(--card);color:var(--ink)}
  #who{width:124px}
  .fld{display:block;margin:0 0 10px;font-size:12px;color:var(--dim)}
  .fld select,.fld textarea{display:block;width:100%;margin-top:4px;
       font-size:14px;color:var(--ink)}
  .none{color:var(--dim)}
  .flinks{display:flex;gap:10px;align-items:center;justify-content:center;
          margin-top:6px;flex-wrap:wrap;font-size:12px}
  .flinks a{color:var(--accent);text-decoration:none;border-bottom:1px solid transparent}
  .flinks a:hover{border-bottom-color:var(--accent)}
  .flinks code{font:11px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--dim);
               background:var(--bg);border:1px solid var(--line);border-radius:4px;
               padding:1px 5px;max-width:100%;overflow-wrap:anywhere}
  .bar{height:5px;background:var(--line);border-radius:99px;overflow:hidden;width:150px}
  .bar>i{display:block;height:100%;background:var(--ok);transition:width .2s}
  /* stretch, not start: the picture card and the side card are rarely
     the same height, and whichever is shorter left a band of page
     showing under it before the details card began. Equal heights put
     their bottom edges on one line. */
  main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:16px;padding:16px;
       align-items:stretch}
  @media(max-width:900px){main{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:14px}
  figure{margin:0;text-align:center}
  figure img{max-width:100%;max-height:var(--stage-max-h,72vh);border-radius:7px;background:#fff}
  .two{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  /* "Move stamp": the generated pane becomes a canvas drawn from the
     unstamped frame, sized exactly like the image it replaces. */
  /* Both dimensions auto under max limits: a canvas has no object-fit,
     so a FIXED height (the image's --pane-h) plus a max-width clamp
     stretched it into a tall, skinny picture. Auto/auto with max-width
     and max-height keeps its own aspect ratio, and with no letterboxing
     a click maps straight onto the frame. */
  canvas.stampcv{max-width:100%;max-height:var(--canvas-max-h,72vh);
    width:auto;height:auto;border-radius:7px;background:#fff;display:inline-block;
    vertical-align:top}
  canvas.stampcv.edit{cursor:crosshair;outline:2px dashed var(--accent)}
  .stampctl{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:center;
    margin-top:8px;font-size:13px}
  .stampctl input[type=range]{width:160px}
  .stampnote{font-size:12px;color:var(--dim);margin-top:6px}
  .two figcaption{font-size:12px;color:var(--dim);margin-top:5px}
  h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;
     color:var(--dim);margin:0 0 7px}
  dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:3px 10px;font-size:13px}
  dt{color:var(--dim)}
  dd{margin:0}
  /* A spec part with no "Label:" has no dt of its own, so grid
     auto-placement drops it into the narrow label column and the row
     after it reads as a continuation of the wrong thing. Any dd
     following another dd spans the full width instead. */
  dd + dd{grid-column:1 / -1}
  .sublabel{margin:0;font-size:13px;color:var(--dim)}
  ul{margin:5px 0 0;padding-left:18px;font-size:13px}
  li{margin-bottom:3px}
  .verdict{font-size:13px;border-radius:7px;padding:9px 11px;margin-bottom:12px}
  .verdict.bad{background:#fdf0f0;border:1px solid #f2caca}
  .verdict.good{background:#eff8f1;border:1px solid #c9e6d3}
  .verdict.none{background:var(--bg);border:1px solid var(--line);color:var(--dim)}
  .count{font-weight:600;background:#fff6e0;border:1px solid #ecd9a8;
         border-radius:7px;padding:9px 11px;margin-bottom:12px;font-size:13px}
  textarea{width:100%;min-height:72px;resize:vertical}
  .acts{display:flex;gap:9px;margin:12px 0 0}
  .acts button{flex:1}
  /* Approve/Reject keep .acts' flex:1, so the pair fills the side
     panel, and sit taller than a plain button -- they are the two
     controls this screen exists for. */
  .acts.decide button{padding:11px 16px}
  .status{font-size:12px;font-weight:600;border-radius:99px;padding:2px 9px}
  .status.approved{background:#eff8f1;color:var(--ok)}
  .status.rejected{background:#fdf0f0;color:var(--no)}
  .status.pending{background:var(--bg);color:var(--dim)}
  .strip{display:flex;gap:5px;overflow-x:auto;padding:9px 16px;background:var(--card);
         border-top:1px solid var(--line);position:sticky;bottom:0}
  .strip button{padding:0;border-radius:5px;width:46px;height:46px;flex:0 0 auto;
                overflow:hidden;position:relative}
  .strip img{width:100%;height:100%;object-fit:cover;display:block}
  .strip .dot{position:absolute;right:2px;bottom:2px;width:9px;height:9px;border-radius:99px;
              border:1.5px solid #fff}
  .dot.approved{background:var(--ok)} .dot.rejected{background:var(--no)}
  .dot.pending{background:#b9b9c2}
  .strip button.cur{outline:2px solid var(--accent);outline-offset:1px}
  /* At the top the strip is a plain band under the header, not a
     sticky footer: see applyCfg for why the app wants it there. */
  .strip.top{position:static;border-top:0;border-bottom:1px solid var(--line)}
  .chk{display:none;align-items:center;gap:7px;font-size:13px;cursor:pointer;
       user-select:none}
  .chk input{margin:0;cursor:pointer}
  .empty{padding:40px 16px;text-align:center;color:var(--dim)}
  /* The product's own details, when they sit under the whole thing
     rather than in the side column: a full-width card below BOTH the
     picture and the decision, so the side column's trailing gap closes
     instead of growing. Hidden when the details live in the side
     column, which is the offline default. */
  #details{margin:0 16px 16px}
  #details dl{max-width:none}
__LENS_CSS__
  kbd{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;border:1px solid var(--line);
      border-bottom-width:2px;border-radius:4px;padding:0 5px;background:var(--bg)}
</style>

<header>
  <h1 id="hdg">__TITLE__</h1>
  <span class="pill" id="pid"></span>
  <label class="chk" id="promotewrap"
         title="Nothing is sent to Amazon or published anywhere - this is all local. With this on, approving copies the picture over this product's final file for that slot (e.g. output/&lt;sku&gt;/4_dimensions.png), which is the copy handed off when a listing is put together; the file it replaces is kept as a backup. With it off, Approve records your verdict and changes nothing on disk. A multipack pack shot has no slot on the base product, so approving one only ever records the verdict.">
    <input type="checkbox" id="promote">
    <span>Approving also saves it as the product's final image</span>
  </label>
  <span class="grow"></span>
  <select id="filter" title="Which images to show">
    <option value="undecided">Still to review</option>
    <option value="all">All</option>
    <option value="approved">Approved</option>
    <option value="rejected">Rejected</option>
  </select>
  <select id="wf" title="Workflow"><option value="all">Lifestyle + multipack</option>
    <option value="multipack">Multipack only</option>
    <option value="lifestyle">Lifestyle only</option></select>
  <input id="who" type="text" placeholder="Your name" title="Your name -- saved with every decision you download"
         autocomplete="off" spellcheck="false">
  <span class="bar"><i id="barfill"></i></span>
  <span class="pill" id="prog"></span>
  <button class="primary" id="dl">Download results</button>
</header>

<main id="main">
  <section class="card">
    <div id="stage"></div>
  </section>
  <aside class="card" id="side"></aside>
</main>
<section class="card" id="details"></section>
<div class="strip" id="strip"></div>

<script id="data" type="application/json">__DATA__</script>
<script>__LENS_JS__
const ROWS = JSON.parse(document.getElementById('data').textContent);
const PID  = "__PID__";
const SKEY = 'review_' + PID;

/* localStorage on file:// is unreliable -- Chrome gives every local file an
   opaque origin -- so it is a convenience only. The CSV download is the
   real save, and the page says so. Every access is guarded. */
function load(){ try{ return JSON.parse(localStorage.getItem(SKEY)||'{}'); }catch(e){ return {}; } }
function save(){ try{ localStorage.setItem(SKEY, JSON.stringify(STATE)); }catch(e){} }

/* Notes post on a DEBOUNCE. In the app every save posts the state
   back, which is a Streamlit rerun, which is a fresh render event --
   so typing a note was one round-trip per character and a redraw with
   it. localStorage still happens on every keystroke, so nothing typed
   is ever at risk, and Approve/Reject post the whole state anyway, so
   a pending debounce cannot lose an edit. Offline there is no parent
   to post to and this is simply the same local save. */
let _noteT = null;
function saveSoon(){
  try{ localStorage.setItem(SKEY, JSON.stringify(STATE)); }catch(e){}
  if(_noteT) clearTimeout(_noteT);
  _noteT = setTimeout(function(){ _noteT = null; save(); }, 700);
}
let STRIPSIG = '', STRIPBTNS = [], STAGESIG = '', STRIPRESTORE = null;
let STATE = load();
try{
  const w0 = localStorage.getItem('offline_review_reviewer');
  if(w0) document.getElementById('who').value = w0;
}catch(e){}
document.getElementById('who').oninput = e=>{
  try{ localStorage.setItem('offline_review_reviewer', e.target.value); }catch(e2){}
};
ROWS.forEach(r=>{ if(!STATE[r.key]) STATE[r.key] = {status:r.status||'pending', note:r.note||''}; });

/* Defaults are the OFFLINE page's behavior. The in-app board (review_ui)
   overrides these from Streamlit's render args, so one file serves both
   and neither is a copy of the other:
     paths            -- the "inside this package folder" path chip. Useful
                         offline where the file really is next to the page;
                         noise in the app, where nobody is going to open it
                         by hand.
     download         -- the CSV button. Offline it IS the save. In the app
                         decisions go straight to the queue, and there is
                         already an Excel export at the foot of the page.
     ownFilters       -- the header's Status/Workflow selects. In the app
                         Streamlit's own filter bar does this, over the whole
                         store rather than just the rows handed in, so having
                         both is two controls for one job.
     detailsUnderImage-- product identity, specs and bullets in a full-width
                         card under BOTH the picture and the decision, instead
                         of in the side panel.
     hints            -- the keyboard-shortcut footer. Offline it is the only
                         place that says the CSV download is the save; in the
                         app that sentence is simply untrue, because a decision
                         is written to the queue as it is made. */
let CFG = {paths:true, download:true, ownFilters:true, detailsUnderImage:false,
           hints:true, heading:true, positionProgress:false,
           promoteTick:false, promoteOn:false, stripTop:false,
           rowsLeaveOnDecide:false, stageMaxH:"", paneH:"",
           hostDetail:false};

let idx = 0;
let pinned = null;   /* see visible() */
const esc = s => String(s==null?'':s).replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function visible(){
  const f = document.getElementById('filter').value;
  const w = document.getElementById('wf').value;
  const list = ROWS.filter(r=>{
    if(w!=='all' && (r.workflow||'')!==w) return false;
    const s = STATE[r.key].status;
    if(f==='undecided') return s==='pending';
    if(f==='all') return true;
    return s===f;
  });
  /* Setting Status from the dropdown can take the row straight out of
     the current filter -- set "rejected" while showing "Still to
     review" and it no longer belongs. Without this the panel would jump
     to the next image, and the note typed next would be filed against
     the WRONG one. The row stays put, where the reviewer is looking,
     until they navigate away. */
  if(pinned && !list.some(r=>r.key===pinned)){
    const p = ROWS.find(r=>r.key===pinned);
    if(p) list.splice(Math.min(idx, list.length), 0, p);
  }
  return list;
}

/* ---- Move stamp ---------------------------------------------------
   A reviewer clicks where the N PACK sticker should go and sets its size.
   The preview is drawn HERE, on the unstamped frame (r.prestamp), with the
   same design; the final image is always redrawn by Python
   (stamp_edit.py) from that frame, so the file never depends on this
   browser's fonts. Positions are fractions of the frame: center x/width,
   center y/height, diameter/width. */
let EDIT = null, EDITPOS = null;
const _stampImgs = {};
function stampPos(r){
  const s = STATE[r.key] && STATE[r.key].stamp;
  if(s) return {cx:s.cx, cy:s.cy, diam:s.diam};
  return r.stamp ? {cx:r.stamp.cx, cy:r.stamp.cy, diam:r.stamp.diam} : null;
}
/* The reviewer moved it and the image on screen does not have it yet:
   offline until the results are imported, in the app for the moment
   before the server redraws it. */
function stampPending(r){
  const s = STATE[r.key] && STATE[r.key].stamp;
  if(!s || !r.stamp) return false;
  const far = (a,b)=> Math.abs(a-b) > 0.002;
  return far(s.cx,r.stamp.cx) || far(s.cy,r.stamp.cy) || far(s.diam,r.stamp.diam);
}
function clampStamp(p, r){
  // The same size range the slider offers and the redraw enforces.
  const lo = (r && r.stamp && r.stamp.min) || 0.045, hi = (r && r.stamp && r.stamp.max) || 0.12;
  const d = Math.min(Math.max(p.diam, lo), hi);
  return {diam:d, cx:Math.min(Math.max(p.cx, d/2), 1-d/2),
          cy:Math.min(Math.max(p.cy, d/2), 1-d/2)};
}
function drawStamp(cv, r, pos){
  let im = _stampImgs[r.prestamp];
  const go = ()=>{
    if(!im.naturalWidth) return;
    cv.width = im.naturalWidth; cv.height = im.naturalHeight;
    const g = cv.getContext('2d');
    g.drawImage(im, 0, 0);
    const W = cv.width, H = cv.height, d = pos.diam*W;
    const x = Math.min(Math.max(pos.cx*W, d/2), W-d/2);
    const y = Math.min(Math.max(pos.cy*H, d/2), H-d/2);
    g.fillStyle = r.stamp.color || '#c81e1e';
    g.beginPath(); g.arc(x, y, d/2, 0, 2*Math.PI); g.fill();
    const num = String(r.stamp.quantity), word = r.stamp.word || 'PACK';
    const fam = 'Arial, Helvetica, sans-serif';
    const fn = Math.round(d*(num.length<3 ? 0.46 : 0.34));
    let fw = Math.round(d*0.19);
    g.font = 'bold '+fw+'px '+fam;
    for(let i=0;i<8 && g.measureText(word).width > d*0.74;i++){
      fw = Math.max(6, Math.round(fw*0.9)); g.font = 'bold '+fw+'px '+fam;
    }
    const nh = fn*0.72, wh = fw*0.72, gap = d*0.04;
    const top = y - (nh+gap+wh)/2;
    g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'alphabetic';
    g.font = 'bold '+fn+'px '+fam; g.fillText(num, x, top+nh);
    g.font = 'bold '+fw+'px '+fam; g.fillText(word, x, top+nh+gap+wh);
  };
  if(!im){ im = new Image(); _stampImgs[r.prestamp] = im; im.onload = go; im.src = r.prestamp; }
  else if(im.complete && im.naturalWidth) go();
  else im.addEventListener('load', go);
}

function render(){
  const list = visible();
  const done = ROWS.filter(r=>STATE[r.key].status!=='pending').length;
  /* Two different questions, and only one of them is answerable in
     each place. Offline the board holds every row it was sent, so
     "how many have I decided" is real progress. In the app the queue
     filter decides what reaches the board, so a decided row LEAVES --
     "decided" would read 0 of N forever. There the honest counter is
     where you are in what is left. */
  function setProg(n, of){
    document.getElementById('prog').textContent =
      CFG.positionProgress ? (of ? n+' of '+of : 'nothing to show')
                           : (n+' of '+of+' decided');
    document.getElementById('barfill').style.width = (of? n/of*100 : 0)+'%';
  }
  if(!CFG.positionProgress) setProg(done, ROWS.length);
  document.getElementById('pid').textContent = 'package ' + PID;

  /* The strip is rebuilt ONLY when the row window actually changed.
     It used to be wiped and re-created on every render, so each one
     made ten brand-new <img loading="lazy"> elements -- every one of
     them starting unloaded, so every one painting blank before it
     filled. And every render did it: a note keystroke, the promote
     tick, any unrelated rerun. Measured: one window is 9.2 MB of
     full-resolution files (median 0.76 MB, max 7.13) displayed at
     46x46, so that blank interval is long enough to watch. Now only
     `cur` and the status dot change and the pictures stay put. */
  const strip = document.getElementById('strip');
  const sig = list.map(r=>r.key).join('|');
  if(sig !== STRIPSIG){
    /* Keep where the reviewer had scrolled to. `innerHTML=''` resets
       scrollLeft to 0, so a rebuild used to throw them back to the
       first thumbnails -- and a rebuild happens on ordinary actions,
       not just obvious ones: clicking a thumbnail clears `pinned`,
       which can drop a row out of `list` and change the signature. The
       reported symptom was selecting an image further along and
       landing back at the start. */
    const keepLeft = strip.scrollLeft || 0;
    STRIPSIG = sig;
    STRIPBTNS = [];
    strip.innerHTML = '';
    STRIPRESTORE = keepLeft;
    list.forEach((r,i)=>{
      const b = document.createElement('button');
      b.title = r.product || r.sku;
      if(r.thumb || r.image){
        const im = document.createElement('img');
        /* A real thumbnail when one was generated, the full file
           otherwise -- the offline package sends no `thumb`, so it is
           unchanged by construction. */
        im.src = r.thumb || r.image; im.alt = ''; im.loading = 'lazy';
        b.appendChild(im);
      }
      const dot = document.createElement('span');
      b.appendChild(dot);
      b._dot = dot;
      b.onclick = ()=>{ idx=i; pinned=null; EDIT=null; EDITPOS=null; render(); };
      strip.appendChild(b);
      STRIPBTNS.push(b);
    });
  }
  for(let i=0;i<STRIPBTNS.length;i++){
    STRIPBTNS[i].className = (i===idx? 'cur':'');
    if(STRIPBTNS[i]._dot){
      STRIPBTNS[i]._dot.className = 'dot ' + STATE[list[i].key].status;
    }
  }
  if(STRIPRESTORE !== null){ strip.scrollLeft = STRIPRESTORE; STRIPRESTORE = null; }
  /* Then make sure the selected one is actually visible. Restoring the
     old offset alone is not enough when the selection moved somewhere
     else -- 'nearest' scrolls only if it is off-screen, so a thumbnail
     already in view does not jolt the strip. */
  /* NOT scrollIntoView: it also scrolls every scrollable ancestor --
     including, through a same-origin iframe, the Streamlit page around
     the in-app board -- so clicking a thumbnail far along the strip made
     the carousel and the page jump. Adjust the strip's own scrollLeft,
     horizontally only, and only when the thumbnail is out of view. */
  const curbtn = STRIPBTNS[idx];
  if(curbtn && curbtn.getBoundingClientRect && strip.getBoundingClientRect){
    try{
      const br = curbtn.getBoundingClientRect(), sr = strip.getBoundingClientRect();
      const pad = 16;
      if(br.left < sr.left + pad) strip.scrollLeft -= (sr.left + pad - br.left);
      else if(br.right > sr.right - pad) strip.scrollLeft += (br.right - (sr.right - pad));
    }catch(e){}
  }

  if(!list.length){
    STAGESIG = '';
    document.getElementById('stage').innerHTML =
      '<div class="empty"><p><strong>Nothing to show.</strong></p>'
      + '<p>Everything matching this filter has been decided. '
      + 'Remember to <strong>Download results</strong>.</p></div>';
    document.getElementById('side').innerHTML = '';
    if(CFG.positionProgress) setProg(0, 0);
    return;
  }
  if(idx>=list.length) idx = list.length-1;
  if(CFG.positionProgress) setProg(idx+1, list.length);
  const r = list[idx];
  const st = STATE[r.key];
  // Any way of leaving the row (arrows, strip, a decision) ends an edit.
  if(EDIT && EDIT !== r.key){ EDIT = null; EDITPOS = null; }

  // Links to the file itself. These images are ALREADY on disk next to
  // this page, so the useful thing is not really "download" -- it is
  // getting the file into Preview/Photoshop and knowing where it lives.
  // Both are offered: `download` saves a copy where the browser
  // supports it on file://, and the plain link opens it in a tab (which
  // works everywhere) so it can be dragged out or saved from there.
  function openViewer(src){
    try{
      const url = new URL(src, location.href).href;
      const w = window.open('', '_blank');
      if(!w) return true;
      w.document.write('<!doctype html><meta charset="utf-8"><title>'
        + String(src).split('?')[0].split('/').pop() + '</title><body style="margin:0;background:#1e1e1e;'
        + 'display:flex;flex-direction:column;align-items:center;justify-content:center;'
        + 'min-height:100vh;font:13px system-ui;color:#ccc">'
        + '<img id="v" src="' + url + '" style="max-width:100vw;max-height:calc(100vh - 32px);'
        + 'object-fit:contain;cursor:zoom-in;background:#fff">'
        + '<div style="padding:8px">Click the image for real size &middot; '
        + 'right-click &rarr; Save Image As to keep a copy</div>'
        + '<script>var v=document.getElementById("v"),f=1;v.onclick=function(){f=!f;'
        + 'v.style.maxWidth=f?"100vw":"none";v.style.maxHeight=f?"calc(100vh - 32px)":"none";'
        + 'v.style.cursor=f?"zoom-in":"zoom-out"};<\/script>');
      w.document.close();
      return false;
    }catch(e){ return true; }
  }
  window.openViewer = openViewer;

  function fileLinks(src, generated){
    // Without the "?v=" cache-buster the image URL carries in the app:
    // left in, the saved file was named "x.png?v=179..." and macOS saw an
    // unknown document instead of a PNG.
    const name = String(src).split('?')[0].split('/').pop();
    // In-app, "Open full size" on the GENERATED image hands off to the
    // host instead of opening the file: it posts this row's key and
    // Streamlit opens its own full-image dialog, which carries the
    // prompt, the automatic verdict and Redo as well as the picture --
    // none of which can live in here (Redo spends real money and needs
    // the generator picker and refinement history). The reference pane
    // keeps the plain link: there is nothing to regenerate about it.
    const own = CFG.hostDetail && generated;
    // Opened as a plain file the browser shows the image at its real
    // pixel size -- a 2500px reference reads as zoomed in, with no way
    // to see the whole thing. `openViewer` shows it fitted to the window
    // instead (click to toggle real size). If the pop-up is blocked the
    // click falls through to the plain link, so it can never do less
    // than before.
    const open = own
      ? '<a href="#" id="openfull">Open full size &#8599;</a>'
      : '<a href="'+esc(src)+'" target="_blank" rel="noopener" '
        + 'onclick="return openViewer(this.getAttribute(\'href\'))">Open full size &#8599;</a>';
    return '<div class="flinks">'
      + open
      // Offline there is no working "save": Chrome and Safari ignore the
      // `download` attribute on a page opened from disk (file://), so the
      // link only ever opened the image. The file is already in the
      // unzipped images/ folder, so say where it is instead. In-app the
      // page is served over http, where `download` does work.
      + (CFG.hostDetail
         ? '<a href="'+esc(src)+'" download="'+esc(name)+'">Save a copy &#8595;</a>'
         : '<span class="saved" title="Already saved: this file is in the folder you '
           + 'unzipped. To save elsewhere, open full size and right-click the image.">'
           + 'Saved in the zip folder</span>')
      + (CFG.paths? '<code title="Inside this package folder">'+esc(src)+'</code>':'')
      + '</div>';
  }

  const canStamp = !!(r.stamp && r.prestamp);
  const editing = canStamp && EDIT === r.key;
  const showCanvas = canStamp && (editing || stampPending(r));
  let genPane;
  if(showCanvas){
    const pct = clampStamp(EDITPOS || stampPos(r), r).diam*100;
    genPane = '<canvas id="stampcv" class="stampcv'+(editing?' edit':'')+'"></canvas>'
      + (editing
         ? '<div class="stampctl"><span>Click the picture where the sticker should go.</span>'
           + '<label>Size <input type="range" id="stampsz" min="'+(r.stamp.min*100)
           + '" max="'+(r.stamp.max*100)+'" step="0.1" value="'+pct.toFixed(1)+'">'
           + ' <span id="stampszv">'+pct.toFixed(1)+'%</span></label>'
           + '<button class="primary" id="stampsave">Save stamp</button>'
           + '<button id="stampcancel">Cancel</button></div>'
         : '<div class="stampnote">Your moved sticker (preview). '
           + (CFG.hostDetail ? 'Redrawing it now&hellip;'
              : 'The final image is redrawn from it when your results are imported.')
           + '</div>');
  } else {
    genPane = '<img data-lens src="'+esc(r.image)+'" alt="">';
  }
  let stage = '<figure>';
  if(r.reference && showRef){
    stage += '<div class="two">'
      + '<div>'+genPane
      + '<figcaption>Generated</figcaption>'+fileLinks(r.image, true)+'</div>'
      + '<div><img '+(editing?'':'data-lens ')+'src="'+esc(r.reference)+'" alt=""><figcaption>Reference photo &mdash; '
      + 'the real product this was made from</figcaption>'+fileLinks(r.reference, false)+'</div></div>';
  } else if(r.image){
    stage += genPane + fileLinks(r.image, true);
  } else {
    stage += '<div class="empty">Image file missing from this package.</div>';
  }
  stage += '</figure>';

  const reasons = (r.ai_reasons||'').trim();
  let verdict;
  if(!r.ai_verdict || r.ai_verdict==='not checked'){
    verdict = '<div class="verdict none">Not checked automatically &mdash; your eyes are the only check.</div>';
  } else if(r.ai_verdict==='failed'){
    verdict = '<div class="verdict bad"><strong>Automatic check flagged this.</strong>'
            + (reasons? '<br>'+esc(reasons):'') + '</div>';
  } else {
    verdict = '<div class="verdict good"><strong>Passed the automatic check.</strong><br>'
            + 'It misses small printed text, so please still look.</div>';
  }

  // The SAME fields as review.xlsx, in the same order. A reviewer
  // reading the sheet and typing here should never have to reconcile
  // two different shapes of the same record.
  const row = (label, value) =>
    '<dt>'+esc(label)+'</dt><dd>'+(value? esc(value):'<span class="none">—</span>')+'</dd>';

  /* Two blocks, so the caller can put the reference material under the
     picture and keep the side panel for the judgement alone. */
  let details = '<h2>'+esc(r.product||r.sku||'Product')+'</h2>';
  let side = '';
  if(r.expected_units){
    side += '<div class="count">Should show exactly '+esc(r.expected_units)
          + ' item(s). Count them.</div>';
  }
  details += '<dl>'
    + row('SKU', r.sku)
    + row('ASIN', r.asin)
    + row('Model number', r.model_number)
    + row('Brand', r.brand)
    + row('Category', r.category)
    + '</dl>';

  details += '<h2>Specifications</h2>';
  if(r.specs){
    const parts = String(r.specs).split('|');
    /* A product with no measurements on file falls back to its own
       bullets, prefixed "Features:" (48 of 142 products). That is a
       LIST, not label/value pairs -- feeding it to the two-column dl
       put the second bullet in the narrow LABEL column and the third
       back on the right, so the features read as a zigzag. Rendered as
       a list, the text starts below the heading where it belongs. */
    if(parts[0].trim().toLowerCase().indexOf('features:') === 0){
      details += '<p class="sublabel">Features</p><ul>';
      parts.forEach((part,i)=>{
        const t = (i===0 ? part.replace(/^[^:]*:/, '') : part).trim();
        if(t) details += '<li>'+esc(t)+'</li>';
      });
      details += '</ul>';
    } else {
    details += '<dl>';
    parts.forEach(part=>{
      const bits = part.split(':');
      if(bits.length>1) details += '<dt>'+esc(bits[0].trim())+'</dt><dd>'
                              + esc(bits.slice(1).join(':').trim())+'</dd>';
      else if(part.trim()) details += '<dd>'+esc(part.trim())+'</dd>';
    });
    details += '</dl>';
    }
  } else {
    details += '<p class="none">Nothing on file.</p>';
  }

  details += '<dl>' + row('Image type', r.image_type) + '</dl>';

  // Status and notes are the two editable things, placed where the
  // sheet has them rather than only as Approve/Reject buttons -- the
  // buttons stay below for the fast path, and both write the same state.
  side += '<h2>Your decision</h2>'
    + '<label class="fld">Status'
    + '<select id="status">'
    + ['pending','approved','rejected'].map(v =>
        '<option value="'+v+'"'+(st.status===v?' selected':'')+'>'+v+'</option>').join('')
    + '</select></label>'
    + '<label class="fld">Reviewer notes'
    + '<textarea id="note" placeholder="What is wrong with it? (especially useful on a reject)">'
    + esc(st.note) + '</textarea></label>'
    + '<div class="acts decide">'
    + '<button class="primary" id="ok" title="Approve (shortcut: A)">Approve</button>'
    + '<button class="danger" id="no" title="Reject (shortcut: R)">Reject</button>'
    + '</div>';

  if(canStamp && !editing){
    side += '<div class="acts"><button id="movestamp" title="Click to place the N PACK '
      + 'sticker yourself and set its size. Redrawn from the unstamped image -- no AI cost.">'
      + 'Move and resize stamp</button></div>';
  }
  side += '<h2>AI check</h2>' + verdict;

  if(r.bullets){
    // Not one of the agreed columns, kept because judging whether a
    // picture matches what the listing claims is most of the job.
    details += '<h2>Product bullets</h2><ul>';
    String(r.bullets).split('|').forEach(b=>{ if(b.trim()) details += '<li>'+esc(b.trim())+'</li>'; });
    details += '</ul>';
  }

  side += (r.reference? '<div class="acts"><button id="ref" class="'+(showRef?'on':'')+'">'
       +(showRef?'Hide reference':'Compare with reference')+'</button></div>':'')
    /* Offline only. The keyboard shortcuts are worth stating once on a
       page nobody was shown how to use -- but the sentence after them
       is FALSE in the app: a decision there is written straight to the
       review queue the moment it is made, so "the CSV download is the
       save" would be wrong, not just noise. */
    + (CFG.hints
        ? '<p class="none" style="font-size:12px;margin:12px 0 0">'
          + '<kbd>&larr;</kbd> <kbd>&rarr;</kbd> move &middot; <kbd>N</kbd> note. '
          + 'Progress is remembered in this browser, but the '
          + '<strong>CSV download is the save</strong>.</p>'
        : '');
  /* Details go in their own full-width card UNDER everything, or back
     at the top of the side panel -- same markup either way, so nothing
     is styled twice. Under everything means under the decision too,
     not just under the picture: putting them in the picture's own
     column made that column taller and left more empty space beside
     the decision, which is the opposite of what was wanted. */
  /* Only when the picture itself changed. Approving or rejecting
     renders TWICE: once optimistically here, and again when the server
     round-trip brings back a row list the decided row has left. In the
     app this page's own Status filter is forced to `all`, so that first
     render still shows the SAME row -- it was rewriting the identical
     <img>, which recreates it, which blanks it until it reloads. That
     was a gratuitous flash of the current image before the next one
     even arrived. Keeping the element also keeps each lens's chosen
     zoom across a render, which a rebuild silently reset. */
  const sp = showCanvas ? JSON.stringify(stampPos(r)) : '';
  const stagesig = (r.image||'') + '|' + (r.reference||'') + '|' + (showRef?1:0)
                 + '|' + (editing?'E':'') + sp;
  if(stagesig !== STAGESIG){
    STAGESIG = stagesig;
    document.getElementById('stage').innerHTML = stage;
    // The stage was rebuilt, so the previous lens elements went with it.
    if(window.Lens) window.Lens.attachAll(document.getElementById('stage'));
  }
  document.getElementById('side').innerHTML =
    (CFG.detailsUnderImage? '' : details) + side;
  const dEl = document.getElementById('details');
  if(dEl){
    dEl.innerHTML = CFG.detailsUnderImage ? details : '';
    dEl.style.display = CFG.detailsUnderImage ? '' : 'none';
  }

  const cv = document.getElementById('stampcv');
  if(cv && showCanvas){
    if(editing && !EDITPOS) EDITPOS = clampStamp(stampPos(r), r);
    drawStamp(cv, r, editing ? EDITPOS : stampPos(r));
    if(editing){
      cv.onclick = e=>{
        const b = cv.getBoundingClientRect();
        if(!b.width || !b.height) return;
        EDITPOS = clampStamp({cx:(e.clientX-b.left)/b.width, cy:(e.clientY-b.top)/b.height,
                              diam:EDITPOS.diam}, r);
        drawStamp(cv, r, EDITPOS);
      };
      const sz = document.getElementById('stampsz');
      if(sz) sz.oninput = e=>{
        EDITPOS = clampStamp({cx:EDITPOS.cx, cy:EDITPOS.cy, diam:parseFloat(e.target.value)/100}, r);
        const v = document.getElementById('stampszv');
        if(v) v.textContent = parseFloat(e.target.value).toFixed(1)+'%';
        drawStamp(cv, r, EDITPOS);
      };
      const sv = document.getElementById('stampsave');
      if(sv) sv.onclick = ()=>{
        const p = EDITPOS;
        STATE[r.key].stamp = {cx:+p.cx.toFixed(4), cy:+p.cy.toFixed(4), diam:+p.diam.toFixed(4)};
        EDIT = null; EDITPOS = null; pinned = r.key; save(); render();
      };
      const cc = document.getElementById('stampcancel');
      if(cc) cc.onclick = ()=>{ EDIT = null; EDITPOS = null; render(); };
    }
  }
  const mvb = document.getElementById('movestamp');
  if(mvb) mvb.onclick = ()=>{ EDIT = r.key; EDITPOS = null; pinned = r.key; render(); };

  const noteEl = document.getElementById('note');
  noteEl.oninput = e=>{ STATE[r.key].note = e.target.value; saveSoon(); };
  // Leaving the field posts straight away, so nothing downstream ever
  // waits on the debounce.
  // In-app, "Open full size" on the generated image asks the HOST to
  // open its own dialog rather than navigating to the file. The <a>
  // keeps a real href so it still looks and reads like a link, hence
  // the preventDefault.
  const fullEl = document.getElementById('openfull');
  if(fullEl) fullEl.onclick = (e)=>{
    e.preventDefault();
    if(window._reviewDetail) window._reviewDetail(r.key);
    return false;
  };
  noteEl.onblur = ()=>{
    if(_noteT){ clearTimeout(_noteT); _noteT = null; }
    save();
  };
  // Setting the status directly does NOT advance to the next image, on
  // purpose: Approve/Reject are the "done, next" path, and someone
  // correcting a status wants to stay on the row they are correcting.
  document.getElementById('status').onchange = e=>{
    STATE[r.key].status = e.target.value;
    pinned = r.key;            /* keep this row on screen -- see visible() */
    save(); render();
  };
  document.getElementById('ok').onclick = ()=> decide(r,'approved');
  document.getElementById('no').onclick = ()=> decide(r,'rejected');
  const rb = document.getElementById('ref');
  if(rb) rb.onclick = ()=>{ showRef = !showRef; render(); };
}

// Shown by default: comparing against the real product photo is most
// of the job, so making it the thing you have to go and switch on had
// it the wrong way round.
let showRef = true;
function decide(r, status){
  STATE[r.key].status = status; pinned = null; save();
  const f = document.getElementById('filter').value;
  /* Advance only when the row will still be sitting here afterwards.
     It leaves on its own whenever the view excludes decided rows --
     offline that is this page's own "Still to review"; in the app it
     is the queue's Status filter further up, which this page cannot
     see, so review_ui tells it. Doing both at once is what made the
     counter skip an image on every decision. */
  if(f !== 'undecided' && !CFG.rowsLeaveOnDecide) idx++;
  render();
}

document.getElementById('filter').onchange = ()=>{ idx=0; render(); };
document.getElementById('wf').onchange = ()=>{ idx=0; render(); };

document.addEventListener('keydown', e=>{
  if(['TEXTAREA','INPUT','SELECT'].includes(e.target.tagName)){
    if(e.key==='Escape') e.target.blur();
    return;
  }
  const list = visible(); if(!list.length) return;
  const r = list[Math.min(idx,list.length-1)];
  if(e.key==='a'||e.key==='A') decide(r,'approved');
  else if(e.key==='r'||e.key==='R') decide(r,'rejected');
  else if(e.key==='ArrowRight'){ idx=Math.min(idx+1,list.length-1); pinned=null; render(); }
  else if(e.key==='ArrowLeft'){ idx=Math.max(idx-1,0); pinned=null; render(); }
  else if(e.key==='n'||e.key==='N'){ const n=document.getElementById('note'); if(n){n.focus();e.preventDefault();} }
});

/* Applied once, before the first render: the header is static markup,
   so there is nothing to re-hide on every pass. Hiding a filter also
   forces it to "all" -- leaving it on "Still to review" while invisible
   would silently drop every decided row with no control to explain it. */
function applyCfg(){
  /* The picture's height cap must NOT be in viewport units when this
     page is an iframe whose height WE set from its own content: 72vh
     resolves against the height we last asked for, so
     image -> body -> setFrameHeight -> vh -> image is a feedback loop.
     It converges (ratio 0.72) but takes ~8 steps at 250ms each, which
     on screen is the picture pumping for two seconds on every render,
     and the layout shifting under a stationary cursor makes the lens
     hide and show itself as the pointer effectively leaves the image.
     Offline the frame IS the browser viewport, so 72vh is right there
     and stays the stylesheet default. */
  document.documentElement.style.setProperty('--stage-max-h',
                                             CFG.stageMaxH || '72vh');
  // --pane-h gives the generated image and the reference photo the SAME
  // displayed height. Without it `max-width:100%` only ever scales an
  // image DOWN, so a 1024px generated image sat as a thumbnail beside a
  // 2500px reference photo capped to the same box. Unset offline, where
  // the page scrolls in a real browser and natural size reads fine.
  document.documentElement.style.setProperty('--pane-h',
                                             CFG.paneH || 'auto');
  // The Move-and-resize canvas: the same height cap as the picture it
  // replaces, as a real length (max-height cannot take 'auto').
  document.documentElement.style.setProperty('--canvas-max-h',
                                             CFG.paneH || CFG.stageMaxH || '72vh');
  const d2 = document.getElementById('details');
  if(d2) d2.style.display = CFG.detailsUnderImage ? '' : 'none';
  /* In the app the page already has its own title above this frame,
     and the package id is a hash of the row keys -- it identifies
     which package a reviewer was sent, which means nothing when the
     rows came from the queue directly.

     Set BOTH ways rather than only hiding: applyCfg runs twice in the
     app (once at load with the offline defaults, again when the real
     settings arrive), so it should land on the same result whatever
     order it is called in. */
  ['hdg','pid'].forEach(id=>{
    const e = document.getElementById(id);
    if(e) e.style.display = CFG.heading ? '' : 'none';
  });
  const dl = document.getElementById('dl');
  if(dl) dl.style.display = CFG.download ? '' : 'none';
  /* Offered only in the app, and in the header rather than above the
     frame so it shares the line with the name and the counter. */
  const pw = document.getElementById('promotewrap');
  if(pw) pw.style.display = CFG.promoteTick ? 'flex' : 'none';
  const pc = document.getElementById('promote');
  if(pc) pc.checked = !!CFG.promoteOn;
  /* Offline this page scrolls inside the browser, so a strip stuck to
     the bottom of the viewport stays reachable while you read. In the
     app the frame is exactly as tall as its content and never scrolls
     itself, so "sticky bottom" just means "after everything" -- the
     picture, the details, the lot -- which is the worst place for the
     control you use most. There it goes above the picture. */
  const strip = document.getElementById('strip');
  const mainEl = document.getElementById('main');
  if(strip && mainEl && strip.classList){
    /* Move the strip ONLY when it is not already in place. Moving an
       element in the DOM resets its scroll position to 0, and in the app
       this function re-runs on every render event -- which Streamlit sends
       whenever the frame's height changes, i.e. after a thumbnail click
       shows a different image. Measured in Chrome on a 1,238-image queue:
       the strip went from 720 to 0, and the selected thumbnail was then
       scrolled in from the right edge, so it looked as if the carousel
       jumped to the end. The scroll position is kept across a real move. */
    const keep = strip.scrollLeft || 0;
    if(CFG.stripTop){
      strip.classList.add('top');
      if(mainEl.parentNode && strip.nextSibling !== mainEl)
        mainEl.parentNode.insertBefore(strip, mainEl);
    } else {
      strip.classList.remove('top');
      if(mainEl.parentNode && mainEl.parentNode.lastChild !== strip)
        mainEl.parentNode.appendChild(strip);
    }
    if(strip.scrollLeft !== keep) strip.scrollLeft = keep;
  }
  if(!CFG.ownFilters){
    ['filter','wf'].forEach(id=>{
      const e = document.getElementById(id);
      if(e){ e.value='all'; e.style.display='none'; }
    });
  }
}

document.getElementById('dl').onclick = ()=>{
  const q = s => '"' + String(s==null?'':s).replace(/"/g,'""') + '"';
  const when = new Date().toISOString().slice(0,19).replace('T',' ');
  const who = (document.getElementById('who').value || '').trim();
  if(!who && !confirm('You have not filled in "Your name" at the top.\n\n'
      + 'Downloading still works, but nobody will be able to tell your decisions '
      + 'apart from another reviewer\u2019s.\n\nDownload anyway?')) return;
  const lines = ['key,status,note,reviewer,decided_at,stamp_x,stamp_y,stamp_size'];
  ROWS.forEach(r=>{
    const s = STATE[r.key];
    const m = s.stamp || {};
    lines.push([q(r.key), q(s.status), q(s.note), q(who), q(when),
                q(m.cx==null?'':m.cx), q(m.cy==null?'':m.cy),
                q(m.diam==null?'':m.diam)].join(','));
  });
  const blob = new Blob(['﻿'+lines.join('\r\n')], {type:'text/csv;charset=utf-8'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'review_results_' + PID + '.csv';
  a.click(); URL.revokeObjectURL(a.href);
};

applyCfg();
render();
</script>
"""


def _html(rows: list[dict], *, package_id: str, title: str) -> str:
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    return (_HTML.replace("__DATA__", data)
                 .replace("__PID__", package_id)
                 .replace("__TITLE__", title)
                 # The magnifier is shared with the Streamlit Review page
                 # (lens.py) so the two cannot drift apart.
                 .replace("__LENS_CSS__", LENS_CSS)
                 .replace("__LENS_JS__", LENS_JS))


# -------------------------------------------------------------- applying

def apply_results(results: list[dict], *, review_mod, root: Path = ROOT) -> dict:
    """Merge returned decisions into the main app's review records.

    Reports rather than overwrites where it matters. Three outcomes are
    kept apart because they need different human responses:

      applied   -- the record was pending here and now carries their call.
      conflict  -- someone here had already decided it, DIFFERENTLY, since
                   the package went out. Left alone: silently overwriting
                   one person's judgement with another's is the one thing
                   this must not do.
      unknown   -- no record matches that key, so the sheet is stale or
                   from a different project.

    Deliberately does NOT promote an approved image into the product's
    slot. That writes a real file, and it should be a deliberate act
    here, not a side effect of importing a spreadsheet.
    """
    by_key: dict[str, tuple[str, object]] = {}
    for sku, records in review_mod.load_all_records().items():
        for r in records:
            by_key[r.file_path] = (sku, r)

    out = {"applied": [], "conflict": [], "unchanged": [], "unknown": [],
           "moved": []}
    for res in results:
        hit = by_key.get(res["key"])
        if not hit:
            out["unknown"].append(res["key"])
            continue
        sku, rec = hit
        # A moved sticker is applied whatever the decision: it is redrawn
        # from the unstamped frame by our own drawing code, so the final
        # file never depends on the reviewer's browser.
        if res.get("stamp"):
            try:
                from pipeline.images import stamp_edit
                if stamp_edit.differs(res["key"], res["stamp"]):
                    m = stamp_edit.apply_move(res["key"], res["stamp"]["cx"],
                                              res["stamp"]["cy"], res["stamp"]["diam"],
                                              reviewer=res.get("reviewer", ""),
                                              source="review.html", trusted=True)
                    if m.get("ok"):
                        out["moved"].append(res["key"])
            except Exception:
                pass
        if rec.status == res["status"]:
            out["unchanged"].append(res["key"])
            continue
        if rec.status != "pending":
            out["conflict"].append({"key": res["key"], "here": rec.status,
                                    "theirs": res["status"]})
            continue
        note = res["note"]
        if res.get("reviewer"):
            note = f"{note} [{res['reviewer']}]" if note else f"[{res['reviewer']}]"
        # Stamp the decision with the offline reviewer who actually made it
        # (trusted, so it wins over the importer's own SSO identity). The
        # file backend ignores the actor and keeps the "[name]" note.
        review_mod.set_feedback(sku, res["key"], status=res["status"],
                                feedback=note or None,
                                actor=res.get("reviewer") or None, trusted=True)
        out["applied"].append(res["key"])
    return out
