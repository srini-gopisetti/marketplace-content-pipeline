"""Where every product is in the content flow, and one command to move SKUs along.

The pieces were built one at a time (copy, multipack copy, images, discrepancy
checks, listing alerts), each with its own files. This ties them together
WITHOUT a new store: a product's status is worked out from the files those
tools already write, so it can never disagree with them.

Stages, in order (the first one not done is where the product is):

    facts       a product record (ProductHub / workbook sheet) and no undecided
                high-priority discrepancy
    copy        titles and bullets written, then approved on Review copy
    pack copy   only for a multipack family's base SKU: written, then approved
    images      at least one image approved (opt-in: --images, it costs ~$1)
    hand-off    everything approved; images go to the creative team for Binder/PIM (then ProductHub picks them
                up), copy waits on the ProductHub route (the platform lead; the integrations lead to say early Dec)

Each stage is either something the code can do (write copy, write pack copy,
make images) or something a person must do (review, decide a discrepancy).
`advance` only ever does the first kind, within a budget, and never approves
or publishes anything.

    python content_flow.py status                     # every product, summary
    python content_flow.py status 24380494 24559063   # these products, in detail
    python content_flow.py advance 24380494 24559063  # plan: what would run, cost
    python content_flow.py advance --file skus.txt --go --budget 5
    python content_flow.py advance ... --images --go  # also make images

Writes reports/_content_flow/status_<date>.xlsx (status) and appends every run to
reports/_content_flow/log.jsonl (advance --go).
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
OUT = ROOT / "reports" / "_content_flow"
PY = sys.executable

# per-product cost, from measured runs (batch_copy --estimate-only says $0.06-0.12;
# the 400-family multipack run; the 2611667 lifestyle set cost $0.92)
COST = {"write copy": 0.12, "write pack copy": 0.05, "make images": 1.00}


# ---------------------------------------------------------------- reading what exists

def _json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _all_skus() -> set[str]:
    s = set()
    for pat in ("product_data/*.json", "curated_listings/sheet_products/*.json",
                "curated_listings/llm_cache/*.json"):
        s |= {Path(f).stem for f in glob.glob(str(ROOT / pat))}
    s -= {x for x in s if x.endswith("_description")}
    from pipeline.copy import multipack_copy as mc
    s |= {Path(f).stem for f in glob.glob(str(mc.OUT / "*.json"))}
    return s


class World:
    """Everything the status needs, read once."""

    def __init__(self):
        from pipeline.alerts import discrepancy_report as dr
        from pipeline.copy import multipack_copy as mc
        from pipeline.review import review
        self.records = review.load_all_records()
        self.decisions = dr.load_decisions()
        try:
            rows, _ = dr.build(photo_cache_only=True)
        except Exception:
            rows = []
        self.disc = {}
        for r in rows:
            self.disc.setdefault(r["sku"], []).append(r)
        self.families = {}
        try:
            self.families = {f["base_sku"]: f for f in mc.families()}
        except Exception:
            pass
        self.pack = {r["sku"]: r for r in mc.load_all()}
        self.alerts = {}
        latest = sorted(glob.glob(str(ROOT / "reports" / "alerts" / "listing_alerts_*.json")))
        if latest:
            from pipeline.alerts import listing_alerts as la
            for a in (_json(Path(latest[-1])) or {}).get("alerts") or []:
                # alerts are per Amazon seller SKU; products here are filed by Northwind item
                # number, so key by the item (the product master's, else the leading digits)
                for k in {str(a.get("sku")), la.item_number(a)} - {""}:
                    self.alerts.setdefault(k, []).append(a)
        try:
            from pipeline import app
            self._verdict = app._ai_verdict
        except Exception:
            self._verdict = None

    def image_failed(self, r) -> bool:
        ar = r.ai_review or {}
        if not ar or not self._verdict:
            return False
        ok, reasons = self._verdict(ar)
        return bool(reasons) or ok is False


def status(sku: str, w: World) -> dict:
    """{sku, product, stage, next, who, blockers, ...} for one product."""
    from pipeline.copy import multipack_copy as mc
    pd_ = _json(ROOT / "product_data" / f"{sku}.json") or _json(
        ROOT / "curated_listings" / "sheet_products" / f"{sku}.json") or {}
    cache = _json(ROOT / "curated_listings" / "llm_cache" / f"{sku}.json")
    pack = w.pack.get(sku)
    in_family = sku in w.families or pack is not None
    recs = w.records.get(sku, [])
    open_disc = [r for r in w.disc.get(sku, [])
                 if r.get("priority") == "high" and not w.decisions.get(r["id"], {}).get("decision")]
    alerts = w.alerts.get(sku, [])
    product = (pd_.get("title") or (cache or {}).get("audit", {}).get("product_title")
               or (pack or {}).get("base_title") or "")
    s = {"sku": sku, "product": product,
         "facts": "on file" if pd_ else "not on file",
         "open discrepancies": len(open_disc),
         # a family's base SKU IS the multipack (354 of 403 families): its copy is the pack copy
         "copy": ("not needed (multipack)" if not cache and pack is not None else
                  "not written" if not cache else (cache.get("approval_status") or "waiting for review")),
         "pack copy": ("" if not in_family else "not written" if not pack else mc.status(pack)
                       .replace("undecided", "waiting for review")),
         "images approved": sum(r.status == "approved" for r in recs),
         "images waiting": sum(r.status == "pending" for r in recs),
         "images failed check": sum(r.status == "pending" and w.image_failed(r) for r in recs),
         "live alerts": "; ".join(sorted({a.get("label", "") for a in alerts
                                          if a.get("kind") != "buyable_again"})),
         }
    # the first stage not done
    if open_disc:
        stage, nxt, who = "facts", f"decide {len(open_disc)} high-priority discrepanc" + (
            "y" if len(open_disc) == 1 else "ies") + " (Data discrepancies)", "reviewer"
    elif s["copy"] == "not written":
        stage, nxt, who = "copy", "write copy", "code"
    elif s["copy"] == "rejected":
        stage, nxt, who = "copy", "rewrite copy with the reviewer's note (--force)", "code"
    elif s["copy"] == "waiting for review":
        stage, nxt, who = "copy", "review copy (Review copy)", "reviewer"
    elif s["pack copy"] == "not written":
        stage, nxt, who = "pack copy", "write pack copy", "code"
    elif s["pack copy"] == "waiting for review":
        stage, nxt, who = "pack copy", "review pack copy (Review copy > Multipack families)", "reviewer"
    elif s["pack copy"] == "rejected":
        stage, nxt, who = "pack copy", "rewrite pack copy (--force)", "code"
    elif s["images waiting"]:
        stage, nxt, who = "images", f"review {s['images waiting']} image(s) (Images > Review)", "reviewer"
    elif not s["images approved"]:
        stage, nxt, who = "images", "make images", "code"
    else:
        stage, nxt, who = "hand-off", ("send approved images to the creative team (Binder/PIM); approved copy waits on the "
                                       "ProductHub route"), "the platform lead"
    s.update(stage=stage, next=nxt, who=who)
    return s


# ---------------------------------------------------------------- moving along

def plan(rows: list[dict], images: bool, budget: float) -> tuple[dict[str, list[str]], list[str], float]:
    """({action: [skus]}, skipped notes, cost) for the steps the code can do."""
    todo, skipped, spent = {}, [], 0.0
    for r in rows:
        act = r["next"]
        if r["who"] != "code":
            continue
        key = ("write copy" if act.startswith(("write copy", "rewrite copy")) else
               "write pack copy" if "pack copy" in act else "make images")
        if key == "make images" and not images:
            skipped.append(f"{r['sku']}: images not made (add --images, about $1 each)")
            continue
        if spent + COST[key] > budget:
            skipped.append(f"{r['sku']}: {key} left for next time (budget ${budget:g} reached)")
            continue
        spent += COST[key]
        todo.setdefault(key, []).append(r["sku"] + ("|force" if act.startswith("rewrite") else ""))
    return todo, skipped, spent


def _run(cmd: list[str]) -> int:
    print("  $", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def execute(todo: dict[str, list[str]]) -> list[dict]:
    done = []
    for key, items in todo.items():
        force = [s.split("|")[0] for s in items if s.endswith("|force")]
        plain = [s for s in items if not s.endswith("|force")]
        for skus, extra in ((plain, []), (force, ["--force"])):
            if not skus:
                continue
            if key == "write copy":
                cmd = [PY, "-m", "pipeline.copy.batch_copy", *skus, *extra]
            elif key == "write pack copy":
                cmd = [PY, "-m", "pipeline.copy.multipack_copy", *skus, "--workers", "4", *extra]
            else:
                cmd = [PY, "-m", "pipeline.images.batch_runner", "--skus", ",".join(skus), "--cost-cap",
                       f"{COST['make images'] * len(skus) * 1.5:.2f}"]
            code = _run(cmd)
            done.append({"action": key, "skus": skus, "exit": code})
    return done


# ---------------------------------------------------------------- output

STEP_NAME = {"facts": "1. Check product data", "copy": "2. Listing copy", "pack copy": "3. Multipack copy",
             "images": "4. Images", "hand-off": "5. Hand-off"}
WHO_NAME = {"reviewer": "A reviewer", "code": "Automatic (the pipeline)", "the platform lead": "the platform lead (push to ProductHub)"}
STEP_HELP = [
    ("1. Check product data", "A high-priority conflict between our product record and the live Amazon "
     "listing (handedness, color, pack count, brand) is undecided. Copy waits until someone decides it, so "
     "the copy isn't written from wrong facts. Where: Listing content > Data discrepancies."),
    ("2. Listing copy", "Title, Item Highlights, bullets and search terms for a single product. The pipeline "
     "writes it; a reviewer approves, edits or rejects it. Where: Listing content > Review copy."),
    ("3. Multipack copy", "Copy for each pack size of a multipack family (1 pack, 2 pack, ...). Same idea, "
     "approved per family. Where: Review copy > Multipack families."),
    ("4. Images", "Listing images (hero, dimensions, features, scene). A reviewer approves each one. "
     "Where: Images > Review."),
    ("5. Hand-off", "Everything approved. Images go to the creative team for Binder/PIM and reach ProductHub and Amazon "
     "from there. Copy waits on the route into ProductHub (the platform lead; the integrations lead expects an answer in early December)."),
]
COLS = [  # (header, width, row key, note)
    ("Northwind SKU", 12, "sku", "Our item number (or the product's file name when it has none)."),
    ("Product", 48, "product", None),
    ("Step it's on", 18, "step", "The first step not finished, in order 1 to 5 (see Read me)."),
    ("What's next", 46, "next", "The one thing that moves this product forward."),
    ("Who", 22, "who", "A reviewer (a person decides) or the platform lead (the hand-off). Products the pipeline "
     "handles by itself aren't listed here; the email gives their count."),
    ("Where in the app", 30, "where", None),
    ("Product record saved", 11, "facts", "Yes when the product's details from ProductHub are saved here. "
     "Multipack families usually say No: their copy is built from the family instead."),
    ("Undecided data conflicts", 11, "open discrepancies", "High-priority conflicts between our record and "
     "the Amazon listing that nobody has decided yet. Any number above 0 holds the copy back."),
    ("Single-product copy", 18, "copy", "Not needed: the product is sold as a multipack, so step 3 covers it."),
    ("Multipack copy", 18, "pack copy", "Blank: not part of a multipack family."),
    ("Images approved", 9, "images approved", None),
    ("Images waiting for review", 9, "images waiting", None),
    ("Of those, failed the automatic check", 10, "images failed check", "Waiting images the AI check "
     "flagged (wrong count, garbled text, ...). Still the reviewer's call."),
    ("Amazon listing alerts", 30, "live alerts", "From today's listing alerts: stopped being buyable, new error, "
     "suppressed, ... (Listing content > Listing alerts)."),
]
_WHERE = [("Data discrepancies", "Listing content > Data discrepancies"),
          ("Multipack families", "Listing content > Review copy > Multipack families"),
          ("Review copy", "Listing content > Review copy"),
          ("Images > Review", "Images > Review")]
_PLAIN = {"on file": "Yes", "not on file": "No", "not needed (multipack)": "Not needed (sold as a multipack)",
          "not written": "Not written yet", "waiting for review": "Waiting for review",
          "approved": "Approved", "rejected": "Rejected"}


def _display(r: dict) -> dict:
    nxt = r["next"]
    where = next((w for k, w in _WHERE if k in nxt), "Listing content > Generate copy"
                 if nxt in ("write copy", "write pack copy") else "Images > Generate"
                 if nxt == "make images" else "")
    nxt = re.sub(r"\s*\((Review copy|Data discrepancies|Review copy > Multipack families|Images > Review)\)", "", nxt)
    nxt = {"write copy": "Write the copy (the pipeline does this; start it from Generate copy "
                         "or with content_flow.py advance)",
           "write pack copy": "Write the multipack copy (the pipeline does this)",
           "make images": "Make the images (the pipeline does this, about $1 a product)"}.get(nxt, nxt)
    return {**r, "step": STEP_NAME.get(r["stage"], r["stage"]), "who": WHO_NAME.get(r["who"], r["who"]),
            "next": nxt[:1].upper() + nxt[1:], "where": where,
            "facts": _PLAIN.get(r["facts"], r["facts"]), "copy": _PLAIN.get(r["copy"], r["copy"]),
            "pack copy": _PLAIN.get(r["pack copy"], r["pack copy"])}


def write_xlsx(rows: list[dict], path: Path) -> Path:
    """One sheet: the products waiting on a person (reviewer, the platform lead). Rows the pipeline
    does by itself are left out (counted in the email). Column meanings are the header
    comments; the step definitions are the comment on "Step it's on"."""
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill
    head_fill = PatternFill("solid", fgColor="DDE4EE")
    top = Alignment(vertical="top", wrap_text=True)
    order = {k: i for i, k in enumerate(STEP_NAME)}
    disp = sorted((_display(r) for r in rows if r["who"] != "code"),
                  key=lambda r: (order.get(r["stage"], 9), r["next"], r["sku"]))
    notes = {k: n for _, _, k, n in COLS}
    notes["step"] = ("The first step not finished, in order:\n\n" + "\n\n".join(f"{a}: {b}" for a, b in STEP_HELP)
                     + "\n\nThis sheet is the content tool's own queue, not Amazon. Only products waiting on a "
                     "person are listed; nothing is approved or published automatically.")
    wb = Workbook()
    ws = wb.active
    ws.title = "Waiting on a person"
    for i, (h, wdt, k, _) in enumerate(COLS, 1):
        c = ws.cell(1, i, h)
        c.font, c.fill, c.alignment = Font(bold=True), head_fill, top
        if notes.get(k):
            big = k == "step"
            c.comment = Comment(notes[k], "Content status", width=460 if big else 300, height=520 if big else 110)
        ws.column_dimensions[c.column_letter].width = wdt
    ws.row_dimensions[1].height = 45
    for r in disp:
        ws.append([r.get(k, "") for _, _, k, _ in COLS])
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = top
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def summary(rows: list[dict]) -> str:
    """For the email: what's waiting on people (the attached sheet) and what the pipeline
    will do by itself (not in the sheet). The content tool's queue, not Amazon."""
    import collections
    people = [r for r in rows if r["who"] != "code"]
    auto = [r for r in rows if r["who"] == "code"]
    lines = [f"{len(rows)} products in the content tool (our queue, not what's live on Amazon).",
             f"Waiting on a person, {len(people)} (the attached sheet):"]
    for nxt, n in collections.Counter(_display(r)["next"] for r in people).most_common(8):
        lines.append(f"  {n:>4}  {nxt}")
    if auto:
        lines.append(f"The pipeline will do by itself, {len(auto)} (not in the sheet):")
        for nxt, n in collections.Counter(r["next"] for r in auto).most_common():
            lines.append(f"  {n:>4}  {nxt}")
    alerts = sum(1 for r in rows if r["live alerts"])
    if alerts:
        lines.append(f"{alerts} of these also have a live Amazon listing alert (see the listing alerts sheet).")
    return "\n".join(lines)


def resolve(skus: list[str]) -> tuple[list[str], dict[str, str]]:
    """Typed item numbers / ASINs -> the product key the tools file them under (24380494 is
    stored as 8in_scissors), with the app's own local lookup. Free: no ProductHub call."""
    try:
        from pipeline import app
        products = app.load_all_products()
    except Exception:
        return skus, {}
    out, renamed = [], {}
    for s in skus:
        key = s if s in products else (app._match_sku_in_local_data(s, products) or s)
        if key != s:
            renamed[s] = key
        out.append(key)
    return list(dict.fromkeys(out)), renamed


def _skus_from(args) -> list[str]:
    skus = list(args.skus)
    if args.file:
        skus += [x.strip() for x in Path(args.file).read_text().split() if x.strip()]
    return list(dict.fromkeys(skus))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["status", "advance"])
    ap.add_argument("skus", nargs="*")
    ap.add_argument("--file", help="SKUs, one per line")
    ap.add_argument("--go", action="store_true", help="advance: actually run (default: show the plan)")
    ap.add_argument("--budget", type=float, default=5.0, help="advance: dollars this run may spend")
    ap.add_argument("--images", action="store_true", help="advance: also make images (about $1 each)")
    args = ap.parse_args(argv)
    from pipeline.images import batch_runner
    batch_runner._load_env()
    skus, renamed = resolve(_skus_from(args))
    for a, b in renamed.items():
        print(f"{a} is filed as {b}")
    if args.command == "advance" and not skus:
        raise SystemExit("advance needs SKUs (arguments or --file): it never runs the whole catalog by itself")
    w = World()
    rows = [status(s, w) for s in (skus or sorted(_all_skus()))]
    if args.command == "status":
        print(summary(rows))
        if skus:
            for r in rows:
                print(f"\n{r['sku']}  {r['product'][:70]}\n  at {r['stage']}: {r['next']}  [{r['who']}]"
                      + (f"\n  live alert: {r['live alerts']}" if r["live alerts"] else ""))
        p = write_xlsx(rows, OUT / f"status_{datetime.date.today():%Y%m%d}.xlsx")
        print("wrote", p)
        return
    todo, skipped, cost = plan(rows, args.images, args.budget)
    waiting = [r for r in rows if r["who"] != "code"]
    print(f"Plan, about ${cost:.2f}:" if todo else "Nothing for the code to do.")
    for key, items in todo.items():
        print(f"  {key}: {', '.join(s.split('|')[0] for s in items)}")
    for s in skipped:
        print("  skipped:", s)
    for r in waiting:
        print(f"  waiting on {r['who']}: {r['sku']} ({r['next']})")
    if not args.go:
        if todo:
            print("\nNothing run. Add --go to run it.")
        return
    done = execute(todo)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "log.jsonl", "a") as fh:
        fh.write(json.dumps({"at": datetime.datetime.now().isoformat(timespec="seconds"),
                             "user": os.environ.get("USER", ""), "budget": args.budget,
                             "estimate": round(cost, 2), "done": done, "skipped": skipped}) + "\n")
    w = World()
    print("\nNow:")
    for s in skus:
        r = status(s, w)
        print(f"  {s}: at {r['stage']}: {r['next']} [{r['who']}]")


if __name__ == "__main__":
    main()
