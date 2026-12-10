"""
stamp_edit.py -- a reviewer moves or resizes the pack-count sticker.

The automatic placement (`batch_runner.place_pack_sticker`) handles most
images; the odd product (a sugar box, trash-bag boxes) takes a person one
click instead of another rule change that can shift every other product.

Nothing here calls a model. Every multipack candidate that carries a
sticker also has `<name>__prestamp.png` (the same frame, unstamped) and,
from 2026-10-24, `<name>__stamp.json` (quantity, brand, word and where the
automatic placement put it). A move redraws the sticker on the unstamped
frame with `multipack_composite.place_sticker_manually` -- the same
drawing code as the automatic one -- and writes it over the candidate in
place, so the review record keeps pointing at the right file. The
automatic version is kept once as `<name>__autostamp.png`.

Every move is appended to `stamp_placements.jsonl` in the review data
folder: product, pack size, where the automatic placement had it, where
the reviewer put it, the size, who and from where. That log is for a
person to read (`python stamp_edit.py`) -- repeated moves on one product
become that product's `sticker_spot` hint, and patterns across products
become code changes, deliberately not applied automatically.

Positions are fractions of the frame: center x of width, center y of
height, diameter of width -- so they survive any display size.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
DIAM_MIN, DIAM_MAX = 0.045, 0.12      # the automatic sizing's own clamp
_QTY = re.compile(r"multipack_(\d+)pack")


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _sibling(path: Path, suffix: str) -> Path:
    return path.with_name(path.stem + suffix)


def _measure_auto(stamped: Path, prestamp: Path) -> dict | None:
    """The sticker's center and diameter (fractions), from the bounding box
    of the pixels that differ between the two frames. None if they do not
    differ in a roughly square patch -- not a sticker."""
    try:
        from PIL import ImageChops
        a = Image.open(stamped).convert("RGB")
        b = Image.open(prestamp).convert("RGB")
        if a.size != b.size:
            return None
        diff = ImageChops.difference(a, b).convert("L").point(lambda v: 255 if v > 24 else 0)
        box = diff.getbbox()
        if not box:
            return None
        l, t, r, btm = box
        w, h = a.size
        bw, bh = r - l, btm - t
        if not bw or not bh or max(bw, bh) / min(bw, bh) > 1.3:
            return None
        diam = max(bw, bh) / w
        # Only the sticker should differ. A bounding box far bigger than any
        # sticker means the whole frame differs (an image from an older
        # stamp design that rescaled the picture, or a re-encoded file), and
        # treating it as the sticker read as "Size 100%" (2026-10-27).
        if not (DIAM_MIN * 0.5 <= diam <= DIAM_MAX * 1.5):
            return None
        return {"cx": (l + r) / 2 / w, "cy": (t + btm) / 2 / h, "diam": diam}
    except Exception:
        return None


def stamp_info(file_path: str | Path) -> dict | None:
    """What a move needs for this candidate, or None when it cannot be
    moved (no unstamped frame was kept -- an image with no sticker, or one
    made before frames were saved)."""
    path = _abs(file_path)
    pre = _sibling(path, "__prestamp.png")
    if not pre.exists():
        return None
    meta = {}
    side = _sibling(path, "__stamp.json")
    if side.exists():
        try:
            meta = json.loads(side.read_text())
        except Exception:
            meta = {}
    if not meta.get("auto") and path.exists() and not _sibling(path, "__autostamp.png").exists():
        # Made before the sidecar existed: recover the automatic position
        # exactly from what differs between the stamped and unstamped
        # frames (only the sticker does), and keep it for next time.
        auto = _measure_auto(path, pre)
        if auto:
            meta["auto"] = auto
            try:
                side.write_text(json.dumps(meta, ensure_ascii=False))
            except Exception:
                pass
    qty = meta.get("quantity")
    if not qty:
        m = _QTY.search(path.name)
        qty = int(m.group(1)) if m else None
    if not qty:
        return None
    brand = meta.get("brand")
    if not brand:
        sku = path.parent.parent.name
        try:
            brand = json.loads((ROOT / "product_data" / f"{sku}.json")
                               .read_text()).get("details", {}).get("brand")
        except Exception:
            brand = None
    return {"prestamp": pre, "quantity": int(qty), "brand": brand or "Northwind",
            "word": meta.get("word") or "PACK",
            "auto": meta.get("auto"), "manual": meta.get("manual")}


def current(info: dict) -> dict:
    """Where the sticker is NOW: the last manual move, else the automatic
    placement, else a top-right default for images made before the
    sidecar existed (the reviewer is about to place it anyway)."""
    pos = info.get("manual") or info.get("auto") or \
        {"cx": 0.75, "cy": 0.25, "diam": 0.08}
    diam = min(max(float(pos["diam"]), DIAM_MIN), DIAM_MAX)
    return {"cx": float(pos["cx"]), "cy": float(pos["cy"]), "diam": diam}


def differs(file_path: str | Path, stamp: dict, tol: float = 0.002) -> bool:
    """True when `stamp` is not where the sticker already is -- so a
    re-sent or replayed placement is applied once, not on every rerun."""
    info = stamp_info(file_path)
    if not info:
        return False
    now = current(info)
    return any(abs(float(stamp[k]) - now[k]) > tol for k in ("cx", "cy", "diam"))


def row_payload(file_path: str | Path) -> dict | None:
    """What the review page needs to offer "Move stamp" on this image:
    the design (number, word, color) and the current position. None
    when the image cannot be moved."""
    info = stamp_info(file_path)
    if not info:
        return None
    try:
        from pipeline.shared import brand_rules
        r, g, b = brand_rules.accent_rgb(info["brand"])
    except Exception:
        r, g, b = (200, 30, 30)
    return {"quantity": info["quantity"], "word": info["word"],
            "color": f"#{r:02x}{g:02x}{b:02x}",
            "min": DIAM_MIN, "max": DIAM_MAX, **current(info)}


def log_path() -> Path:
    from pipeline.review import review
    d = Path(review._review_dir())
    d.mkdir(parents=True, exist_ok=True)
    return d / "stamp_placements.jsonl"


def apply_move(file_path: str | Path, cx: float, cy: float, diam: float, *,
               reviewer: str = "", source: str = "app", trusted: bool = False) -> dict:
    """Redraw the sticker at (cx, cy) with diameter `diam` (fractions) and
    write it over the candidate. Returns {"ok", "message", "off_product"}."""
    path = _abs(file_path)
    info = stamp_info(path)
    if not info:
        return {"ok": False, "message": "no unstamped frame kept for this image"}
    cx = min(max(float(cx), 0.0), 1.0)
    cy = min(max(float(cy), 0.0), 1.0)
    diam = min(max(float(diam), DIAM_MIN), DIAM_MAX)
    from pipeline.images import multipack_composite as mc
    rep: list = []
    out = mc.place_sticker_manually(Image.open(info["prestamp"]).convert("RGB"),
                                    info["quantity"], cx, cy, diam,
                                    brand=info["brand"], word=info["word"],
                                    report=rep)
    keep = _sibling(path, "__autostamp.png")
    if path.exists() and not keep.exists():
        keep.write_bytes(path.read_bytes())       # the automatic version, once
    out.save(path)
    off = rep[0].get("off_product_fraction") if rep else None

    side = _sibling(path, "__stamp.json")
    meta = {}
    if side.exists():
        try:
            meta = json.loads(side.read_text())
        except Exception:
            meta = {}
    meta.setdefault("quantity", info["quantity"])
    meta.setdefault("brand", info["brand"])
    meta.setdefault("word", info["word"])
    meta["manual"] = {"cx": cx, "cy": cy, "diam": diam, "by": reviewer,
                      "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    side.write_text(json.dumps(meta, ensure_ascii=False))

    entry = {"at": meta["manual"]["at"], "sku": path.parent.parent.name,
             "image_type": path.name.split("_batch")[0],
             "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
             "quantity": info["quantity"], "auto": info.get("auto"),
             "manual": {"cx": round(cx, 4), "cy": round(cy, 4), "diam": round(diam, 4)},
             "off_product": off, "reviewer": reviewer, "source": source}
    _append_log(entry, reviewer, trusted=trusted)

    msg = "Sticker moved."
    if off and off > 0.02:
        msg += f" Note: {off * 100:.0f}% of it is off the product."
    return {"ok": True, "message": msg, "off_product": off}


# The move log moves to Postgres behind SSO (each move stamped with the
# signed-in user); off -> the JSONL beside the review records. Only the LOG
# switches -- the redrawn image and its __stamp.json / __autostamp.png
# sidecars above stay on disk either way.
def _use_db() -> bool:
    try:
        from pipeline.data import datastore
        return datastore.enabled()
    except Exception:
        return False


def _append_log(entry: dict, reviewer: str, trusted: bool = False) -> None:
    if _use_db():
        from pipeline.data import datastore
        datastore.record_stamp_move(entry, actor=(reviewer or None), trusted=trusted)
        return
    with log_path().open("a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_log() -> list[dict]:
    if _use_db():
        from pipeline.data import datastore
        return datastore.all_stamp_moves()
    p = log_path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def summary() -> str:
    """Per product: how many moves, and the average shift from the
    automatic spot -- the input for deciding a hint or a code change."""
    rows = read_log()
    if not rows:
        return "No sticker moves recorded yet."
    by: dict = {}
    for r in rows:
        by.setdefault(r["sku"], []).append(r)
    lines = [f"{len(rows)} move(s) across {len(by)} product(s)\n"]
    for sku, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        shifts = [(r["manual"]["cx"] - r["auto"]["cx"], r["manual"]["cy"] - r["auto"]["cy"],
                   r["manual"]["diam"] - r["auto"]["diam"])
                  for r in rs if r.get("auto")]
        line = f"{sku:<22} {len(rs)} move(s)"
        if shifts:
            n = len(shifts)
            dx, dy, dd = (sum(s[i] for s in shifts) / n for i in range(3))
            line += (f"  avg shift right {dx:+.3f}, down {dy:+.3f}, "
                     f"size {dd:+.3f} (fractions of the frame)")
        lines.append(line)
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
