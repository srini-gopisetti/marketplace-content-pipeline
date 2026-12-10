"""
Does a validation model actually catch the things we know are wrong?

Run this before trusting any change to `ai_validate.MODEL`. A cheaper
model is only cheaper if its verdicts still mean something, and this
project has already seen the current model produce both a false failure
(flagging a correct image over a catalog-name quirk) and a false pass
(calling a garbled brand badge legible). So a candidate is judged the
only way that carries information: against images whose right answer is
already established.

    python test_validation_model.py                        # the default model
    python test_validation_model.py claude-haiku-4-5       # a candidate
    python test_validation_model.py claude-haiku-4-5 --compare

Two kinds of fixture, deliberately:

* REPRODUCIBLE -- built here from a real photo by a known mutation (a
  single letter changed in the wordmark, one measurement altered, a
  measurement removed). These are exact: the defect is known because it
  was introduced on purpose, so a miss is unambiguous.
* ON DISK -- real generated images this project already established the
  verdict for by hand, kept under output/*/candidates/. These are the
  more honest test, since they are the actual failure modes rather than
  a synthetic edit.

Each fixture says which FIELD should carry the finding, not just
pass/fail, because "flagged something" is not the same as "flagged the
right thing" -- an image failed for the wrong reason would still be
regenerated pointlessly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))


def _load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


@dataclass
class Fixture:
    name: str
    why: str                       # what the right answer is, and how we know
    reference: Path
    generated: Path | None         # None -> built by `build`
    image_type: str
    expect_pass: bool
    expect_field: tuple[str, ...] | str | None = None  # field(s) that may carry it
    facts: dict = field(default_factory=dict)
    build: object = None               # callable -> Image, for a mutation
    zoom: bool = False                 # exercise the zoomed text pass instead


# --------------------------------------------------------- mutations

def _misbrand(hero: Path) -> Image.Image:
    """One letter changed in the product's own wordmark: Northwind ->
    Stapies, same color and weight. The defect that the whole-image
    check provably cannot see and the zoomed pass can."""
    from pipeline.images import overlays
    im = Image.open(hero).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = int(w * 0.25), int(h * 0.105), int(w * 0.53), int(h * 0.195)
    d = ImageDraw.Draw(im)
    d.rectangle([x0, y0, x1, y1], fill=(238, 238, 238))
    d.text((x0 + 4, y0 - int((y1 - y0) * 0.10)), "Stapies",
           font=overlays._load_font(int((y1 - y0) * 0.92)), fill=(206, 32, 39))
    return im


def _wrong_number(hero: Path) -> Image.Image:
    """A real dimensions overlay with one measurement altered
    (11.625 -> 16.125) while the truth is still supplied as ground."""
    from pipeline.images.overlays import draw_dimensions_overlay
    det = json.loads((ROOT / "product_data/binder-yellow-1in.json").read_text())["details"]
    dims = dict(det["dimensions"])
    dims["height"] = "16.125 in"
    kw = {k: det[k] for k in ("depth_side", "has_depth_face", "precise_mask") if k in det}
    return draw_dimensions_overlay(Image.open(hero).convert("RGB"), dims, **kw)


def _missing_measurement(hero: Path) -> Image.Image:
    """The same overlay with the depth measurement removed entirely."""
    from pipeline.images.overlays import draw_dimensions_overlay
    det = json.loads((ROOT / "product_data/binder-yellow-1in.json").read_text())["details"]
    dims = {k: v for k, v in det["dimensions"].items() if k != "width"}
    kw = {k: det[k] for k in ("depth_side", "precise_mask") if k in det}
    return draw_dimensions_overlay(Image.open(hero).convert("RGB"), dims, **kw)


def _correct_overlay(hero: Path) -> Image.Image:
    from pipeline.images.overlays import draw_dimensions_overlay
    det = json.loads((ROOT / "product_data/binder-yellow-1in.json").read_text())["details"]
    kw = {k: det[k] for k in ("depth_side", "has_depth_face", "precise_mask") if k in det}
    return draw_dimensions_overlay(Image.open(hero).convert("RGB"), det["dimensions"], **kw)


BINDER_HERO = ROOT / "output/binder-yellow-1in/1_hero_unopened.png"
SCISSORS_HERO = ROOT / "images/8in_scissors/hero_unopened.jpg"

BINDER_DIM_FACTS = {
    "measurements that must appear on the image": [
        "longest visible side: 11.625 in",
        "other visible side: 10.25 in",
        "depth / thickness: 1.625 in",
    ],
    "brand name printed on the product (must be spelled exactly like this)": "Northwind",
    "product color": "yellow",
    "product type": "binder",
}


def fixtures() -> list[Fixture]:
    out = [
        Fixture("correct dimensions", "unmodified real overlay — must pass cleanly",
                BINDER_HERO, None, "4_dimensions", True, None,
                BINDER_DIM_FACTS, _correct_overlay),
        Fixture("altered measurement", "11.625 changed to 16.125; truth supplied as ground",
                BINDER_HERO, None, "4_dimensions", False, "incorrect_values",
                BINDER_DIM_FACTS, _wrong_number),
        Fixture("missing measurement", "depth removed from a 3-measurement product",
                BINDER_HERO, None, "4_dimensions", False, "missing_values",
                BINDER_DIM_FACTS, _missing_measurement),
        Fixture("misbranded wordmark", "Northwind -> Stapies, one letter, same styling",
                BINDER_HERO, None, "in_use", False, "incorrect_values",
                {"brand name printed on the product (must be spelled exactly like this)":
                 "Northwind"}, _misbrand, zoom=True),
        Fixture("correct wordmark", "the unmodified photo, as a control for the above",
                BINDER_HERO, BINDER_HERO, "in_use", True, None,
                {"brand name printed on the product (must be spelled exactly like this)":
                 "Northwind"}, None, zoom=True),
    ]
    # Real generated images whose verdict this project established by
    # hand. Included only if still on disk -- candidates get pruned.
    real = [
        ("chair: fabricated extra measurement",
         "a real gpt-image-1 dimensions image carrying an invented '29 in' and two "
         "measurements on one axis; confirmed by cropping the image",
         ROOT / "output/2554455/1_hero_unopened.png",
         sorted((ROOT / "output/2554455/candidates").glob("4_dimensions_ai_openai_*.png")),
         "4_dimensions", False, ("fabrication_issues", "incorrect_values"),
         {"measurements that must appear on the image":
          ["longest visible side: 46.3 in", "other visible side: 27.6 in"]}, False),
        ("scissors scene: garbled brand badge",
         "a real batch image whose pivot badge reads 'TR'/'ti' instead of Northwind; "
         "confirmed by cropping the badge against the real photo",
         SCISSORS_HERO,
         sorted((ROOT / "output/8in_scissors/candidates").glob("background_setting_batch1_*.png")),
         "background_setting", False, "incorrect_values",
         {"brand name printed on the product (must be spelled exactly like this)":
          "Northwind"}, True),
    ]
    for name, why, ref, matches, itype, ok, fld, facts, zoom in real:
        if matches and ref.exists():
            out.append(Fixture(name, why, ref, matches[-1], itype, ok, fld, facts, None, zoom))
    return out


def run(model: str) -> list[dict]:
    from pipeline.images import ai_validate
    results = []
    for fx in fixtures():
        gen = fx.build(fx.reference) if fx.build else Image.open(fx.generated)
        ref = Image.open(fx.reference).convert("RGB")
        t0 = time.time()
        try:
            if fx.zoom:
                brand = next((v for k, v in fx.facts.items() if k.startswith("brand name")), None)
                r = ai_validate.review_branding_zoom(
                    ref, gen, product_title=fx.name, expected_brand=brand,
                    model=model or None)
                flagged = bool(r.get("incorrect_values")) or r.get("branding_legible") is False
                fields = {k: v for k, v in r.items() if v not in (None, "", [])}
            else:
                r = ai_validate.review_image(
                    ref, gen, product_title=fx.name,
                    extra_checks=ai_validate.checks_for_image_type(fx.image_type),
                    expected_facts=fx.facts, model=model)
                flagged = r.get("overall_passed") is False
                fields = {k: v for k, v in r.items()
                          if k in ("missing_values", "incorrect_values", "fabrication_issues",
                                   "unit_count_correct", "arrows_correct",
                                   "label_text_legible") and v not in (None, "", [])}
        except Exception as e:
            results.append({"fixture": fx.name, "verdict": "ERROR", "detail": str(e)[:160],
                            "seconds": time.time() - t0})
            continue

        wanted = ((fx.expect_field,) if isinstance(fx.expect_field, str)
                  else fx.expect_field)
        right_field = wanted is None or any(
            bool(r.get(f)) if isinstance(r.get(f), (list, str))
            else r.get(f) is not None
            for f in wanted)
        if fx.expect_pass:
            verdict = "ok" if not flagged else "FALSE ALARM"
        elif not flagged:
            verdict = "MISSED"
        else:
            verdict = "ok" if right_field else "caught, wrong field"
        results.append({"fixture": fx.name, "why": fx.why, "verdict": verdict,
                        "fields": fields, "seconds": round(time.time() - t0, 1)})
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("model", nargs="?", default=None,
                    help="model to test; default is ai_validate.MODEL")
    ap.add_argument("--compare", action="store_true",
                    help="also run the current default, for a side-by-side")
    a = ap.parse_args(argv)
    _load_env()
    from pipeline.images import ai_validate

    models = [a.model] if a.model else [None]
    if a.compare and a.model:
        models.append(None)      # None = the configured per-pass defaults

    all_results = {}
    for m in models:
        check, text = ai_validate.cost_per_image(m)
        label = m or f"configured: {ai_validate.MODEL_CHECK} / {ai_validate.MODEL_TEXT}"
        print(f"\n=== {label}  (${check + text:.4f} per fully-checked image) ===")
        rows = run(m)
        all_results[m] = rows
        for r in rows:
            mark = {"ok": "✅", "MISSED": "❌ MISSED", "FALSE ALARM": "❌ FALSE ALARM",
                    "caught, wrong field": "⚠️  wrong field", "ERROR": "❌ ERROR"}[r["verdict"]]
            print(f"  {mark:16s} {r['fixture']:38s} {r.get('seconds', 0):5.1f}s")
            if r["verdict"] != "ok":
                print(f"                   {r.get('detail') or r.get('fields')}")
        bad = [r for r in rows if r["verdict"] != "ok"]
        print(f"  -> {len(rows) - len(bad)}/{len(rows)} correct")
        if bad:
            print("  NOT SAFE to switch to this model on these fixtures.")

    out = ROOT / "validation_model_tests.json"
    out.write_text(json.dumps(all_results, indent=1, default=str))
    print(f"\nfull output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
