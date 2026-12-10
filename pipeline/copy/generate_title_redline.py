import base64
import csv
import io
import json
import os

from PIL import Image

from pipeline.copy.amazon_aplus_content import (
    BANNER_CROP_UNSAFE_SKUS,
    BRAND_STORY_LOGO_MISSING_NOTE,
    generate_brand_story_text,
    generate_module_text,
    prepare_banner_image,
    prepare_brand_showcase_tile,
    prepare_comparison_image,
    prepare_feature_crop,
    prepare_module_image,
)
from pipeline.copy.amazon_listing import (
    derive_keywords_from_competitor_titles,
    generate_backend_search_terms,
)
from pipeline.copy.amazon_title_generator import generate_description, qa_check_coverage
from pipeline.providers.product_api import get_product_api

CACHE_DIR = "curated_listings/llm_cache"
SKUS = ["wall_file_holder", "mesh_letter_holder", "black_binder_notebook",
        "8in_scissors", "8in_scissors_white", "8in_scissors_pointed", "binder-yellow-1in"]



def main() -> None:
    """Everything this script does.

    Behind a guard because it was all top-level: merely IMPORTING
    this module ran the whole report and made live API calls. That is
    the same hazard that once had an import sweep overwrite a
    finished image in this project.
    """
    with open("sqp_data/keyword_mapping.json") as f:
        kw_map = json.load(f)

    SKU_TO_COMPETITOR_FILE = {
        "8in_scissors": "scissors",
        "8in_scissors_white": "scissors",
        "8in_scissors_pointed": "scissors",
        "black_binder_notebook": "meeting_notebook",
        "mesh_letter_holder": "letter_holder",
        "wall_file_holder": "wall_file_holder",
        "binder-yellow-1in": "view_binder",
    }

    def load_competitor_titles(sku):
        comp_file = SKU_TO_COMPETITOR_FILE.get(sku)
        if not comp_file:
            return []
        path = os.path.join("competitor_data", f"{comp_file}.csv")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [{"brand": row["brand"], "title": row["title"]} for row in csv.DictReader(f)]

    api = get_product_api()
    out = []

    def best_candidate(candidates):
        def avg(c):
            s = c.get("score_breakdown", {})
            vals = [s.get(k, 0) for k in ("weighted_keyword_value", "compliance_fit", "readability_and_intent", "risk_flags")]
            return sum(vals) / len(vals) if vals else 0
        return max(candidates, key=avg)

    for sku in SKUS:
        with open(os.path.join(CACHE_DIR, f"{sku}.json")) as f:
            result = json.load(f)
        product = api.get_product(sku)
        details = product["details"]
        feats = details.get("features", [])
        orig_bullets = [f["text"] if isinstance(f, dict) else f for f in feats]

        best = best_candidate(result["candidates"])
        qa = qa_check_coverage(product["title"], best["title"], best.get("item_highlights"))

        competitor_rows = load_competitor_titles(sku)

        keywords = kw_map.get(sku, [])
        all_candidate_titles = " ".join(c["title"] for c in result["candidates"])
        visible_text = all_candidate_titles + " " + " ".join(result.get("bullets", []))
        backend_terms, backend_notes, backend_source = "", [], None
        if keywords:
            backend_terms, backend_notes = generate_backend_search_terms(keywords, visible_text)
            backend_source = "sqp"
        elif competitor_rows:
            # Fallback for SKUs with no real Amazon Search Query Performance
            # data (2 of 7: 8in_scissors_pointed is Northwind-branded, outside
            # the Northwind SQP export; binder-yellow-1in's category has zero
            # rows in that export) -- derives ranked terms from real
            # competitor title vocabulary instead. Lower confidence than
            # real SQP volume, labeled as such in the UI.
            fallback_keywords = derive_keywords_from_competitor_titles(competitor_rows)
            backend_terms, backend_notes = generate_backend_search_terms(fallback_keywords, visible_text)
            backend_source = "competitor"

        aplus_image_b64, aplus_text, aplus_warnings = None, "", []
        banner_image_b64 = None
        banner_skip_reason = "Skipped -- background_setting's composition (product fills most of the frame, not a flat-lay) makes a plain center crop cut through the product. Needs a hand-picked crop or different source image." if sku in BANNER_CROP_UNSAFE_SKUS else None
        bg_path = os.path.join("output", sku, "3_background_setting.png")
        if os.path.exists(bg_path):
            bg_image = Image.open(bg_path).convert("RGB")

            module_img = prepare_module_image(bg_image)
            buf = io.BytesIO()
            module_img.save(buf, format="JPEG", quality=85)
            aplus_image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            aplus_result = generate_module_text(product, sku)
            aplus_text = aplus_result["text"]
            aplus_warnings = aplus_result["warnings"]
            print(f"{sku}: A+ text {'(cached)' if aplus_result.get('cached') else ''} {len(aplus_text)} chars")

            if sku not in BANNER_CROP_UNSAFE_SKUS:
                banner_img = prepare_banner_image(bg_image)
                buf2 = io.BytesIO()
                banner_img.save(buf2, format="JPEG", quality=85)
                banner_image_b64 = base64.b64encode(buf2.getvalue()).decode("ascii")

        description_result = generate_description(product, sku)
        print(f"{sku}: description {'(cached)' if description_result.get('cached') else ''} {len(description_result['description'])} chars")

        # A+ Content -- feature-icon grid module. Simple crops from the real
        # hero photo around each feature's already-existing anchor point (no
        # new generation, no new fabrication risk -- see amazon_aplus_
        # content.prepare_feature_crop) -- text reuses the SAME real feature
        # strings already curated for the bullets, not a fresh LLM call.
        feature_grid = []
        anchored_feats = [f for f in feats if isinstance(f, dict) and "anchor" in f]
        if anchored_feats:
            hero_key = "unopened" if details.get("overlay_hero") == "unopened" else "opened"
            hero_path = os.path.join("output", sku, "1_hero_unopened.png" if hero_key == "unopened" else "2_hero_opened.png")
            if os.path.exists(hero_path):
                hero_img = Image.open(hero_path).convert("RGB")
                for f in anchored_feats:
                    crop = prepare_feature_crop(hero_img, f["anchor"])
                    buf3 = io.BytesIO()
                    crop.save(buf3, format="JPEG", quality=88)
                    feature_grid.append({
                        "image_b64": base64.b64encode(buf3.getvalue()).decode("ascii"),
                        "text": f["text"],
                    })
                print(f"{sku}: feature grid {len(feature_grid)} icons")

        out.append({
            "sku": sku,
            "brand": details.get("brand"),
            "category": details.get("category"),
            "item_number": details.get("item_number"),
            "model_number": details.get("model_number"),
            "asin": (details.get("amazon_asins") or [None])[0],
            "original_title": product["title"],
            "original_bullets": orig_bullets,
            "keywords": kw_map.get(sku, []),
            "competitor_titles": competitor_rows,
            "candidates": result["candidates"],
            "ai_bullets": result.get("bullets", []),
            "backend_terms": backend_terms,
            "backend_terms_notes": backend_notes,
            "backend_source": backend_source,
            "aplus_image_b64": aplus_image_b64,
            "aplus_text": aplus_text,
            "aplus_warnings": aplus_warnings,
            "banner_image_b64": banner_image_b64,
            "banner_skip_reason": banner_skip_reason,
            "description": description_result["description"],
            "description_warnings": description_result["warnings"],
            "feature_grid": feature_grid,
            "comparison_chart": None,  # filled in below for the scissors variant group
            "brand_story": None,  # filled in below, per brand group
            "qa": qa,
            "qa_against": best["title"],
        })
        print(f"{sku}: qa coverage {qa.get('coverage_percent')}%")

    # --- A+ Content -- comparison chart module -------------------------------
    # Expanded 2026-09-08 from the original 2-way pair (the two Northwind
    # color variants, confirmed 2026-09-04) to a 3-way group adding the
    # Northwind-branded 8in_scissors_pointed, per direct user request.
    #
    # The original 2-way version used INDEX-based row mapping (both Northwind
    # SKUs' `features` lists are confirmed byte-identical, same order, so
    # feature[i] safely meant the same thing for both). That assumption
    # breaks for the Northwind SKU: checked directly and its features list is
    # genuinely different content, different order, different count (7 vs
    # 6) -- e.g. no titanium-coating claim at all, and "left or right
    # handed" (ambidextrous) instead of Northwind's "right-handed" claim, a
    # REAL differentiator worth showing accurately, not glossing over.
    # Switched to explicit per-SKU hand-authored row values instead --
    # every value below is copied verbatim from that SKU's own real
    # `product_data` fields (never invented), just organized by real
    # semantic meaning instead of raw feature-list position. Deliberately
    # still not a general "compare any N SKUs" framework -- this hand-
    # mapping is specific to these 3 confirmed SKUs.
    COMPARISON_GROUPS = [
        {
            "skus": ["8in_scissors", "8in_scissors_white", "8in_scissors_pointed"],
            "rows": [
                {"label": "Brand", "values": {
                    "8in_scissors": "Northwind", "8in_scissors_white": "Northwind", "8in_scissors_pointed": "Northwind"}},
                {"label": "Color", "values": {
                    "8in_scissors": "Gray", "8in_scissors_white": "White", "8in_scissors_pointed": "Black"}},
                {"label": "Blade Material", "values": {
                    "8in_scissors": "Stainless steel, titanium-coated blades",
                    "8in_scissors_white": "Stainless steel, titanium-coated blades",
                    "8in_scissors_pointed": "Stainless steel"}},
                {"label": "Handle Design", "values": {
                    "8in_scissors": "Ergonomic soft-touch handle for comfort and control",
                    "8in_scissors_white": "Ergonomic soft-touch handle for comfort and control",
                    "8in_scissors_pointed": "Simple symmetrical handle for added comfort"}},
                {"label": "Tip Style", "values": {
                    "8in_scissors": "Pointed tip for precision cutting",
                    "8in_scissors_white": "Pointed tip for precision cutting",
                    "8in_scissors_pointed": "Pointed tip for precise cuts"}},
                {"label": "Handedness", "values": {
                    "8in_scissors": "Right-handed",
                    "8in_scissors_white": "Right-handed",
                    "8in_scissors_pointed": "Left or right handed (ambidextrous)"}},
                {"label": "Pack Quantity", "values": {
                    "8in_scissors": "2 scissors per pack",
                    "8in_scissors_white": "2 scissors per pack",
                    "8in_scissors_pointed": "2 per pack"}},
            ],
        },
    ]

    comparison_by_sku = {}
    for group in COMPARISON_GROUPS:
        products_info = []
        for sku in group["skus"]:
            with open(f"product_data/{sku}.json") as f:
                pdata = json.load(f)
            pdet = pdata["details"]
            hero_path = f"output/{sku}/1_hero_unopened.png"
            img = Image.open(hero_path).convert("RGB")
            comp_img = prepare_comparison_image(img)
            buf4 = io.BytesIO()
            comp_img.save(buf4, format="JPEG", quality=88)
            products_info.append({
                "sku": sku,
                "title": pdata["title"],
                "image_b64": base64.b64encode(buf4.getvalue()).decode("ascii"),
            })

        rows = [{"label": r["label"], "values": [r["values"].get(sku, "—") for sku in group["skus"]]}
                for r in group["rows"]]

        chart = {
            "products": [{"sku": p["sku"], "title": p["title"], "image_b64": p["image_b64"]} for p in products_info],
            "rows": rows,
        }
        for sku in group["skus"]:
            comparison_by_sku[sku] = chart

    for item in out:
        if item["sku"] in comparison_by_sku:
            item["comparison_chart"] = comparison_by_sku[item["sku"]]
            print(f"{item['sku']}: comparison chart attached")

    # --- A+ Content -- Brand Story module (brand-wide, added 2026-09-08, --
    # expanded to a second brand 2026-09-08) -----------------------------
    # Genuinely different from every other module here: shown across every
    # ASIN of a brand, not tied to one SKU. Northwind (5 of 7 catalog SKUs,
    # spanning 4 real categories) was the original; NORTHWIND (the other 2
    # SKUs, spanning 2 real categories) reuses the exact same pipeline, not
    # a separate implementation -- both are real, multi-category brand
    # stories, not single-product ones. Neither has a hero banner image
    # (see amazon_aplus_content.prepare_brand_banner's docstring -- confirmed
    # unusable against this pipeline's square 1024px source images for the
    # Northwind case; the same underlying constraint -- square lifestyle
    # renders, not brand-specific content -- applies equally to Northwind, so
    # it wasn't re-tested, just skipped on the same grounds) or a logo (no
    # real logo file exists anywhere in this project for either brand -- not
    # fabricated for either). What IS real and shown for both: brand-level
    # text grounded only in that brand's own real product features (no
    # invented company history), and showcase tiles cropped from each
    # product's own real hero photo, cross-promoting the brand's OTHER real
    # catalog items.
    BRAND_GROUPS = {
        "Northwind": ["8in_scissors", "8in_scissors_white", "black_binder_notebook",
                    "mesh_letter_holder", "wall_file_holder"],
        "northwind": ["8in_scissors_pointed", "binder-yellow-1in"],
    }

    for brand_key, brand_skus in BRAND_GROUPS.items():
        brand_summaries = []
        for sku in brand_skus:
            with open(f"product_data/{sku}.json") as f:
                bdata = json.load(f)
            bdet = bdata["details"]
            brand_summaries.append({
                "sku": sku, "title": bdata["title"], "category": bdet.get("category"),
                "features": [f["text"] if isinstance(f, dict) else f for f in bdet.get("features", [])],
            })

        brand_text_result = generate_brand_story_text(
            brand_key, [{"category": s["category"], "features": s["features"]} for s in brand_summaries])
        print(f"{brand_key} brand story text {'(cached)' if brand_text_result.get('cached') else ''}: {brand_text_result['text'][:60]}...")

        brand_tiles_by_sku = {}
        for s in brand_summaries:
            hero_path = f"output/{s['sku']}/1_hero_unopened.png"
            tile_img = prepare_brand_showcase_tile(Image.open(hero_path).convert("RGB"))
            buf5 = io.BytesIO()
            tile_img.save(buf5, format="JPEG", quality=88)
            brand_tiles_by_sku[s["sku"]] = {
                "sku": s["sku"], "title": s["title"], "image_b64": base64.b64encode(buf5.getvalue()).decode("ascii"),
            }

        for item in out:
            if item["sku"] in brand_skus:
                item["brand_story"] = {
                    "brand_label": "Northwind" if brand_key == "Northwind" else "Northwind",
                    "text": brand_text_result["text"],
                    "warnings": brand_text_result["warnings"],
                    "logo_missing_note": BRAND_STORY_LOGO_MISSING_NOTE,
                    "showcase_tiles": [brand_tiles_by_sku[s["sku"]] for s in brand_summaries if s["sku"] != item["sku"]],
                }

    with open("_artifact_data.json", "w") as f:
        json.dump(out, f, indent=2)
    print("wrote _artifact_data.json")
    with open("_artifact_data.json") as f:
        data = json.load(f)

    data_json = json.dumps(data).replace("</script", "<\\/script")

    CSS = r"""
    :root {
      --paper: #EFF1EC;
      --paper-raised: #FFFFFF;
      --paper-sunken: #E4E7E0;
      --ink: #1E2320;
      --ink-soft: #52584F;
      --ink-faint: #8A9086;
      --line: #D8DAD3;
      --brand-red: #C41230;
      --brand-red-soft: #F4DADD;
      --original: #8B6A2E;
      --original-soft: #EFE6D3;
      --original-strong: #6E5322;
      --ai: #23616F;
      --ai-soft: #DCEBEE;
      --ai-strong: #184A55;
      --good: #2F7A4D;
      --good-soft: #DCEEE1;
      --warn: #B4740E;
      --warn-soft: #F5E6CC;
      --bad: #B3273A;
      --bad-soft: #F7DEE1;
      --shadow: 0 1px 2px rgba(30,35,32,0.06), 0 4px 14px rgba(30,35,32,0.07);
      --display: "Fraunces", Georgia, "Times New Roman", serif;
      --serif: "Source Serif 4", Georgia, "Times New Roman", serif;
      --sans: "IBM Plex Sans", -apple-system, "Segoe UI", sans-serif;
      --mono: "IBM Plex Mono", "SF Mono", Consolas, monospace;
    }
    @media (prefers-color-scheme: dark) {
      :root:not([data-theme="light"]) {
        --paper: #151815;
        --paper-raised: #1D2119;
        --paper-sunken: #10130F;
        --ink: #ECEEE9;
        --ink-soft: #A9AFA3;
        --ink-faint: #6C726A;
        --line: #30352D;
        --brand-red: #FF5D71;
        --brand-red-soft: #3A1620;
        --original: #E0B369;
        --original-soft: #34290F;
        --original-strong: #F2CD8C;
        --ai: #74C6D4;
        --ai-soft: #102A2E;
        --ai-strong: #9BDBE6;
        --good: #74CE95;
        --good-soft: #123420;
        --warn: #E7B14A;
        --warn-soft: #3B2A0B;
        --bad: #F17E8B;
        --bad-soft: #3A1218;
        --shadow: 0 1px 2px rgba(0,0,0,0.3), 0 6px 20px rgba(0,0,0,0.35);
      }
    }
    :root[data-theme="dark"] {
      --paper: #151815;
      --paper-raised: #1D2119;
      --paper-sunken: #10130F;
      --ink: #ECEEE9;
      --ink-soft: #A9AFA3;
      --ink-faint: #6C726A;
      --line: #30352D;
      --brand-red: #FF5D71;
      --brand-red-soft: #3A1620;
      --original: #E0B369;
      --original-soft: #34290F;
      --original-strong: #F2CD8C;
      --ai: #74C6D4;
      --ai-soft: #102A2E;
      --ai-strong: #9BDBE6;
      --good: #74CE95;
      --good-soft: #123420;
      --warn: #E7B14A;
      --warn-soft: #3B2A0B;
      --bad: #F17E8B;
      --bad-soft: #3A1218;
      --shadow: 0 1px 2px rgba(0,0,0,0.3), 0 6px 20px rgba(0,0,0,0.35);
    }

    * { box-sizing: border-box; }
    html { color-scheme: light dark; }
    body {
      margin: 0;
      background: var(--paper);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 15px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    ::selection { background: var(--ai-soft); color: var(--ai-strong); }

    .app {
      display: grid;
      grid-template-columns: 290px 1fr;
      min-height: 100vh;
    }
    @media (max-width: 860px) {
      .app { grid-template-columns: 1fr; }
      .sidebar { position: static; height: auto; border-right: none; border-bottom: 1px solid var(--line); }
    }

    .sidebar {
      position: sticky;
      top: 0;
      height: 100vh;
      overflow-y: auto;
      border-right: 1px solid var(--line);
      padding: 28px 18px 24px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .brand {
      display: flex;
      flex-direction: column;
      gap: 4px;
      padding: 0 6px;
    }
    .brand-mark {
      font-family: var(--display);
      font-weight: 600;
      font-size: 21px;
      letter-spacing: -0.01em;
      text-wrap: balance;
    }
    .brand-mark em { color: var(--brand-red); font-style: normal; }
    .brand-sub {
      font-family: var(--mono);
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--ink-faint);
    }

    .summary-strip {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 6px;
      padding: 0 6px;
    }
    .summary-cell {
      background: var(--paper-raised);
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 6px;
      text-align: center;
    }
    .summary-num {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 18px;
      font-weight: 600;
    }
    .summary-label {
      font-size: 9.5px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-faint);
      margin-top: 2px;
    }

    .sku-list { display: flex; flex-direction: column; gap: 3px; }
    .sku-item {
      all: unset;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      gap: 5px;
      padding: 10px 10px;
      border-radius: 8px;
      border: 1px solid transparent;
    }
    .sku-item:hover { background: var(--paper-raised); }
    .sku-item:focus-visible { outline: 2px solid var(--ai); outline-offset: 1px; }
    .sku-item[aria-current="true"] {
      background: var(--paper-raised);
      border-color: var(--line);
      box-shadow: var(--shadow);
    }
    .sku-item-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    .sku-name { font-size: 12.5px; font-weight: 600; letter-spacing: 0.01em; }
    .sku-cat { font-size: 10.5px; color: var(--ink-faint); text-transform: capitalize; }
    .chip-row { display: flex; gap: 5px; flex-wrap: wrap; }
    .chip {
      font-family: var(--mono);
      font-size: 10px;
      font-weight: 600;
      letter-spacing: 0.02em;
      padding: 2px 7px;
      border-radius: 99px;
      white-space: nowrap;
    }
    .chip-brand-tru { background: var(--brand-red-soft); color: var(--brand-red); }
    .chip-brand-northwind { background: var(--paper-sunken); color: var(--ink-soft); }
    .chip-good { background: var(--good-soft); color: var(--good); }
    .chip-warn { background: var(--warn-soft); color: var(--warn); }
    .chip-bad { background: var(--bad-soft); color: var(--bad); }

    .main {
      padding: 34px 44px 80px;
      max-width: 980px;
    }
    @media (max-width: 640px) { .main { padding: 24px 18px 60px; } }

    .sku-header {
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin-bottom: 30px;
    }
    .meta-row {
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      align-items: center;
    }
    .meta-item {
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--ink-soft);
    }
    .meta-item b { color: var(--ink); font-weight: 600; }
    .meta-item a { color: var(--ai); text-decoration: none; border-bottom: 1px dotted var(--ai); }

    .section-label {
      display: flex;
      align-items: center;
      gap: 10px;
      margin: 34px 0 12px;
    }
    .section-label .dot { width: 8px; height: 8px; border-radius: 50%; }
    .section-label .dot.original { background: var(--original); }
    .section-label .dot.ai { background: var(--ai); }
    .section-label span.txt {
      font-family: var(--mono);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: var(--ink-soft);
    }
    .section-label::after { content: ""; flex: 1; height: 1px; background: var(--line); }

    .orig-card {
      background: var(--paper-raised);
      border: 1px solid var(--line);
      border-left: 3px solid var(--original);
      border-radius: 4px;
      padding: 20px 24px;
      box-shadow: var(--shadow);
    }
    .orig-title {
      font-family: var(--serif);
      font-size: 19px;
      line-height: 1.4;
      text-wrap: balance;
    }
    .orig-bullets {
      margin: 14px 0 0;
      padding-left: 20px;
      font-family: var(--serif);
      font-size: 13.5px;
      color: var(--ink-soft);
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .kw-strip {
      margin-top: 16px;
      display: flex;
      gap: 7px;
      flex-wrap: wrap;
    }
    .kw-pill {
      font-family: var(--mono);
      font-size: 10.5px;
      background: var(--paper-sunken);
      color: var(--ink-soft);
      padding: 3px 9px;
      border-radius: 99px;
      display: flex;
      gap: 5px;
      align-items: baseline;
    }
    .kw-pill b { color: var(--ink); font-weight: 600; }
    .kw-none {
      margin-top: 14px;
      font-size: 12px;
      color: var(--warn);
      background: var(--warn-soft);
      display: inline-block;
      padding: 5px 10px;
      border-radius: 5px;
    }

    .competitor-details {
      margin-top: 12px;
      font-size: 11.5px;
    }
    .competitor-details summary {
      cursor: pointer;
      font-family: var(--mono);
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-faint);
    }
    .competitor-list {
      margin: 8px 0 0;
      padding-left: 18px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      color: var(--ink-soft);
    }
    .competitor-list b { color: var(--ink); font-weight: 600; }

    .cand-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
      gap: 14px;
    }
    .cand-card {
      background: var(--paper-raised);
      border: 1px solid var(--line);
      border-left: 3px solid var(--ai);
      border-radius: 4px;
      padding: 16px 18px 18px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .cand-num {
      font-family: var(--mono);
      font-size: 10.5px;
      color: var(--ink-faint);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
    .cand-title {
      font-family: var(--sans);
      font-size: 14.5px;
      font-weight: 600;
      line-height: 1.55;
      color: var(--ink);
    }
    .highlight-line {
      font-family: var(--sans);
      font-size: 12px;
      color: var(--ink-soft);
    }

    .budget-bar {
      height: 5px;
      border-radius: 3px;
      background: var(--paper-sunken);
      overflow: hidden;
      position: relative;
    }
    .budget-fill { height: 100%; border-radius: 3px; }
    .budget-fill.ok { background: var(--good); }
    .budget-fill.over { background: var(--bad); }
    .budget-caption {
      font-family: var(--mono);
      font-size: 10.5px;
      font-variant-numeric: tabular-nums;
      color: var(--ink-faint);
      display: flex;
      justify-content: space-between;
    }
    .budget-caption .over-txt { color: var(--bad); font-weight: 600; }

    .score-grid { display: flex; flex-direction: column; gap: 4px; margin-top: 2px; }
    .score-row { display: grid; grid-template-columns: 92px 1fr 26px; align-items: center; gap: 8px; }
    .score-name { font-size: 10px; color: var(--ink-faint); text-transform: uppercase; letter-spacing: 0.03em; }
    .score-track { height: 4px; background: var(--paper-sunken); border-radius: 3px; overflow: hidden; }
    .score-fill { height: 100%; background: var(--ai); border-radius: 3px; }
    .score-val { font-family: var(--mono); font-size: 10.5px; text-align: right; color: var(--ink-soft); font-variant-numeric: tabular-nums; }

    .tag-line { font-size: 11.5px; color: var(--ink-soft); }
    .tag-line b { color: var(--ink); font-weight: 600; }

    .warn-box {
      font-size: 11.5px;
      color: var(--warn);
      background: var(--warn-soft);
      padding: 7px 9px;
      border-radius: 5px;
      line-height: 1.45;
    }

    .bullets-compare {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }
    @media (max-width: 640px) { .bullets-compare { grid-template-columns: 1fr; } }
    .bullets-col {
      background: var(--paper-raised);
      border: 1px solid var(--line);
      border-radius: 4px;
      padding: 16px 18px;
    }
    .bullets-col.orig { border-left: 3px solid var(--original); }
    .bullets-col.ai { border-left: 3px solid var(--ai); }
    .bullets-col h4 {
      margin: 0 0 10px;
      font-family: var(--mono);
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--ink-faint);
      font-weight: 600;
    }
    .bullets-col ol { margin: 0; padding-left: 18px; display: flex; flex-direction: column; gap: 7px; }
    .bullets-col.orig ol { font-family: var(--serif); font-size: 13.5px; }
    .bullets-col.ai ol { font-family: var(--sans); font-size: 13.5px; }

    .qa-card {
      margin-top: 30px;
      background: var(--paper-raised);
      border: 1px solid var(--line);
      border-radius: 4px;
      padding: 18px 22px;
    }
    .qa-top { display: flex; align-items: baseline; gap: 20px; flex-wrap: wrap; }
    .qa-metric { display: flex; flex-direction: column; gap: 2px; }
    .qa-metric .val { font-family: var(--mono); font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
    .qa-metric .lbl { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-faint); }
    .qa-against { font-size: 11.5px; color: var(--ink-faint); margin-top: 4px; }
    .qa-rec { margin-top: 10px; font-size: 13px; }
    .qa-missing { margin-top: 8px; font-size: 12px; color: var(--bad); }
    .qa-added { margin-top: 4px; font-size: 12px; color: var(--ink-soft); }

    .aplus-card {
      background: var(--paper-raised);
      border: 1px solid var(--line);
      border-left: 3px solid var(--ai);
      border-radius: 4px;
      padding: 18px;
      display: flex;
      gap: 18px;
      align-items: flex-start;
    }
    @media (max-width: 640px) { .aplus-card { flex-direction: column; } }
    .aplus-image {
      width: 150px;
      height: 150px;
      border-radius: 4px;
      object-fit: cover;
      flex-shrink: 0;
      box-shadow: var(--shadow);
    }
    .aplus-body { flex: 1; display: flex; flex-direction: column; gap: 10px; min-width: 0; }
    .aplus-text {
      font-family: var(--serif);
      font-size: 14px;
      line-height: 1.55;
      color: var(--ink);
    }
    .aplus-spec {
      font-family: var(--mono);
      font-size: 10px;
      color: var(--ink-faint);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }

    .feature-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 14px;
    }
    .feature-icon-card {
      background: var(--paper-raised);
      border: 1px solid var(--line);
      border-radius: 4px;
      overflow: hidden;
      box-shadow: var(--shadow);
    }
    .feature-icon-card img { display: block; width: 100%; height: auto; }
    .feature-icon-card .feature-icon-text {
      padding: 10px 12px;
      font-size: 12px;
      color: var(--ink-soft);
      line-height: 1.4;
    }

    .comparison-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    .comparison-table th, .comparison-table td {
      border: 1px solid var(--line);
      padding: 10px 12px;
      text-align: left;
      vertical-align: top;
    }
    .comparison-table th {
      background: var(--paper-sunken);
      font-family: var(--mono);
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--ink-soft);
    }
    .comparison-table td.row-label {
      font-weight: 600;
      background: var(--paper-sunken);
      white-space: nowrap;
    }
    .comparison-table img { width: 100px; height: 200px; object-fit: cover; border-radius: 3px; }
    .comparison-table .this-sku { background: var(--ai-soft); }

    .brand-story-text {
      font-family: var(--serif);
      font-size: 14.5px;
      line-height: 1.55;
      color: var(--ink);
    }
    .brand-tiles {
      margin-top: 14px;
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    .brand-tile {
      width: 100px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .brand-tile img {
      width: 100px;
      height: 110px;
      object-fit: cover;
      border-radius: 4px;
      border: 1px solid var(--line);
      box-shadow: var(--shadow);
    }
    .brand-tile .tile-label {
      font-size: 10px;
      color: var(--ink-faint);
      line-height: 1.3;
    }

    .footnote {
      margin-top: 40px;
      padding-top: 16px;
      border-top: 1px solid var(--line);
      font-size: 11px;
      color: var(--ink-faint);
      line-height: 1.6;
    }
    """

    HTML_TEMPLATE = """<!doctype html>
    <meta charset="utf-8" />
    <title>Title Redline</title>
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Source+Serif+4:ital,wght@0,400;0,600;1,400&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>__CSS__</style>

    <div class="app">
      <nav class="sidebar" id="sidebar">
        <div class="brand">
          <div class="brand-mark">Title <em>Redline</em></div>
          <div class="brand-sub">Original catalog copy vs. AI-optimized Amazon copy</div>
        </div>
        <div class="summary-strip" id="summaryStrip"></div>
        <div class="sku-list" id="skuList"></div>
      </nav>
      <main class="main" id="main"></main>
    </div>

    <script id="redline-data" type="application/json">__DATA__</script>
    <script>
    const DATA = JSON.parse(document.getElementById('redline-data').textContent);

    function esc(s) { return (s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

    function riskChipClass(risk) {
      if (risk === 'High') return 'chip-bad';
      if (risk === 'Medium') return 'chip-warn';
      return 'chip-good';
    }
    function coverageChipClass(pct) {
      if (pct == null) return 'chip-warn';
      if (pct >= 85) return 'chip-good';
      if (pct >= 70) return 'chip-warn';
      return 'chip-bad';
    }

    function renderSummary() {
      const n = DATA.length;
      const avgCov = Math.round(DATA.reduce((s, d) => s + (d.qa.coverage_percent || 0), 0) / n);
      const flagged = DATA.filter(d => d.candidates.some(c => c.warnings && c.warnings.length)).length;
      const noKw = DATA.filter(d => !d.keywords || d.keywords.length === 0).length;
      document.getElementById('summaryStrip').innerHTML = `
        <div class="summary-cell"><div class="summary-num">${n}</div><div class="summary-label">SKUs</div></div>
        <div class="summary-cell"><div class="summary-num">${avgCov}%</div><div class="summary-label">Avg cover</div></div>
        <div class="summary-cell"><div class="summary-num">${flagged}</div><div class="summary-label">Flagged</div></div>
      `;
    }

    function renderSidebar(activeSku) {
      const list = document.getElementById('skuList');
      list.innerHTML = '';
      DATA.forEach(d => {
        const btn = document.createElement('button');
        btn.className = 'sku-item';
        btn.setAttribute('aria-current', d.sku === activeSku ? 'true' : 'false');
        const brandChip = d.brand === 'Northwind'
          ? `<span class="chip chip-brand-tru">Northwind</span>`
          : `<span class="chip chip-brand-northwind">${esc(d.brand || 'NORTHWIND')}</span>`;
        const covPct = d.qa.coverage_percent;
        btn.innerHTML = `
          <div class="sku-item-top">
            <span class="sku-name">${esc(d.sku)}</span>
          </div>
          <span class="sku-cat">${esc(d.category || '')}</span>
          <div class="chip-row">
            ${brandChip}
            <span class="chip ${coverageChipClass(covPct)}">${covPct != null ? covPct + '%' : '—'}</span>
            <span class="chip ${riskChipClass(d.qa.seo_risk)}">${esc(d.qa.seo_risk || '—')}</span>
          </div>
        `;
        btn.addEventListener('click', () => selectSku(d.sku));
        list.appendChild(btn);
      });
    }

    function scoreRow(name, val) {
      const v = val == null ? 0 : val;
      return `
        <div class="score-row">
          <span class="score-name">${name}</span>
          <div class="score-track"><div class="score-fill" style="width:${v}%"></div></div>
          <span class="score-val">${v}</span>
        </div>`;
    }

    function renderMain(sku) {
      const d = DATA.find(x => x.sku === sku);
      const main = document.getElementById('main');

      const metaBits = [
        `<span class="meta-item">Brand <b>${esc(d.brand || '—')}</b></span>`,
        `<span class="meta-item">Item # <b>${esc(d.item_number || '—')}</b></span>`,
        `<span class="meta-item">Model # <b>${esc(d.model_number || '—')}</b></span>`,
      ];
      if (d.asin) metaBits.push(`<span class="meta-item">ASIN <a href="https://www.amazon.com/dp/${esc(d.asin)}" target="_blank" rel="noopener">${esc(d.asin)} ↗</a></span>`);

      const kwHtml = (d.keywords && d.keywords.length)
        ? `<div class="kw-strip">${d.keywords.slice(0, 6).map(k => `<span class="kw-pill"><b>${k.weekly_volume}</b>/wk “${esc(k.term)}”</span>`).join('')}</div>`
        : `<div class="kw-none">No matching real SQP keyword data for this brand/category — candidates below are attribute-driven only.</div>`;

      const competitorHtml = (d.competitor_titles && d.competitor_titles.length) ? `
        <details class="competitor-details">
          <summary>Real competitor titles referenced (${d.competitor_titles.length}, via Keepa)</summary>
          <ol class="competitor-list">
            ${d.competitor_titles.map(c => `<li><b>${esc(c.brand)}</b> — ${esc(c.title)}</li>`).join('')}
          </ol>
        </details>` : '';

      const candHtml = d.candidates.map((c, idx) => {
        const n = c.title.length;
        const over = n > 75;
        const sb = c.score_breakdown || {};
        const warnings = (c.warnings || []).map(w => `<div class="warn-box">⚠ ${esc(w)}</div>`).join('');
        return `
          <div class="cand-card">
            <span class="cand-num">Candidate ${idx + 1}</span>
            <div class="cand-title">${esc(c.title)}</div>
            ${c.item_highlights ? `<div class="highlight-line">Item Highlight: ${esc(c.item_highlights)}</div>` : ''}
            <div>
              <div class="budget-bar"><div class="budget-fill ${over ? 'over' : 'ok'}" style="width:${Math.min(100, n / 75 * 100)}%"></div></div>
              <div class="budget-caption"><span>${n} / 75 chars</span>${over ? `<span class="over-txt">over budget</span>` : ''}</div>
            </div>
            <div class="score-grid">
              ${scoreRow('Keyword', sb.weighted_keyword_value)}
              ${scoreRow('Compliance', sb.compliance_fit)}
              ${scoreRow('Readability', sb.readability_and_intent)}
              ${scoreRow('Risk', sb.risk_flags)}
            </div>
            <div class="tag-line"><b>Kept</b> ${esc((c.retained_terms || []).join(', ') || '—')}</div>
            <div class="tag-line"><b>Dropped</b> ${esc((c.dropped_terms || []).join(', ') || 'none')}</div>
            ${warnings}
          </div>`;
      }).join('');

      const origBulletsHtml = d.original_bullets.map(b => `<li>${esc(b)}</li>`).join('');
      const aiBulletsHtml = d.ai_bullets.map(b => `<li>${esc(b)}</li>`).join('');

      // 249 bytes -- Amazon's backend-search-terms field limit (BACKEND_SEARCH_TERMS_MAX_BYTES
      // in amazon_listing.py); hardcoded here the same way the 75-char title budget above is.
      const BACKEND_MAX_BYTES = 249;
      const backendBytes = d.backend_terms ? new TextEncoder().encode(d.backend_terms).length : 0;
      const backendOver = backendBytes > BACKEND_MAX_BYTES;
      const backendSourceLabel = d.backend_source === 'sqp'
        ? '<span class="chip chip-good">real SQP search volume</span>'
        : d.backend_source === 'competitor'
          ? '<span class="chip chip-warn">derived from competitor titles — lower confidence, no real search-volume data for this SKU</span>'
          : '';
      const backendHtml = d.backend_terms || (d.backend_terms_notes && d.backend_terms_notes.length) ? `
        <div class="section-label"><span class="dot ai"></span><span class="txt">Backend search terms (generated)</span></div>
        <div class="orig-card" style="border-left-color: var(--ai);">
          ${backendSourceLabel ? `<div style="margin-bottom:10px;">${backendSourceLabel}</div>` : ''}
          <div class="cand-title" style="font-family: var(--mono); font-size: 13px;">${esc(d.backend_terms) || '(none generated)'}</div>
          <div style="margin-top: 10px;">
            <div class="budget-bar"><div class="budget-fill ${backendOver ? 'over' : 'ok'}" style="width:${Math.min(100, backendBytes / BACKEND_MAX_BYTES * 100)}%"></div></div>
            <div class="budget-caption"><span>${backendBytes} / ${BACKEND_MAX_BYTES} bytes</span>${backendOver ? `<span class="over-txt">over budget</span>` : ''}</div>
          </div>
          ${d.backend_terms_notes && d.backend_terms_notes.length ? `<div class="tag-line" style="margin-top:10px;"><b>Skipped real candidate terms</b><br>${d.backend_terms_notes.map(n => esc(n)).join('<br>')}</div>` : ''}
        </div>` : '';

      // 350 chars -- APLUS_IMAGE_TEXT_MAX_CHARS in amazon_aplus_content.py; hardcoded
      // here the same way the other field budgets above are.
      const APLUS_MAX_CHARS = 350;
      const aplusLen = (d.aplus_text || '').length;
      const aplusOver = aplusLen > APLUS_MAX_CHARS;
      const aplusHtml = d.aplus_image_b64 ? `
        <div class="section-label"><span class="dot ai"></span><span class="txt">A+ Content — Standard Image and Text module</span></div>
        <div class="aplus-card">
          <img class="aplus-image" src="data:image/jpeg;base64,${d.aplus_image_b64}" alt="A+ module image" />
          <div class="aplus-body">
            <span class="aplus-spec">300×300 image · cropped from background_setting</span>
            <div class="aplus-text">${esc(d.aplus_text)}</div>
            <div>
              <div class="budget-bar"><div class="budget-fill ${aplusOver ? 'over' : 'ok'}" style="width:${Math.min(100, aplusLen / APLUS_MAX_CHARS * 100)}%"></div></div>
              <div class="budget-caption"><span>${aplusLen} / ${APLUS_MAX_CHARS} chars</span>${aplusOver ? `<span class="over-txt">over budget</span>` : ''}</div>
            </div>
            ${d.aplus_warnings && d.aplus_warnings.length ? d.aplus_warnings.map(w => `<div class="warn-box">⚠ ${esc(w)}</div>`).join('') : ''}
          </div>
        </div>` : '';

      const bannerHtml = d.banner_image_b64 ? `
        <div class="section-label"><span class="dot ai"></span><span class="txt">A+ Content — Full-width banner module</span></div>
        <div class="orig-card" style="border-left-color: var(--ai); padding: 0; overflow: hidden;">
          <img src="data:image/jpeg;base64,${d.banner_image_b64}" alt="A+ banner image" style="display:block; width:100%; height:auto;" />
        </div>
        <div class="aplus-spec" style="margin-top:6px;">970×300 · cropped from background_setting</div>` : (d.banner_skip_reason ? `
        <div class="section-label"><span class="dot ai"></span><span class="txt">A+ Content — Full-width banner module</span></div>
        <div class="warn-box">⚠ ${esc(d.banner_skip_reason)}</div>` : '');

      const descBytes = d.description ? new TextEncoder().encode(d.description).length : 0;
      const descOver = descBytes > 2000;
      const descriptionHtml = d.description ? `
        <div class="section-label"><span class="dot ai"></span><span class="txt">Product description (generated)</span></div>
        <div class="orig-card" style="border-left-color: var(--ai);">
          <div class="aplus-text">${esc(d.description).replace(/&lt;br&gt;/g, '<br>')}</div>
          <div style="margin-top: 12px;">
            <div class="budget-bar"><div class="budget-fill ${descOver ? 'over' : 'ok'}" style="width:${Math.min(100, descBytes / 2000 * 100)}%"></div></div>
            <div class="budget-caption"><span>${descBytes} / 2000 bytes</span>${descOver ? `<span class="over-txt">over budget</span>` : ''}</div>
          </div>
          ${d.description_warnings && d.description_warnings.length ? d.description_warnings.map(w => `<div class="warn-box" style="margin-top:8px;">⚠ ${esc(w)}</div>`).join('') : ''}
        </div>` : '';

      const featureGridHtml = (d.feature_grid && d.feature_grid.length) ? `
        <div class="section-label"><span class="dot ai"></span><span class="txt">A+ Content — Feature-icon grid module</span></div>
        <div class="feature-grid">
          ${d.feature_grid.map(f => `
            <div class="feature-icon-card">
              <img src="data:image/jpeg;base64,${f.image_b64}" alt="Feature detail" />
              <div class="feature-icon-text">${esc(f.text)}</div>
            </div>`).join('')}
        </div>
        <div class="aplus-spec" style="margin-top:6px;">220×220 each · cropped from the real hero photo at each feature's existing anchor point, no new generation</div>` : '';

      const comparisonHtml = d.comparison_chart ? `
        <div class="section-label"><span class="dot ai"></span><span class="txt">A+ Content — Comparison chart module</span></div>
        <table class="comparison-table">
          <thead><tr><th></th>${d.comparison_chart.products.map(p => `<th class="${p.sku === d.sku ? 'this-sku' : ''}">${esc(p.title)}</th>`).join('')}</tr></thead>
          <tbody>
            <tr><td class="row-label">Image</td>${d.comparison_chart.products.map(p => `<td class="${p.sku === d.sku ? 'this-sku' : ''}"><img src="data:image/jpeg;base64,${p.image_b64}" alt="${esc(p.sku)}" /></td>`).join('')}</tr>
            ${d.comparison_chart.rows.map(row => `
              <tr><td class="row-label">${esc(row.label)}</td>${row.values.map((v, i) => `<td class="${d.comparison_chart.products[i].sku === d.sku ? 'this-sku' : ''}">${esc(v)}</td>`).join('')}</tr>`).join('')}
          </tbody>
        </table>
        <div class="aplus-spec" style="margin-top:6px;">Highlighted column is this SKU</div>` : '';

      const BRAND_STORY_MAX_CHARS = 300;
      const brandStoryHtml = d.brand_story ? `
        <div class="section-label"><span class="dot ai"></span><span class="txt">A+ Content — Brand Story module (${esc(d.brand_story.brand_label)}, brand-wide)</span></div>
        <div class="orig-card" style="border-left-color: var(--ai);">
          <div class="warn-box" style="margin-bottom:12px;">⚠ No hero banner image (a 5:1 crop of this pipeline's square lifestyle renders was tried and confirmed unusable — every crop position failed for a different real reason). ⚠ ${esc(d.brand_story.logo_missing_note)}</div>
          <div class="brand-story-text">${esc(d.brand_story.text)}</div>
          <div class="budget-caption" style="margin-top:8px;"><span>${d.brand_story.text.length} / ${BRAND_STORY_MAX_CHARS} chars</span></div>
          ${d.brand_story.warnings && d.brand_story.warnings.length ? d.brand_story.warnings.map(w => `<div class="warn-box" style="margin-top:8px;">⚠ ${esc(w)}</div>`).join('') : ''}
          <div class="brand-tiles">
            ${d.brand_story.showcase_tiles.map(t => `
              <div class="brand-tile">
                <img src="data:image/jpeg;base64,${t.image_b64}" alt="${esc(t.title)}" />
                <span class="tile-label">${esc(t.title.slice(0, 40))}${t.title.length > 40 ? '…' : ''}</span>
              </div>`).join('')}
          </div>
        </div>` : '';

      const qa = d.qa;
      main.innerHTML = `
        <div class="sku-header">
          <div class="meta-row">${metaBits.join('')}</div>
        </div>

        <div class="section-label"><span class="dot original"></span><span class="txt">Original catalog copy</span></div>
        <div class="orig-card">
          <div class="orig-title">${esc(d.original_title)}</div>
          <ol class="orig-bullets">${origBulletsHtml}</ol>
          ${kwHtml}
          ${competitorHtml}
        </div>

        <div class="section-label"><span class="dot ai"></span><span class="txt">AI-optimized candidates</span></div>
        <div class="cand-grid">${candHtml}</div>

        <div class="section-label"><span class="dot ai"></span><span class="txt">Bullets, before / after</span></div>
        <div class="bullets-compare">
          <div class="bullets-col orig"><h4>Original</h4><ol>${origBulletsHtml}</ol></div>
          <div class="bullets-col ai"><h4>AI-generated</h4><ol>${aiBulletsHtml}</ol></div>
        </div>

        ${descriptionHtml}

        ${backendHtml}

        ${aplusHtml}

        ${bannerHtml}

        ${featureGridHtml}

        ${comparisonHtml}

        ${brandStoryHtml}

        <div class="qa-card">
          <div class="qa-top">
            <div class="qa-metric"><span class="val">${qa.coverage_percent != null ? qa.coverage_percent + '%' : '—'}</span><span class="lbl">Attribute coverage</span></div>
            <div class="qa-metric"><span class="val">${esc(qa.seo_risk || '—')}</span><span class="lbl">SEO risk</span></div>
          </div>
          <div class="qa-against">Checked against: “${esc(d.qa_against)}”</div>
          <div class="qa-rec">${esc(qa.recommendation || '')}</div>
          ${qa.missing_attributes && qa.missing_attributes.length ? `<div class="qa-missing">Missing: ${esc(qa.missing_attributes.join(', '))}</div>` : ''}
          ${qa.additional_attributes_added && qa.additional_attributes_added.length ? `<div class="qa-added">Added: ${esc(qa.additional_attributes_added.join(', '))}</div>` : ''}
        </div>

        <div class="footnote">
          "Kept"/"Dropped" below each candidate lists which real attributes from the original made it into that title. Scores and the QA coverage check are self-reported by the generation model and re-validated against amazon_listing.py's deterministic rules where applicable — treat as a starting point for review, not a verdict. The product description (where shown) is LLM-generated from real product data, re-validated against the same banned-language and byte-budget checks as everything else here. Backend search terms are rule-based, not LLM-generated — ranked either by real weekly search volume (sqp_data/) or, for the 2 SKUs with no matching SQP data, by word frequency across real competitor titles instead (labeled on each card, and treated as lower confidence since it's not real search-volume data) — word-deduplicated against every title candidate and the bullets so nothing here repeats visible content, packed greedily against Amazon's 249-byte field limit. "Skipped" terms are real, sourced candidates that didn't make it in, either because every one of their words was already covered or because they didn't fit the remaining byte budget. The A+ Content modules (where shown) now cover all 4 real module types. "Standard Image and Text" and the full-width banner are plain center-crops of the existing background_setting output (no new image generation), paired with LLM-written text re-validated the same way as titles/bullets/description. One SKU's banner is deliberately skipped (flagged inline) rather than shown with a bad crop — see amazon_aplus_content.py's prepare_banner_image for why. The feature-icon grid is plain crops of the real hero photo at each feature's already-existing anchor point (same coordinates the features overlay already uses) paired with the same real feature text already curated for the bullets — no new generation, no new LLM call. The comparison chart is scoped to a 3-way group (the two Northwind 8-inch scissors color variants plus the Northwind-branded one) with hand-authored, per-SKU row values, not index-mapped — the Northwind SKU's real features are genuinely different content/order/count from the Northwind pair's, confirmed directly, so every value shown is copied verbatim from that SKU's own real data, organized by real semantic meaning. Not a general "compare any N SKUs" framework — see CLAUDE.md for why. The Brand Story module (shown on the 5 Northwind SKUs only) is brand-wide, not per-SKU — its text is grounded only in real features shared across those 5 products (no invented company history), and its showcase tiles are real crops of each product's own hero photo. It ships with no hero banner and no logo — a 5:1 banner crop was tried and confirmed unusable against this pipeline's square source images (every crop position failed differently), and no real Northwind logo file exists in this project; both are flagged inline rather than faked. "Real competitor titles referenced" (collapsed by default) are real listings pulled via the Keepa API, structural reference only — the generation prompt explicitly instructs against copying their wording or borrowing an attribute that isn't independently true of this product.
        </div>
      `;
    }

    function selectSku(sku) {
      try { localStorage.setItem('redline-last-sku', sku); } catch (e) {}
      renderSidebar(sku);
      renderMain(sku);
      window.scrollTo({ top: 0, behavior: 'instant' });
    }

    let initial = DATA[0].sku;
    try {
      const saved = localStorage.getItem('redline-last-sku');
      if (saved && DATA.some(d => d.sku === saved)) initial = saved;
    } catch (e) {}

    renderSummary();
    selectSku(initial);
    </script>
    """

    html = HTML_TEMPLATE.replace("__CSS__", CSS).replace("__DATA__", data_json)

    with open("curated_listings/title_redline.html", "w", encoding="utf-8") as f:
        f.write(html)

    print("wrote curated_listings/title_redline.html", len(html), "bytes")


if __name__ == "__main__":
    main()
