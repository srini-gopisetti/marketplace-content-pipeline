"""Turn SmartScout organic-rank rows into keyword evidence for the title/
bullet/description prompts.

WHY THIS IS AN IMPORT STEP RATHER THAN A LIVE CALL
--------------------------------------------------
SmartScout reaches this project through its MCP server, whose tools are
available to the ASSISTANT, not to app.py -- so every row flows through
the assistant's context (~15k tokens per product). That is fine for the
priority list and cannot scale to 141 products. The REST API
(POST /api/v1/search-terms/relevant-search-terms/{Asin}) would let the
app fetch directly and also carries `estimateSearches`, i.e. real
volume -- but it needs an X-Api-Key that this account cannot mint
(admin-only, 403). Until then: rows are appended to
smartscout_data/organic_ranks_raw.json a few products at a time, and
this module filters them. Same "import first, API later, one seam"
shape as sqp_import.py.

WHAT THIS DATA IS, AND WHAT IT IS NOT
-------------------------------------
get_organic_ranks returns keywords this ASIN already ranks for and its
average position. That is a RELEVANCE signal of real strength -- Amazon
itself associates the listing with the term -- and it is NOT a DEMAND
signal. There is no search volume in it. So `weekly_volume` is
deliberately absent from every row this module emits rather than filled
with a rank-derived number, which would be a fabricated figure sitting
in the same field real SQP volume occupies. Ordering is by average
rank, best first.

Measured on the first five products fetched (2026-10-13): 220 raw
terms, 60-91 for office products, 11 for a consumable, and one product
returning nothing at all -- so coverage is good but not universal.
"""
from __future__ import annotations

import json
import os
import re

RAW_PATH = os.path.join("smartscout_data", "organic_ranks_raw.json")
OUT_PATH = os.path.join("smartscout_data", "organic_keywords.json")

MAX_WORDS = 6          # beyond this a "keyword" is a pasted product title
MAX_AVG_RANK = 50.0    # below page-1-ish relevance, not worth a title slot
MAX_KEYWORDS = 40      # nothing downstream caps the prompt; see filter_rows

# Brand tokens seen in real rank rows. The list is NOT a competitor
# blacklist -- it is "words that identify a particular product line",
# ours included, and the rule below is what makes it useful: a brand
# token may only survive in a term if it also appears in THIS product's
# own data. That single test removes two different defects at once:
#
#   * a competitor's brand, which Amazon policy forbids using and which
#     this project's title prompt already bans ("westcott 8 all purpose
#     ... scissors" ranked #25 on our scissors ASIN)
#   * a SIBLING Northwind sub-brand for a DIFFERENT product, which would
#     misdescribe this one ("northwind hyken", "northwind sorina chair" and
#     "dexley" all rank on one chair ASIN; at most one of them is this
#     chair)
#
# Extend it when a new rank batch shows a brand it does not know --
# anything unknown is KEPT, so a gap here costs a stray term for a
# human to catch, never a silently dropped good one.
BRAND_TOKENS = {
    # Northwind house brands
    "northwind", "tru", "coastwide", "perk", "brighton", "provisions",
    # Northwind furniture/sub-brand lines
    "hyken", "dexley", "sorina", "kroy", "traymore", "cartwright",
    "flexfit", "worklife", "union",
    # third-party brands
    "westcott", "fellowes", "fellows", "smead", "royal", "keurig",
    "herman", "miller", "aeron", "boulies", "ezstax", "trimagic",
    "ifill", "arbuckles", "roadhouse", "powershred", "finecut",
    # added 2026-10-13 after a second rank batch: each of these was
    # KEPT by the previous list and had to be caught by eye, which is
    # the fail-open behavior this list is designed around rather than
    # a defect. "domino sugar packets" (9,273/mo) is the one that makes
    # the point -- real demand, a competitor's brand, and Amazon policy
    # forbids putting it in our title however well the ASIN ranks.
    "domino", "dominos", "equal", "gatorade", "woolsche", "sidiz",
    "hinomi", "calami", "cloudrest", "branch",  # "traymore" already listed above
    # added 2026-10-15 after the full-catalog rank fetch. 102 terms
    # across 26 tokens had been KEPT by the list above -- again the
    # fail-open behavior working as designed, not a defect, but it is
    # 102 competitor brand names that would otherwise have been handed
    # to a title generator that is told never to use one.
    "hon", "avery", "boardwalk", "marcal", "marcel", "scott", "kirkland",
    "seventh", "georgia", "pacific", "dimex", "comix", "alliance",
    "annie", "marathon", "enmotion", "vondrehle", "wausau", "prosheets",
    "arkeiliy", "rhodia", "cambridge", "condren", "taja", "reli",
    "supervalue", "noxbox", "fairfield", "cesun", "amazoncommercial",
    "nickys", "brilliant",
    # "Bankers Box" is a Fellowes registered trademark. It has largely
    # genericised as a category name, which is why it reads as harmless
    # and why it survived the earlier lists -- but Amazon's own rule is
    # a competitor's brand name, genericised or not, and this is the
    # single biggest drop in this batch (27 of 804204's 40 terms, 15 of
    # 230524's 36). Both products keep real generic demand afterwards
    # ("heavy duty file box", "file boxes with lids heavy duty",
    # "document boxes"), which is what makes the safe call affordable.
    # Worth a second look if a human decides the genericised use is
    # defensible -- it is two words to put back.
    "bankers", "banker",
}
# Each of these is also an ordinary word ("red" is a color, "hp" is a
# spec, "scale" is a verb, "amazon" is the marketplace), which is why
# they are listed apart -- but they get the SAME source-text test as
# the strong tokens, not a looser one. An earlier version required two
# of them before treating a term as brand-bearing, and that let
# "hp shredder auto feed microcut shredder" through onto a Northwind
# shredder. The source-text test is already the protection these words
# need: a genuinely red product says "red" in its own data, and a
# Northwind TECH listing that really sells HP toner says "hp" in its.
WEAK_BRAND_TOKENS = {"red", "hp", "scale", "amazon", "basics", "clear",
                     # 2026-10-15: "advantage" is Alliance Rubber's line
                     # and "joe" is Genuine Joe; both are ordinary words,
                     # so they sit here -- but see above, the test is the
                     # same one the strong tokens get.
                     "advantage", "joe"}

# A handful of non-English function words, enough to catch a foreign
# term sitting in a US rank list ("cortadora de papel").
FOREIGN_HINTS = {"de", "la", "el", "para", "con", "y", "der", "die",
                 "und", "pour", "avec", "per", "di"}


def _words(term: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", term.lower()) if w]


def _source_text(data: dict) -> str:
    """Everything this product says about itself, lowercased."""
    det = data.get("details") or {}
    # `sub_brand` matters here specifically: a Northwind product line name
    # (Dexley, Hyken, Cartwright) is exactly the kind of token the brand
    # rule tests for, and several stored titles omit it even though the
    # LIVE Amazon title carries it -- 24541932's rank data is dominated
    # by "dexley" terms and they were all being dropped as unsupported
    # until the live listing confirmed the sub-brand and it was recorded.
    parts = [str(data.get("title") or ""), str(det.get("brand") or ""),
             str(det.get("sub_brand") or ""),
             str(det.get("category") or ""), str(det.get("model_number") or ""),
             str(det.get("color") or "")]
    for f in det.get("features") or []:
        parts.append(f if isinstance(f, str) else str(f.get("text") or ""))
    return " ".join(parts).lower()


def filter_rows(rows: list[dict], data: dict,
                volumes: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(kept, dropped) -- dropped rows carry a `why`, so the UI can show
    what was removed instead of silently shrinking the list."""
    src = _source_text(data)
    src_words = set(_words(src))
    kept, dropped = [], []
    for r in rows:
        term = (r.get("term") or "").strip()
        ws = _words(term)
        why = None
        if not term or not ws:
            why = "empty"
        elif len(ws) > MAX_WORDS:
            why = f"{len(ws)} words -- reads as a pasted product title, not a search term"
        elif any(w in FOREIGN_HINTS for w in ws):
            why = "non-English term in a US rank list"
        else:
            brandish = [w for w in ws
                        if w in BRAND_TOKENS or w in WEAK_BRAND_TOKENS]
            alien = [w for w in brandish if w not in src_words]
            if alien:
                why = ("names a brand/product line this product's own data never "
                       f"mentions: {', '.join(sorted(set(alien)))}")
        try:
            avg = float(r.get("avg"))
        except (TypeError, ValueError):
            avg = None
        if why is None and (avg is None or avg > MAX_AVG_RANK):
            why = f"average rank {avg} is beyond {MAX_AVG_RANK:.0f}"
        if why:
            dropped.append({**r, "why": why})
        else:
            row = {"term": term, "avg_rank": avg,
                   "latest_rank": r.get("latest") or None}
            vol = (volumes or {}).get(term)
            if vol is not None:
                row["search_volume_monthly"] = vol
            kept.append(row)
    # Order by DEMAND where we know it, falling back to rank. Rank alone
    # is the wrong priority for a title and this data proved it: 118273
    # ranks #1.8 for "alphabetical file dividers" (399/mo) and #17.4 for
    # "file cabinet dividers" (9,925/mo) -- 25x the demand on the term we
    # rank worse for. A rank-ordered list would have put the small one
    # first. Terms with no volume on file sort after the ones that have it
    # rather than being treated as zero-demand.
    kept.sort(key=lambda k: (0 if "search_volume_monthly" in k else 1,
                             -(k.get("search_volume_monthly") or 0),
                             k["avg_rank"]))
    # Cap the list. Nothing downstream does: _build_user_prompt emits
    # EVERY term it is handed, and one real product came back with 190
    # ranked terms -- feeding those to a 75-character title prompt buries
    # the signal and bloats every call. The list is already ordered by
    # demand then rank, so this keeps the strongest and drops the tail.
    if len(kept) > MAX_KEYWORDS:
        for k in kept[MAX_KEYWORDS:]:
            dropped.append({"term": k["term"],
                            "why": f"beyond the top {MAX_KEYWORDS} by demand/rank"})
        kept = kept[:MAX_KEYWORDS]
    return kept, dropped


def build(products: dict, raw_path: str = RAW_PATH,
          out_path: str = OUT_PATH) -> dict:
    """Filter the raw file into OUT_PATH. `products` is app.load_all_products()."""
    with open(raw_path) as f:
        raw = json.load(f)
    out, report = {}, {}
    for sku, entry in (raw.get("products") or {}).items():
        data = products.get(sku) or {}
        kept, dropped = filter_rows(entry.get("rows") or [], data,
                                    raw.get("volumes") or {})
        report[sku] = {"asin": entry.get("asin"), "raw": len(entry.get("rows") or []),
                       "kept": len(kept), "dropped": dropped}
        if kept:
            out[sku] = {"asin": entry.get("asin"),
                        "fetched": raw.get("_fetched"),
                        "volume_period": raw.get("_volume_period"),
                        "keywords": kept}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    return report


def load() -> dict:
    """{sku: {"asin","fetched","keywords":[{"term","avg_rank","latest_rank"}]}}"""
    try:
        with open(OUT_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


if __name__ == "__main__":
    from pipeline import app
    rep = build(app.load_all_products())
    for sku, r in rep.items():
        print(f"{sku:16s} {r['asin']}  raw {r['raw']:3d} -> kept {r['kept']:3d}")
        seen = {}
        for d in r["dropped"]:
            seen.setdefault(d["why"].split(":")[0], []).append(d["term"])
        for why, terms in seen.items():
            print(f"    - {why} ({len(terms)}): {', '.join(terms[:3])}"
                  + (" ..." if len(terms) > 3 else ""))
