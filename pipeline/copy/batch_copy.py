"""Write titles, bullets and descriptions for a list of SKUs in one run.

The images side has batch_runner.py; copy did not have an equivalent, so
a series of products meant one "Generate / load the listing copy" button
click each, 25 per screen. That is the friction this removes -- it is
the same two generator calls the page makes, in a loop, with a cost
estimate first and a report at the end.

Reuses app._keyword_evidence and app._competitor_bullets rather than
re-deriving the evidence, so a batch and a single product are written
from identical inputs. Nothing here is a new generation path.

Caching is the existing one: generate_listing_content and
generate_description each skip a product that already has a cached
result unless --force. So a re-run after a crash costs nothing for what
already succeeded.

  python batch_copy.py --estimate-only            # the priority list
  python batch_copy.py 24380494 B08512NSMW        # specific products
  python batch_copy.py --all --estimate-only      # whole catalog
  python batch_copy.py --file skus.txt --force

Output: curated_listings/batch_copy_<stamp>.csv, one row per product,
with the measured bullet median, both claim checks' flag counts and the
retry count -- the columns a reviewer sorts by to decide what to read
first.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import statistics
import sys
import time

# ~3 calls per product measured on real runs (the retry loop stops early
# when a failure signature repeats), plus one claim-check call. Stated
# as a range because a clean product costs one attempt and a stubborn
# one costs three.
CALLS_PER_PRODUCT = (2, 4)
COST_PER_CALL = 0.03
SECONDS_PER_CALL = 9


def _load_env(path: str = ".env") -> None:
    """A plain CLI run must see the keys. Third time in this project a
    missing key has read as a broken lookup rather than a missing key."""
    try:
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    except FileNotFoundError:
        pass


def resolve_skus(args) -> list[str]:
    from pipeline import app
    if args.all:
        return sorted(app.load_all_products())
    if args.file:
        with open(args.file) as f:
            return [l.strip() for l in f if l.strip() and not l.startswith("#")]
    if args.skus:
        return args.skus
    with open("curated_listings/priority_skus.json") as f:
        return [s["sku"] for s in json.load(f)["skus"]]


def estimate(skus: list[str], force: bool) -> dict:
    from pipeline.copy import amazon_title_generator as atg
    todo = [s for s in skus
            if force or not os.path.exists(atg._cache_path(s))]
    lo, hi = CALLS_PER_PRODUCT
    return {
        "products": len(skus), "to_write": len(todo),
        "cached": len(skus) - len(todo),
        "calls": (len(todo) * lo, len(todo) * hi),
        "cost": (len(todo) * lo * COST_PER_CALL, len(todo) * hi * COST_PER_CALL),
        "minutes": (len(todo) * lo * SECONDS_PER_CALL / 60,
                    len(todo) * hi * SECONDS_PER_CALL / 60),
    }


def run_one(sku: str, force: bool, description: bool = True, web: bool = False) -> dict:
    """One product. Returns a report row; never raises."""
    from pipeline import app
    from pipeline.copy import amazon_listing as al
    from pipeline.copy import amazon_title_generator as atg

    row = {"sku": sku, "status": "", "note": ""}
    try:
        # Same resolver the copy page uses, so a batch and a single
        # product agree about which product an ASIN refers to. It also
        # returns the canonical sku, which may differ from what was
        # typed (an ASIN resolves to the SKU that owns it).
        # Local catalog first, then a product staged from an uploaded
        # sheet (copy_sheet.stage -- the row IS the ProductHub record, so no
        # lookup and no VPN, and the only source for a product with no
        # title yet), then a live lookup.
        from pipeline.copy import copy_sheet
        products = app.load_all_products()
        staged = copy_sheet.staged_product(sku)
        srow = copy_sheet.staged_row(sku)
        if sku in products:
            hit = (sku, products[sku])
        elif srow is not None:
            from pipeline.copy import copy_enrich
            en = copy_enrich.enrich(sku, srow, use_cache=not force)
            if web:
                en = copy_enrich.add_web_research(sku, en)
            row["sources"] = "; ".join(en.get("sources") or [])
            if copy_enrich.is_dead(en.get("title", "")):
                row["status"] = "skipped"
                row["note"] = f"catalog marks it not for use: {en['title'][:80]}"
                return row
            hit = (sku, {"title": en["title"], "details": en["details"]}) \
                if en.get("title") else None
        elif staged and staged.get("title"):
            hit = (sku, staged)
        else:
            hit = app._curated_resolve(sku, products)
        if not hit:
            row["status"] = "not found"
            return row
        sku, data = hit
        # A reviewer's chosen facts and uploaded data sheets (product_facts).
        from pipeline.copy import product_facts
        data = product_facts.apply(sku, data)
        row["sku"] = sku
        row["title_in"] = data.get("title", "")[:80]
        # Competitors for a product with an Amazon listing and none on
        # file: the best sellers in its Amazon category, from Keepa.
        # Only when copy is about to be written, since it spends tokens.
        if force or not os.path.exists(atg._cache_path(sku)):
            from pipeline.providers import competitors
            msg = competitors.ensure(data.get("details") or {}, data.get("title", ""))
            if msg:
                row["competitors"] = msg
                print(f"    {msg}", flush=True)
                # New competitor ASINs: fetch their Brand Analytics terms
                # now (seconds), not at the next weekly pull.
                if msg.startswith("Keepa: ") and "best sellers" in msg:
                    from pipeline.keywords import brand_analytics
                    print(f"    {brand_analytics.refresh_if_stale()}", flush=True)
        ev = app._keyword_evidence(sku, data)
        row["keyword_source"] = ev["source"]
        row["keywords"] = len(ev.get("keywords") or [])
        cb = app._competitor_bullets(ev.get("competitor_file") or "") or None
        row["competitor_bullets"] = len(cb or [])
        row["live_bullets"] = len(al.load_live_copy(sku).get("bullets") or [])

        # A reviewer's saved edit lives in the same cache file, and a
        # rewrite replaces the file. Keep the edit: it is the reviewer's
        # copy, and copy_sheet.final_copy still prefers it.
        kept_edit = None
        if force and os.path.exists(atg._cache_path(sku)):
            try:
                with open(atg._cache_path(sku)) as f:
                    kept_edit = json.load(f).get("edited")
            except Exception:
                kept_edit = None
        res = atg.generate_listing_content(
            data, sku,
            priority_keywords=app._keyword_terms(ev) or None,
            competitor_titles=ev["competitor_titles"] or None,
            competitor_bullets=cb,
            keyword_source=ev["source"], keyword_details=ev["keywords"],
            force=force)
        if kept_edit and os.path.exists(atg._cache_path(sku)):
            with open(atg._cache_path(sku)) as f:
                cur = json.load(f)
            cur["edited"] = kept_edit
            with open(atg._cache_path(sku), "w") as f:
                json.dump(cur, f, indent=2)
            row["note"] = (row.get("note", "") + " kept the reviewer's edit").strip()
        row["cached"] = bool(res.get("cached"))
        row["attempts"] = (res.get("audit") or {}).get("attempts", "")
        bl = [len(b) for b in (res.get("bullets") or [])]
        row["bullet_median"] = int(statistics.median(bl)) if bl else 0
        row["bullet_max"] = max(bl) if bl else 0
        cands = res.get("candidates") or []
        row["candidates"] = len(cands) + len(res.get("long_candidates") or [])
        covs = [(c.get("measured") or {}).get("keyword_coverage")
                for c in cands if (c.get("measured") or {}).get("keyword_coverage") is not None]
        row["best_coverage"] = round(max(covs), 3) if covs else ""
        row["warnings"] = len(res.get("warnings") or [])

        try:
            if not description:
                raise _Skip()
            desc = atg.generate_description(
                data, sku, force=force,
                priority_keywords=app._keyword_terms(ev) or None,
                competitor_titles=ev["competitor_titles"] or None,
                competitor_bullets=cb,
                keyword_source=ev["source"], keyword_details=ev["keywords"])
            row["description_bytes"] = len((desc.get("description") or "").encode())
        except _Skip:
            pass
        except Exception as e:
            row["note"] = f"description failed: {e}"[:140]

        # The two claim checks, which are the whole reason a reviewer can
        # trust longer bullets. Numeric is free; the judgement one is a
        # real call and is what catches an invented property.
        first = (cands[0] if cands else {})
        num = al.check_claims_against_data(
            data["details"], title=first.get("title", ""),
            bullets=res.get("bullets") or [], description="")
        row["numeric_flags"] = len(num.get("unsupported") or [])
        row["numeric_detail"] = " | ".join(
            f"{u.get('number')} ({u.get('where')})" for u in num.get("unsupported") or [])[:300]
        merged = {**data, "details": al.with_live_copy(data["details"], sku)}
        claims = atg.check_claims_supported(
            merged, title=first.get("title", ""),
            item_highlights=first.get("item_highlights", "") or "",
            bullets=res.get("bullets") or [])
        ucs = claims.get("unsupported_claims") or []
        row["claim_flags"] = len(ucs)
        row["claim_high"] = sum(1 for u in ucs if u.get("severity") == "high")
        # High first, so the part that survives the cut is the part to read.
        order = {"high": 0, "medium": 1, "low": 2}
        row["claim_detail"] = " | ".join(
            f"{u.get('severity')}:{u.get('phrase')}"
            for u in sorted(ucs, key=lambda u: order.get(u.get("severity"), 3)))[:600]
        row["status"] = "ok"
    except Exception as e:
        row["status"] = "error"
        row["note"] = f"{type(e).__name__}: {e}"[:200]
    return row


class _Skip(Exception):
    pass


FIELDS = ["sku", "status", "keyword_source", "keywords", "live_bullets",
          "competitor_bullets", "competitors", "cached", "attempts", "candidates",
          "best_coverage", "bullet_median", "bullet_max", "description_bytes",
          "numeric_flags", "claim_flags", "claim_high", "warnings",
          "title_in", "sources", "claim_detail", "numeric_detail", "note"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("skus", nargs="*")
    ap.add_argument("--all", action="store_true", help="the whole catalog")
    ap.add_argument("--file", help="one SKU or ASIN per line")
    ap.add_argument("--force", action="store_true",
                    help="rewrite products that already have cached copy")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-description", action="store_true",
                    help="titles and bullets only")
    ap.add_argument("--out", help="report CSV path (default: timestamped)")
    ap.add_argument("--web", action="store_true",
                    help="search the web for product facts (~$0.25-0.30 each)")
    a = ap.parse_args(argv)

    _load_env()
    skus = resolve_skus(a)
    if a.limit:
        skus = skus[:a.limit]

    est = estimate(skus, a.force)
    print(f"{est['products']} product(s): {est['to_write']} to write, "
          f"{est['cached']} already cached")
    print(f"  {est['calls'][0]}-{est['calls'][1]} calls, "
          f"${est['cost'][0]:.2f}-${est['cost'][1]:.2f}, "
          f"{est['minutes'][0]:.0f}-{est['minutes'][1]:.0f} min "
          f"(plus one claim check per product)")
    if a.estimate_only:
        return 0
    if est["to_write"] and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set -- put it in .env. Nothing written.")
        return 2

    # Search terms exist only for products with a Northwind Amazon listing,
    # so a run of workbook products that have none does not ask Snowflake
    # (or open a sign-in page) for nothing.
    if est["to_write"]:
        from pipeline.providers import sqp_snowflake
        asins = sqp_snowflake.catalog_asins()
        listed = {s for v in asins.values() for s in v} | set(asins)
        if listed & {s.upper() if s.upper() in asins else s for s in skus}:
            print(sqp_snowflake.refresh_if_stale())
        # Matched by product type, so it serves every product in any run.
        from pipeline.keywords import ad_search_terms
        print(ad_search_terms.refresh_if_stale())
        from pipeline.keywords import brand_analytics
        print(brand_analytics.refresh_if_stale())

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = a.out or os.path.join("curated_listings", f"batch_copy_{stamp}.csv")
    os.makedirs("curated_listings", exist_ok=True)
    rows, t0 = [], time.time()
    for i, sku in enumerate(skus, 1):
        row = run_one(sku, a.force, description=not a.no_description, web=a.web)
        rows.append(row)
        print(f"[{i}/{len(skus)}] {sku:22s} {row['status']:9s} "
              f"median={row.get('bullet_median','')} "
              f"cov={row.get('best_coverage','')} "
              f"flags={row.get('claim_flags','')}"
              f"({row.get('claim_high','')} high) "
              f"{row.get('note','')}")
        # Written every product, not at the end: a run that dies at
        # product 90 must not lose the first 89.
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    ok = [r for r in rows if r["status"] == "ok"]
    flagged = [r for r in ok if r.get("claim_flags") or r.get("numeric_flags")]
    high = [r for r in ok if r.get("claim_high")]
    print(f"\n{len(ok)}/{len(rows)} written in {(time.time()-t0)/60:.1f} min")
    print(f"  {len(flagged)} with at least one claim flag, "
          f"{len(high)} with a HIGH-severity one -- read those first")
    if ok:
        meds = [r["bullet_median"] for r in ok if r.get("bullet_median")]
        if meds:
            print(f"  bullet median across the run: {int(statistics.median(meds))}")
    print(f"  report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
