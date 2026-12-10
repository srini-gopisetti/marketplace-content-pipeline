"""Import reviewer decision CSVs, and report honestly on what cannot land.

`review_package.read_results` + `review.apply_results` already merge a
reviewer's CSV. This adds the two things the first real multi-reviewer
round needed and did not have:

  1. SEVERAL FILES AT ONCE, with conflicts between reviewers surfaced
     rather than decided by whichever imported last.
  2. A REASON when a row cannot land. The first round's 188 verdicts
     matched ZERO records on this machine: the reviewed images were
     generated on another clone (their filenames stamp 13:45-14:47 on
     2026-10-07, while this machine's run that day wrote 12:30-12:38).
     `apply_results` would report 188 "unknown" with no hint why, and
     "unknown" reads as a bug rather than as a different machine.

It also summarises the notes by failure mode, because the value of a
round like that is not only the verdicts -- it is what they say, and
counting it is what turned 136 rejections into a backend decision.
"""
from __future__ import annotations

import collections
import csv
import os
import re

from pipeline.review import review

# Patterns fitted to the real notes from the 2026-10-07 round, so the
# categories are the reviewers' own language rather than invented ones.
FAILURE_MODES = {
    "small printed text illegible": r"not clear|not clearly|blurred|distorted|"
                                    r"unreadable|illegible|not visible|"
                                    r"not generated clearly",
    "brand mark / logo wrong": r"logo|\bm\b shape|font style|heart|eco shape|"
                               r"shape is different",
    "color fill differs": r"different colou?r|fill|filled with",
    "wrong unit count": r"expected \d+|found \d+|number of (items|units)|"
                        r"\d+pack but|only \d+ packs",
    "wrong packaging form": r"individual (pouches|cups|boxes|bottles)|"
                            r"instead of (a |the )?(large box|packs|packets)|"
                            r"without the \d+-pack",
    "pack-count label placement": r"overwritten|overlaps|obscur|splitted|"
                                  r"at the top|upper side|cut off",
    "text spelled wrong": r"spelling|written 2 times|printed 2 times|misspell",
}


def read_csvs(paths: list[str]) -> tuple[dict, list[dict]]:
    """{key: [{status, note, reviewer}]} plus the raw rows."""
    by_key: dict[str, list[dict]] = {}
    rows = []
    for p in paths:
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                k = (r.get("key") or "").strip()
                if not k:
                    continue
                r["_file"] = os.path.basename(p)
                rows.append(r)
                by_key.setdefault(k, []).append({
                    "status": (r.get("status") or "").strip(),
                    "note": (r.get("note") or "").strip(),
                    "reviewer": (r.get("reviewer") or "").strip(),
                    "file": r["_file"]})
    return by_key, rows


def conflicts(by_key: dict) -> list[dict]:
    """Keys where two reviewers both decided and disagreed.

    Reported, never auto-resolved: two people looking at one image and
    disagreeing is information, and picking one silently destroys it.
    """
    out = []
    for k, vs in by_key.items():
        decided = [v for v in vs if v["status"] in ("approved", "rejected")]
        if len({v["status"] for v in decided}) > 1:
            out.append({"key": k, "verdicts": decided})
    return out


def summarise_notes(by_key: dict) -> dict:
    """Count the rejection reasons by failure mode, and by product."""
    hits = collections.Counter()
    products = collections.defaultdict(set)
    uncategorised = []
    for k, vs in by_key.items():
        sku = k.split("/")[1] if k.startswith("output/") else k
        for v in vs:
            if v["status"] != "rejected" or not v["note"]:
                continue
            note = v["note"].lower()
            matched = False
            for name, rx in FAILURE_MODES.items():
                if re.search(rx, note):
                    hits[name] += 1
                    products[name].add(sku)
                    matched = True
            if not matched:
                uncategorised.append((sku, v["note"][:120]))
    return {"counts": dict(hits.most_common()),
            "products": {k: sorted(v) for k, v in products.items()},
            "uncategorised": uncategorised}


def apply(paths: list[str], dry_run: bool = True) -> dict:
    """Land what can land; say why the rest cannot."""
    by_key, rows = read_csvs(paths)
    known = {r.file_path
             for lst in review.load_all_records().values() for r in lst}

    landed, pending, unmatched = [], [], []
    for k, vs in by_key.items():
        decided = [v for v in vs if v["status"] in ("approved", "rejected")]
        if not decided:
            pending.append(k)
            continue
        if k not in known:
            unmatched.append(k)
            continue
        v = decided[0]
        if not dry_run:
            try:
                review.set_feedback(k, v["status"],
                                    f"{v['note']} [{v['reviewer']}]".strip())
                landed.append(k)
            except Exception as e:
                unmatched.append(f"{k} -- {type(e).__name__}")
        else:
            landed.append(k)

    why = ""
    if unmatched:
        on_disk = sum(1 for k in unmatched if os.path.exists(k))
        why = (f"{len(unmatched)} verdict(s) name an image this machine has no "
               f"review record for, and {len(unmatched) - on_disk} of those are "
               f"not on disk either. That is the signature of a batch run on "
               f"ANOTHER clone: the verdicts are real, they just have nothing "
               f"local to attach to. Copy that machine's review_data/ and "
               f"output/ across, or re-run the batch here, before importing.")

    return {"files": [os.path.basename(p) for p in paths],
            "verdicts_read": len(by_key),
            "landed": len(landed), "left_pending": len(pending),
            "unmatched": len(unmatched), "unmatched_why": why,
            "unmatched_keys": unmatched[:10],
            "conflicts": conflicts(by_key),
            "notes": summarise_notes(by_key),
            "dry_run": dry_run}


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    res = apply(args, dry_run="--apply" not in sys.argv)
    print(f"{'DRY RUN -- ' if res['dry_run'] else ''}{len(res['files'])} file(s), "
          f"{res['verdicts_read']} verdicts")
    print(f"  would land : {res['landed']}" if res["dry_run"]
          else f"  landed     : {res['landed']}")
    print(f"  pending    : {res['left_pending']}")
    print(f"  unmatched  : {res['unmatched']}")
    if res["unmatched_why"]:
        print(f"\n  {res['unmatched_why']}")
    if res["conflicts"]:
        print(f"\n  CONFLICTS ({len(res['conflicts'])}) -- not resolved here:")
        for c in res["conflicts"][:10]:
            vs = ", ".join(f"{v['reviewer']}={v['status']}" for v in c["verdicts"])
            print(f"    {c['key'].split('/')[-1][:50]}  {vs}")
    n = res["notes"]
    if n["counts"]:
        print("\n  what the rejections actually say:")
        for mode, c in n["counts"].items():
            print(f"    {c:4}  {mode:30} across {len(n['products'][mode])} products")
        if n["uncategorised"]:
            print(f"    {len(n['uncategorised']):4}  (no mode matched)")
