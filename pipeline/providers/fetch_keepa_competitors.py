"""
Pull real competitor TITLES and BULLETS from Keepa's Product Finder +
Product API, per category, for the SKUs already in this catalog. Real schema
confirmed via https://keepa.com/api-docs/product-finder.html and
product.html (2026-09-04) -- not guessed.

Two-step, since /query only returns ASINs, not product data:
  1. POST /query -- title keyword filter, sorted by current sales rank
     ascending (best sellers first). perPage=50 is the real minimum.
     Cost: 10 tokens + 1 per 100 ASINs returned (~10-11 tokens/category).
  2. GET /product -- batch ASIN lookup for the top N from step 1, with
     history=0 (no extra token cost, strips price-history fields we
     don't need) and no offers/buybox/stats (each of those costs extra
     tokens and isn't needed for title/brand). Cost: 1 token/ASIN.

Saves one CSV per category to competitor_data/, matching this project's
existing data-folder convention (sqp_data/, product_data/), plus the
competitor BULLETS to competitor_data/bullets/<label>.json.

The bullets come from the SAME /product response as the titles, so a
refresh costs no extra tokens -- they were simply being discarded. They
are kept in their own JSON file rather than widened into the CSV because
a bullet list does not CSV-encode legibly, and because the CSV is
already wired into the generator as the title source.

`--bullets-only` skips step 1 and reuses the ASINs already in each
CSV. That is the top-up for data fetched before bullets were captured:
it costs 1 token/ASIN instead of re-running the Product Finder, and --
more to the point -- it keeps the SAME competitors rather than whatever
the Finder ranks highest today.
"""
import csv
import json
import os
import time
import urllib.parse
import urllib.request

# Read lazily, with a real message: importing this module used to raise
# a bare KeyError on any machine without the key set, which is what a
# teammate opening a fresh copy of the project hits first.
KEEPA_KEY = os.environ.get("KEEPA_API_KEY", "")


def _require_key() -> str:
    if not KEEPA_KEY:
        raise SystemExit(
            "KEEPA_API_KEY is not set. Copy .env.example to .env and put your "
            "Keepa key in it — see SETUP.md.")
    return KEEPA_KEY
BASE = "https://api.keepa.com"
DOMAIN = 1  # amazon.com

OUT_DIR = "competitor_data"
BULLETS_DIR = os.path.join(OUT_DIR, "bullets")

# category label -> title keyword query for Keepa's Product Finder
QUERIES = {
    "scissors": "office scissors 8 inch",
    "meeting_notebook": "spiral meeting notebook",
    "letter_holder": "magazine holder",
    "wall_file_holder": "wall file holder",
    "view_binder": "view binder rings",
}
TOP_N = 15


def _get(path, params):
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req) as resp:
        import gzip
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        return json.loads(raw)


def _post(path, params, body):
    _require_key()
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/json", "Accept-Encoding": "gzip",
    })
    with urllib.request.urlopen(req) as resp:
        import gzip
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        return json.loads(raw)


def find_asins(title_query: str) -> list[str]:
    selection = {
        "title": title_query,
        "singleVariation": True,  # confirmed necessary, not just defensive
        # (2026-09-04): without this, results were dominated by one
        # product's own color/size variation ASINs repeated many times
        # ("Kuntine.B Wall File Organizer" x6 in a 15-result page),
        # crowding out genuinely different competitor products.
        "sort": [["current_SALES", "asc"]],
        "perPage": 50,
        "page": 0,
    }
    result = _post("/query", {"key": KEEPA_KEY, "domain": DOMAIN}, selection)
    print(f"    query tokensLeft={result.get('tokensLeft')} tokensConsumed={result.get('tokensConsumed')} totalResults={result.get('totalResults')}")
    return result.get("asinList", [])[:TOP_N]


# Keepa returns `images` as a list of RECORDS, not URLs:
#   {"l": "71tDXKVYOeL.jpg", "lH": 1500, "lW": 1500,
#    "m": "41ik1iRtfCL.jpg", "mH": 500, "mW": 500, "variant": "MAIN"}
# `l` is the large (typically 1500px) variant and needs Amazon's own CDN
# prefix to be fetchable. Here, in one place, because having the prefix
# written out at each call site is how one caller ended up passing the
# raw dicts to requests.get() -- which raises InvalidSchema, was caught,
# and silently reported the product as having no photos.
_IMAGE_CDN = "https://m.media-amazon.com/images/I/"


def image_urls(record: dict, size: str = "l") -> list[str]:
    """Real, fetchable photo URLs from a Keepa product record."""
    out = []
    for im in (record or {}).get("images") or []:
        if isinstance(im, dict) and im.get(size):
            out.append(_IMAGE_CDN + im[size])
        elif isinstance(im, str) and im:
            # Already a URL (or a bare filename from an older caller).
            out.append(im if im.startswith("http") else _IMAGE_CDN + im)
    return out


def fetch_products(asins: list[str]) -> list[dict]:
    if not asins:
        return []
    result = _get("/product", {
        "key": KEEPA_KEY, "domain": DOMAIN,
        "asin": ",".join(asins), "history": 0,
    })
    print(f"    product tokensLeft={result.get('tokensLeft')} tokensConsumed={result.get('tokensConsumed')}")
    return result.get("products", [])


def _asins_from_csv(label: str) -> list[str]:
    """The ASINs already on disk for this category, in their saved order."""
    path = os.path.join(OUT_DIR, f"{label}.csv")
    try:
        with open(path, newline="") as f:
            return [r["asin"] for r in csv.DictReader(f) if r.get("asin")]
    except FileNotFoundError:
        return []


def main(bullets_only: bool = False):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(BULLETS_DIR, exist_ok=True)
    for label, query in QUERIES.items():
        if bullets_only:
            asins = _asins_from_csv(label)
            print(f"[{label}] {len(asins)} ASINs already on disk")
        else:
            print(f"[{label}] query: {query!r}")
            asins = find_asins(query)
            print(f"  found {len(asins)} ASINs")
        if not asins:
            continue
        products = fetch_products(asins)
        rows = []
        for p in products:
            rows.append({
                "asin": p.get("asin", ""),
                "title": p.get("title", ""),
                "brand": p.get("brand", ""),
                "manufacturer": p.get("manufacturer", ""),
                "salesRank": p.get("salesRanks", {}) and next(iter(p.get("salesRanks", {}).values()), [None])[-1] if p.get("salesRanks") else "",
            })
        bullets = {
            "fetched": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "query": query,
            "products": [{
                "asin": p.get("asin", ""),
                "title": p.get("title", ""),
                "brand": p.get("brand", ""),
                # Keepa's own field names, confirmed against a real
                # response rather than guessed: `features` is the live
                # bullet list, `itemHighlights` the newer short field.
                "bullets": [b for b in (p.get("features") or []) if b],
                "item_highlights": p.get("itemHighlights") or "",
            } for p in products],
        }
        b_path = os.path.join(BULLETS_DIR, f"{label}.json")
        with open(b_path, "w") as f:
            json.dump(bullets, f, indent=1)
        n_with = sum(1 for x in bullets["products"] if x["bullets"])
        print(f"  wrote {b_path} ({n_with}/{len(rows)} with bullets)")

        if not bullets_only:
            out_path = os.path.join(OUT_DIR, f"{label}.csv")
            with open(out_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["asin", "title", "brand", "manufacturer", "salesRank"])
                writer.writeheader()
                writer.writerows(rows)
            print(f"  wrote {out_path} ({len(rows)} rows)")
        time.sleep(1)


def _load_env(path: str = ".env") -> None:
    """Make a plain CLI run see the key, same as app.py does on import.

    Without this the module-level KEEPA_KEY is empty on a shell that has
    not exported it, and _require_key's message is the only thing that
    stops it reading as a broken lookup.
    """
    global KEEPA_KEY
    try:
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    except FileNotFoundError:
        pass
    KEEPA_KEY = KEEPA_KEY or os.environ.get("KEEPA_API_KEY", "")


if __name__ == "__main__":
    import sys
    _load_env()
    _require_key()
    main(bullets_only="--bullets-only" in sys.argv)
