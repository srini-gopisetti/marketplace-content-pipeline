"""
Pluggable product-data source.

Same role as backend.py's ImageGenBackend seam, but for product title +
details instead of image generation: keeps generate_scenes.py (and any
future batch runner) from committing to a real product-data source --
Northwind' PIM/catalog API, a DAM export, a scrape -- before that access is
confirmed. Everything downstream talks to the ProductAPI interface only;
it has no idea which real source is behind it.

Swap sources via env var:
    PRODUCT_API_BACKEND=northwind_pim   (real, verified live 2026-08-28 -- see NorthwindPIMBackend)
    PRODUCT_API_BACKEND=mock          (default -- reads product_data/<sku>.json)
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod

from pipeline.paths import REPO_ROOT


class ProductAPI(ABC):
    """Common interface every product-data source must implement."""

    @abstractmethod
    def _get_product_file(self, sku: str) -> dict:
        """
        Returns {"title": str, "details": dict} for the given sku -- the
        same shape pipeline.ProductInput's title/details already expect,
        so callers need zero changes regardless of which real source ends
        up behind this.

        Raises KeyError if the sku isn't found.
        """
        raise NotImplementedError

    def _list_products_file(self, page: int = 0, page_size: int = 50) -> tuple[list[str], bool]:
        """
        Returns (skus, has_more) for one page of the full catalog -- the
        source `batch_intake.py` will page through once a real listing
        endpoint exists. NOT abstract (no `@abstractmethod`): most
        callers only ever need `get_product` for one already-known sku,
        so a source without a real listing endpoint yet shouldn't be
        forced to implement this. Default raises; override where a real
        listing endpoint is confirmed.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no product-listing endpoint wired up."
        )


class MockProductAPI(ProductAPI):
    """
    Reads product_data/<sku>.json from local disk -- no external calls.
    Stands in for a real product-data source before that access is
    confirmed, the same role MockBackend plays for image generation in
    backend.py. Swap for a real backend later (see NorthwindPIMBackend
    below) -- zero changes needed in generate_scenes.py or anywhere else
    that calls get_product_api(), same pattern as backend.py's
    get_backend().
    """

    def __init__(self, data_dir: str = "product_data"):
        self.data_dir = data_dir

    def _get_product_file(self, sku: str) -> dict:
        path = os.path.join(self.data_dir, f"{sku}.json")
        if not os.path.exists(path):
            raise KeyError(f"no product data found for sku {sku!r} at {path}")
        with open(path) as f:
            data = json.load(f)
        if "title" not in data or "details" not in data:
            raise ValueError(f"{path} is missing 'title' and/or 'details'")
        return {"title": data["title"], "details": data["details"]}

    def _list_products_file(self, page: int = 0, page_size: int = 50) -> tuple[list[str], bool]:
        """All `product_data/<sku>.json` filenames, sorted for a stable
        order -- lets batch_intake.py be exercised end-to-end against
        this project's own existing test data before the real Bynder
        listing endpoint exists."""
        if not os.path.isdir(self.data_dir):
            return [], False
        skus = sorted(f[:-5] for f in os.listdir(self.data_dir) if f.endswith(".json"))
        start = page * page_size
        chunk = skus[start:start + page_size]
        has_more = start + page_size < len(skus)
        return chunk, has_more


class NorthwindPIMBackend(ProductAPI):
    """
    Real implementation, confirmed working 2026-08-28 -- hits
    https://producthub.internal.example/merc/app/api/products/<sku>, a real
    internal Northwind product endpoint (no auth needed from this
    environment; `sku` here is the Northwind item number, e.g. "24402451",
    same as the `item_number` field already used in product_data/*.json).
    Verified against three real SKUs already in this project (mesh
    letter holder, notebook, 7in scissors) -- the returned `skuName` and
    `bullets` matched this project's hand-typed title/features
    byte-for-byte, and the structured `itemLength`/`itemHeight`/
    `itemWidth` confirmed a dimension-axis mapping that had previously
    only been reverse-engineered from the hero photo's own pixel aspect
    ratio (see CLAUDE.md, mesh_letter_holder's "dimension-mapping bug").

    **Deliberately does NOT populate every field `product_data/*.json`
    files carry** -- several of this project's fields are CURATED,
    derived from actually looking at the hero photo, not from product
    data, and auto-filling them from this API would silently reintroduce
    bugs this project has already hit and fixed:

    - `dimensions` (the overlay dict with "height"/"length"/"width" keys)
      is NOT set here. Those keys are photo-axis selectors (whichever
      key maps to the PCA-detected principal axis becomes "height",
      regardless of the real-world dimension it represents) -- CLAUDE.md
      documents a real bug where assuming real-world labels matched
      photo axes gave a WRONG mapping. The API's real, unambiguous
      measurements are returned separately as `real_dimensions`
      (`{"length": ..., "width": ..., "height": ...}`, real inches, real
      semantic labels) for a human/caller to cross-check against the
      photo before deciding the `dimensions` dict.
    - `category` IS now set (2026-09-16, previously left blank), from
      the API's real `merchantCategory` field (confirmed present and
      populated across every real product checked -- "Scissors",
      "Notebooks", "Coffee Condiments", etc.). Real, raw category data,
      but NOT guaranteed to match this project's OWN narrower vocabulary
      ("scissors", "notebook", "letter holder", ...) used as a lookup
      key into brief.py's template dicts -- e.g. ProductHub's "Scissors"
      (capitalized) vs. this project's own "scissors" -- still worth a
      human glance/normalization before relying on it to drive a scene
      template, but it's a real, populated starting point now instead
      of an empty field needing to be filled from scratch.
    - `features` here are plain strings (the API's own `bullets`, unedited) --
      anchored features (`{"text": ..., "anchor": [x, y]}`) still need a
      human to look at the actual photo and place the anchor point, same
      as every SKU processed by hand so far.
    - `overlay_hero`, `has_depth_face`, `depth_side`, `features_secondary`
      have no equivalent in this API at all -- these come purely from
      how THIS pipeline's overlays need to be drawn on THIS product's
      specific photos.

    `images` is a list of real, full-resolution (2500x2500 via the API's
    own `wid`/`hei` query params) hosted image URLs -- primary image
    first, then any marketplace/secondary images -- for a caller to
    review and selectively download, not auto-saved anywhere (this
    project's own standing rule is to never write into `images/<sku>/`
    without a human choosing what goes there first).
    """

    BASE_URL = "https://producthub.internal.example/merc/app/api/products"

    # ------------------------------------------------------------------
    # FILE-BASED IMPLEMENTATION (replaces the live ProductHub API call so the
    # app no longer needs VPN). Public contract is unchanged: same class
    # name, same constructor (timeout kept for compatibility, now unused),
    # same get_product()/list_products() signatures and return shapes.
    # The original HTTP implementation is preserved, commented out, below.
    # ------------------------------------------------------------------
    # Override with PRODUCT_XLSX_PATH in .env; by default, look for the
    # product master spreadsheet in ./data/ next to this file.
    XLSX_PATH = os.environ.get(
        "PRODUCT_XLSX_PATH",
        os.path.join(REPO_ROOT, "data", "Grouped_Products.xlsx"),
    )

    # Only these spreadsheet columns are read (the file has 135; loading
    # all of them is much slower and needlessly memory-hungry).
    _COLUMNS = [
        "SKU", "SKU Name", "Description", "Brand Name", "True Color", "Color Family",
        "Manufacturer Part Number", "Merchant Category", "Short Description",
        "Bullet 1", "Bullet 2", "Bullet 3", "Bullet 4", "Bullet 5", "Additional Bullets",
        "Primary Image", "Amazon Primary Image", "Amazon Image 1", "Amazon Image 2",
        "Amazon Image 3", "Amazon Image 4", "Amazon Additional Images",
        "Item Length", "Item Width", "Item Height", "Item Weight",
        "Amazon ASIN", "Marketplace Item IDs",
    ]

    # Parsed once per process and shared by every instance: {sku: row dict}.
    _index: dict | None = None

    def __init__(self, timeout: float = 15.0):
        self.timeout = timeout  # used by the HTTP fallback when no spreadsheet is present

    @classmethod
    def _load_index(cls) -> dict:
        """Parse the xlsx into {sku: row} once. Reading the ~138k-row workbook
        takes about a minute, so the parsed result is also pickled next to
        this file (product_data_cache.pkl) and reused until the xlsx's
        mtime changes."""
        if cls._index is not None:
            return cls._index
        import pickle

        if not os.path.exists(cls.XLSX_PATH):
            raise FileNotFoundError(
                f"product spreadsheet not found at {cls.XLSX_PATH!r} "
                "(set PRODUCT_XLSX_PATH to override)"
            )
        mtime = os.path.getmtime(cls.XLSX_PATH)
        cache = os.path.join(REPO_ROOT, "product_data_cache.pkl")
        try:
            with open(cache, "rb") as f:
                cached = pickle.load(f)
            if cached.get("path") == cls.XLSX_PATH and cached.get("mtime") == mtime:
                cls._index = cached["rows"]
                return cls._index
        except Exception:
            pass  # missing/corrupt cache -> rebuild below

        import warnings

        import pandas as pd

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # openpyxl "no default style" noise
            df = pd.read_excel(cls.XLSX_PATH, usecols=cls._COLUMNS, dtype=str)
        rows = {}
        for rec in df.to_dict("records"):
            sku = str(rec.get("SKU") or "").strip()
            if sku and sku != "nan":
                # drop empty cells so lookups are simple truthiness checks
                rows[sku] = {k: v.strip() for k, v in rec.items()
                             if isinstance(v, str) and v.strip()}
        cls._index = rows
        try:
            with open(cache, "wb") as f:
                pickle.dump({"path": cls.XLSX_PATH, "mtime": mtime, "rows": rows}, f)
        except OSError:
            pass  # cache is an optimisation only
        return rows

    def _get_product_file(self, sku: str) -> dict:
        row = self._load_index().get(str(sku).strip())
        if row is None:
            raise KeyError(f"no product found for sku {sku!r} in {self.XLSX_PATH}")

        def _float_or_none(v):
            try:
                return float(v) if v not in (None, "") else None
            except (TypeError, ValueError):
                return None

        def _split(v):
            return [u.strip() for u in (v or "").split("|") if u.strip()]

        # Images: the API's marketplaceImages.amazonPrimary / amazonSecondary
        # map to the "Amazon *" columns, which already carry
        # ?wid=2500&hei=2500&fmt=jpeg. Same fallback as before: if there is
        # no Amazon primary, use the bare Primary Image with the size params.
        images = []
        primary = row.get("Amazon Primary Image")
        if not primary and row.get("Primary Image"):
            bare = row["Primary Image"]
            primary = bare if "?" in bare else f"{bare}?wid=2500&hei=2500&fmt=jpeg"
        if primary:
            images.append(primary)
        secondary = [row.get(f"Amazon Image {i}") for i in range(1, 5)]
        secondary += _split(row.get("Amazon Additional Images"))
        for url in secondary:
            if url and url not in images:
                images.append(url)

        real_dimensions = {
            "length": _float_or_none(row.get("Item Length")),
            "width": _float_or_none(row.get("Item Width")),
            "height": _float_or_none(row.get("Item Height")),
        }
        real_dimensions = {k: v for k, v in real_dimensions.items() if v is not None}

        brand = row.get("Brand Name", "").replace("™", "").replace("®", "").strip()

        features = [row[f"Bullet {i}"] for i in range(1, 6) if row.get(f"Bullet {i}")]
        features += _split(row.get("Additional Bullets"))

        details = {
            "brand": brand,
            "color": row.get("True Color") or row.get("Color Family") or "",
            "item_number": row.get("SKU") or str(sku).strip(),
            "model_number": row.get("Manufacturer Part Number", ""),
            "category": row.get("Merchant Category", ""),
            "features": features,
            "images": images,
        }
        if real_dimensions:
            details["real_dimensions"] = real_dimensions
        weight = _float_or_none(row.get("Item Weight"))
        if weight is not None:
            details["weight_lbs"] = weight
        if row.get("Short Description"):
            details["description"] = row["Short Description"]
        asins = _split(row.get("Amazon ASIN")) or _split(row.get("Marketplace Item IDs"))
        if asins:
            details["amazon_asins"] = asins

        title = row.get("SKU Name") or row.get("Description") or ""
        if not title:
            raise ValueError(f"sku {sku!r} has no usable title (SKU Name/Description both empty)")
        return {"title": title, "details": details}

    def _list_products_file(self, page: int = 0, page_size: int = 50) -> tuple[list[str], bool]:
        """One page of skus in spreadsheet order (previously a stub)."""
        skus = list(self._load_index())
        start = page * page_size
        return skus[start:start + page_size], start + page_size < len(skus)


    @classmethod
    def _have_spreadsheet(cls) -> bool:
        """True when the product spreadsheet is actually on disk.

        The file-based path is the preferred one -- it needs no VPN -- but
        the spreadsheet is NOT committed to this repo, so a fresh clone has
        the code and not the data. Rather than fail every lookup in that
        state, fall back to the live ProductHub HTTP call (which does need VPN)
        so the app behaves exactly as it did before. Once the spreadsheet is
        in place the fallback never runs.
        """
        return cls._index is not None or os.path.exists(cls.XLSX_PATH)

    def source(self) -> str:
        """Which backing source a lookup will actually use right now.

        Exposed so the UI can say so plainly instead of reporting "ProductHub
        unreachable" when the app is in fact reading a local file and needs
        no VPN at all.
        """
        return "spreadsheet" if self._have_spreadsheet() else "producthub_http"

    def get_product(self, sku: str) -> dict:
        if self._have_spreadsheet():
            return self._get_product_file(sku)
        return self._get_product_http(sku)

    def list_products(self, page: int = 0, page_size: int = 50) -> tuple[list[str], bool]:
        if self._have_spreadsheet():
            return self._list_products_file(page, page_size)
        return self._list_products_http(page, page_size)

    # ==================================================================
    # LIVE PRODUCTHUB HTTP IMPLEMENTATION (needs VPN).
    # The original implementation, kept LIVE rather than commented out:
    # it is the fallback used when the spreadsheet above is absent.
    # ==================================================================

    def _get_product_http(self, sku: str) -> dict:
        import requests

        resp = requests.get(f"{self.BASE_URL}/{sku}", timeout=self.timeout)
        if resp.status_code == 404:
            raise KeyError(f"no product found for sku {sku!r} via NorthwindPIMBackend")
        resp.raise_for_status()
        data = resp.json()

        attrs = data.get("attributes", {}) or {}

        # `data["primaryImage"]` is a BARE url with no size query params --
        # confirmed via a real download (2026-08-28, wall_file_holder,
        # batch_intake.py's first real end-to-end test) that fetching it
        # as-is returns a tiny, non-square default thumbnail (400x187px),
        # not a usable hero photo. `marketplaceImages.amazonPrimary` is
        # the SAME image but already carries `?wid=2500&hei=2500&fmt=
        # jpeg` (same as every `amazonSecondary` entry) -- prefer that,
        # and only fall back to manually appending the size params onto
        # the bare url if amazonPrimary is somehow missing. This bug was
        # latent (not caught by any prior manual SKU intake this
        # session) because every prior download appended those query
        # params by hand rather than trusting this list's own first
        # entry -- batch_intake.py doesn't, so it needed the real fix.
        marketplace = data.get("marketplaceImages") or {}
        images = []
        primary = marketplace.get("amazonPrimary") or data.get("primaryImage")
        if primary:
            if primary == data.get("primaryImage") and "?" not in primary:
                primary = f"{primary}?wid=2500&hei=2500&fmt=jpeg"
            images.append(primary)
        for url in (marketplace.get("amazonSecondary") or {}).values():
            if url and url not in images:
                images.append(url)

        def _float_or_none(v):
            try:
                return float(v) if v not in (None, "") else None
            except (TypeError, ValueError):
                return None

        real_dimensions = {
            "length": _float_or_none(attrs.get("itemLength")),
            "width": _float_or_none(attrs.get("itemWidth")),
            "height": _float_or_none(attrs.get("itemHeight")),
        }
        real_dimensions = {k: v for k, v in real_dimensions.items() if v is not None}

        # Real trademark symbols (TM/R) show up in ProductHub's own brandName
        # field (e.g. "Pick Me Up Provisions™") -- confirmed correct as the
        # actual brand (cross-checked against the real live Amazon listing
        # via Keepa, 2026-09-16: same "Pick Me Up Provisions" with no
        # symbol), so the symbol itself is just presentation noise, not a
        # sign the underlying brand name is wrong. Stripped here since this
        # value flows into generated prompt text/filenames/UI labels
        # throughout the app, where a stray ™ has no purpose.
        raw_brand = data.get("brandName") or attrs.get("presentationBrand") or ""
        brand = raw_brand.replace("™", "").replace("®", "").strip()

        details = {
            "brand": brand,
            "color": data.get("trueColor") or attrs.get("colorFamily") or "",
            "item_number": data.get("sku", sku),
            "model_number": data.get("manufacturerPartNumber", ""),
            "category": data.get("merchantCategory") or "",
            "features": list(attrs.get("bullets") or []),
            "images": images,
        }
        if real_dimensions:
            details["real_dimensions"] = real_dimensions
        weight = _float_or_none(attrs.get("itemWeight"))
        if weight is not None:
            details["weight_lbs"] = weight
        if attrs.get("shortDscr"):
            details["description"] = attrs["shortDscr"]
        # The real Amazon ASIN(s) this item is already linked to, if any --
        # confirmed 2026-08-31 as a genuinely populated, correct field
        # (not `attributes.amazonAsin`, which was blank on every SKU
        # checked -- the real linkage lives in this top-level list
        # instead). Cross-validated against 6 independent web-search
        # lookups from the prior session: every ASIN found by searching
        # Amazon directly matched this field exactly, including one SKU
        # (8in_scissors_pointed) a web search had wrongly concluded had
        # NO live listing -- this field corrected that. Doesn't give the
        # ASIN's actual current live content (title/bullets/images as
        # published on Amazon) -- only Northwind' own internal data for
        # that, same caveat as every other field here -- but is a much
        # more reliable way to find the ASIN than searching the web ever
        # was, and should be checked FIRST for any future sku before
        # falling back to a web search.
        asins = data.get("asins") or []
        if asins:
            details["amazon_asins"] = asins

        title = data.get("skuName") or data.get("description") or ""
        if not title:
            raise ValueError(f"sku {sku!r} returned no usable title (skuName/description both empty)")

        return {"title": title, "details": details}

    def _list_products_http(self, page: int = 0, page_size: int = 50) -> tuple[list[str], bool]:
        """
        STUB -- the Bynder team is providing a real paginated `/products`
        listing endpoint (expected the week of 2026-09-01, per the user).
        Once that's confirmed live, this should hit it directly (same
        `BASE_URL` host, likely `/merc/app/api/products?page=...` or
        similar -- confirm the real path/params/response shape against
        that endpoint once it exists, don't guess it here) and return the
        sku list from its response, same two-value shape every other
        `list_products` override already returns. Every caller
        (`batch_intake.py`) is already written against that
        `(skus, has_more)` shape, so wiring the real endpoint in only
        means changing the body of this one method -- no caller changes.
        """
        raise NotImplementedError(
            "NorthwindPIMBackend.list_products is a stub -- the Bynder /products "
            "listing endpoint isn't wired up yet. Use MockProductAPI.list_products "
            "(reads product_data/*.json) to test batch_intake.py until then, or "
            "pass an explicit sku list to batch_intake.py directly."
        )


# Northwind' Scene7 server caches each rendition (format + size) on its own,
# and some cached renditions are a ~400px version of the photo padded into
# the 2500px frame. Measured 2026-11-04: the shredder 24565987 is 311px as
# jpeg and png but 1932px as png-alpha; the laminator 24588926 is the
# reverse (2429px jpeg, 387px png-alpha); 2612127's jpeg was 300px one
# hour and 1881px the next. the platform lead's multipack references were the small
# ones, and a reviewer rejected those products for invented packaging text,
# logos and buttons. So when the product comes back small, ask for the
# other renditions and keep the largest.
_SCENE7_ALT = ("fmt=png-alpha", "fmt=png")
SMALL_PRODUCT = 0.5          # of the frame's longer side


def product_span(img) -> float:
    """The product's longer side as a share of the frame, on white."""
    import numpy as np
    a = np.asarray(img.convert("L"))
    ys, xs = np.where(a < 237)
    if not len(xs):
        return 0.0
    return max(np.ptp(xs), np.ptp(ys)) / max(a.shape)


def fetch_photo(url: str, timeout: float = 60.0) -> bytes:
    """A product photo as JPEG bytes, at the largest rendition Scene7 has.

    Raises on a failed download, like requests would."""
    import io

    import requests
    from PIL import Image

    def get(u):
        r = requests.get(u, timeout=timeout)
        r.raise_for_status()
        im = Image.open(io.BytesIO(r.content))
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            bg.alpha_composite(im)
            im = bg
        return im.convert("RGB"), r.content

    img, raw = get(url)
    if "/s7/is/image/" not in url or product_span(img) >= SMALL_PRODUCT:
        return raw
    best, span = img, product_span(img)
    base = url.split("?")[0] + "?wid=2500&hei=2500&"
    for alt in _SCENE7_ALT:
        try:
            im, _ = get(base + alt)
        except Exception:
            continue
        s = product_span(im)
        if s > span:
            best, span = im, s
    if best is img:
        return raw
    buf = io.BytesIO()
    best.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def get_product_api(name: str | None = None) -> ProductAPI:
    """Factory -- the one line callers use; everything about which real
    source is behind it lives in env vars / this file."""
    name = (name or os.environ.get("PRODUCT_API_BACKEND", "mock")).lower()
    if name == "mock":
        return MockProductAPI()
    if name == "northwind_pim":
        return NorthwindPIMBackend()
    raise ValueError(f"Unknown product API backend: {name!r}. Expected mock or northwind_pim.")
