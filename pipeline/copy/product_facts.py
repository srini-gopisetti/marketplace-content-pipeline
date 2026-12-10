"""Product facts a reviewer chooses, from the web and from data sheets.

Asked for 2026-10-26, after a web search for SKU 24544094 (UVBrite Go
bottle) found real specs that disagreed between sources -- stainless
steel vs aluminum, micro-USB vs USB-C, 50 vs 60 cycles. Feeding all of
that to the copy generator would let it pick a side silently. So:

1. `research()` gathers candidate values PER ATTRIBUTE, each with the
   pages or files it came from. Sources: the open web (opt-in, it costs
   ~25 cents), any data sheet the reviewer uploads, and the product's
   matched Amazon listing. Values that disagree stay separate.
2. A reviewer picks one value per attribute, or leaves it out
   (`save_selection`).
3. `apply()` puts the picks into the product as `reviewer_facts`, plus
   the data sheet text, before anything is generated or checked. The
   prompt treats them as the most authoritative source, and the claim
   checks count them as real source.

Everything for one product lives in curated_listings/product_facts/<sku>.json.
Unconfirmed web facts never reach the generator once a reviewer has
saved a selection.
"""
from __future__ import annotations

import datetime
import io
import json
import os
import re
from pathlib import Path

from pipeline.paths import REPO_ROOT
from pipeline.shared import claude_call

ROOT = REPO_ROOT
DIR = ROOT / "curated_listings" / "product_facts"

OMIT = "__omit__"
SHEET_CHARS = 15000          # per data sheet, stored
PROMPT_SHEET_CHARS = 6000    # per data sheet, sent to the copy generator
COST_WEB = 0.25
COST_SHEET_ONLY = 0.03


def path(sku: str) -> Path:
    return DIR / f"{sku}.json"


def load(sku: str) -> dict:
    try:
        return json.loads(path(sku).read_text())
    except Exception:
        return {}


def save(sku: str, obj: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    path(sku).write_text(json.dumps(obj, indent=1))


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


# ------------------------------------------------------------ data sheets

def _text_from_image(data: bytes, mime: str) -> str:
    import base64

    import anthropic
    c = anthropic.Anthropic(timeout=120.0, max_retries=2)
    r = claude_call.create(c, 
        model=os.environ.get("RESEARCH_MODEL", "claude-sonnet-5-5"), max_tokens=3000,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": mime,
                                         "data": base64.b64encode(data).decode()}},
            {"type": "text", "text": "Transcribe every word and number on this "
             "product data sheet or packaging, keeping labels next to their "
             "values. Output the text only, no commentary."}]}])
    return "".join(getattr(x, "text", "") for x in r.content)


def read_datasheet(name: str, data: bytes) -> str:
    """Plain text from an uploaded file. Raises ValueError if unreadable."""
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        import pdfplumber
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            parts = []
            for page in pdf.pages[:20]:
                parts.append(page.extract_text() or "")
                for t in page.extract_tables() or []:
                    parts.extend(" | ".join(str(c or "") for c in row) for row in t)
        text = "\n".join(parts)
    elif ext in (".xlsx", ".xls", ".csv"):
        import pandas as pd
        if ext == ".csv":
            frames = {"sheet": pd.read_csv(io.BytesIO(data), dtype=str)}
        else:
            frames = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=str)
        text = "\n\n".join(f"[{n}]\n" + df.fillna("").to_csv(index=False)
                           for n, df in frames.items())
    elif ext in (".png", ".jpg", ".jpeg", ".webp"):
        mime = {"jpg": "image/jpeg"}.get(ext[1:], f"image/{ext[1:]}")
        text = _text_from_image(data, mime)
    else:   # .txt, .md, .html, anything text-like
        text = data.decode("utf-8", errors="replace")
        if ext in (".html", ".htm") or "<html" in text[:500].lower():
            text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
            text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    if len(text) < 20:
        raise ValueError("no readable text found in that file")
    return text[:SHEET_CHARS]


def add_datasheet(sku: str, name: str, data: bytes) -> dict:
    text = read_datasheet(name, data)
    f = load(sku)
    sheets = [s for s in f.get("datasheets", []) if s.get("name") != name]
    sheets.append({"name": name, "text": text, "added": _now()})
    f["datasheets"] = sheets
    save(sku, f)
    return f


def remove_datasheet(sku: str, name: str) -> None:
    f = load(sku)
    f["datasheets"] = [s for s in f.get("datasheets", []) if s.get("name") != name]
    save(sku, f)


# --------------------------------------------------------------- research

_PROMPT = """You are collecting product facts for a reviewer to confirm.

THE PRODUCT
{about}

SOURCES YOU ALREADY HAVE
{known}

{task}

Return ONLY JSON:
{{"matched": true|false,
  "match_basis": "UPC" | "model" | "name, size, color and count" | "none",
  "attributes": [
    {{"name": "Material",
      "conflict": true|false,
      "values": [{{"value": "stainless steel",
                   "sources": [{{"label": "eBay listing", "url": "https://..."}}]}}]}}
  ],
  "notes": "anything the reviewer should know, e.g. a UPC that differs"}}

Rules:
- Only facts stated about THIS exact product (same UPC or model, or the
  same size, color and count). Nothing about the category in general.
- Group by attribute (Material, Capacity, Dimensions, Weight, Charging,
  Battery, Included items, Warranty, Color, Features, Compatibility ...).
  Use one short attribute name; put each distinct claim under the right one.
- When sources agree, list one value with every source that states it.
- Several values under one attribute can ALL be true (an included bottle
  AND an included cable; several features). List each separately.
- Set "conflict": true ONLY when the values cannot all be true at once:
  different numbers for the same thing (50 vs 60 cycles, 1 lb vs 1.2 lb),
  different materials, different ports, different model numbers.
  Otherwise "conflict": false.
- Every value needs at least one source. For a web page give its URL. For
  a data sheet or the Amazon listing use the label shown above, with url "".
- Keep each value short and factual (a phrase, not a sentence of marketing).
- Write the JSON compactly, without indentation. Give at most 3 sources per
  value (the most specific first) and at most 20 attributes.
- If nothing matches this product, return matched false and no attributes.
"""


def _about(product: dict) -> str:
    d = product.get("details") or {}
    rows = [("Name", product.get("title")), ("Internal name", d.get("internal_name")),
            ("Brand", d.get("brand")), ("Category", d.get("category")),
            ("Model / part number", d.get("model_number")), ("UPC", d.get("upc")),
            ("Color", d.get("color"))]
    return "\n".join(f"{k}: {v}" for k, v in rows if v)


def _known(product: dict, sheets: list[dict]) -> str:
    d = product.get("details") or {}
    out = []
    if d.get("amazon_match_title"):
        lab = f"Amazon listing {d.get('amazon_match_asin', '')}".strip()
        out.append(f"[{lab}] (matched by {d.get('amazon_match_relation', 'unknown')})")
        out.append("  " + d["amazon_match_title"])
        out += ["  - " + b for b in d.get("amazon_match_bullets") or []]
    for s in sheets:
        out.append(f"[Data sheet: {s['name']}] (uploaded by the reviewer)")
        out.append(s["text"][:PROMPT_SHEET_CHARS])
    return "\n".join(out) or "(none)"


_UNITS = {"lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
          "oz": "oz", "ounce": "oz", "ounces": "oz", "ml": "ml", "l": "l",
          "in": "in", "inch": "in", "inches": "in", '"': "in", "cm": "cm", "mm": "mm",
          "ft": "ft", "feet": "ft", "hour": "h", "hours": "h", "hr": "h", "hrs": "h",
          "minute": "min", "minutes": "min", "second": "s", "seconds": "s",
          "cycle": "cycle", "cycles": "cycle", "mah": "mah", "w": "w", "watt": "w",
          "watts": "w", "v": "v", "volt": "v", "volts": "v", "year": "yr",
          "years": "yr", "day": "d", "days": "d", "sheets": "sheet", "count": "count",
          "pack": "pack", "gal": "gal", "gallon": "gal", "gallons": "gal"}
_TOKEN = re.compile(r'\d+(?:\.\d+)?|[a-z]+|"', re.I)


def _measures(text: str) -> dict:
    """{unit: {numbers}} stated in a value, e.g. "1.2 pounds" -> {"lb": {1.2}}.
    The unit may follow the number by up to two words ("60 disinfection
    cycles", "18.6 fluid ounces")."""
    toks = _TOKEN.findall((text or "").lower())
    out: dict = {}
    for i, t in enumerate(toks):
        if not t[0].isdigit():
            continue
        for u in toks[i + 1:i + 4]:
            if u[0].isdigit():
                break
            unit = _UNITS.get(u)
            if unit:
                out.setdefault(unit, set()).add(float(t))
                break
    return out


def numeric_conflict(values: list[str]) -> bool:
    """True when two values give different numbers for the same unit
    (1.2 lb vs 1 lb, 50 vs 60 cycles). Measured, so it does not depend on
    the model remembering to flag it."""
    seen: dict = {}
    for v in values:
        for unit, nums in _measures(v).items():
            if unit in seen and seen[unit] != nums:
                return True
            seen.setdefault(unit, nums)
    return False


def research(sku: str, product: dict, *, web: bool = True, max_searches: int = 4) -> dict:
    """Candidate values per attribute, each with its sources. Saved."""
    import anthropic
    f = load(sku)
    sheets = f.get("datasheets") or []
    task = ("Search the web by UPC and model number first, then by brand and "
            "name, and read the most specific pages (the brand's own page, "
            "then retailers). Combine what you find with the sources above."
            if web else
            "Do NOT search. Extract facts only from the sources above.")
    msg = _PROMPT.format(about=_about(product), known=_known(product, sheets), task=task)
    c = anthropic.Anthropic(timeout=240.0, max_retries=2)
    kw = {}
    if web:
        kw["tools"] = [{"type": "web_search_20250305", "name": "web_search",
                        "max_uses": max_searches}]
    r = claude_call.create(c, model=os.environ.get("RESEARCH_MODEL", "claude-sonnet-5-5"),
                          max_tokens=16000, messages=[{"role": "user", "content": msg}], **kw)
    txt = "".join(getattr(x, "text", "") for x in r.content if x.type == "text")
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except Exception:
        out = None
    if out is None or (r.stop_reason == "max_tokens" and not out):
        # A cut-off reply must not read as "nothing found for this product".
        raise ValueError("the reply was cut off before it finished "
                         f"(stop reason: {r.stop_reason}); try again")
    attrs = []
    for a in out.get("attributes") or []:
        if not isinstance(a, dict) or not a.get("name"):
            continue
        vals = []
        for v in a.get("values") or []:
            if not isinstance(v, dict) or not str(v.get("value", "")).strip():
                continue
            srcs = [s for s in v.get("sources") or []
                    if isinstance(s, dict) and (s.get("url") or s.get("label"))]
            if srcs:
                vals.append({"value": str(v["value"]).strip(), "sources": srcs})
        if vals:
            attrs.append({"name": str(a["name"]).strip(), "values": vals,
                          "conflict": len(vals) > 1 and (
                              bool(a.get("conflict"))
                              or numeric_conflict([v["value"] for v in vals]))})
    res = {"matched": bool(out.get("matched")) and bool(attrs),
           "match_basis": out.get("match_basis", ""), "notes": out.get("notes", ""),
           "attributes": attrs, "web": web, "at": _now()}
    f["research"] = res
    save(sku, f)
    return res


# ---------------------------------------------------------- the decision

def save_selection(sku: str, selected: dict, reviewer: str = "") -> None:
    """`selected` maps attribute name -> the list of values the reviewer
    ticked (empty list = leave the attribute out)."""
    f = load(sku)
    f["selected"] = selected
    f["reviewer"] = reviewer
    f["saved_at"] = _now()
    save(sku, f)


def confirmed_facts(f: dict) -> list[dict]:
    """[{attribute, value, sources}] for the values a reviewer picked."""
    sel = f.get("selected") or {}
    out = []
    for a in (f.get("research") or {}).get("attributes") or []:
        pick = sel.get(a["name"]) or []
        if isinstance(pick, str):          # older single-choice saves
            pick = [] if pick == OMIT else [pick]
        for v in a["values"]:
            if v["value"] in pick:
                out.append({"attribute": a["name"], "value": v["value"],
                            "sources": v["sources"]})
    # A value the reviewer typed in by hand (not in the research).
    for name, val in (f.get("typed") or {}).items():
        if str(val).strip():
            out.append({"attribute": name, "value": str(val).strip(),
                        "sources": [{"label": "entered by the reviewer", "url": ""}]})
    return out


def changed_at(sku: str) -> float:
    """When the facts that reach the generator last changed (mtime), or 0."""
    p = path(sku)
    f = load(sku)
    if not (f.get("saved_at") or f.get("datasheets")):
        return 0.0
    return p.stat().st_mtime if p.exists() else 0.0


def apply(sku: str, product: dict) -> dict:
    """The product with the reviewer's facts and data sheets merged in.
    Returns a NEW dict; the input is not modified."""
    f = load(sku)
    if not f:
        return product
    d = dict(product.get("details") or {})
    facts = confirmed_facts(f)
    if f.get("saved_at"):
        d["reviewer_facts"] = facts
        # The reviewer has judged the web results; the raw, unconfirmed
        # list must not reach the generator alongside their choice.
        d.pop("web_facts", None)
    sheets = f.get("datasheets") or []
    if sheets:
        d["datasheets"] = [{"name": s["name"], "text": s["text"]} for s in sheets]
    return {**product, "details": d}
