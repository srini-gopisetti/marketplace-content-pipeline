"""
Reads `brand_rules.md` -- the one place brand and compliance rules live.

Two audiences, one file. The prose goes into every image prompt so the
model is told the rules in words; the `### settings` blocks are parsed
into real values so the deterministic overlays draw in the same color
and font the file describes. Keeping both in one document is the point:
change the accent color there and both the generated images and the
drawn overlays follow, instead of drifting apart.

    from pipeline.shared.brand_rules import prompt_prefix, setting
    prompt = prompt_prefix("Northwind") + my_prompt
    color = setting("Northwind", "accent_color")

Why a file and not a constant: the rules are a business artifact, not
code. the creative team's team can edit them, they can be reviewed in a pull
request, and they are shared with the rest of the team by the same
`share_to_folder.py` push as everything else.

Honest note on "send it to OpenAI once and let it remember": the Images
API is stateless. `images.edit` takes a prompt and an image and holds
no conversation, so there is nothing to initialise once and reuse --
the rules have to accompany every call. That is what `prompt_prefix`
does, and it costs nothing extra worth measuring (a few hundred tokens
against an image generation). Conversation history for ITERATING on an
image is a separate thing, kept on our side -- see `refinements` in
review.py.
"""
from __future__ import annotations

import re
from pathlib import Path

RULES_FILE = Path(__file__).resolve().parent / "brand_rules.md"

GLOBAL_SECTION = "All brands"
COMPLIANCE_SECTION = "Amazon listing compliance"
# A brand with no section of its own inherits this one. Everything
# in this catalog is a Northwind house brand, so its styling is a
# much better default than the global rules alone.
DEFAULT_BRAND = "Northwind"

_cache: dict = {"mtime": None, "sections": {}}


def _parse() -> dict:
    """{section name: {"prose": str, "settings": {k: v}}}, re-read when
    the file changes so an edit takes effect without a restart."""
    try:
        mtime = RULES_FILE.stat().st_mtime
    except OSError:
        return {}
    if _cache["mtime"] == mtime:
        return _cache["sections"]

    sections: dict[str, dict] = {}
    name, prose, settings, in_settings = None, [], {}, False
    for raw in RULES_FILE.read_text().splitlines():
        if raw.startswith("## "):
            if name:
                sections[name] = {"prose": "\n".join(prose).strip(),
                                  "settings": settings}
            name, prose, settings, in_settings = raw[3:].strip(), [], {}, False
            continue
        if name is None:
            continue                      # preamble above the first heading
        if raw.strip().startswith("### settings"):
            in_settings = True
            continue
        if raw.startswith("###"):
            in_settings = False
            continue
        if in_settings:
            m = re.match(r"\s{2,}(\w+):\s*(.+)$", raw)
            if m:
                settings[m.group(1)] = m.group(2).strip()
            # continuation lines of a *_note are ignored on purpose:
            # notes are for humans reading the file, not for the code.
        elif raw.strip() != "---":
            prose.append(raw)
    if name:
        sections[name] = {"prose": "\n".join(prose).strip(), "settings": settings}

    _cache.update(mtime=mtime, sections=sections)
    return sections


def _match(brand: str | None) -> str | None:
    """The section for this brand, case- and punctuation-insensitively.
    `Northwind`, `Northwind` and `Northwind` all find the same one."""
    if not brand:
        return None
    want = re.sub(r"[^a-z0-9]", "", brand.lower())
    for name in _parse():
        if re.sub(r"[^a-z0-9]", "", name.lower()) == want:
            return name
    return None


def resolve_brand(brand: str | None) -> tuple[str | None, bool]:
    """(section to use, whether it was inherited).

    A brand with no section of its own inherits Northwind', rather than
    falling back to the global rules alone -- everything in this
    catalog is sold under a Northwind house brand, so Northwind' styling
    is a far better default than none. The caller is told it was
    inherited so it can say so instead of implying the brand was
    configured.
    """
    m = _match(brand)
    if m and m != GLOBAL_SECTION:
        return m, False
    fallback = _match(DEFAULT_BRAND)
    if fallback:
        return fallback, True
    return None, False


def sections_for(brand: str | None, *, compliance: bool = False) -> list[str]:
    """Which sections apply, in the order they should be stated."""
    out = [GLOBAL_SECTION]
    m, _inherited = resolve_brand(brand)
    if m and m != GLOBAL_SECTION:
        out.append(m)
    if compliance:
        out.append(COMPLIANCE_SECTION)
    return [s for s in out if s in _parse()]


def known_brands() -> list[str]:
    """Brand sections in the file, excluding the global and compliance
    ones, in the order they appear."""
    return [n for n in _parse()
            if n not in (GLOBAL_SECTION, COMPLIANCE_SECTION)]


def upsert_brand(name: str, prose: str, settings: dict | None = None) -> bool:
    """Add or replace one brand's section in brand_rules.md.

    Rewrites only that section, leaving every other line of the file --
    including anything a person has edited by hand -- exactly as it was.
    A new section is inserted before the compliance section so that one
    stays last.
    """
    name = name.strip()
    if not name:
        return False
    body = [f"## {name}", ""]
    if prose.strip():
        body += [prose.rstrip(), ""]
    if settings:
        body += ["### settings", ""]
        body += [f"    {k}: {v}" for k, v in settings.items()]
        body += [""]
    body += ["---", ""]
    block = "\n".join(body)

    text = RULES_FILE.read_text() if RULES_FILE.exists() else ""
    existing = _match(name)
    lines = text.splitlines(keepends=True)

    if existing:
        start = next(i for i, l in enumerate(lines)
                     if l.startswith("## ") and l[3:].strip() == existing)
        end = len(lines)
        for i in range(start + 1, len(lines)):
            if lines[i].startswith("## "):
                end = i
                break
        # swallow a trailing --- separator belonging to the old section
        new = lines[:start] + [block] + lines[end:]
    else:
        anchor = next((i for i, l in enumerate(lines)
                       if l.startswith("## ") and l[3:].strip() == COMPLIANCE_SECTION),
                      len(lines))
        new = lines[:anchor] + [block] + lines[anchor:]

    RULES_FILE.write_text("".join(new))
    _cache["mtime"] = None          # force a re-read
    return True


def prompt_prefix(brand: str | None, *, compliance: bool = False,
                  scene_only: bool = False) -> str:
    """The rules, as a constraint line to put in front of an image prompt.

    CAREFUL -- this text is fed to an IMAGE model, which will happily
    draw anything that looks like content. The first version emitted a
    heading ("RULES THAT OVERRIDE ANYTHING BELOW"), section titles and
    markdown bullet lists, and a real generation came back as an
    infographic OF THE RULES: a gray banner reading "RULES THAT OVERRIDE
    ANYNYTHING BELOW" above a garbled bulleted list, with the product
    shrunk into the middle. The rules have to read as constraints on how
    to draw, never as a document to reproduce.

    So: one flowing paragraph, no headings, no bullet characters, no
    section names, no "end of rules" marker -- and it ends by saying the
    picture contains none of this text.

    scene_only is for the COMPOSITE path, where the model draws only the
    background and the real product is pasted in afterwards from its own
    photograph. There, every wordmark-fidelity rule is not merely
    useless but actively harmful: the model never draws the product, yet
    the rules hand it the literal brand string.

    Measured, 2026-10-01 (mesh_letter_holder): the rule "The wordmark
    reads `Northwind` -- two words, both capitalised ... frequently
    rendered as Northwind ... any of those is a reject" was prepended to a
    background-scene prompt, and the scene came back with fabricated TRU
    RED branded props in it. A rule written to PROTECT the branding
    caused branding to be fabricated, by the same mechanism as naming
    the product line in the scene description.

    So in this mode the wordmark/reproduction clauses are dropped and
    replaced with a flat prohibition: nothing in the scene carries a
    brand at all.
    """
    parsed = _parse()
    clauses: list[str] = []
    for name in sections_for(brand, compliance=compliance):
        current = None
        for raw in parsed[name]["prose"].splitlines() + [""]:
            line = raw.strip()
            if line.startswith(("- ", "* ")):
                if current:
                    clauses.append(current)
                current = line[2:].strip()
            elif not line or line.endswith(":") or line.startswith("#"):
                if current:
                    clauses.append(current)
                current = None
            elif current is not None:
                current += " " + line        # a wrapped continuation
        if current:
            clauses.append(current)
    # Drop prose ABOUT the rules; it is never an instruction to a model.
    clauses = [c.rstrip(".").strip() for c in clauses
               if not c.lower().startswith(("these apply", "applies to",
                                            "sourced from", "northwind' own",
                                            "text and labeling"))]
    if scene_only:
        # Anything that spells out, protects or reproduces branding is
        # about pixels this path never generates -- and supplying the
        # string is what gets it painted onto props.
        drop = ("wordmark", "branding", "brand name", "logo", "re-letter",
                "restyle", "small print", "printed on the real product",
                "as photographed")
        clauses = [c for c in clauses if not any(d in c.lower() for d in drop)]
        clauses.append(
            "No object anywhere in the scene carries any brand name, wordmark, "
            "logo or readable label of any kind -- every prop is plain and "
            "unbranded")
    if not clauses:
        return ""
    seen, uniq = set(), []
    for c in clauses:
        k = c.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return ("Constraints for this picture, which override anything that "
            "follows: " + "; ".join(uniq) +
            ". These constraints describe how to draw the picture. Do not "
            "render any of this text, or any heading, list or caption, into "
            "the image itself.\n\n")


def setting(brand: str | None, key: str, default=None):
    """One machine-readable value, brand first then the global fallback."""
    parsed = _parse()
    for name in reversed(sections_for(brand)):     # most specific first
        v = parsed.get(name, {}).get("settings", {}).get(key)
        if v:
            return v
    return default


def accent_rgb(brand: str | None, default=(200, 30, 30)) -> tuple:
    """`accent_color` as an (r, g, b) tuple for PIL."""
    v = setting(brand, "accent_color")
    if isinstance(v, str):
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})", v.strip())
        if m:
            h = m.group(1)
            return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return default


def font_candidates(brand: str | None) -> list[str]:
    v = setting(brand, "font_family") or ""
    return [p.strip() for p in v.split(",") if p.strip()]


if __name__ == "__main__":       # a quick look at what the file parses to
    for name, body in _parse().items():
        print(f"## {name}\n   settings: {body['settings']}\n"
              f"   prose: {len(body['prose'])} chars")
    print("\naccent for Northwind:", accent_rgb("Northwind"))
    print("prefix for Perk, with compliance:\n")
    print(prompt_prefix("Perk", compliance=True)[:600], "…")
