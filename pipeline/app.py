"""
Ops-team UI for the ASIN Lifestyle Image Pipeline.

Wraps the pipeline's safe, low-risk parts -- read-only status,
deterministic overlay regeneration, and prompt building for both
Multipack and Background & In-Use. This app does NOT call any image-
generation API itself: every AI image in this pipeline (background
scene, in-use, multipack hero) is built as a prompt here, run manually
by a person in Copilot/ChatGPT/Databricks/whatever with the real
product photo attached, then uploaded back in -- staged to output/
<sku>/candidates/ and logged to the Review Queue, never auto-promoted
over an already-finalized image. Curated Content and the Review
Queue's AI first-pass review DO make real API calls (Anthropic), since
those are text/vision judgment calls rather than image generation.

Run with: streamlit run app.py
"""
from __future__ import annotations

import base64
import collections
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

from pipeline.copy import amazon_listing, amazon_title_generator, product_facts
from pipeline.images import ai_validate, batch_runner, multipack_composite, openai_backend, overlays
from pipeline.images.multipack import (
    build_bundle_multipack_prompt,
    build_multipack_prompt,
    detect_unit_pack_size,
    suggest_representative_count,
    suggest_small_pack_threshold,
)
from pipeline.images.validate import validate_hero_image
from pipeline.paths import REPO_ROOT
from pipeline.providers.product_api import NorthwindPIMBackend
from pipeline.review import review, review_package
from pipeline.shared import claude_call
from pipeline.shared.brief import build_scene_brief

ROOT = REPO_ROOT


def _load_env_file(path: Path) -> None:
    # No dotenv dependency in this codebase -- match the existing
    # convention (plain os.environ reads) used throughout backend.py
    # and the one-off scripts, so REPLICATE_API_TOKEN/ANTHROPIC_API_KEY
    # are available no matter how `streamlit run` was launched.
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_env_file(ROOT / ".env")
PRODUCT_DATA_DIR = ROOT / "product_data"
OUTPUT_DIR = ROOT / "output"
# Zips built for reviewers. On disk rather than in session memory: see
# _export_zip. Gitignored.
REVIEW_ZIP_DIR = ROOT / "review_zips"

EXPECTED_IMAGES = [
    "1_hero_unopened", "2_hero_opened", "3_background_setting",
    "4_dimensions", "5_features", "6_in_use", "7_scale_comparison",
]

st.set_page_config(page_title="Content Pipeline", layout="wide")

# File-folder styled tabs (raised, rounded top corners, active tab flush with
# the content panel) instead of Streamlit's default flat underline indicator.
# NOTE: written blind -- this environment can't render/screenshot a live
# browser, so this is a best-effort first pass based on Streamlit's known
# tab DOM structure (data-baseweb attributes), not something visually
# confirmed here. Check it live and tell me what to adjust.
st.markdown("""
<style>
/* Streamlit's default top padding on the main block container leaves a
   large empty gap between the header bar (Deploy menu) and the page
   title. Trimmed so the title sits close to the top.

   The testid here was `stAppViewBlockContainer` for three rounds, which
   Streamlit 1.50 does NOT emit -- confirmed by grepping the shipped
   frontend bundle, where the real one is `stMainBlockContainer` (and it
   carries the `block-container` class too). So half of every rule was
   dead and failed silently, which is exactly why two separate attempts
   at closing the gap under the status line changed nothing. */
.block-container, div[data-testid="stMainBlockContainer"] {
    /* 4rem, and the number is taken from Streamlit's own theme rather
       than picked by eye: `sizes.headerHeight` is 3.75rem, so anything
       below that puts the top of the page UNDERNEATH the fixed toolbar
       and it gets clipped -- which is exactly what 2rem did here. The
       default is 6rem, so this still removes 2rem of dead space, which
       was the point; it just stops short of the header instead of
       sliding under it. */
    padding-top: 4rem;
}
/* An st.markdown that contains only a <style> block still occupies a
   slot in the vertical flex layout, so each one adds the container's
   gap to the page for nothing. This page injects two. `:has()` is in
   every current browser and a miss is harmless -- the gap comes back,
   nothing else changes. */
[data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > style) {
    display: none;
}
div[data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 1px solid rgba(128, 128, 128, 0.3);
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"] {
    background-color: rgba(128, 128, 128, 0.10);
    border: 1px solid rgba(128, 128, 128, 0.3);
    border-bottom: 1px solid rgba(128, 128, 128, 0.3);
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
    margin-bottom: -1px;
}
div[data-baseweb="tab-list"] button[aria-selected="true"] {
    background-color: rgba(128, 128, 128, 0.02);
    border-color: rgba(128, 128, 128, 0.3);
    border-bottom-color: rgba(128, 128, 128, 0.02);
    font-weight: 600;
}
div[data-baseweb="tab-highlight"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_all_products() -> dict[str, dict]:
    products = {}
    for path in sorted(PRODUCT_DATA_DIR.glob("*.json")):
        with open(path) as f:
            products[path.stem] = json.load(f)
    return products


def _update_product_details(sku: str, updates: dict) -> None:
    """
    Merges `updates` into product_data/<sku>.json's "details" dict and
    writes it back. Used by the inline dimension/feature-anchor curation
    UI on the Dimensions/Features/Scale page -- a product onboarded via
    the live ProductHub lookup (or any product with no dimensions dict /
    anchored features yet) can be fixed right here, by a human looking
    at the actual photo, instead of needing a developer to hand-edit the
    JSON file.
    """
    path = PRODUCT_DATA_DIR / f"{sku}.json"
    if path.exists():
        data = json.loads(path.read_text())
    else:
        # A batch can record images for a product that was resolved live
        # and never written to product_data. Curating it is exactly the
        # moment it becomes worth keeping, so create it from whatever
        # real data the lookup returns rather than refusing to save.
        live = _fetch_live_any(sku) or {}
        data = {"title": live.get("title", sku), "details": live.get("details", {})}
        path.parent.mkdir(parents=True, exist_ok=True)
    data.setdefault("details", {}).update(updates)
    path.write_text(json.dumps(data, indent=2))
    load_all_products.clear()


def output_dir_for(sku: str) -> Path:
    return OUTPUT_DIR / sku


def find_output_image(sku: str, stem: str) -> Path | None:
    d = output_dir_for(sku)
    for ext in (".png", ".jpg", ".jpeg"):
        p = d / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def has_hero_photo(sku: str) -> bool:
    return find_output_image(sku, "1_hero_unopened") is not None


def _clear_all_caches() -> None:
    """Drops every cached lookup AND the per-session UI state (open
    panels, previous selections, generated-but-unsaved previews). Saved
    files and the Review Queue are untouched -- those live on disk."""
    st.cache_data.clear()
    for k in list(st.session_state.keys()):
        if k != _BOOT_KEY:
            del st.session_state[k]


# Streamlit's caches live in the server process, so a real restart
# already drops them -- but a browser tab reconnecting to the restarted
# server keeps sending its old WIDGET state, which is what makes panels
# and selections look like they survived from the previous session.
# Stamping the process start time and comparing per session clears that
# once, on the first render after any restart.
# MUST be stable across reruns and different across restarts. An initial
# version used `time.time()` at module level, which looks right but is
# badly wrong: Streamlit re-executes this whole script on EVERY
# interaction, so the id changed each rerun and wiped session state
# continuously -- every widget reset itself the moment you touched it.
# Caught by a real interaction test (a radio refusing to hold its value),
# not by inspection. The process id is the correct handle: constant for
# the life of the server, new after any restart.
_BOOT_KEY = "_boot_id"
_BOOT_ID = str(os.getpid())


def _reset_stale_session() -> None:
    if st.session_state.get(_BOOT_KEY) != _BOOT_ID:
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.session_state[_BOOT_KEY] = _BOOT_ID


@st.cache_data(show_spinner=False, ttl=120)
def _system_status() -> dict[str, tuple[bool, str]]:
    """
    Real reachability of each external system this app depends on, as
    {name: (ok, detail)}. Added 2026-09-18 -- previously a dropped VPN or
    an unset key surfaced only as "product not found", which is a
    materially different (and misleading) thing to tell someone.

    Each check is the cheapest real call that proves the system answers:
    product data reports the local spreadsheet when one is present (no call
    at all, and no VPN needed) and otherwise gets a GET against a
    known-good ProductHub item, Keepa gets its
    free /token endpoint (no product tokens spent), and the two LLM keys
    are presence checks only -- deliberately NOT live calls, since those
    cost real money and would be charged on every page load.

    Cached for 2 minutes: long enough not to re-probe on every rerun,
    short enough that reconnecting a VPN shows up quickly.
    """
    status: dict[str, tuple[bool, str]] = {}

    # Product data comes from a local spreadsheet when one is present (no
    # VPN needed) and from the live ProductHub API otherwise -- so probing
    # ProductHub unconditionally would report "unreachable (VPN?)" on a machine
    # that is in fact working perfectly from a file. Ask which source is
    # really in use before deciding what to report.
    try:
        from pipeline.providers.product_api import NorthwindPIMBackend

        if NorthwindPIMBackend._have_spreadsheet():
            status["ProductHub (Northwind product data)"] = (
                True, "local spreadsheet — no VPN needed"
            )
        else:
            r = requests.get(
                "https://producthub.internal.example/merc/app/api/products/24380494", timeout=6
            )
            status["ProductHub (Northwind product data)"] = (
                (True, "live API — connected") if r.status_code == 200
                else (False, f"live API responded {r.status_code}")
            )
    except Exception as e:
        status["ProductHub (Northwind product data)"] = (False, f"unreachable — {type(e).__name__} (VPN?)")

    if not os.environ.get("KEEPA_API_KEY"):
        status["Keepa (Amazon/ASIN lookup)"] = (False, "no KEEPA_API_KEY set")
    else:
        try:
            r = requests.get(
                "https://api.keepa.com/token",
                params={"key": os.environ["KEEPA_API_KEY"]}, timeout=6,
            )
            left = (r.json() or {}).get("tokensLeft")
            status["Keepa (Amazon/ASIN lookup)"] = (
                (True, f"connected · {left} tokens left") if r.status_code == 200
                else (False, f"responded {r.status_code}")
            )
        except Exception as e:
            status["Keepa (Amazon/ASIN lookup)"] = (False, f"unreachable — {type(e).__name__}")

    status["OpenAI (image generation)"] = (
        (True, "key set") if os.environ.get("OPENAI_API_KEY") else (False, "no OPENAI_API_KEY set")
    )
    status["Anthropic (AI review, text)"] = (
        (True, "key set") if os.environ.get("ANTHROPIC_API_KEY") else (False, "no ANTHROPIC_API_KEY set")
    )
    return status


def _lookup_unavailable_reason(value: str) -> str | None:
    """
    If the system actually NEEDED to resolve `value` is down, returns a
    plain explanation; otherwise None (meaning a not-found really does
    mean not-found).

    Real bug this fixes (2026-09-21): `_any_lookup_available()` asked
    only "is ANY lookup up?", so with ProductHub down but Keepa up it
    returned True -- and a Northwind item number that failed purely
    because ProductHub was unreachable got reported as "no product found
    with that item number". Confirmed live: item 24330082 reported as
    not found while ProductHub was returning connection errors for EVERY
    sku, including ones that had resolved minutes earlier. The
    identifier type decides which system matters: a numeric Northwind
    item number needs ProductHub, an ASIN needs Keepa.
    """
    status = _system_status()
    producthub_ok = status.get("ProductHub (Northwind product data)", (False, ""))[0]
    keepa_ok = status.get("Keepa (Amazon/ASIN lookup)", (False, ""))[0]
    v = str(value).strip()
    is_asin = _looks_like_asin(v) and not v.isdigit()

    if is_asin and not keepa_ok:
        return (
            f"Keepa (used to look up Amazon ASINs) isn't reachable right now — "
            f"{status.get('Keepa (Amazon/ASIN lookup)', (False, 'unknown'))[1]}."
        )
    if not is_asin and not producthub_ok:
        return (
            "ProductHub (Northwind product data) isn't reachable right now — this usually means "
            "the VPN isn't connected. Northwind item numbers can't be looked up until it is."
        )
    return None


def _render_system_status() -> None:
    """Startup banner: compact when everything's up, explicit when not.
    Rendered in a right-aligned column at the very top so it sits on the
    same line as Streamlit's own Deploy control rather than pushing the
    page title down."""
    if _reviewer_mode():
        # Deliberately does NOT call _system_status(): a reviewer uses no
        # external system, so probing would cost a 6s timeout each for
        # ProductHub and Keepa on a machine with no VPN and then report four
        # failures that mean nothing to them. State what is true instead.
        with st.container(key="sys_status_bar"):
            _hdr, _ = st.columns([8, 10])
            with _hdr:
                with st.popover("✅ Ready to review"):
                    st.caption("✅ **Images and records** — loaded from this folder")
                    st.caption("✅ **No VPN needed** — nothing here calls out to a network")
                    st.caption("✅ **Nothing here spends money**")
                    st.divider()
                    st.caption(
                        "Reviewer mode is on. To use the full tool instead, "
                        "unset REVIEWER_ONLY and restart.")
        return

    status = _system_status()
    down = {k: v for k, v in status.items() if not v[0]}
    if not down:
        # Lifted up onto Streamlit's own header row (the Deploy line) via
        # CSS on a marker class -- Streamlit has no API to add elements to
        # that toolbar, so this positions our own element over it instead.
        # NOTE written blind: this environment can't render a browser, so
        # the offsets are a best-effort first pass against Streamlit's
        # known header height. Say the word if it sits wrong.
        # Positioned via `st.container(key=...)`, which stamps a real
        # `st-key-<key>` class onto the container's own DOM node. An
        # earlier attempt used a marker div plus an adjacent-sibling
        # selector and simply never matched -- Streamlit nests elements
        # inside vertical-block wrappers, so the popover was never the
        # sibling that selector assumed. This hook is Streamlit's own and
        # doesn't depend on guessing the DOM shape.
        #
        # LEFT-aligned on the header line, deliberately, not right next
        # to Deploy: Streamlit puts its own transient controls (the
        # Rerun / Always-rerun prompt, the Stop button while a script is
        # running) immediately to the LEFT of Deploy, so anything parked
        # there would be overlapped exactly when those appear. The left
        # edge of the same line is always free.
        st.markdown("""
        <style>
        /* Pulled up onto the Deploy line, as asked, but by an amount
           that CANNOT clip -- which is what the earlier -3.6rem did.
           The arithmetic, against Streamlit's own theme constants
           rather than values picked by eye:

             container padding-top .. 4rem      (set above)
             this margin-top ........ -2.6rem
             -> this row's top ...... 1.4rem    comfortably > 0
             -> its bottom .......... ~2.9rem   inside the 3.75rem band
             + the block gap ........ ~1rem
             -> the title starts .... just below the band

           It stays in normal document flow so the left edge still lines
           up with the page title (position:fixed would sit in the band
           without affecting flow, but would then collide with
           Streamlit's own Rerun/Stop controls, which is the one thing
           this was explicitly asked not to do -- those appear to the
           LEFT of Deploy, and this row is left-aligned). The z-index
           puts it over the fixed toolbar rather than under it. */
        .st-key-sys_status_bar {
            margin-top: -2.6rem;
            margin-bottom: 0;
            width: auto;
            z-index: 999990;
            position: relative;
        }
        /* Streamlit's h1 carries a generous top padding of its own, and
           the popover's column block has a min-height -- together that
           left a visible band of nothing between the status line and
           the page title.

           TWO real reasons the previous versions of these rules did
           nothing at all, both found by grepping the shipped frontend
           bundle rather than guessing again:
             * the container testid was `stAppViewBlockContainer`, which
               1.50 does not emit -- it is `stMainBlockContainer`;
             * a title with a `help=` tooltip (Review's does) is wrapped
               in `stHeadingWithActionElements`, NOT `stHeading`, so even
               a correct container selector would have missed exactly the
               page this was reported against.
           Both are covered now, and nothing here pulls any more -- the
           gap is closed by removing padding, which cannot push content
           off-screen the way a negative margin can. */
        .st-key-sys_status_bar [data-testid="stHorizontalBlock"] { min-height: 0; }
        div[data-testid="stMainBlockContainer"] [data-testid="stHeading"],
        div[data-testid="stMainBlockContainer"] [data-testid="stHeadingWithActionElements"] {
            /* Zero, not negative. Once the selectors above were corrected
               these rules started applying for the first time, and the
               -1.1rem they carried pulled the title up under the header.
               The space between this and the status row is now closed by
               removing the h1's own padding and the empty style blocks'
               flex gap, neither of which can push anything off-screen. */
            margin-top: 0;
        }
        div[data-testid="stMainBlockContainer"] [data-testid="stHeading"] h1,
        div[data-testid="stMainBlockContainer"] [data-testid="stHeadingWithActionElements"] h1 {
            padding-top: 0;
            padding-bottom: 0.4rem;
        }
        .st-key-sys_status_bar [data-testid="stPopover"] button {
            padding: 0.1rem 0.6rem;
            font-size: 0.78rem;
            min-height: 0;
            border-radius: 0.5rem;
        }
        </style>
        """, unsafe_allow_html=True)
        with st.container(key="sys_status_bar"):
            # Wider first column: at [3, 3, 12] the label wrapped onto a
            # second line, which made the header two rows tall.
            _hdr, _brand, _ = st.columns([6, 4, 8])
            with _brand:
                _brand_rules_menu()
            with _hdr:
              with st.popover("✅ All systems online"):
                  for name, (_ok, detail) in status.items():
                      st.caption(f"✅ **{name}** — {detail}")
                  st.divider()
                  st.checkbox(
                      "Reviewer only — hide Redo, curation and the cut-out control",
                      value=_reviewer_mode(), key=REVIEWER_MODE_KEY,
                      help=(
                          "For reviewers with no VPN. Those three controls are the "
                          "only things in Review that reach the network or spend "
                          "money, so hiding them makes this screen safe to hand "
                          "over. Approve, Reject, feedback, filters, the AI verdict "
                          "and the Excel export all still work."))
                  st.checkbox(
                      "Check AI-made images automatically when saved",
                      value=_auto_ai_check_on(), key=AUTO_AI_CHECK_KEY,
                      help=(
                          "Runs the deeper AI check once per image you SAVE (not on every "
                          "generate) — the whole-image review plus the zoomed pass that "
                          "proof-reads printed text, so two small API calls. Images this "
                          "tool draws itself are skipped; they're computed, not generated."
                      ),
                  )
                  if st.button("Clear cache & refresh", key="sys_clear_cache"):
                      _clear_all_caches()
                      st.rerun()
        return
    st.warning(
        "⚠️ **Some systems aren't available right now.** Anything that depends on them "
        "will fail or come back empty — that's a connection problem, not missing products."
    )
    with st.expander("What's affected", expanded=True):
        for name, (ok, detail) in status.items():
            st.caption(f"{'✅' if ok else '❌'} **{name}** — {detail}")
        if not status.get("ProductHub (Northwind product data)", (True, ""))[0]:
            st.caption("→ ProductHub down usually means the VPN isn't connected.")


AUTO_AI_CHECK_KEY = "auto_ai_check"


def _auto_ai_check_on() -> bool:
    return bool(st.session_state.get(AUTO_AI_CHECK_KEY, True))


def _auto_ai_check(review_key: str, image_type: str, img, reference_path,
                   product_title: str, source: str, file_path: str) -> None:
    """
    Runs the deeper check automatically when an AI-produced image is
    SAVED -- not when it's generated.

    Save is the right trigger and generate is the wrong one. Saving is
    already a deliberate act on a result worth keeping, so the cost is
    bounded at one check per kept image; generating is the fast,
    throwaway loop where people regenerate repeatedly, and checking
    every attempt would multiply both the spend and the wait for images
    that get discarded seconds later.

    Deliberately skipped for `deterministic` images (the computed
    overlays and the exact composite). Those are drawn from real pixels
    and real product data by this tool's own code -- there is no model
    that could have invented or misread anything, so a paid check on
    them buys nothing.
    """
    if source == "deterministic" or not _auto_ai_check_on():
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return
    try:
        with st.spinner("Running the automatic AI check…"):
            result = _run_full_check(
                reference_path, img, review_key, image_type, product_title, source,
            )
        review.set_ai_review(review_key, file_path, result)
        st.markdown("**Automatic AI check**")
        _render_ai_result(result, has_reference=bool(reference_path))
    except Exception as e:
        # Never let a check failure cost someone the save they just made.
        hint = _credit_hint(e)
        if hint:
            st.warning(hint)
        else:
            st.caption(f"(Automatic AI check couldn't run: {e})")


def _credit_hint(exc: Exception) -> str | None:
    """Turns a provider's out-of-credit 400 into something actionable.

    Worth special-casing because it is indistinguishable from a real
    failure in the logs otherwise, and because the two providers bill
    separately -- a run can die on the validation balance while image
    generation still has plenty of credit, which is exactly what
    happened on a real 122-product run."""
    text = str(exc).lower()
    if "credit balance is too low" in text or "billing" in text:
        return ("The **Anthropic** account (used for checking images) is out of credit — "
                "top it up at console.anthropic.com. This is separate from the OpenAI "
                "credit used to generate images.")
    if "insufficient_quota" in text or "exceeded your current quota" in text:
        return ("The **OpenAI** account (used to generate images) is out of credit — "
                "top it up at platform.openai.com. This is separate from the Anthropic "
                "credit used to check them.")
    return None


def _warn_if_missing_env(var_name: str, used_for: str) -> bool:
    """
    Shows a clear, plain-language banner (not a raw exception later) if a
    required API key isn't set up -- called both up front on a page (so
    someone without a key knows immediately, before filling out a form)
    and again right before the actual paid/API call as a real guard, not
    just a warning. Returns True if the key IS present.
    """
    if os.environ.get(var_name):
        return True
    st.error(
        f"No {var_name} found — {used_for} won't work until a real API key is "
        f"set up. Ask whoever set up this tool for you for one, or see the "
        f".env.example file if you're setting this up yourself."
    )
    return False


def _validate_uploaded_image(image: Image.Image) -> list[str]:
    """
    Cheap, deterministic, zero-cost sanity checks on an uploaded image --
    catches obvious mistakes (wrong file, a tiny screenshot/icon, oddly
    cropped proportions), not a substitute for a human actually looking
    at it, and NOT the same as ai_validate.py's deeper AI review (which
    costs a real API call and has its own documented limits -- reliable
    for count/fabrication, confirmed unreliable for small printed text).
    These checks never block the upload, only warn -- same "flag, don't
    block" pattern used elsewhere in this app (e.g. banned-language
    checks). Returns a list of warning strings, empty if nothing looks off.
    """
    warnings = []
    w, h = image.size
    if w < 400 or h < 400:
        warnings.append(f"This image is only {w}x{h}px — unusually small for a generated scene. Double-check this is the right file.")
    aspect = w / h if h else 0
    if aspect < 0.5 or aspect > 2.0:
        warnings.append(f"This image's proportions ({w}x{h}) look unusual for a product scene — double-check this is the right file.")
    return warnings


def _as_copilot_prompt(title: str, scene_description: str) -> str:
    """
    brief.py's background_prompt/usage_prompt strings are pure scene
    description, written for a direct image-generation API call (the
    `prompt` parameter IS the whole input there, no framing needed).
    Confirmed via a real Copilot test that pasting that raw text into a
    chat assistant instead gets read as "help me refine this prompt,"
    not "generate this image now" -- Copilot responded with a rewritten
    prompt + a suggested negative prompt instead of ever generating
    anything. multipack.py's prompts never had this problem because
    they already open with an explicit "Create an e-commerce PDP hero
    image of..." instruction. Adds that same kind of imperative framing
    here, WITHOUT changing brief.py's own strings (still used as-is by
    the direct-API path) -- this wrapping happens only at the point a
    prompt is about to be shown for a human to paste into a chat tool.
    """
    return (
        f"Create a photorealistic e-commerce lifestyle photo of {title}, "
        f"utilizing the attached photo as the real product reference. {scene_description}"
    )


def _as_copilot_usage_prompt(title: str, scene_description: str) -> str:
    """
    Same imperative wrapping as _as_copilot_prompt, but for the in-use
    image specifically -- confirmed via a real generated pair that the
    background and in-use images otherwise come out looking almost
    identical (same passive "product sitting in a nice scene" framing
    for both). This project's own established "passive framing beats
    active gesture" lesson (see CLAUDE.md) was validated against the
    OLD segment-and-composite pipeline, which pastes the real product's
    fixed-pose pixels into a scene and genuinely cannot depict a new
    action -- that limitation doesn't apply here, since Copilot/GPT-
    image-1 generates the whole image itself rather than compositing
    fixed pixels, and has already shown it can handle a real product
    convincingly in a new pose. Explicitly asks for the product ACTIVELY
    being used, layered on top of (not replacing) the real scene
    description underneath, which still carries whatever category-
    specific context brief.py already curated (props, setting, etc.).

    Deliberately does NOT hard-code example actions (an earlier version
    said "if it's a stapler, show it stapling... if it's scissors,
    show it cutting...") -- this pipeline is meant to generalize across
    a real, varied catalog, and two hardcoded examples would either be
    irrelevant noise for most products or bias the model toward
    stapler/scissors-like actions even when they don't fit. Trusts the
    model to look at the actual attached photo + real title and infer
    the product's own genuine use -- the same real capability already
    confirmed elsewhere in this project (e.g. correctly inferring an
    office-desk setting for this exact stapler with no explicit
    instruction to do so).
    """
    return (
        f"Create a photorealistic e-commerce lifestyle photo of {title} actively being used for its "
        f"real, intended purpose right now. Look at the actual product in the attached photo and its "
        f"real name, then show it genuinely in use, mid-action, doing the specific job this exact "
        f"product is designed for -- not just sitting or resting in a scene. This must look clearly "
        f"different from a plain background/setting shot -- show real use in progress. Utilizing the "
        f"attached photo as the real product reference. {scene_description}"
    )


def _show_reference_photo(path: Path, key: str) -> None:
    """
    Shows the real hero photo to attach in Copilot/ChatGPT/etc., plus an
    explicit Download button -- relying on "right-click and save" to get
    the file onto your computer isn't obvious to everyone and isn't
    consistent across browsers, so this gives a real, visible way to do
    it instead.
    """
    st.image(str(path), caption="Attach this real photo", width=240)
    st.download_button(
        "⬇ Download this photo", data=path.read_bytes(), file_name=path.name,
        mime=f"image/{path.suffix.lstrip('.').replace('jpg', 'jpeg')}", key=f"dl_{key}",
    )


def _prompt_and_upload_section(
    key_prefix: str, review_key: str, step_num: int, label: str, image_type: str, base_prompt: str,
    *, reference_image_path: Path | None = None, product_title: str = "", no_reference_reason: str | None = None,
    reference_location: str | None = None,
) -> None:
    """
    Shared "run this prompt externally, then upload what you got back"
    pair of steps -- used by both the Multipack page and Background &
    In-Use. Never writes to the real output/<sku>/{stem}.png-style slot
    -- results always land in output/<sku>/candidates/ and get logged
    via review.py, same as everything else in this app.

    Also offers a real, optional third path when a reference photo is
    available: generating directly via the OpenAI Images API
    (openai_backend.py), added 2026-09-16 as a stopgap while the user's
    own Copilot/Designer enterprise API access is stuck in procurement
    -- confirmed with the business stakeholder as acceptable for this
    prototype. Shown alongside, not instead of, the copy/paste flow --
    someone without an OpenAI key (or who'd rather use Copilot/ChatGPT
    directly) still has the exact same manual path as before. A real
    cost estimate and an explicit confirmation checkbox are required
    before the button is even clickable, matching this app's standing
    "never spend real money silently" rule.

    reference_image_path, when given, offers the deeper AI check
    (ai_validate.py) right here instead of only in the Review Queue --
    real API cost and its known reliability gap (branding/text) are
    both stated plainly next to the button, never hidden.

    no_reference_reason: shown instead of the generic "no reference
    photo" fallback when reference_image_path is None -- lets a caller
    that knows WHY (e.g. "a real photo is one click away, you just
    haven't onboarded it yet" vs. "nothing findable anywhere") say so
    specifically, rather than every no-photo case reading the same way.
    """
    st.markdown(f"**Copy this prompt** into Copilot/ChatGPT/Databricks/your tool of choice, "
                f"with the {label.lower()} photo attached.")
    addendum = review.feedback_as_prompt_addendum(review_key, image_type)
    full_prompt = base_prompt + addendum
    if addendum:
        st.caption("⚠ Feedback from an earlier review has been added to this prompt automatically "
                   "(it doesn't change the template itself, just this one run).")
    st.code(full_prompt, language=None)

    if reference_image_path and reference_image_path.exists():
        if reference_location:
            # The photo AND its download already sit somewhere above on
            # this page (Multipack's Step 2; the product header on the
            # merged Generate page) -- not repeated here, just named and
            # pointed at so it's unambiguous which file to attach.
            st.caption(
                f"Attach the reference photo: `{reference_image_path.name}` "
                f"(shown {reference_location}, with a download button)."
            )
        else:
            # Background & In-Use has no separate reference step, so the
            # photo and its download belong here -- this is the only
            # place they'd otherwise appear at all.
            st.caption(f"Attach this photo: `{reference_image_path.name}`")
            _show_reference_photo(
                reference_image_path, f"{key_prefix}_pu_{review_key}_{image_type}",
            )

    st.markdown("**Then upload what you got back:**")
    up = st.file_uploader(
        f"Upload the {label.lower()} image", type=["png", "jpg", "jpeg"],
        key=f"{key_prefix}_upload_{review_key}_{image_type}",
    )
    if up is not None:
        try:
            img = Image.open(up).convert("RGB")
        except Exception as e:
            st.error(f"Couldn't read that as an image ({e}) — try uploading again.")
            return

        for w in _validate_uploaded_image(img):
            st.warning(f"⚠ {w}")

        candidates_dir = output_dir_for(review_key) / "candidates"
        candidates_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = candidates_dir / f"{image_type}_manual_{ts}.png"
        img.save(out_path)
        review.record_generation(
            review_key, image_type=image_type, source="manual_upload",
            prompt_text=full_prompt, file_path=str(out_path.relative_to(ROOT)),
        )
        st.success("Saved for review — check the Review Queue tab.")
        _ensure_in_catalog(review_key)
        st.image(str(out_path), width=300)
        _auto_ai_check(
            review_key, image_type, img, reference_image_path, product_title,
            "manual_upload", str(out_path.relative_to(ROOT)),
        )

        has_reference = bool(reference_image_path and reference_image_path.exists())
        if has_reference:
            st.caption(_deep_check_blurb(image_type))
        else:
            # No local reference photo -- still offer a real, honestly-
            # SCOPED check rather than none at all (confirmed via direct
            # user feedback that a missing button here read as broken).
            # Unit count and fabrication are genuinely judgeable from the
            # generated image alone; branding/color fidelity checks are
            # skipped (need a real photo to compare against), stated
            # plainly so this doesn't look like the full check.
            st.caption(
                (no_reference_reason + " ") if no_reference_reason else ""
            )
            st.caption(
                "A REDUCED check is still available: unit count and fabrication only (no "
                "branding/color check, since there's no local reference photo to compare "
                "against). **Costs a small real API call.**"
            )
        deep_key = f"{key_prefix}_deepcheck_{review_key}_{image_type}"
        if st.button("Run deeper AI check", key=f"{deep_key}_btn"):
            if _warn_if_missing_env("ANTHROPIC_API_KEY", "running the deeper AI check"):
                with st.spinner("Calling Claude…"):
                    try:
                        ai_result = _run_full_check(
                            reference_image_path if has_reference else None, img,
                            review_key, image_type, product_title,
                        )
                        review.set_ai_review(review_key, str(out_path.relative_to(ROOT)), ai_result)
                        _render_ai_result(ai_result, has_reference=has_reference)
                        st.caption("Full result also saved to the Review Queue.")
                    except Exception as e:
                        st.error(f"AI review failed: {e}")


def _run_full_check(reference_path, img, review_key: str, image_type: str,
                    product_title: str, r_source: str | None = None) -> dict:
    """The whole deeper check: the normal whole-image review, plus a
    second ZOOMED pass that proof-reads the product's printed text.

    The second pass exists because the first provably can't do it. A
    real hero photo edited to read "Stapies" instead of "Northwind" -- in
    the product's own large red wordmark, with the correct photo
    supplied as reference -- passed the whole-image check as "proper
    Northwind branding", identically to the unedited control. The SAME
    pair, handed over as zoomed crops with an explicit "read it letter
    by letter and state both readings" instruction, was caught exactly:
    "reference reads 'Northwind', generated reads 'Stapies'. The fourth
    letter is incorrect". Zoom and a forced read-aloud, not a different
    model.

    Costs one extra API call, and only runs when there's a real
    reference photo to compare against -- there's nothing to proof-read
    text against without one.
    """
    result = ai_validate.review_image(
        Image.open(reference_path) if reference_path else None, img,
        product_title=product_title or review_key,
        expected_count=(lambda m: int(m.group(1)) if m else None)(
            re.search(r"(\d+)pack", image_type)
        ),
        extra_checks=ai_validate.checks_for_image_type(image_type),
        expected_facts=_expected_facts_for(review_key, image_type),
    )
    # The zoomed pass is 66% of the validation bill, so it runs where it
    # can actually find something: only when the product's pixels were
    # regenerated (a drawn overlay pastes the real photo unchanged, so
    # there is no mangled text to find) and only when the whole-image
    # check hasn't already failed.
    drawn = (r_source or "") == "deterministic"
    already_failed = result.get("overall_passed") is False
    if reference_path and not drawn and not already_failed:
        try:
            facts = _expected_facts_for(review_key, image_type) or {}
            brand = next(
                (v for k, v in facts.items() if k.startswith("brand name")), None
            )
            result["branding_zoom"] = ai_validate.review_branding_zoom(
                Image.open(reference_path), img,
                product_title=product_title or review_key, expected_brand=brand,
            )
        except Exception as e:
            result["branding_zoom"] = {"error": str(e)}
    return result



def _local_time(iso: str) -> str:
    """A stored timestamp in the reader's own timezone.

    `created_at` is written UTC-aware on purpose -- it has to be
    comparable across machines and across a batch running in another
    process -- but showing raw UTC means the times never match the
    clock on the laptop looking at them.
    """
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone().strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(iso)[:16].replace("T", " ")


def _ai_verdict(ar: dict) -> tuple[bool | None, list[str]]:
    """(passed?, the specific reasons it didn't). Pulled out so the
    headline can lead with WHY, rather than making someone infer it from
    a list of ticks and crosses -- reported directly as "I'm not seeing
    a reason why it failed", and fair: the reasons were all on screen,
    just never stated as the verdict."""
    reasons: list[str] = []
    if ar.get("unit_count_correct") is False:
        reasons.append(f"wrong number of units (found {ar.get('unit_count_detected')})")
    for label, key in (("missing", "missing_values"), ("wrong", "incorrect_values"),
                       ("fabricated content", "fabrication_issues")):
        for v in (ar.get(key) or []):
            reasons.append(f"{label}: {v}")
    if ar.get("arrows_correct") is False and ar.get("arrow_notes"):
        reasons.append(f"arrows: {ar['arrow_notes']}")
    if ar.get("label_text_legible") is False:
        reasons.append(f"overlay text not legible: {ar.get('label_text_notes') or ''}".strip())
    if ar.get("color_material_correct") is False:
        reasons.append("color or material doesn't match the real photo")

    # The zoomed text pass FLAGS, it does not fail -- it reads printed
    # text well when the text is genuinely garbled, and false-positives
    # on clean stylised wordmarks often enough that failing on it cost
    # paid retries of correct images (see batch_runner.passed). Its
    # findings are still listed, after the real reasons and marked as
    # worth a look rather than a verdict.
    passed = not reasons and ar.get("overall_passed") is not False
    bz = ar.get("branding_zoom")
    if isinstance(bz, dict) and not bz.get("error"):
        for v in (bz.get("incorrect_values") or []):
            reasons.append(f"worth checking by eye \u2014 printed text: {v}")
        if bz.get("font_matches_reference") is False:
            reasons.append("worth checking by eye \u2014 lettering style "
                           "doesn't match the real photo")
    return passed, reasons


# Stable CATEGORIES for a failure, as opposed to _ai_verdict's prose.
# Measured on the real queue (2026-10-05, 816 failing records): 64%
# are printed text, and 433 of them have exactly one cause -- so the
# queue groups cleanly, and 1,100 undifferentiated items become seven
# buckets a person can judge a class at a time.
REASON_TAGS = [
    "printed text wrong",
    "missing expected value",
    "arrows wrong",
    "fabricated content",
    "overlay text illegible",
    "wrong unit count",
    "color/material wrong",
]


def _ai_reason_tags(ar: dict) -> set[str]:
    """Which CLASSES of problem this record has.

    Derived from the same fields as _ai_verdict so the two cannot
    disagree about whether something failed -- anything with reasons
    but no recognised class still gets one, rather than vanishing from
    a filter that claims to cover the queue.
    """
    t: set[str] = set()
    if ar.get("unit_count_correct") is False:
        t.add("wrong unit count")
    if ar.get("missing_values"):
        t.add("missing expected value")
    if ar.get("incorrect_values"):
        t.add("printed text wrong")
    if ar.get("fabrication_issues"):
        t.add("fabricated content")
    if ar.get("arrows_correct") is False and ar.get("arrow_notes"):
        t.add("arrows wrong")
    if ar.get("label_text_legible") is False:
        t.add("overlay text illegible")
    if ar.get("color_material_correct") is False:
        t.add("color/material wrong")
    bz = ar.get("branding_zoom")
    if isinstance(bz, dict) and not bz.get("error"):
        if bz.get("incorrect_values") or bz.get("font_matches_reference") is False:
            t.add("printed text wrong")
    if not t:
        ok, reasons = _ai_verdict(ar)
        # Also catches a record that failed with no itemised reason
        # (overall_passed False and nothing else set). Without this the
        # filter silently held 23 fewer rows than the count that links
        # to it, which is the kind of quiet disagreement this project
        # has been bitten by before.
        if reasons or ok is False:
            t.add("other")
    return t


def _render_ai_result(ar: dict, *, has_reference: bool = True) -> None:
    """One place that renders an ai_validate result, so all three spots
    that show one (upload tab, OpenAI tab, Review Queue) stay in step.

    Only reports on what the check actually judged: a field left null
    means "not applicable to this image type", and printing a ✅ for it
    would be a fabricated pass. Older records predate the structured
    fields entirely and simply have none of them -- .get() handles that
    without special-casing.
    """
    ok, reasons = _ai_verdict(ar)
    if ok:
        st.success("**Passed the automatic check.** Still worth your own look — fine "
                   "print and small logos are where it's weakest.")
    else:
        st.error("**Did not pass** — " + ("; ".join(reasons[:4]) if reasons
                                          else "see the details below."))
        if len(reasons) > 4:
            with st.expander(f"{len(reasons) - 4} more"):
                for x in reasons[4:]:
                    st.write("• " + x)

    # Everything past the verdict is the per-check breakdown. It is the
    # evidence behind the line above, not a second verdict, so it opens
    # closed: a reviewer reads pass/fail and the reason, and goes
    # looking at the individual checks only when that is not enough.
    bz = ar.get("branding_zoom")
    _has_detail = any((
        ar.get("unit_count_correct") is not None,
        ar.get("expected_values_present") is not None,
        ar.get("missing_values"), ar.get("incorrect_values"),
        ar.get("arrows_correct") is not None,
        ar.get("label_text_legible") is not None,
        ar.get("fabrication_issues"),
        ar.get("color_material_correct") is False,
        isinstance(bz, dict),
        bz is None and (ar.get("branding_legible") is not None
                        or ar.get("branding_notes")),
        not has_reference,
        ar.get("summary"),
    ))
    if not _has_detail:
        return

    # No enclosing expander at any of this function's four call sites --
    # checked with an AST pass, because nesting one raises.
    with st.expander("What the check looked at"):
        if ar.get("unit_count_correct") is not None:
            icon = "✅" if ar["unit_count_correct"] else "❌"
            st.write(f"{icon} Unit count: detected {ar.get('unit_count_detected')}")

        missing = ar.get("missing_values") or []
        incorrect = ar.get("incorrect_values") or []
        if ar.get("expected_values_present") is not None or missing or incorrect:
            if not missing and not incorrect:
                st.write("✅ All expected values present and correct")
            if missing:
                st.write("❌ Missing from the image: " + "; ".join(str(m) for m in missing))
            if incorrect:
                st.write("❌ Wrong value: " + "; ".join(str(i) for i in incorrect))

        if ar.get("arrows_correct") is not None:
            icon = "✅" if ar["arrows_correct"] else "❌"
            note = ar.get("arrow_notes") or ""
            st.write(f"{icon} Arrows" + (f": {note}" if note else " point the right way"))

        if ar.get("label_text_legible") is not None:
            icon = "✅" if ar["label_text_legible"] else "❌"
            note = ar.get("label_text_notes") or ""
            st.write(f"{icon} Overlay text legible" + (f": {note}" if note else ""))

        if ar.get("fabrication_issues"):
            st.write("❌ " + "; ".join(ar["fabrication_issues"]))
        if ar.get("color_material_correct") is False:
            st.write("❌ Color/material mismatch vs. reference")

        if isinstance(bz, dict) and not bz.get("error"):
            # The zoomed pass is the one that can actually read printed text,
            # so its findings are reported ahead of (and instead of) the
            # whole-image branding verdict below. `incorrect_values` is the
            # authoritative signal here, not `branding_legible`: text can be
            # perfectly legible AND wrong, and the model has returned exactly
            # that combination on a real misprint.
            st.markdown("**Printed text & branding (zoomed check)**")
            wrong = bz.get("incorrect_values") or []
            if wrong:
                for w in wrong:
                    st.write(f"❌ {w}")
            elif bz.get("branding_legible") is None:
                st.write(
                    "⚠️ Couldn't read the product's printed text at this size — check it "
                    "yourself before approving."
                )
            else:
                st.write("✅ Printed text matches the reference photo")
            if bz.get("font_matches_reference") is False:
                st.write("❌ Lettering style doesn't match the reference")
            if bz.get("branding_notes"):
                st.caption(bz["branding_notes"])
        elif isinstance(bz, dict) and bz.get("error"):
            st.caption(f"(Zoomed text check couldn't run: {bz['error']})")

        if bz is None and (ar.get("branding_legible") is not None or ar.get("branding_notes")):
            _verdict = {
                True: "said the printed branding looks readable",
                False: "said the printed branding looks wrong or unreadable",
            }.get(ar.get("branding_legible"), "couldn't judge the printed branding")
            st.caption(
                f"⚠️ **Printed branding: don't rely on this line.** The AI {_verdict}"
                + (f" — \u201c{ar['branding_notes']}\u201d" if ar.get("branding_notes") else "")
                + ". We tested this specific check three different ways against an image we "
                "KNEW had garbled branding, and it called it fine every time. A 'readable' "
                "verdict proves nothing — zoom in on the real logos and text yourself. A "
                "'wrong' verdict is still worth a look."
            )
        if not has_reference:
            st.caption("(No branding/color check — no reference photo was available.)")
        if ar.get("summary"):
            st.caption(f"Summary: {ar['summary']}")


def _expected_facts_for(sku: str, image_type: str, details: dict | None = None) -> dict | None:
    """
    Ground truth for the deeper AI check to compare an image AGAINST.

    Without this the dimensions checklist asked the model to verify that
    every number matched "the real measurements" while never supplying
    them -- so the only thing it could actually report was whether the
    image looked plausible. Supplying the real values is what turns that
    into a genuine check: a wrong digit is now a comparison failure, not
    something the model has to notice unaided.

    The keys deliberately describe each value the way it can be VERIFIED
    from the picture ("longest visible side"), not the way it's stored.
    `dimensions`' own "length"/"height"/"width" keys are photo-axis
    selectors, not real-world words (see CLAUDE.md) -- handing those
    over as-is would invite the model to check "height" against the
    vertical arrow on a product photographed lying down.
    """
    t = (image_type or "").lower()
    if details is None:
        details = (load_all_products().get(sku) or {}).get("details", {}) or {}

    if "dimension" in t or "scale" in t:
        dims, _ = _auto_dimensions(sku, details)
        if not dims:
            return None
        labeled = []
        # "height" is the PCA-detected dominant (longest) photo axis;
        # "length" the other visible one; "width" the hidden depth.
        for key, human in (("height", "longest visible side"),
                           ("length", "other visible side"),
                           ("width", "depth / thickness")):
            if dims.get(key):
                labeled.append(f"{human}: {dims[key]}")
        if not labeled:
            return None
        facts = {"measurements that must appear on the image": labeled}
        _add_identity_facts(facts, sku, details)
        if "scale" in t:
            ref = overlays.REFERENCE_OBJECTS.get(
                details.get("scale_reference", "letter_paper"), {}
            )
            if ref:
                facts["size reference object shown beside the product"] = (
                    f"{ref.get('label')} — {ref.get('width_in')} x {ref.get('height_in')} inches"
                )
                # The expected RATIO, computed here rather than left for
                # the model to work out. "Do these look proportionate?"
                # is a judgement call; "is the measured ratio within 15%
                # of 1.06?" is a comparison -- and the whole point of
                # this image is that the proportion is truthful.
                longest = _inches(dims.get("height")) or _inches(dims.get("length"))
                ref_h = ref.get("height_in")
                if longest and ref_h:
                    facts["expected size relationship"] = (
                        f"the product should look {_size_relationship(longest / ref_h)} "
                        f"than the reference object (product {longest} in vs reference "
                        f"{ref_h} in)"
                    )
        return facts

    if "feature" in t:
        feats = []
        for f in details.get("features", []) or []:
            feats.append(f.get("text") if isinstance(f, dict) else str(f))
        feats = [f for f in feats if f]
        if not feats:
            return None
        facts = {"features that must appear on the image": feats}
        _add_identity_facts(facts, sku, details)
        return facts

    if any(k in t for k in ("background", "in_use", "in-use", "lifestyle", "pack")):
        # The product in a generated scene has to stay the SAME product.
        # Brand spelling is the defect that matters most here and the
        # one a reviewer is least likely to catch at a glance.
        facts = {}
        _add_identity_facts(facts, sku, details)
        return facts or None

    return None


def _size_relationship(ratio: float) -> str:
    """The expected size comparison in WORDS rather than a number.

    Measured finding, not a stylistic preference: asked to report a
    numeric height ratio, the AI check returned confident figures that
    were wrong in both directions on the same pair of images -- 0.95 and
    1.14 where the real rendered values were 1.032 and 1.028 (verified
    by measuring the actual pixels). It also claimed the two objects
    didn't share a baseline when they align exactly. Estimating pixel
    proportions is simply not something it does reliably, so it's asked
    for the coarse relationship it CAN judge, and only a clear
    contradiction counts as a failure.
    """
    if ratio >= 1.5:
        return "much taller"
    if ratio >= 1.15:
        return "clearly taller"
    if ratio >= 1.05:
        return "slightly taller"
    if ratio >= 0.95:
        return "about the same height"
    if ratio >= 0.67:
        return "clearly shorter"
    return "much shorter"


def _inches(value) -> float | None:
    """First number in a measurement string ("11.625 in" -> 11.625)."""
    if value is None:
        return None
    m = re.search(r"[\d.]+", str(value))
    try:
        return float(m.group(0)) if m else None
    except ValueError:
        return None


def _add_identity_facts(facts: dict, sku: str, details: dict) -> None:
    """Brand / color / product type -- the things a generated image can
    silently get wrong about WHICH product it's showing."""
    title = (load_all_products().get(sku) or {}).get("title")
    if details.get("brand"):
        facts["brand name — ONLY if it is actually printed on the product in the reference photo; if the reference shows no brand anywhere on the product, that is correct and is NOT a defect. When it is shown, it must be spelled exactly like this"] = (
            details["brand"]
        )
    if details.get("color"):
        facts["product color"] = details["color"]
    if details.get("category"):
        facts["product type"] = details["category"]
    if title:
        facts["full product name"] = title


def _deep_check_blurb(image_type: str) -> str:
    """What the deeper AI check actually looks at for THIS image type.
    The generic unit-count wording is simply wrong for an infographic --
    a dimensions image has one product in it by definition -- so each
    type states its own real checks (see ai_validate._EXTRA_CHECKS)."""
    t = (image_type or "").lower()
    # Two different reliability statements, because they were measured
    # separately and came out differently:
    #   - PRINTED branding on the product (small engraved/moulded text):
    #     confirmed unreliable, tested three ways against a known-bad
    #     image that it called fine every time.
    #   - OVERLAY text added by this tool or by an AI infographic (big,
    #     high-contrast): it caught a label clipped at the image edge,
    #     but did NOT flag text that was merely soft/low-resolution.
    common = (
        " It also runs a second, ZOOMED pass that proof-reads the product's printed text "
        "against the real photo letter by letter — that one does catch a misspelled brand "
        "(tested: it found \"Stapies\" for \"Northwind\"), but it reports honestly when the "
        "text is too small in the scene to read, and then it's on you. Costs two small API "
        "calls."
    )
    overlay_text = (
        " It's given the real values to check against, so a wrong or missing number is a "
        "direct comparison rather than a guess. It catches overlay text that's clipped at "
        "the edge or missing, but won't flag text that's merely soft or low-resolution."
    )
    if "dimension" in t:
        return (
            "Optional: run a deeper AI check. For a dimensions image it checks four things "
            "separately: every expected measurement is actually shown, each number matches "
            "the real value, each arrow runs along the axis it claims to measure and spans "
            "the product properly without overlapping anything, and the labels are legible."
            + overlay_text + common
        )
    if "feature" in t:
        return (
            "Optional: run a deeper AI check. For a features image it looks at whether each "
            "callout points at the part its caption describes, whether every real feature "
            "is present, whether captions match the product's real features, and whether "
            "any text or lines overlap." + overlay_text + common
        )
    if "scale" in t:
        return (
            "Optional: run a deeper AI check. For a size-comparison image it checks that the "
            "reference object is the right one, drawn the right way up and labeled with its "
            "real size, and that the product is the right product. ⚠️ It does **not** check "
            "whether the two are sized truthfully against each other — tried three ways, and "
            "it was wrong on an image we'd measured as correct and passed one whose reference "
            "was 3.5x too small. The **Built here** version gets proportions right by "
            "construction (it derives the reference from the product's own measured pixels); "
            "an AI-generated one needs your eye." + common
        )
    if "background" in t or "in_use" in t or "in-use" in t:
        return (
            "Optional: run a deeper AI check. For a lifestyle image it looks at whether the "
            "product is the right product and isn't duplicated, whether its color and "
            "material match the real photo, whether anything floats or is scaled wrongly, "
            "whether any person or hand appears, and whether props are blurred or carry "
            "invented text. Staged props themselves are expected and are not treated as "
            "defects." + common
        )
    if "pack" in t or "bundle" in t:
        return (
            "Optional: run a deeper AI check. For a multipack image it counts the units and "
            "compares that against the pack size, checks every unit is the same product as "
            "the real photo, that branding is present on each one, and that the background "
            "is plain white with no added props or stickers." + common
        )
    return (
        "Optional: run a deeper AI check. **Reliable** for catching the wrong number of units "
        "or fabricated/extra content." + common
    )


_ZOOM_STEPS = [220, 320, 480, 700, 1000]


@st.cache_data(show_spinner=False, max_entries=24)
def _data_uri(path: str, mtime: float) -> str:
    """An image as a `data:` URI, for the magnifier component.

    `components.html` renders into a sandboxed iframe, which has no
    access to this app's media endpoint or to the local filesystem, so
    the bytes have to travel inline. `mtime` is in the signature purely
    so the cache re-reads a replaced file.

    JPEG at 90, at FULL resolution. Measured on real files: a 2,500px
    hero is 3.8 MB as PNG (5.1 MB once base64-encoded) against 0.75 MB
    as JPEG -- a ~5x saving on what has to be inlined. Resolution is
    what makes the lens worth having, so that is what is kept; quality
    90 does not blur a letter, and the artifacts are nowhere near the
    scale of the defect being judged (a whole word coming out wrong).
    """
    from PIL import Image as _I

    with _I.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _lens_compare(panes: list[tuple[str, str]], *, height: int = 560) -> bool:
    """Show images side by side, each with a magnifier. True if rendered.

    `panes` is [(path, caption), ...]. Uses the same lens as the offline
    `Review.html` (lens.py), so the two screens behave identically and
    there is one implementation to fix.

    Replaces `_image_with_zoom` in the Review dialog specifically. That
    control scaled the WHOLE image up a step at a time, which to read a
    40px badge in a 2,500px photo means enlarging everything and then
    hunting for the badge again. A lens reads one spot without losing
    your place -- and samples the file's own resolution, so it shows
    pixels that were never on screen at any zoom step.
    """
    import streamlit.components.v1 as components

    from pipeline.shared import lens as _lens

    built = []
    for path, caption in panes:
        pp = Path(path)
        if not pp.exists():
            continue
        try:
            built.append({"src": _data_uri(str(pp), pp.stat().st_mtime),
                          "caption": caption})
        except Exception:
            continue          # a lens is a convenience; never block the review
    if not built:
        return False
    components.html(_lens.standalone_html(built, height=height), height=height)
    return True


def _image_with_zoom(image_or_path, key: str, *, default_idx: int = 1) -> None:
    """
    An image plus real zoom-out / reset / zoom-in controls.

    Honest scope: Streamlit's own fullscreen expander (the ⤢ on every
    image) has no API to add controls inside it -- that overlay is
    Streamlit's, not ours, and closing it always returns to whatever
    size the page was already showing. So rather than pretend to
    control that, this changes the size the image is rendered at ON THE
    PAGE, which is genuinely controllable: zoom in far enough to read
    small print without opening the overlay at all, and Reset returns to
    the normal small size. The fullscreen control still works as before
    on top of this.
    """
    idx_key = f"zoom_{key}"
    idx = st.session_state.get(idx_key, default_idx)
    idx = max(0, min(idx, len(_ZOOM_STEPS) - 1))

    st.image(image_or_path, width=_ZOOM_STEPS[idx])
    c1, c2, c3, _sp = st.columns([1, 1, 1, 6])
    with c1:
        if st.button("➖", key=f"{idx_key}_out", help="Zoom out", disabled=idx == 0):
            st.session_state[idx_key] = idx - 1
            st.rerun()
    with c2:
        if st.button("⟲", key=f"{idx_key}_reset", help="Reset to normal size",
                     disabled=idx == default_idx):
            st.session_state[idx_key] = default_idx
            st.rerun()
    with c3:
        if st.button("➕", key=f"{idx_key}_in", help="Zoom in",
                     disabled=idx == len(_ZOOM_STEPS) - 1):
            st.session_state[idx_key] = idx + 1
            st.rerun()


def _openai_direct_option(
    key_prefix: str, review_key: str, label: str, image_type: str, base_prompt: str,
    reference_image_path: Path | None, product_title: str,
    reference_location: str | None = None,
) -> None:
    """
    Option 1 of the three generation paths: call the OpenAI Images API
    directly and show the result inline, no copy/paste into another tool
    and no manual re-upload. Extracted out of `_prompt_and_upload_
    section` (2026-09-17) so the three real options can sit side by side
    as equals rather than this one being buried mid-way through the
    copy/paste flow.

    Cost and expected wait are both stated concretely up front, and the
    confirmation checkbox names the real dollar figure rather than an
    abstract "this spends money" -- confirmed via direct feedback that
    the abstract wording gave the person clicking it nothing actionable
    to weigh.
    """
    if not (reference_image_path and reference_image_path.exists()):
        st.info(
            "Not available for this row — there's no product photo on file yet to send "
            "as the reference. Use one of the other options."
        )
        return
    if not os.environ.get("OPENAI_API_KEY"):
        st.warning(
            "No OpenAI key set up yet — add `OPENAI_API_KEY` to the `.env` file to enable "
            "this. The other two options work without it."
        )
        return

    addendum = review.feedback_as_prompt_addendum(review_key, image_type)
    full_prompt = base_prompt + addendum
    if addendum:
        st.caption("⚠ Feedback from an earlier review has been added to this prompt automatically.")

    oa_key = f"{key_prefix}_openai_{review_key}_{image_type}"
    # No reference-photo thumbnail here -- it's already shown once in
    # Step 2 where it's actually chosen, and repeating it inside each
    # option tab was confirmed as redundant clutter. The filename is
    # still named in the caption so it's unambiguous which photo gets
    # sent.
    quality = st.selectbox(
        "Quality", ["low", "medium", "high"], index=1,
        key=f"{oa_key}_quality",
        help="Higher quality costs more per image. Medium is a good default for review.",
    )
    est_cost = openai_backend.ESTIMATED_COST_PER_IMAGE.get(quality, 0.034)
    # Only point at a location that actually exists on THIS page --
    # hardcoding "Step 2" here was wrong for any page without one.
    # Callers pass the phrase; None means the photo isn't shown above.
    ref_source = f" (shown {reference_location})" if reference_location else ""
    st.caption(
        f"Uses **{reference_image_path.name}**{ref_source} as the product reference. "
        f"About **${est_cost:.3f}** and **{openai_backend.TYPICAL_SECONDS.get(quality, '30–90')} "
        f"seconds** for one image ({openai_backend.DEFAULT_MODEL}, {quality} quality)."
    )

    confirmed = st.checkbox(
        f"Yes — generate one image now for about ${est_cost:.3f}", key=f"{oa_key}_confirm",
    )
    if st.button("Generate image", key=f"{oa_key}_btn", disabled=not confirmed, type="primary"):
        with st.spinner(
            f"Generating at {quality} quality — usually "
            f"{openai_backend.TYPICAL_SECONDS.get(quality, '30–90')} seconds…"
        ):
            try:
                started = time.time()
                result_img = openai_backend.generate_image(
                    full_prompt, Image.open(reference_image_path), quality=quality,
                )
                st.session_state[f"{oa_key}_result"] = result_img
                st.session_state[f"{oa_key}_elapsed"] = time.time() - started
                st.session_state[f"{oa_key}_prompt"] = full_prompt
                st.session_state[f"{oa_key}_attempt"] = 1
                # Generating is itself an explicit act on a real result,
                # so it adds the product here too -- not just saving.
                _ensure_in_catalog(review_key)
            except Exception as e:
                st.error(f"Generation failed: {e}")

    oa_result = st.session_state.get(f"{oa_key}_result")
    if oa_result is not None:
        elapsed = st.session_state.get(f"{oa_key}_elapsed")
        attempt = st.session_state.get(f"{oa_key}_attempt", 1)
        st.caption(
            f"Attempt {attempt}" + (f" — took {elapsed:.0f} seconds." if elapsed else ".")
        )
        st.image(oa_result, width="stretch")
        for w in _validate_uploaded_image(oa_result):
            st.warning(f"⚠ {w}")

        import io as _io
        _buf = _io.BytesIO()
        oa_result.save(_buf, format="PNG")
        st.download_button(
            "⬇ Download this image", data=_buf.getvalue(),
            file_name=f"{image_type}_attempt{attempt}.png", mime="image/png",
            key=f"{oa_key}_dl",
        )

        saved_flag = f"{oa_key}_saved_attempt"
        is_saved = st.session_state.get(saved_flag) == attempt
        st.caption(
            "✅ This version is saved and will appear in the Review Queue."
            if is_saved else
            "⚠️ **Not saved yet** — nothing appears in the Review Queue until you click "
            "Save. Regenerating replaces what's on screen and the current version is lost."
        )

        save_col, regen_col = st.columns(2)
        with save_col:
            if st.button("Save this for review", key=f"{oa_key}_save", type="primary"):
                candidates_dir = output_dir_for(review_key) / "candidates"
                candidates_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                oa_out_path = candidates_dir / f"{image_type}_openai_{ts}.png"
                oa_result.save(oa_out_path)
                review.record_generation(
                    review_key, image_type=image_type, source="openai_api",
                    prompt_text=st.session_state.get(f"{oa_key}_prompt", full_prompt),
                    file_path=str(oa_out_path.relative_to(ROOT)),
                )
                st.session_state[saved_flag] = attempt
                st.success("Saved for review — check the Review Queue tab.")
                _ensure_in_catalog(review_key)
                _auto_ai_check(
                    review_key, image_type, oa_result, reference_image_path, product_title,
                    "openai_api", str(oa_out_path.relative_to(ROOT)),
                )
        with regen_col:
            # A real regenerate path -- these models give a genuinely
            # different composition on each call even at identical
            # prompt/settings, so "didn't like it, try again" is the
            # normal case, not an edge case. Costs another real call,
            # so the button names the price rather than hiding it.
            # Regenerating throws away whatever is on screen. If it was
            # never saved, that's a real loss the person may not expect,
            # so it needs an explicit acknowledgement -- confirmed via
            # direct feedback that silently replacing it (and separately,
            # auto-logging every attempt) was the wrong behavior in both
            # directions: nothing should reach the Review Queue unasked,
            # and nothing should vanish unasked either.
            regen_ok = is_saved or st.checkbox(
                "Discard this version and regenerate", key=f"{oa_key}_regenok",
                help="This version hasn't been saved, so regenerating loses it. "
                     "Save it first if you might want it.",
            )
            if st.button(
                f"Don't like it? Regenerate (~${est_cost:.3f})", key=f"{oa_key}_regen",
                disabled=not regen_ok,
            ):
                with st.spinner(
                    f"Regenerating — usually "
                    f"{openai_backend.TYPICAL_SECONDS.get(quality, '30–90')} seconds…"
                ):
                    try:
                        started = time.time()
                        new_img = openai_backend.generate_image(
                            full_prompt, Image.open(reference_image_path), quality=quality,
                        )
                        st.session_state[f"{oa_key}_result"] = new_img
                        st.session_state[f"{oa_key}_elapsed"] = time.time() - started
                        st.session_state[f"{oa_key}_prompt"] = full_prompt
                        st.session_state[f"{oa_key}_attempt"] = attempt + 1
                        # Drop any AI review of the PREVIOUS image --
                        # leaving it would show a verdict about an image
                        # that's no longer on screen.
                        st.session_state.pop(f"{oa_key}_ai", None)
                        st.session_state.pop(f"{oa_key}_regenok", None)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Regeneration failed: {e}")

        # Deeper AI check on the just-generated image, so a bad one can
        # be caught and regenerated without leaving this tab. Honest
        # scoping: this project has already tested `branding_legible`
        # THREE separate ways against a real known-bad image (garbled
        # pivot-screw badge) -- full images, a wide crop, and a tight
        # crop with an explicit "read it letter by letter" instruction --
        # and all three confidently reported the text as legible when it
        # was not. So this check genuinely cannot be relied on to catch
        # illegible fonts, which is stated plainly here rather than
        # implied away. It IS reliable for unit count and fabricated
        # content, which is why it's still worth offering.
        st.divider()
        st.caption(_deep_check_blurb(image_type))
        if st.button("Run deeper AI check", key=f"{oa_key}_deepcheck"):
            if _warn_if_missing_env("ANTHROPIC_API_KEY", "running the deeper AI check"):
                with st.spinner("Calling Claude…"):
                    try:
                        ai_result = _run_full_check(
                            reference_image_path, oa_result, review_key, image_type,
                            product_title,
                        )
                        st.session_state[f"{oa_key}_ai"] = ai_result
                    except Exception as e:
                        st.error(f"AI review failed: {e}")

        ai_result = st.session_state.get(f"{oa_key}_ai")
        if ai_result:
            _render_ai_result(ai_result)
            st.caption(
                "If this flagged a real problem, use the Regenerate button above — each "
                "call produces a different composition."
            )


def _generation_options(
    key_prefix: str, review_key: str, label: str, image_type: str, base_prompt: str,
    *, reference_image_path: Path | None = None, product_title: str = "",
    no_reference_reason: str | None = None, composite: dict | None = None,
    reference_location: str | None = None,
) -> None:
    """
    The three real ways to produce one image, presented side by side as
    equal, clearly-labeled options (2026-09-17, per direct request) --
    previously these were stacked vertically in one long scroll with the
    OpenAI path buried mid-way through the copy/paste steps, which made
    it read as a sub-step of the manual flow rather than its own choice.

    `composite`, when given (Multipack only -- background/in-use has no
    composite equivalent), carries the kwargs `_composite_section`
    needs; when None, only the first two options are shown.
    """
    tab_labels = [
        "1. Generate it for me (OpenAI)",
        "2. I'll use my own tool (Copilot/ChatGPT)",
    ]
    if composite is not None:
        tab_labels.append("3. Exact composite (no AI)")

    tabs = st.tabs(tab_labels)
    with tabs[0]:
        _openai_direct_option(
            key_prefix, review_key, label, image_type, base_prompt,
            reference_image_path, product_title, reference_location,
        )
    with tabs[1]:
        _prompt_and_upload_section(
            key_prefix, review_key, 1, label, image_type, base_prompt,
            reference_image_path=reference_image_path, product_title=product_title,
            no_reference_reason=no_reference_reason,
            reference_location=reference_location,
        )
    if composite is not None:
        with tabs[2]:
            _composite_section(
                key_prefix, review_key, image_type,
                reference_image_path, product_title, composite["pack_quantity"],
                brand=composite.get("brand", "Northwind"),
                small_pack_threshold=composite.get("small_pack_threshold", 6),
                representative_count=composite.get("representative_count", 3),
                with_sticker=composite.get("with_sticker"),
                default_crop_pct=composite.get("default_crop_pct", 100),
            )


def _composite_section(
    key_prefix: str, review_key: str, image_type: str, hero_path: Path | None, product_title: str,
    pack_quantity: int, *, brand: str = "Northwind", small_pack_threshold: int = 6,
    representative_count: int = 3, with_sticker: bool | None = None,
    default_crop_pct: int = 100,
) -> None:
    """
    A real, guaranteed-exact alternative to the Copilot prompt/upload
    flow above -- composites REAL, pixel-identical copies of the actual
    photographed product (multipack_composite.py) instead of asking a
    generative model to synthesize new copies of it. Built 2026-09-15
    after a real, live example ("Pick Me Up Provisions Pure Sugar")
    confirmed a generative tool cannot reliably reproduce small printed
    text/logos across duplicated units -- see multipack_composite.py's
    own module docstring for the full reasoning. This sidesteps that
    limitation entirely, since no product pixel is ever regenerated,
    only cropped and repositioned.

    Shown alongside (not instead of) the Copilot prompt above -- the
    generative path can still produce a genuinely different LIFESTYLE
    composition (a real styled scene) that this compositor deliberately
    doesn't attempt; this is the right tool specifically when exact
    branding matters more than a styled backdrop.

    `default_crop_pct` -- confirmed real bug, 2026-09-16: the trim
    slider below defaults to 100% (no change) unless a caller says
    otherwise, and it sits inside a collapsed "Advanced" expander --
    a user who clicks Generate without first opening and adjusting it
    silently gets the untrimmed (loose-accessory-items-included)
    result, which looks identical to the already-reported "same
    problem as before" defect. Once a human has confirmed the right
    trim value for a specific product BY LOOKING AT THE PHOTO (same
    reasoning as `depth_side`/`has_depth_face` elsewhere in this
    codebase), it's saved to that product's own `product_data/<sku>.
    json` as `multipack_crop_height_frac` and passed in here as the
    slider's real default, so the correct result is what a plain click
    produces -- not something that has to be rediscovered by hand every
    time this product's multipack image is regenerated.
    """
    if not hero_path or not hero_path.exists():
        return
    st.markdown("**Or: build an exact composite instead (no AI, guaranteed pixel-perfect branding)**")
    st.caption(
        "Crops the real photo and pastes real copies of it side by side with a soft shadow, on plain "
        "white -- every logo and word is the literal photographed pixels, never regenerated, so nothing "
        "can come out garbled or altered. Won't produce a styled scene the way a generative tool can -- "
        "just the real product, repeated."
    )
    btn_key = f"{key_prefix}_composite_{review_key}_{image_type}"
    with st.expander("Advanced: trim the photo"):
        st.caption(
            "If the reference photo above shows a few loose accessory items (sample packets, contents, "
            "etc.) sitting separately below the product, lower this so only the product itself gets "
            "used — confirmed real issue: those loose items don't fill their own crop the way the main "
            "product does, so overlapping units can cut into each other's product. Leave at 100% for a "
            "photo that's just the product on its own."
        )
        if default_crop_pct < 100:
            st.caption(f"ℹ️ Defaulted to {default_crop_pct}% — already confirmed correct for this product.")
        trim_pct = st.slider(
            "Use the top ___% of the photo", min_value=50, max_value=100, value=default_crop_pct, step=1,
            key=f"{btn_key}_trimpct",
        )
    if st.button("Generate exact composite", key=f"{btn_key}_btn"):
        try:
            hero_img = Image.open(hero_path).convert("RGB")
            composite = multipack_composite.compose_multipack(
                hero_img, pack_quantity, brand=brand,
                small_pack_threshold=small_pack_threshold,
                representative_count=representative_count, with_sticker=with_sticker,
                crop_height_frac=trim_pct / 100.0,
            )
            st.session_state[btn_key] = composite
        except Exception as e:
            st.error(f"Composite failed: {e}")

    composite = st.session_state.get(btn_key)
    if composite is not None:
        _image_with_zoom(composite, btn_key, default_idx=3)
        st.caption(
            "⚠️ **Not saved yet** — nothing reaches the Review Queue until you click Save. "
            "Regenerating replaces what's on screen."
        )
        if st.button("Save this composite for review", key=f"{btn_key}_save"):
            candidates_dir = output_dir_for(review_key) / "candidates"
            candidates_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out_path = candidates_dir / f"{image_type}_composite_{ts}.png"
            composite.save(out_path)
            review.record_generation(
                review_key, image_type=image_type, source="deterministic",
                prompt_text=(
                    f"multipack_composite.compose_multipack(pack_quantity={pack_quantity}, "
                    f"with_sticker={with_sticker}, brand={brand!r}, "
                    f"crop_height_frac={trim_pct / 100.0})"
                ),
                file_path=str(out_path.relative_to(ROOT)),
            )
            st.success("Saved for review — check the Review Queue tab.")
            _ensure_in_catalog(review_key)


# ---------------------------------------------------------------- Dashboard

# The three real workflows this app is organised around, each matching
# one generation tab. Used by the Dashboard to report progress per
# workflow rather than as one undifferentiated "4/7 images" count --
# knowing WHICH workflow is outstanding is what actually tells someone
# where to go next.
_IMAGE_GROUPS = {
    "Dimensions/Features/Scale": ["4_dimensions", "5_features", "7_scale_comparison"],
    "Background & In-Use": ["3_background_setting", "6_in_use"],
}
_HERO_IMAGES = ["1_hero_unopened", "2_hero_opened"]

_SHORT_NAME = {
    "4_dimensions": "dimensions", "5_features": "features",
    "7_scale_comparison": "scale", "3_background_setting": "background",
    "6_in_use": "in-use",
}


_MP_TITLE_RE = re.compile(
    r"hero image of a bundle of \d+ separate real units of (.+?)(?: \(each one already|, utilizing)",
    re.IGNORECASE,
)
_MP_QTY_RE = re.compile(r"bundle_(\d+)pack|multipack_(\d+)pack")


@st.cache_data(show_spinner=False, max_entries=2000)
def _content_state(sku: str, _mtime: float) -> str:
    """Listing-copy coverage for one product, for the Dashboard.

    Images had per-workflow columns here; copy had none, so there was
    no way to see that 132 of 143 products have no copy at all, or
    that generated candidates were sitting unpicked. Cached on the
    cache file's own mtime for the same reason the hero check is --
    every tab body runs on every rerun.
    """
    from pipeline.copy import copy_sheet
    try:
        d = copy_sheet.load_copy(sku)
    except Exception:
        return "unreadable"
    if d is None:
        return "none yet"
    n = len(d.get("candidates") or [])
    if not n:
        return "none yet"
    if "selected_candidate_index" in d:
        return "✓ chosen"
    return f"⏳ {n} to pick from"


def _content_state_for(sku: str) -> str:
    path = Path(amazon_title_generator._cache_path(sku))
    return _content_state(sku, path.stat().st_mtime if path.exists() else 0.0)


def _review_summary(records: list) -> str:
    """
    Compact per-product review state for the Dashboard. Ordered by what
    needs attention first: anything rejected is the thing to act on, so
    it leads; then still-pending; then a clean all-approved state.
    """
    if not records:
        return "—"
    approved = sum(1 for r in records if r.status == "approved")
    rejected = sum(1 for r in records if r.status == "rejected")
    pending = sum(1 for r in records if r.status == "pending")
    bits = []
    if rejected:
        bits.append(f"⚠ {rejected} rejected")
    if pending:
        bits.append(f"⏳ {pending} pending")
    if approved:
        bits.append(f"✓ {approved} approved")
    return ", ".join(bits) if bits else "—"


@st.cache_data(show_spinner=False, max_entries=2000)
def _hero_check_cached(path: str, _mtime: float) -> str:
    """The Dashboard's photo-quality column, cached per file.

    This was the single most expensive thing in the app and it ran on
    EVERY interaction anywhere: `st.tabs` executes every tab body on
    every rerun, so ticking a checkbox in Review re-validated every
    product's hero photo -- segmentation, sharpness, the lot. Measured
    at 3.68s per rerun for the Dashboard against 0.1-0.15s for all three
    other tabs combined, which is exactly the "why is it running
    something every time I click" that got reported.

    Keyed by modification time, so replacing a hero photo still
    re-checks it.
    """
    if not path:
        return "error: no hero photo"
    try:
        result = validate_hero_image(Image.open(path).convert("RGB"))
        if result.passed:
            return "Pass"
        # A bare "FAIL" doesn't say what's wrong with the photo -- name
        # the specific checks that didn't pass.
        failed = [name for name, (ok, _msg) in result.checks.items() if not ok]
        return "Fail: " + ", ".join(failed)
    except Exception as e:
        return f"error: {e}"




def _sync_roots() -> list:
    """Folders on this machine that OneDrive keeps in sync with the cloud.

    This is the honest way to "upload to SharePoint" from here. The app
    is a Python process; it cannot borrow the SharePoint session from
    your browser -- that session lives in the browser's own protected
    store, and reusing it would be credential theft even when it is your
    own. Driving a real browser would trip MFA and conditional access.
    A synced library, though, is just a folder: copy into it and
    OneDrive does the upload, the conflict handling and the versioning.
    """
    home = Path.home()
    roots = []
    for base in (home / "Library/CloudStorage", home):
        if not base.exists():
            continue
        try:
            for d in base.iterdir():
                if d.is_dir() and any(k in d.name for k in
                                      ("OneDrive", "SharePoint", "Northwind")):
                    roots.append(d)
        except OSError:
            pass
    return sorted(set(roots))


def _folder_ready(path, timeout: float = 4.0) -> str:
    """"" if the folder can really be read and written, else why not.

    A synced folder EXISTING says nothing about whether it works. On
    this machine `~/Library/CloudStorage/OneDrive-Northwind` is present
    and OneDrive is running, yet every read and write against it times
    out after 60s -- the file provider is not serving it. Offering that
    as a destination means a copy that appears to start and then hangs.

    The probe runs on a thread with a deadline, because the failure mode
    being detected is precisely a call that never returns: doing it
    inline would hang the app instead of reporting on it.
    """
    import threading
    out: dict = {}

    def run():
        try:
            list(os.scandir(path))
        except Exception as e:
            out["why"] = f"cannot be read ({type(e).__name__})"
            return
        probe = Path(path) / f".__probe_{os.getpid()}"
        try:
            probe.write_text("x")
            probe.unlink()
        except Exception as e:
            out["why"] = f"is read-only here ({type(e).__name__})"

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return ("is not responding — OneDrive is not serving it. Open the OneDrive "
                "app, finish signing in, and wait for it to say 'Up to date'")
    return out.get("why", "")


def _sharepoint_push_ui() -> None:
    """Copy the finished work into a synced SharePoint/OneDrive folder.

    Optional: the file-share integration isn't part of the demo, so if the
    helper module isn't present the panel is simply hidden."""
    try:
        import share_to_folder as stf
    except ModuleNotFoundError:
        return

    with st.expander("Send finished work to SharePoint"):
        roots = _sync_roots()
        if not roots:
            st.warning(
                "No synced OneDrive or SharePoint folder found on this machine. "
                "Open the library in your browser, choose **Sync**, and it will "
                "appear here as an ordinary folder."
            )
            return
        st.caption(
            "Copies into a folder OneDrive already keeps in sync, so it uploads "
            "itself. The app cannot use your browser's SharePoint session, and "
            "should not — but a synced folder needs no sign-in at all."
        )
        root = st.selectbox("Synced location", roots,
                            format_func=lambda p: str(p).replace(str(Path.home()), "~"),
                            key="sp_root")
        problem = _folder_ready(root)
        if problem:
            st.error(
                f"`{str(root).replace(str(Path.home()), '~')}` {problem}.\n\n"
                f"Until that folder answers, nothing can be copied into it — the "
                f"folder existing is not the same as it working."
            )
            st.caption(
                "If the SharePoint library you want isn't here at all: open it in "
                "the browser, click **Sync** once, and it appears as another "
                "folder in this list. No sign-in is needed from this app."
            )
            return
        sub = st.text_input("Folder inside it", value="Content Pipeline",
                            key="sp_sub",
                            help="Created if it doesn't exist.")
        dest = Path(root) / sub.strip("/ ") if sub.strip() else Path(root)

        c1, c2 = st.columns([1, 1])
        with c1:
            include_rejected = st.checkbox(
                "Include rejected images", value=False, key="sp_rej",
                help="Off by default — they are wrong images, and sharing them "
                     "invites someone using one by mistake.")
        with c2:
            include_cands = st.checkbox("Include every attempt", value=False,
                                        key="sp_cand",
                                        help="Off by default: roughly 4x the data, "
                                             "almost all of it discarded drafts.")

        if st.button("Copy now", key="sp_go", type="primary"):
            with st.spinner(f"Copying into {dest}…"):
                try:
                    dest.mkdir(parents=True, exist_ok=True)
                    n = stf.transfer(ROOT, dest, include_candidates=include_cands,
                                     dry_run=False, only=None,
                                     include_rejected=include_rejected)
                except Exception as e:
                    st.error(f"Couldn't copy: {e}")
                    return
            st.success(
                f"Copied {n} file(s) into `{dest}`. OneDrive uploads them in the "
                f"background — watch its icon reach 'up to date' before telling "
                f"the team it is ready."
            )


def _dashboard_files_view(query: str) -> None:
    """Where every generated image is, per file, and an export.

    Answers "what exists for this ASIN and where is the file" without
    opening folders, and gives the whole list to anyone who needs the
    images rather than the tool. One of the Dashboard's three views --
    the row grain here is a FILE, not a product.
    """
    from pipeline.images import image_index
    root = image_index.output_root()
    st.caption(
        f"Every image file and where it is. Images are written to `{root}` as "
        f"they are made, not held in the browser — a long session doesn't "
        f"accumulate them. To get them onto SharePoint, use **Send finished "
        f"work to SharePoint** above."
    )
    rows = image_index.build()
    if not rows:
        st.info("Nothing generated yet.")
        return
    import pandas as pd
    st.download_button(
        "⬇ Download the full list (CSV)",
        data=pd.DataFrame(rows).to_csv(index=False).encode(),
        file_name=f"images_{datetime.now():%Y%m%d}.csv", mime="text/csv",
        help="Every image with its product, ASIN, item number, slot, review "
             "status and file path.")
    q = (query or "").strip().lower()
    shown = [r for r in rows if not q or q in r["asins"].lower()
             or q in r["item_number"].lower() or q in r["title"].lower()]
    st.caption(f"{len(shown)} image(s) across "
               f"{len({r['sku'] for r in shown})} product(s)")
    st.dataframe(
        pd.DataFrame(shown)[["item_number", "asins", "title", "slot",
                             "review_status", "path"]],
        width="stretch", hide_index=True, height=420)




def _sku_list_export(rows: list) -> None:
    """Export a product list that the Generate tab can read straight back.

    Deliberately uses the column names the sheet reader already detects
    -- "Northwind SKU", "ASIN", "Product Description", "Final suggested
    pack size" -- so the file that comes out of here is a file you can
    upload there without editing it.
    """
    if not rows:
        return
    import io as _io

    import pandas as pd

    with st.expander("Export a product list to generate from"):
        which = st.radio(
            "Which products?",
            ["Both", "Single products only", "Multipacks only"],
            horizontal=True, key="dash_exp_which")
        only_unfinished = st.checkbox(
            "Only those with nothing approved yet", value=True,
            key="dash_exp_todo",
            help="Leaves out products you have already signed off, so the "
                 "exported list is the work that is actually left.")
        packs = ""
        if which != "Single products only":
            packs = st.text_input(
                "Pack sizes to request for multipacks", value="2, 3",
                key="dash_exp_packs",
                help="Written into the pack-size column, which the Generate tab "
                     "reads back automatically.")

        picked = rows
        if which == "Single products only":
            picked = [r for r in picked if r["Type"] == "Single"]
        elif which == "Multipacks only":
            picked = [r for r in picked if r["Type"] == "Multipack"]
        if only_unfinished:
            picked = [r for r in picked if not r["Approved"]]

        out = [{
            "Northwind SKU": r["SKU"],
            "ASIN": r["ASIN"],
            "Product Description": r["Title"],
            "Brand": r["Brand"],
            "Final suggested pack size": packs if r["Type"] == "Multipack" else "",
        } for r in picked]
        if not out:
            st.info("Nothing matches that combination.")
            return

        df = pd.DataFrame(out)
        buf = _io.BytesIO()
        try:
            with pd.ExcelWriter(buf, engine="openpyxl") as xl:
                df.to_excel(xl, index=False, sheet_name="Final recs")
            data, name, mime = (buf.getvalue(),
                                f"to_generate_{datetime.now():%Y%m%d}.xlsx",
                                "application/vnd.openxmlformats-officedocument."
                                "spreadsheetml.sheet")
        except Exception:
            data, name, mime = (df.to_csv(index=False).encode(),
                                f"to_generate_{datetime.now():%Y%m%d}.csv", "text/csv")
        st.download_button(f"⬇ Export {len(out)} product(s)", data=data,
                           file_name=name, mime=mime, key="dash_exp_dl")
        st.caption("Upload this on **Generate Images** — the SKU and pack-size "
                   "columns are named so it reads them without any setup.")



LIFESTYLE_SLOTS = [
    ("1_hero_unopened", "Hero"), ("4_dimensions", "Dimensions"),
    ("5_features", "Features"), ("7_scale_comparison", "Scale"),
    ("3_background_setting", "Background"), ("6_in_use", "In use"),
]


def _dashboard_checklist_view(products: dict, all_records: dict,
                              type_filter: str, query: str,
                              progress_rows: list) -> None:
    """One row per product, one tick per image -- is the set complete?

    A tick means the file exists AND someone approved it; a dot means
    the file is there but nobody has signed it off, which is a genuinely
    different state and the one most likely to be mistaken for finished.

    Multipacks have no lifestyle set, so the type filter genuinely
    applies here -- `progress_rows` says which SKUs are which, rather
    than this view working it out a second way and drifting.
    """
    kind = {str(r.get("SKU")): r.get("Type") for r in progress_rows}
    rows = []
    for sku in sorted(set(products) | {k for k in all_records
                                       if not k.startswith("multipack")}):
        det = (products.get(sku) or {}).get("details", {})
        shown_sku = det.get("item_number") or sku
        if type_filter == "Single products only" and kind.get(shown_sku) == "Multipack":
            continue
        if type_filter == "Multipacks only" and kind.get(shown_sku) != "Multipack":
            continue
        approved = {r.image_type for r in all_records.get(sku, [])
                    if r.status == "approved"}
        row = {"SKU": shown_sku,
               "Product": (products.get(sku) or {}).get("title", "")[:46]}
        n_done = 0
        for stem, label in LIFESTYLE_SLOTS:
            exists = find_output_image(sku, stem) is not None
            ok = stem in approved or stem.split("_", 1)[-1] in approved
            row[label] = "✅" if (exists and ok) else ("•" if exists else "—")
            n_done += bool(exists and ok)
        row["Complete"] = f"{n_done}/{len(LIFESTYLE_SLOTS)}"
        rows.append(row)
    q = (query or "").strip().lower()
    if q:
        rows = [r for r in rows if any(q in str(v).lower() for v in r.values())]
    if not rows:
        st.info("Nothing matches.")
        return
    only_incomplete = st.checkbox(
        "Only products that aren't finished", value=True, key="chk_incomplete")
    full = f"{len(LIFESTYLE_SLOTS)}/{len(LIFESTYLE_SLOTS)}"
    shown = [r for r in rows if not only_incomplete or r["Complete"] != full]
    st.caption("✅ made and approved · • made, not yet approved · — not made. "
               f"{sum(1 for r in rows if r['Complete'] == full)} of {len(rows)} "
               f"product(s) complete.")
    st.dataframe(shown, width="stretch", hide_index=True, height=420)


def _render_catalog_table():
    """Every product and where it stands. The title is owned by
    page_catalog, which shows this table or one product's detail."""
    _sharepoint_push_ui()
    st.caption(
        "What has been made for each product, and what is still missing. Use "
        "**Review Images** to judge an individual picture — this screen is "
        "about coverage, and nothing can be changed here."
    )

    products = load_all_products()
    all_records = review.load_all_records()

    # Every product that has curated data OR generated images. Iterating
    # product_data alone hid 116 real products: anything resolved live
    # from ProductHub during a batch is never written there, so SKUs with
    # multipack images generated from a spreadsheet simply did not
    # appear on this screen at all.
    known = set(products)
    from_images = {k for k in all_records if not k.startswith("multipack")}
    rows = []
    skipped = []
    for sku in sorted(known | from_images):
        data = products.get(sku) or {}
        details = data.get("details", {})
        if sku not in known and not all_records.get(sku):
            continue
        if sku in known and not has_hero_photo(sku) and not all_records.get(sku):
            skipped.append(sku)
            continue
        present = [name for name in EXPECTED_IMAGES if find_output_image(sku, name)]
        missing = [name for name in EXPECTED_IMAGES if name not in present]



        # Real item number (e.g. "633757"), not this tool's own internal
        # folder/key -- confirmed via direct feedback that showing the
        # internal slug (used for products onboarded before the item-
        # number-as-key convention, e.g. "8in_scissors") read as wrong.
        # Falls back to the internal key only for the rare product with
        # no real item number recorded at all.
        display_sku = details.get("item_number") or sku

        own_records = all_records.get(sku, [])
        n_multipack = sum(1 for r in own_records if "multipack" in r.image_type)
        asins = details.get("amazon_asins") or []
        title = data.get("title") or next(
            (r.product_title for r in own_records if r.product_title), "")
        row = {
            # What KIND of work this product is in. A product that has
            # had multipack images made is a multipack job; everything
            # else is a single-product job. This replaces the old
            # "Multipack image" column, which said the same thing twice.
            "Type": "Multipack" if n_multipack else "Single",
            "SKU": display_sku,
            "ASIN": ", ".join(asins) if isinstance(asins, list) else str(asins or ""),
            "Title": title,
            "Brand": details.get("brand", ""),
        }
        # What is still MISSING, named. "0/3" kept prompting "what do
        # the numbers mean?" -- because a count answers how many, and
        # the question a person has here is which.
        for group_name, members in _IMAGE_GROUPS.items():
            absent = [_SHORT_NAME.get(m, m) for m in members
                      if not find_output_image(sku, m)]
            if not absent:
                row[group_name] = "✓ done"
            elif len(absent) == len(members):
                row[group_name] = "none yet"
            else:
                row[group_name] = "need " + ", ".join(absent)
        # No "Made" count: it totalled every attempt, so a product with
        # 44 tries and nothing usable read as the busiest on the screen.
        # Approved is what you have, Waiting is what needs you, Rejected
        # is how hard it has been fighting back.
        # Listing copy sits beside the image columns because the
        # question this screen answers -- "where does this product
        # stand" -- is not only about pictures.
        row["Listing copy"] = _content_state_for(sku)
        row["Approved"] = sum(1 for r in own_records if r.status == "approved")
        row["Waiting"] = sum(1 for r in own_records if r.status == "pending")
        row["Rejected"] = sum(1 for r in own_records if r.status == "rejected")
        # No separate "Missing" column any more -- the per-workflow counts
        # above already say what's outstanding, and spelling every missing
        # filename out again made rows long enough to need tall row
        # heights, which was the actual whitespace complaint.
        rows.append(row)

    _sku_list_export(rows)

    # One table, three ways of looking at it. There used to be three
    # separate tables on this screen -- a file index, a per-image
    # completion checklist and this one -- all answering "where does
    # this product stand" at different grains, so the same product was
    # reported three times and you had to know which expander to open.
    view_col, filter_col, search_col = st.columns([1.4, 1, 2.4])
    with view_col:
        view = st.selectbox(
            "View", ["Progress", "Per-image checklist", "Files"], key="dash_view",
            help=("Progress — what's made and what's missing per product. "
                  "Per-image checklist — one tick per lifestyle image, so you "
                  "can see a product is genuinely finished. "
                  "Files — every image file and where it is, with an export."),
        )
    with filter_col:
        type_filter = st.selectbox(
            "Show", ["Everything", "Single products only", "Multipacks only"],
            key="dash_type", disabled=(view == "Files"),
        )
    with search_col:
        search = st.text_input(
            "Search by SKU, ASIN, title or brand",
            key="dash_search", placeholder="e.g. scissors, Northwind, notebook…",
        )

    if view == "Files":
        _dashboard_files_view(search)
        return
    if view == "Per-image checklist":
        _dashboard_checklist_view(products, all_records, type_filter, search, rows)
        return

    shown_rows = rows
    if type_filter == "Single products only":
        shown_rows = [r for r in shown_rows if r["Type"] == "Single"]
    elif type_filter == "Multipacks only":
        shown_rows = [r for r in shown_rows if r["Type"] == "Multipack"]
    if search.strip():
        q = search.strip().lower()
        shown_rows = [r for r in shown_rows if any(q in str(v).lower() for v in r.values())]

    # Back to compact single-line rows. The earlier row_height=150 existed
    # only to stop a newline-joined "Missing" list being clipped -- now
    # that progress is reported as per-workflow counts and that column is
    # gone entirely, tall rows are just wasted space.
    # Row selection turns the Dashboard from a read-only report into a
    # way IN: it already knows where every product stands, and until now
    # you had to go and find that product again somewhere else to act.
    picked_row = st.dataframe(
        shown_rows, width="stretch", hide_index=True,
        on_select="rerun", selection_mode="single-row", key="dash_table",
        column_config={
            "Type": st.column_config.TextColumn(
                "Type", width="small",
                help="Multipack = pack images have been made for this product. "
                     "Single = the normal per-product image set."),
            "SKU": st.column_config.TextColumn("SKU", width="small",
                                               help="Northwind item number."),
            "ASIN": st.column_config.TextColumn("ASIN", width="small",
                                                help="Amazon listing, where known."),
            "Title": st.column_config.TextColumn("Title", width="medium"),
            "Brand": st.column_config.TextColumn(
                "Brand", width="small",
                help="Decides which rules from brand_rules.md are applied when "
                     "images are generated for it."),
            "Dimensions/Features/Scale": st.column_config.TextColumn(
                "Dimensions / Features / Scale", width="medium",
                help="Which of the three still need making."),
            "Background & In-Use": st.column_config.TextColumn(
                "Background & In-Use", width="medium",
                help="Which of the two still need making."),
            "Listing copy": st.column_config.TextColumn(
                "Listing copy", width="medium",
                help="Title/bullet candidates from the Listing Content tab. "
                     "“to pick from” means they were generated but nobody has "
                     "chosen one yet."),
            "Approved": st.column_config.NumberColumn("✓ Approved", width="small"),
            "Waiting": st.column_config.NumberColumn("⏳ Waiting", width="small"),
            "Rejected": st.column_config.NumberColumn("⚠ Rejected", width="small"),
        },
    )
    def _selected_rows(state) -> list:
        """Streamlit's dataframe selection has been both an object with
        .selection.rows and a plain mapping across versions, so read it
        without assuming which."""
        sel = getattr(state, "selection", None)
        if sel is None and isinstance(state, dict):
            sel = state.get("selection")
        if sel is None:
            return []
        rows = getattr(sel, "rows", None)
        if rows is None and isinstance(sel, dict):
            rows = sel.get("rows")
        return list(rows or [])

    sel = _selected_rows(picked_row)
    if sel:
        row = shown_rows[sel[0]]
        st.info(f"Selected **{row.get('Title') or row.get('SKU')}**")
        if st.button("Open this product", type="primary", key="dash_open_product"):
            open_product(str(row.get("SKU")))

    n_single = sum(1 for r in rows if r["Type"] == "Single")
    st.caption(
        f"Showing {len(shown_rows)} of {len(rows)} products "
        f"({n_single} single, {len(rows) - n_single} multipack). "
        "Click a row to open that product."
    )
    with st.expander("What the columns mean"):
        st.markdown(
            "- **The image columns** name what is still missing — "
            "`need scale`, `none yet`, or `✓ done`. They say which, not "
            "how many, because which is the thing you act on.\n"
            "- **✓ Approved** is what you actually have. **⏳ Waiting** needs "
            "someone to look. **⚠ Rejected** is how many attempts have "
            "failed — high numbers mean the product is fighting back, "
            "usually a photo problem rather than a prompt one.\n\n"
            "**This screen vs. Review Images** — this one is per PRODUCT: "
            "what exists, what's missing, where to point a run next. Review "
            "Images is per PICTURE: every individual file, its verdict, and "
            "approve or reject."
        )
    if skipped:
        st.caption(f"Not shown: {', '.join(skipped)} — no usable product photo on file yet, so there's nothing to report.")


# ---------------------------------------- Dimensions, Features & Scale Images

def overlay_history_dir(sku: str) -> Path:
    d = output_dir_for(sku) / "overlay_history"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _backup_current_overlay(sku: str, stem: str) -> Path | None:
    """Copies the CURRENT output/<sku>/{stem}.png (if it exists) into
    overlay_history/ with a timestamp, before it gets overwritten -- so
    Save is never a one-way door. Returns the backup path, or None if
    there was nothing to back up yet."""
    current = find_output_image(sku, stem)
    if current is None:
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = overlay_history_dir(sku) / f"{stem}_{ts}{current.suffix}"
    shutil.copy2(current, backup_path)
    return backup_path


_OVERALL_DIM_RE = re.compile(r'(\d+\.?\d*)\s*"?\s*(H|W|D|L)\b', re.IGNORECASE)


def _parse_overall_dimensions_from_features(features: list) -> dict[str, float]:
    """
    Real product bullets sometimes state overall dimensions as free text
    (e.g. "Overall dimensions: 42.5 - 46.3"H x 27.6"W x 29"D") even when
    the source system's own structured itemLength/itemWidth/itemHeight
    fields are incomplete -- confirmed on a real product (item 2554455,
    an office chair) where itemLength came back empty from ProductHub even
    though the real depth (29") was plainly stated in this bullet.

    Deliberately scoped to a bullet whose text contains "overall
    dimension" -- NOT scanning every bullet indiscriminately, since a
    real listing often ALSO states a sub-component's own size (this same
    chair's "Seat Size: 20.8in W x 19.2in D") that must not be mistaken
    for the product's own overall dimensions.

    Returns real axis LETTERS (H/W/D/L) as keys, not "dominant"/"other" --
    unlike a bare number, an explicit H/W/D label is a genuinely reliable
    signal (not a guess) for which axis is the hidden depth one, since a
    normal product photo shows Height and Width but not Depth.
    """
    for f in features:
        text = f if isinstance(f, str) else f.get("text", "")
        if "overall dimension" not in text.lower():
            continue
        found: dict[str, float] = {}
        for num, axis in _OVERALL_DIM_RE.findall(text):
            found[axis.upper()] = float(num)
        if found:
            return found
    return {}


_DIMENSION_LLM_CACHE_DIR = ROOT / "curated_listings" / "dimension_cache"


def _llm_parse_dimensions(sku: str, features: list, force: bool = False) -> dict[str, float]:
    """
    Fallback for `_parse_overall_dimensions_from_features` when the plain
    regex finds nothing -- confirmed necessary, not hypothetical: real
    bullets already on file in this small catalog use at least 3
    different formats ("...42.5 - 46.3\"H x 27.6\"W x 29\"D", "Medium
    size, 6.5 x 9.5 inches", "Measures 7.1 x 3.7 x 5.2 inches"), and the
    regex only understands the first. Reuses the same Anthropic client/
    model/JSON-extraction already proven in `amazon_title_generator.py`
    rather than a separate implementation.

    Cached at `curated_listings/dimension_cache/<sku>.json` -- a second
    call for the same sku costs nothing unless `force=True`, same
    idempotency pattern as every other LLM call in this app. Returns the
    SAME shape as the regex parser (`{"H":.., "W":.., "D":.., "L":..}`,
    whichever axes the text actually states) so callers don't need to
    know which parser produced the result -- and, like the regex
    result, this is only ever a PRE-FILL SUGGESTION, never written to
    product_data directly; a human still confirms and clicks Save.
    """
    cache_path = _DIMENSION_LLM_CACHE_DIR / f"{sku}.json"
    if not force and cache_path.exists():
        return json.loads(cache_path.read_text())
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return {}

    features_text = "\n".join(
        f"- {f if isinstance(f, str) else f.get('text', '')}" for f in features
    ).strip()
    if not features_text:
        return {}

    prompt = (
        "Here are the real bullet points for one product:\n\n"
        f"{features_text}\n\n"
        "If any bullet states the product's OVERALL physical size (not a "
        "sub-component like a seat, a pocket, a lid, or an accessory), "
        "extract the real numbers in inches. Respond with ONLY a JSON "
        "object using axis letters as keys: H for height, W for width, "
        "D for depth/thickness, L for length -- include only the axes "
        "the text actually states, as plain numbers (no units in the "
        "value itself). If a measurement is given as a range (e.g. "
        "\"42.5 - 46.3\"), use the larger number. If no overall size is "
        "stated anywhere in these bullets, respond with an empty JSON "
        "object: {}"
    )
    try:
        import anthropic
        client = anthropic.Anthropic()
        response = claude_call.create(client, 
            model=amazon_title_generator.MODEL, max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = amazon_title_generator._extract_json(response.content[0].text)
        result = {
            k.upper(): float(v) for k, v in raw.items()
            if k.upper() in {"H", "W", "D", "L"} and isinstance(v, (int, float)) and v > 0
        }
    except Exception:
        return {}

    _DIMENSION_LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(result))
    return result


def _suggested_dimension_values(sku: str, details: dict) -> list[str]:
    """
    Best real guess at the three photo-axis values [dominant, other,
    depth] for a product that has real measurements on file but no
    curated `dimensions` dict yet. Shared by the curation form (as its
    pre-filled values) and by `_auto_dimensions` (which turns them into
    a usable overlay straight away).

    Reads only already-available data -- ProductHub's `real_dimensions`, a
    regex-parsed "Overall dimensions" bullet, and any cached LLM
    extraction. Never makes an API call.
    """
    real_dims = details.get("real_dimensions") or {}
    parsed_bullet = _parse_overall_dimensions_from_features(details.get("features", []))
    llm_cache_path = _DIMENSION_LLM_CACHE_DIR / f"{sku}.json"
    llm_parsed = json.loads(llm_cache_path.read_text()) if llm_cache_path.exists() else {}
    axis_labeled = parsed_bullet or llm_parsed

    if "D" in axis_labeled:
        depth_str = f"{axis_labeled['D']:g} in"
        visible_sorted = sorted((v for k, v in axis_labeled.items() if k != "D"), reverse=True)
        dominant_str = f"{visible_sorted[0]:g} in" if len(visible_sorted) >= 1 else ""
        other_str = f"{visible_sorted[1]:g} in" if len(visible_sorted) >= 2 else ""
        return [dominant_str, other_str, depth_str]

    pool = {round(float(v), 3) for v in list(real_dims.values()) + list(axis_labeled.values())
            if isinstance(v, (int, float)) and v > 0}
    vals_sorted = sorted(pool, reverse=True)
    dominant_str = f"{vals_sorted[0]:g} in" if len(vals_sorted) >= 1 else ""
    other_str = f"{vals_sorted[1]:g} in" if len(vals_sorted) >= 2 else ""
    return [dominant_str, other_str, ""]  # depth blank -- no reliable axis signal in this fallback


def _auto_dimensions(sku: str, details: dict) -> tuple[dict, bool]:
    """
    Returns (dimensions_dict, was_auto_derived).

    Real bug this fixes (reported after a live demo, 2026-09-18, product
    495795 -- a file cabinet): a product onboarded from ProductHub gets
    `real_dimensions` but NOT the photo-axis `dimensions` dict, and
    `draw_dimensions_overlay` correctly draws no line for an axis with
    no stated value. Net effect from the user's side: they supplied a
    perfectly good hero photo and got back a "dimensions image" that was
    just the plain photo with no arrows and no numbers -- indistinguishable
    from the tool being broken, even though every individual piece was
    behaving as designed.

    Rather than leave that silent, this derives a usable dimensions dict
    from the real measurements already on file. It is explicitly a
    SUGGESTION, not curated data: it's returned with was_auto_derived=True
    so the caller can label it and prompt for confirmation, and it is NOT
    written to product_data -- saving stays an explicit human action in
    the curation form, matching this project's standing rule about not
    writing real product data without confirmation.
    """
    existing = details.get("dimensions") or {}
    if existing.get("length") or existing.get("height"):
        return existing, False

    dominant, other, depth = _suggested_dimension_values(sku, details)
    if not dominant:
        return existing, False  # genuinely nothing to work from -- don't invent numbers

    derived = {"height": dominant}  # "height" = the PCA-detected dominant photo axis
    if other:
        derived["length"] = other
    if depth:
        derived["width"] = depth
    return derived, True


def _dimension_curation_ui(sku: str, details: dict, hero_image: Image.Image) -> None:
    """
    Shown above the Dimensions/Scale panels when `details["dimensions"]`
    has no real length/height value yet -- the direct cause of "no line
    showing the dimensions" for a freshly onboarded product (e.g. via the
    live ProductHub lookup, which deliberately never sets this dict -- see
    CLAUDE.md's `NorthwindPIMBackend` notes: dimensions need a human to map
    a real spec onto the correct PHOTO axis, they can't be auto-filled).

    `dimensions`' "height"/"length" keys are NOT the real-world words --
    they're a selector for which DETECTED PHOTO AXIS gets which number
    ("height" = whichever axis is longer/dominant in this exact photo,
    "length" = the other one, "width" = depth/thickness, not visible).
    Detects and shows which axis is actually dominant in THIS photo so
    the person filling this in doesn't have to guess which of their two
    real measurements goes in which box.
    """
    dims = details.get("dimensions") or {}
    if dims.get("length") or dims.get("height"):
        return  # already has at least one real measurement -- nothing to do

    real_dims = details.get("real_dimensions") or {}
    features = details.get("features", [])
    parsed_bullet = _parse_overall_dimensions_from_features(features)
    # The cheap, free, instant regex is tried FIRST -- only fall back to
    # a real LLM call (below) when it finds nothing, so the common case
    # (a bullet already in the one format the regex understands) costs
    # nothing extra. Reads only the disk CACHE here (free) -- the actual
    # LLM call only happens if the user clicks the button further down.
    llm_cache_path = _DIMENSION_LLM_CACHE_DIR / f"{sku}.json"
    llm_already_tried = llm_cache_path.exists()
    llm_parsed = json.loads(llm_cache_path.read_text()) if llm_already_tried else {}
    axis_labeled = parsed_bullet or llm_parsed  # whichever one actually found something

    # A real spec (from ProductHub/Keepa's own itemLength/itemWidth/itemHeight
    # fields, a parsed "Overall dimensions" bullet, or an LLM extraction
    # from free-text bullets) is a real, usable NUMBER, but plain real_
    # dimensions carries no PHOTO-AXIS assignment -- it has no idea which
    # of its values is visually the longer side in THIS photo, vs. hidden
    # depth (this exact ambiguity is why `real_dimensions` and
    # `dimensions` are kept as two separate fields throughout this
    # project, see NorthwindPIMBackend's own notes).
    #
    # Axis-assignment logic lives in `_suggested_dimension_values` so the
    # form's pre-filled values and `_auto_dimensions`' automatic overlay
    # can never drift apart -- they are the same computation.
    suggested = _suggested_dimension_values(sku, details)

    # Collapsed, not expanded -- confirmed via direct feedback that
    # forcing this open read as a required step blocking the real work,
    # when it's genuinely optional: the three images below all generate
    # fine without it (the Dimensions one just has no measurement line).
    # Kept available rather than removed, since a Dimensions image with
    # no line is of little real use, and measurements can't be invented
    # -- fabricating a product spec would be a real compliance problem,
    # not just a quality one.
    with st.expander("Optional: add dimension measurements (no line on the Dimensions image without them)"):
        if real_dims or axis_labeled:
            st.write(
                "This product has no dimension line set up yet -- but real spec "
                "measurements ARE on file, pre-filled below. Double-check them "
                "against the actual photo's orientation, then save."
            )
            known_bits = [f"{k}: {v}\"" for k, v in real_dims.items()]
            known_bits += [f"{k}: {v}\"" for k, v in axis_labeled.items()]
            st.caption(f"Known specs on file: {', '.join(known_bits)}")
        else:
            st.write(
                "This product has no dimension measurements set up yet, so the "
                "Dimensions image just shows the plain photo with no line."
            )
            if llm_already_tried:
                st.caption(
                    "No spec measurements were found in the plain product data, "
                    "and an AI check of the product's bullet points didn't find "
                    "a stated overall size either."
                )
            else:
                st.caption("No spec measurements were found in the plain product data.")
                _warn_if_missing_env("ANTHROPIC_API_KEY", "trying AI extraction from the product bullets")
                if st.button("Try AI extraction from product bullets", key=f"dim_llm_{sku}"):
                    with st.spinner("Reading the product's bullet points…"):
                        # No force=True here on purpose -- this button
                        # only ever shows when nothing was found yet, and
                        # the function's own cache check means a real API
                        # call only happens once per sku, even if clicked
                        # again (e.g. after a page refresh) and even if
                        # the result turns out to be an empty {}
                        # (genuinely nothing found in the bullets) --
                        # avoids re-billing for the same negative result
                        # on every repeat click.
                        _llm_parse_dimensions(sku, features)
                    st.rerun()
            st.caption(
                "Type in real numbers below yourself if you know them "
                "(e.g. from the product's own listing or packaging)."
            )

        dominant_label = "the longer visible side"
        try:
            from pipeline.images.overlays import _detect_object_frame
            _, (_, _length_dir, height_dir, *_rest) = _detect_object_frame(hero_image)
            if abs(height_dir[0]) > abs(height_dir[1]):
                dominant_label = "the side that runs LEFT-to-RIGHT"
            else:
                dominant_label = "the side that runs TOP-to-BOTTOM"
            st.caption(f"In this photo, put the LONGER of your two measurements in the first box — {dominant_label}.")
        except Exception:
            pass

        c1, c2 = st.columns(2)
        with c1:
            dominant_val = st.text_input("Longer visible measurement (e.g. \"9.5 in\")",
                                          value=suggested[0], key=f"dim_dom_{sku}")
        with c2:
            other_val = st.text_input("Other visible measurement (optional)",
                                       value=suggested[1], key=f"dim_other_{sku}")
        depth_val = st.text_input(
            "Depth / thickness — only if you know it, not visible in this photo (optional)",
            value=suggested[2], key=f"dim_depth_{sku}",
        )
        if st.button("Save these measurements", key=f"dim_save_{sku}"):
            new_dims = {}
            if dominant_val.strip():
                new_dims["height"] = dominant_val.strip()
            if other_val.strip():
                new_dims["length"] = other_val.strip()
            if depth_val.strip():
                new_dims["width"] = depth_val.strip()
            if not new_dims:
                st.error("Enter at least one measurement before saving.")
            else:
                updates = {"dimensions": new_dims}
                if "width" not in new_dims:
                    # No real depth face known -- default to a text-only
                    # depth label (no line), the safe generic choice per
                    # CLAUDE.md's `has_depth_face` convention, rather than
                    # guessing a depth-line geometry that could be wrong.
                    updates["has_depth_face"] = False
                _update_product_details(sku, updates)
                st.success("Saved — click \"Generate new image\" below to see it.")
                st.rerun()


def _feature_anchor_ui(sku: str, details: dict, hero_image: Image.Image) -> None:
    """
    Shown above the Features panel when every feature is still a plain
    string (no `{"text": ..., "anchor": [x, y]}` dict) -- the direct
    cause of "just gives a list but doesn't point to areas in the
    image." Anchoring is deliberately a manual, human-confirmed step
    (see `draw_features_overlay`'s own docstring: "Only give a feature
    an anchor if it's genuinely visible... a fabricated pointer to the
    wrong spot is worse than no pointer at all") -- there's no reliable
    way to guess which pixel a feature description refers to, so this
    just makes doing it by hand fast: pick a feature, drag two sliders,
    see a live marker on the actual photo, save.
    """
    features = details.get("features", [])
    plain = [f for f in features if isinstance(f, str)]
    if not plain:
        return  # nothing left to anchor (either no features, or all anchored already)

    # Collapsed, not expanded -- same reasoning as the dimension panel
    # above, and even more clearly optional here: the Features image is
    # already complete and usable without any anchors (it just lists the
    # features beside the photo). Anchoring is pure polish -- a callout
    # line pointing at the real spot on the product -- so it has no
    # business being forced open as if it were a required step.
    with st.expander("Optional: point features at specific spots on the photo"):
        st.write(
            "Not required — without this, features simply show as a list beside "
            "the image, which is perfectly usable. If you'd rather have a callout "
            "line pointing at the real spot: pick a feature, drag the two sliders "
            "until the marker sits on it, then save. Only do this for something "
            "genuinely visible in this exact photo."
        )
        # An AI first pass, because doing this by hand for a whole
        # catalog is the real cost. Measured against the eight
        # products whose anchors were placed by hand earlier: median
        # 0.064 of the image away, 14 of 21 within 0.10 -- good enough
        # to position a slider, not good enough to trust unseen, which
        # is why it fills the sliders instead of saving anything.
        sug_key = f"anchor_sug_{sku}"
        ac1, ac2 = st.columns([2, 5])
        with ac1:
            if st.button("Suggest positions with AI", key=f"anchor_ai_{sku}",
                         disabled=not os.environ.get("ANTHROPIC_API_KEY"),
                         help="One call (~2c). Fills the sliders for features it can "
                              "genuinely locate, and says so when it can't. Always "
                              "check the marker before saving."):
                try:
                    from pipeline.images import ai_validate
                    with st.spinner("Looking at the photo…"):
                        st.session_state[sug_key] = {
                            s["text"]: s for s in ai_validate.propose_feature_anchors(
                                hero_image.convert("RGB"),
                                [f if isinstance(f, str) else f.get("text", "")
                                 for f in features],
                                details.get("title", ""))
                        }
                    st.rerun()
                except Exception as e:
                    st.error(f"Couldn't get suggestions: {e}")
        sugg = st.session_state.get(sug_key) or {}
        if sugg:
            n = sum(1 for s in sugg.values() if s["anchor"])
            with ac2:
                st.caption(f"Suggested a spot for {n} of {len(sugg)}. The rest describe "
                           f"something with no single place to point at (a material, a "
                           f"capacity, an overall look) — those stay as plain text.")

        choice = st.selectbox("Which feature?", plain, key=f"anchor_pick_{sku}")
        s = sugg.get(choice) or {}
        sx, sy = (s.get("anchor") or [0.5, 0.5])
        if s:
            st.caption(f"AI: {s['saw']}" if s.get("anchor")
                       else f"AI: {s['saw'] or 'could not locate this one'} — "
                            f"position the marker yourself, or leave this feature as text.")
        c1, c2 = st.columns(2)
        with c1:
            x = st.slider("Left → right position", 0.0, 1.0, float(sx),
                          key=f"anchor_x_{sku}_{choice[:20]}")
        with c2:
            y = st.slider("Top → bottom position", 0.0, 1.0, float(sy),
                          key=f"anchor_y_{sku}_{choice[:20]}")

        from PIL import ImageDraw
        preview = hero_image.convert("RGB").copy()
        draw = ImageDraw.Draw(preview)
        w, h = preview.size
        px, py = x * w, y * h
        r = max(14, w // 50)
        lw = max(3, w // 300)
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(220, 20, 20), width=lw)
        draw.line([px - r * 1.6, py, px + r * 1.6, py], fill=(220, 20, 20), width=lw)
        draw.line([px, py - r * 1.6, px, py + r * 1.6], fill=(220, 20, 20), width=lw)
        st.image(preview, caption="Drag the sliders until the marker sits on the right spot", width="stretch")

        if st.button("Save this location", key=f"anchor_save_{sku}"):
            new_features = []
            done = False
            for f in features:
                if not done and isinstance(f, str) and f == choice:
                    new_features.append({"text": f, "anchor": [round(x, 4), round(y, 4)],
                                         "anchor_source": "human"})
                    done = True
                else:
                    new_features.append(f)
            _update_product_details(sku, {"features": new_features})
            st.success("Saved — click \"Generate new image\" below to see it.")
            st.rerun()


def _overlay_hero_path(sku: str, details: dict, target: dict | None = None) -> Path | None:
    """Same file `pick_overlay_hero` would select, as a real path (for
    attaching/downloading), not a loaded PIL image.

    `target` carries the already-resolved photo for a product that
    isn't in the local catalog. Without it this looked only in
    `output/<sku>/`, so a ProductHub-only product -- whose photo was on
    screen and selected two panels up -- reported "No hero photo found
    to use as a reference" on the AI tabs. The overlay drawing itself
    had already been given the resolved image; only this path lookup was
    still local-only."""
    if details.get("overlay_hero") == "unopened":
        local = find_output_image(sku, "1_hero_unopened")
    else:
        local = find_output_image(sku, "2_hero_opened") or find_output_image(sku, "1_hero_unopened")
    if local:
        return local
    if target:
        opened = target.get("opened_path")
        unopened = target.get("unopened_path")
        chosen = unopened if details.get("overlay_hero") == "unopened" else (opened or unopened)
        if chosen and Path(chosen).exists():
            return Path(chosen)
    return None


# Per-image-type caveats for the AI versions. Module level (not rebuilt
# inside the render loop) so both the AI tab and anything else can use
# the same text. Each states the REAL measured risk for that type rather
# than one generic "review it carefully" notice.
AI_CAVEATS = {
    "4_dimensions": (
        "⚠️ **Measurements are the one thing to be careful with here.** A real "
        "side-by-side test found the AI version stacked a depth measurement "
        "end-to-end under the height arrow, implying a product nearly twice its "
        "real size. The \"Built here\" tab computes arrows from the actual photo, so "
        "it cannot make that mistake — prefer it when the numbers matter."
    ),
    "5_features": (
        "A real test found the AI version does a reasonably good job on feature "
        "callouts — but it has no way to know when it's UNSURE where a feature "
        "is, so it can point confidently at the wrong spot. It also regenerates "
        "the product rather than using the real photo pixels."
    ),
    "7_scale_comparison": (
        "The \"Built here\" tab sizes the reference object from the product's own "
        "measured pixels, so its proportions are correct by construction; an AI "
        "version's are not guaranteed. Check the relative sizes look truthful."
    ),
}


# --------------------------------------------------------------- Multipack

_GENERIC_ID_KEYWORDS = ["asin", "sku", "item", "model", "title", "product", "name", "description", "brand"]

# Priority order for AUTO-PICKING one identifier column (distinct from
# _GENERIC_ID_KEYWORDS above, which just scores "does this look like a
# product-list header row" for sheet/header-row detection). Northwind
# SKU/item number ranks above ASIN for the same real reason the Multipack
# bundle flow already resolves SKU before ASIN (`_resolve_bundle_
# reference`): a SKU resolves for free via the live ProductHub lookup this
# app already has, while an ASIN needs a separate, real-token-costing
# Keepa call. Confirmed real bug, 2026-09-16: the old plain "first column
# matching ANY keyword" logic picked ASIN over SKU whenever a sheet
# listed ASIN as an earlier (leftmost) column than SKU/Item Number, which
# is common in real content-team sheets (e.g. "ASIN, Northwind SKU,
# Product Description, ...").
_ID_COLUMN_PRIORITY = [
    ["sku", "item"],
    ["model"],
    ["asin"],
    ["title", "product", "name", "description"],
    ["brand"],
]


def _match_sku_in_local_data(value: str, products: dict[str, dict]) -> str | None:
    """
    Best-effort match of one value from the content team's sheet (could be a
    sku key, an item number, a model number, an Amazon ASIN, or a product
    title/description -- the real sheet's column conventions weren't known
    when this was written) against this project's local product_data/*.json.
    Checked fields, in order: the sku key itself, details.item_number,
    details.model_number, details.amazon_asins (an EXACT match -- most
    onboarded products already have their real ASIN recorded, and this is
    far more reliable than the fuzzy title match below, e.g. for matching a
    multipack's ASIN-resolved reference product), then a loose substring
    match against the title either direction as the last resort. Returns
    the matching sku key, or None if nothing looks like a real match --
    callers must handle "no local data for this SKU yet" as a real, expected
    case, not an error, since this sheet almost certainly lists SKUs this
    project hasn't onboarded yet.
    """
    v = str(value).strip().lower()
    if not v:
        return None
    for sku, data in products.items():
        details = data.get("details", {})
        if v == sku.lower():
            return sku
        if v == str(details.get("item_number", "")).strip().lower():
            return sku
        if v == str(details.get("model_number", "")).strip().lower():
            return sku
        if v in {str(a).strip().lower() for a in (details.get("amazon_asins") or [])}:
            return sku
        title = str(data.get("title", "")).lower()
        if title and (v in title or title in v):
            return sku
    return None


@st.cache_data(show_spinner=False, ttl=600)
def _fetch_live_product(item_number: str) -> dict | None:
    """
    Live lookup against the real Northwind PIM/ProductHub API (VPN required) --
    for a typed/uploaded value that doesn't match anything already set up
    locally, checks whether it's actually a real, existing product with
    real images before just calling it "not yet set up." Returns None on
    ANY failure (not a real item number, VPN not connected, network
    error, no product found, etc.) -- this is a nice-to-have enrichment,
    not a hard requirement, so a failure here degrades gracefully to the
    existing "not yet set up" messaging rather than blocking the picker.
    Cached for 10 minutes so re-rendering the same picker doesn't refire
    the same lookup on every rerun.
    """
    item_number = str(item_number).strip()
    if not item_number or not any(c.isdigit() for c in item_number):
        return None  # doesn't look like a real item number, don't bother
    try:
        return NorthwindPIMBackend().get_product(item_number)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=3600)
def _fetch_live_by_asin(asin: str) -> dict | None:
    """
    Resolves an Amazon ASIN into the SAME shape `_fetch_live_product`
    returns for a Northwind item number, so callers can accept either
    identifier without caring which one they got.

    Added 2026-09-18 -- previously only Northwind item numbers could be
    typed into these pages, because ProductHub is keyed by item number and
    has no ASIN reverse lookup. Keepa does have the ASIN, and (verified
    live against a real ASIN before relying on it) returns not just
    title/brand but an `images` array whose large variants are genuine
    full-size product photos -- e.g. B08512NSMW's MAIN image is a real
    2226x2560 JPEG served from Amazon's own CDN. That's big enough to
    use as a real reference photo, which is what makes full ASIN support
    possible rather than title-only.

    Costs a real Keepa token per lookup, so cached for an hour. Returns
    None on any failure, matching every other live-lookup path here.
    """
    found = _fetch_keepa_products((asin,)).get(asin)
    if not found or not found.get("title"):
        return None
    from pipeline.providers import fetch_keepa_competitors as _keepa
    images = _keepa.image_urls(found)
    return {
        "title": found["title"],
        "details": {
            "brand": found.get("brand") or "",
            "item_number": asin,
            "amazon_asins": [asin],
            "images": images,
            "features": [],
        },
    }


def _fetch_live_any(value: str) -> dict | None:
    """
    Resolves either a Northwind item number (via ProductHub) or an Amazon ASIN
    (via Keepa) into one normalized product record -- so every page that
    accepts a typed/uploaded identifier accepts both without the caller
    branching. Tries the free ProductHub lookup first for anything
    numeric-looking, since Keepa costs real tokens.
    """
    value = str(value).strip()
    if not value:
        return None
    if _looks_like_asin(value) and not value.isdigit():
        return _fetch_live_by_asin(value)
    live = _fetch_live_product(value)
    if live:
        return live
    # A value can look like an item number and still not be one -- fall
    # back to trying it as an ASIN rather than giving up.
    return _fetch_live_by_asin(value) if _looks_like_asin(value) else None


def _onboard_live_product(item_number: str, live_data: dict, image_url: str) -> str:
    """
    Downloads ONE real image and creates a local product_data/<item_
    number>.json + images/<item_number>/hero_unopened.jpg + output/
    <item_number>/1_hero_unopened.png (a direct, unmodified copy -- no
    auto-crop, matching this project's standing rule to never alter a
    real source photo without a human confirming it first; validate_
    hero_image's own pass/fail check, already shown on the Dashboard,
    surfaces if it needs manual work). Uses the real item number as the
    new sku key -- simple, guaranteed unique, and directly traceable
    back to the real product, rather than guessing a friendly slug.
    """
    sku = item_number
    img_dir = ROOT / "images" / sku
    img_dir.mkdir(parents=True, exist_ok=True)
    out_dir = output_dir_for(sku)
    out_dir.mkdir(parents=True, exist_ok=True)

    resp = requests.get(image_url, timeout=20)
    resp.raise_for_status()
    raw_path = img_dir / "hero_unopened.jpg"
    raw_path.write_bytes(resp.content)
    Image.open(raw_path).convert("RGB").save(out_dir / "1_hero_unopened.png")

    (PRODUCT_DATA_DIR / f"{sku}.json").write_text(json.dumps(live_data, indent=2))
    load_all_products.clear()  # bust the cache so the new product shows up immediately
    return sku


MAX_BATCH_SKUS = 10  # hard cap on how many SKUs one batch run can touch


def _ensure_in_catalog(review_key: str) -> None:
    """
    Adds a product to the local catalog at the moment its first image is
    GENERATED or SAVED, if it isn't there already.

    Direct answer to "why do I have to pick from products already set up
    here -- can't they be added automatically?" (2026-09-18), extended
    2026-09-21 to fire on GENERATE as well as save ("it should
    automatically be added if I save an image or generated an image").
    Both are explicit human actions on a real result -- unlike merely
    selecting a product or looking at a hero photo, which the user
    specifically said should NOT trigger it, since at that point nothing
    is confirmed. That line is what keeps the project's standing rule
    intact -- never write real product data without a human act -- while
    removing the separate "onboard" chore entirely.

    Silent no-op for anything already local, for multipack review keys
    (those aren't catalog products), and on any failure -- a lookup
    problem must never cost someone the save they just made.
    """
    try:
        if review_key.startswith("multipack"):
            return
        products = load_all_products()
        if review_key in products or _match_sku_in_local_data(review_key, products):
            return
        live = _fetch_live_any(review_key)
        images = (live or {}).get("details", {}).get("images", [])
        if not live or not images:
            return
        _onboard_live_product(str(review_key).strip(), live, images[0])
        st.caption(f"Added **{live.get('title', review_key)}** to this project's product list.")
    except Exception:
        return


def _resolve_lifestyle_target(
    sku: str | None, raw_value: str, products: dict, key_prefix: str,
) -> dict | None:
    """
    Resolves one picked entry into everything the Background & In-Use
    page needs -- title, details (for the scene brief), and reference
    photo paths -- from EITHER the local catalog or, failing that,
    ProductHub directly.

    Added 2026-09-17 so this page no longer requires a product to be
    "onboarded" first. Onboarding writes real files to disk
    (product_data/<sku>.json, images/<sku>/...) and is a genuine
    prerequisite for the Dimensions/Features/Scale page, which draws
    overlays ONTO the local photo file and reads measurements/feature
    anchors out of that JSON. This page needs neither: the photo is only
    ever used as a REFERENCE (attached to a prompt or sent to the API),
    and the scene brief only needs title/category/real_dimensions --
    all of which ProductHub already returns live. Multipack already proved
    this remote-photo pattern works; this brings the same to here, so
    onboarding is now only required where it's genuinely unavoidable.

    Returns None when nothing real could be resolved, so the caller can
    report that honestly rather than rendering a broken section.
    """
    if sku and has_hero_photo(sku):
        data = products[sku]
        return {
            "key": sku,
            "title": data.get("title", sku),
            "details": data.get("details", {}),
            "unopened_path": find_output_image(sku, "1_hero_unopened"),
            "opened_path": find_output_image(sku, "2_hero_opened") or find_output_image(sku, "1_hero_unopened"),
            "has_open_photo": find_output_image(sku, "2_hero_opened") is not None,
            "remote": False,
        }

    # A product can match locally but still have no usable photo (e.g.
    # one onboarded from a too-small thumbnail) -- in that case fall
    # through to ProductHub, but look it up by its REAL item number, not by
    # this project's own internal sku slug. Confirmed real bug, caught by
    # a live test: passing the slug ("7in_scissors_black") made the
    # ProductHub call fail, so a product that ProductHub can genuinely serve a
    # good photo for looked unresolvable.
    lookup_candidates = []
    if sku and sku in products:
        item_no = products[sku].get("details", {}).get("item_number")
        if item_no:
            lookup_candidates.append(str(item_no))
    lookup_candidates.append(str(raw_value))

    live = None
    for cand in lookup_candidates:
        live = _fetch_live_any(cand)
        if live:
            break
    if not live:
        return None
    images = live.get("details", {}).get("images", [])
    if not images:
        return None
    ident = str(live.get("details", {}).get("item_number") or raw_value).strip()
    photo = _pick_producthub_reference_image(ident, images, f"{key_prefix}_mref")
    if not photo:
        return None
    return {
        "key": ident,
        "title": live.get("title", ident),
        "details": live.get("details", {}),
        "unopened_path": photo,
        "opened_path": photo,
        # ProductHub gives several photos but no reliable "this one is the
        # opened state" signal, so this is treated as a single-photo
        # product -- the same path the local flow already takes when a
        # product genuinely has no separate opened photo.
        "has_open_photo": False,
        "remote": True,
    }


def _render_lifestyle_types(
    t: dict, which: str = "both", reference_location: str | None = None,
) -> None:
    """Background and/or in-use for ONE resolved product. Split out of
    the old standalone page (2026-09-21) so the merged Generate Images
    tab can render these beside the overlay types.

    `reference_location` names where the hero photo is already shown on
    the calling page, so the copy/paste tab points at it instead of
    rendering a second copy. None means it isn't shown anywhere else and
    this section should show it itself."""
    sku, details, title = t["key"], t["details"], t["title"]
    brief = build_scene_brief(title, details, has_open_photo=t["has_open_photo"])
    if which in ("both", "background"):
        if which == "both":
            st.markdown("### Background image")
        _generation_options(
            "batch", sku, "Background", "background_setting",
            _as_copilot_prompt(title, brief["background_prompt"]),
            reference_image_path=t["unopened_path"], product_title=title,
            reference_location=reference_location,
        )
    if which in ("both", "in_use"):
        if which == "both":
            st.markdown("### In-use image")
        _generation_options(
            "batch", sku, "In-use", "in_use",
            _as_copilot_usage_prompt(title, brief["usage_prompt"]),
            reference_image_path=t["opened_path"], product_title=title,
            reference_location=reference_location,
        )


_LIFESTYLE_SLOTS = [
    ("dimensions", "Dimensions", "4_dimensions"),
    ("features", "Features", "5_features"),
    ("scale", "Scale comparison", "7_scale_comparison"),
    ("background_setting", "Background scene", "3_background_setting"),
    ("in_use", "In-use", "6_in_use"),
]


_ASIN_RE = re.compile(r"[A-Za-z0-9]{10}")


def _looks_like_asin(value: str) -> bool:
    return bool(_ASIN_RE.fullmatch(value.strip()))


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_keepa_products(asins: tuple[str, ...]) -> dict[str, dict]:
    """
    Real title/brand/pack-quantity lookup for a MULTIPACK's own Amazon
    ASIN. Confirmed necessary rather than reusing the live ProductHub/
    NorthwindPIM lookup (`_fetch_live_product`) -- that's keyed by Northwind'
    internal item number, not an Amazon ASIN, and has no reverse lookup.
    Reuses `fetch_keepa_competitors.py`'s already-proven Keepa /product
    client (same real `KEEPA_API_KEY` already in `.env`, same schema
    confirmed live there) rather than a new client -- verified directly
    against a real ASIN (576346's own B01J1ZH8C2) before trusting the
    field names below: `title`, `brand`, `packageQuantity` all came back
    real and correct.

    Cached (1hr) since this spends real Keepa tokens (1 per ASIN, cheap
    but not free) -- no reason to re-spend on every Streamlit rerun for
    the same ASINs. Returns {} (never raises) if `KEEPA_API_KEY` isn't
    set or the lookup fails for any reason -- callers fall back to
    manual entry, same as every other live-lookup path in this app.
    """
    if not asins or not os.environ.get("KEEPA_API_KEY"):
        return {}
    try:
        from pipeline.providers import fetch_keepa_competitors as _keepa
        products = _keepa.fetch_products(list(asins))
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for p in products:
        asin = p.get("asin")
        if not asin:
            continue
        qty = p.get("packageQuantity")
        out[asin] = {
            "title": p.get("title") or "",
            "brand": p.get("brand") or p.get("manufacturer") or "",
            "pack_quantity": int(qty) if isinstance(qty, (int, float)) and qty and qty >= 2 else None,
            # Real full-size product photos -- Keepa's own `images` array,
            # whose `l` (large) variants are genuine high-res JPEGs on
            # Amazon's CDN (verified: a real 2226x2560). Carried through
            # so an ASIN can supply a usable REFERENCE photo, not just a
            # title (see `_fetch_live_by_asin`).
            "images": p.get("images") or [],
        }
    return out


_BUNDLE_FIELD_KEYWORDS = {
    # Ordered most-specific keyword first per field -- tried across ALL
    # columns before falling back to a less specific keyword, so e.g.
    # "northwind sku" (specific) is preferred over the bare "sku" match
    # when both are present, rather than whichever column happens to be
    # iterated first.
    "asin": ["asin"],
    "northwind_sku": ["northwind sku", "sku"],
    "product_description": ["product description", "description"],
    "pack_sizes": ["final suggested pack size", "suggested pack size", "pack size"],
    "brand": ["brand"],
    "current_pack_size": ["current pack size"],
    "highest_qty_bucket": ["highest qty", "qty bucket", "bucket"],
}
_BUNDLE_REQUIRED_FIELDS = ["asin", "northwind_sku", "product_description", "pack_sizes"]


_QTY_BUCKET_RE = re.compile(r"Qty\s*(\d+)\b")


_PRODUCTHUB_PREVIEW_CACHE_DIR = ROOT / "output" / "_producthub_preview_cache"


def _fetch_producthub_preview_image(sku: str, image_url: str, *, index: int = 0) -> Path | None:
    """
    Downloads (and caches) a real ProductHub product photo for use as a
    reference/comparison image BEFORE the product is formally onboarded
    -- confirmed via direct user feedback that requiring a full
    "Onboard this product" click just to unlock a real branding/color
    check was wrong: ProductHub's own real photo is already shown inline on
    the "Found in ProductHub" card, so there's no reason not to use it
    directly for the prompt reference and the deeper AI check too.
    Cached to disk by sku+index (not just sku -- a sku can have several
    real photos, see `_pick_producthub_reference_image`) so switching which
    one is selected doesn't just reuse a stale single cached file.
    Returns None on any download failure -- a best-effort enrichment,
    same fallback posture as every other live-lookup path in this app.
    """
    import io
    _PRODUCTHUB_PREVIEW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _PRODUCTHUB_PREVIEW_CACHE_DIR / f"{sku}_{index}.jpg"
    if cache_path.exists():
        return cache_path
    try:
        resp = requests.get(image_url, timeout=20)
        resp.raise_for_status()
        Image.open(io.BytesIO(resp.content)).convert("RGB").save(cache_path)
        return cache_path
    except Exception:
        return None


def _pick_producthub_reference_image(sku: str, images: list[str], key_prefix: str) -> Path | None:
    """
    ProductHub often returns SEVERAL real photos for one sku -- confirmed
    real, 2026-09-15: sku 633757's own images include a close-up of a
    single loose packet (the one ProductHub calls "primary") AND a genuine
    photo of the actual shipping box, as a secondary image. Blindly
    using images[0] (the old behavior) silently used whichever one
    ProductHub happens to call primary, with no awareness that a MULTIPACK
    image specifically needs the case/box shot, not a single-unit
    close-up -- confirmed as the direct, reported cause of a real
    generated composite showing loose packets instead of the box.
    There's no reliable signal in ProductHub's own data to tell which
    image is "the box" automatically, so this asks a human instead
    (same pattern this project already uses for `depth_side`/
    `has_depth_face`/feature anchors -- ask when automatic detection
    can't be trusted, rather than guess).

    Defaults to image 1 (index 0, i.e. the exact old behavior) when
    there's only one real image, or when nothing is picked yet -- so
    a product with just one real photo is completely unaffected.
    """
    if not images:
        return None
    if len(images) == 1:
        return _fetch_producthub_preview_image(sku, images[0], index=0)

    thumbs: list[tuple[int, Path]] = []
    for i, url in enumerate(images[:6]):
        p = _fetch_producthub_preview_image(sku, url, index=i)
        if p:
            thumbs.append((i, p))
    if not thumbs:
        return None
    if len(thumbs) == 1:
        return thumbs[0][1]

    # Rank them rather than defaulting to whichever ProductHub calls primary.
    # Scored with validate.score_hero_candidate -- the SAME measurements
    # that decide whether a photo is usable at all (clean white
    # background, how much of the frame the product fills, sharpness,
    # resolution), so ranking and validation can't disagree about what
    # "good" means. It is a heuristic and is presented as one: the
    # scores are shown and the choice stays overridable, because nothing
    # here can tell a single-unit close-up from the case/box shot a
    # multipack actually needs.
    ranked = _rank_hero_candidates(tuple(str(p) for _i, p in thumbs))
    best_pos = ranked["best"]
    st.caption(
        f"ProductHub has {len(thumbs)} real photos for this product. Image "
        f"{thumbs[best_pos][0] + 1} scores highest as a reference and is selected — "
        f"change it if a different one is right (for a multipack, the actual box or "
        f"case rather than a single-unit close-up)."
    )
    cols = st.columns(len(thumbs))
    for pos, (col, (i, p)) in enumerate(zip(cols, thumbs)):
        with col:
            st.image(str(p), width="stretch", caption=f"Image {i + 1}")
            score, failed = ranked["scores"][pos]
            st.caption(
                ("**Best match** · " if pos == best_pos else "")
                + f"score {score:.1f}"
                + (f" · weak on {', '.join(failed)}" if failed else " · passes every check")
            )
    labels = [f"Image {i + 1}" for i, _ in thumbs]
    choice = st.radio(
        "Use which photo as the reference?", labels, index=best_pos, horizontal=True,
        key=f"{key_prefix}_producthub_img_pick_{sku}",
    )
    chosen_i = int(choice.split()[1]) - 1
    return dict(thumbs)[chosen_i]


@st.cache_data(show_spinner=False)
def _rank_hero_candidates(paths: tuple[str, ...]) -> dict:
    """Scores cached by path -- re-ranking the same photos on every
    rerun would re-run real segmentation over several full-resolution
    images for no new information."""
    from pipeline.images import validate as _v
    images = [Image.open(p).convert("RGB") for p in paths]
    best, scored = _v.pick_best_hero(images)
    return {"best": best,
            "scores": [(sc, [n for n, (ok, _d) in res.checks.items() if not ok])
                       for sc, res in scored]}


# ---------------------------------------------------------------- Review Queue

# A run writes its state after every product. A lifestyle product takes
# roughly eight minutes, so a genuinely busy run can be quiet for a
# while -- but not for this long. Beyond it, the process is almost
# certainly gone.
RUN_STALE_MINUTES = 25


def _active_runs(include_stale: bool = False) -> list[tuple[Path, dict]]:
    """Runs that are genuinely still going.

    A run that dies -- killed, crashed, or a test harness that exited --
    leaves `phase: running` in its state file forever, and those then
    counted as live: five "runs already going" when two processes
    existed. Staleness is judged by when the file was last written,
    which is the only evidence available from another process.
    """
    out = []
    now = time.time()
    for f in sorted((ROOT / "batch_runs").glob("*/state.json"), reverse=True):
        try:
            state = json.loads(f.read_text())
        except Exception:
            continue
        if state.get("phase") != "running" or (f.parent / "STOP").exists():
            continue
        quiet_min = (now - f.stat().st_mtime) / 60
        state["_quiet_minutes"] = round(quiet_min, 1)
        state["_stale"] = quiet_min > RUN_STALE_MINUTES
        if state["_stale"] and not include_stale:
            continue
        out.append((f.parent, state))
    return out


def _clear_stale_runs() -> int:
    """Mark long-silent runs as ended, so they stop being counted."""
    n = 0
    for run_dir, state in _active_runs(include_stale=True):
        if not state.get("_stale"):
            continue
        try:
            f = run_dir / "state.json"
            s = json.loads(f.read_text())
            s["phase"] = "ended (no update for a long time — process gone)"
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(s, indent=1))
            os.replace(tmp, f)
            n += 1
        except Exception:
            pass
    return n


def _resolve_plan(identifiers: tuple[str, ...]) -> list[dict]:
    """What each typed identifier actually resolves to, plus every photo
    on offer for it. Cached because it makes real API calls."""
    out = []
    for ident in identifiers:
        # Keep WHY, don't flatten it. Every failure used to collapse into
        # an empty photo list, which the page then reported as "no
        # product or photo found" -- so a real bug (Keepa's image field
        # holds size records, not URLs, and requests.get raised on them)
        # read as a missing product and sent someone to check the
        # identifier instead.
        err = None
        try:
            photos = batch_runner.candidate_photos(ident)
        except Exception as e:
            photos, err = [], f"{type(e).__name__}: {e}"
        title, found = ident, False
        try:
            prod = batch_runner.resolve_product(ident)
            if prod:
                title, found = prod["title"], True
        except Exception as e:
            err = err or f"{type(e).__name__}: {e}"
        out.append({"identifier": ident, "title": title, "found": found,
                    "error": err, "photos": [str(p) for p in photos]})
    return out


@st.cache_data(show_spinner="Looking up products…")
def _resolve_plan_cached(identifiers: tuple[str, ...]) -> list[dict]:
    return _resolve_plan(identifiers)


# Above this many products, showing every reference photo is a wall of
# images rather than a check. Below it, show them all -- a typed list is
# short on purpose, and the photo is the thing being spent money on.
SHOW_PHOTOS_UPTO = 5


def _unit_photo_control(ident: str, entry: dict) -> None:
    """Report the cleaned single-unit photo, and allow a manual override.

    This is NOT a gate. A multipack run prepares its own unit photo
    before drawing anything -- detect, redraw once, proof-read the
    result against the original, use it only if every printed word
    still reads correctly (see batch_runner.prepare_unit_photo) -- so
    nobody has to press anything for a bulk run to come out right.

    What it removes is a loose serving-suggestion sample placed beside
    the pack, which is fine on a hero and wrong the moment the photo is
    copied once per unit. 7 of 10 real products sampled had one.
    """
    have = batch_runner.unit_photo(ident)
    if have:
        c1, c2 = st.columns([1, 4])
        with c1:
            st.image(str(have), width="stretch")
        with c2:
            st.caption("**Tiling this cleaned photo.** The loose sample beside "
                       "the pack was removed so it does not repeat, and the "
                       "printed text was read back against the original.")
            if st.button("Use the catalog photo instead", key=f"uprm_{ident}"):
                batch_runner.set_unit_photo(ident, "")
                st.rerun()
        return
    st.caption("If this photo has a loose sample beside the pack, the run will "
               "redraw it without one and check the printed text before using "
               "it \u2014 nothing to do here.")
    with st.expander("Do it now instead of during the run"):
        st.caption(f"About ${batch_runner.UNIT_EDIT_COST + batch_runner.UNIT_PROOF_COST + batch_runner.UNIT_KEPT_COST + batch_runner.UNIT_DETECT_COST:.2f} "
                   "and roughly a minute. The same thing the run does; only "
                   "useful if you want to see the result first.")
        if st.button("Prepare the unit photo now", key=f"uclean_{ident}"):
            with st.spinner("Checking, redrawing and proof-reading\u2026"):
                r = batch_runner.prepare_unit_photo(ident)
            msg = {"clean": "No loose items in this photo \u2014 nothing to change.",
                   "cleaned": "Cleaned and proof-read. Now in use.",
                   "have": "Already prepared."}.get(r["status"])
            if msg:
                st.success(msg)
            else:
                st.warning(f"Kept the catalog photo \u2014 {r['reason']}")
            st.rerun()


def _photo_row(entry: dict, multipack: bool = False) -> None:
    """One product's reference photo, with a picker when there is a choice.

    Shared by the short-list and long-list paths so the two cannot drift
    into disagreeing about which photo is selected or what gets written
    as the override.
    """
    ident, photos = entry["identifier"], entry["photos"]
    st.markdown(f"**{entry['title'][:80]}** · {ident}")
    if multipack:
        _unit_photo_control(ident, entry)
    if len(photos) == 1:
        c = st.columns([1, 4])[0]
        with c:
            st.image(photos[0], width="stretch")
        st.caption("The only photo available for this product, so nothing to choose.")
        return

    if multipack:
        _pack_photo_row(ident, photos)
        return
    ranked = _rank_hero_candidates(tuple(photos))
    current = batch_runner._photo_override(ident)
    default = photos.index(str(current)) if current and str(current) in photos \
        else ranked["best"]
    cols = st.columns(min(len(photos), 6))
    for pos, (col, path) in enumerate(zip(cols, photos)):
        with col:
            st.image(path, width="stretch")
            score, failed = ranked["scores"][pos]
            st.caption(("**best** · " if pos == ranked["best"] else "")
                       + f"{score:.1f}"
                       + (f" · weak on {failed[0]}" if failed else ""))
    pick = st.radio(
        "Use which?", [f"Photo {i + 1}" for i in range(len(photos))],
        index=default, horizontal=True, key=f"gp_{ident}",
        label_visibility="collapsed",
    )
    chosen = photos[int(pick.split()[1]) - 1]
    if str(current or "") != chosen:
        batch_runner.set_photo_override(ident, chosen)


def _pack_photo_row(ident: str, photos: list[str]) -> None:
    """The multipack picker: shows -- and sets -- the photo the RUN will
    copy, not the main-photo pick.

    The page used to show the main-photo ranking here, which picks the
    clearest single item (365376: photo 1, loose rolls), while the run
    separately chose the case shot (photo 3). So what you saw was not
    what got made, and changing it did nothing: the run read its own
    pack choice and ignored the override. Now both read and write the
    same record, `batch_runner.pack_photo`.

    Asking the picker costs about a cent a product, once; the choice is
    saved, so later visits and the run itself reuse it.
    """
    current = batch_runner.pack_photo(ident)
    if not current:
        with st.spinner("Finding the photo of one sellable unit…"):
            batch_runner.pick_pack_photo(ident)
        current = batch_runner.pack_photo(ident)
    default = photos.index(str(current)) if current and str(current) in photos else 0
    cols = st.columns(min(len(photos), 6))
    for pos, (col, path) in enumerate(zip(cols, photos)):
        with col:
            st.image(path, width="stretch")
            if pos == default and current:
                st.caption("**used for the multipack**")
    st.caption("For a multipack this is the photo copied once per unit, so it "
               "should show ONE unit as sold: the case or carton where there is one, "
               "not a single item from inside it.")
    pick = st.radio(
        "Use which?", [f"Photo {i + 1}" for i in range(len(photos))],
        index=default, horizontal=True, key=f"gpk_{ident}",
        label_visibility="collapsed",
    )
    chosen = photos[int(pick.split()[1]) - 1]
    if str(current or "") != chosen:
        # A human choice. Whether it shows a carton is not known, so it
        # is left unset -- that keeps the case framing rather than
        # guessing the no-box "group" framing.
        batch_runner._remember_pack_photo(ident, Path(chosen), {})


def _photo_choices(plan: list[dict], multipack: bool = False) -> None:
    """Only the products where there is genuinely a choice to make.

    Every product gets the best-scoring photo automatically. Showing a
    picker for all of them would be unusable past a handful, and showing
    none would hide the one case the scoring provably can't judge -- it
    can rank a clean shot above a cluttered one, but not a single-unit
    close-up against the case shot a multipack needs. So: auto-pick, and
    surface only the ambiguous ones.
    """
    ambiguous = [p for p in plan if len(p["photos"]) > 1]
    single = len(plan) - len(ambiguous)

    # With a short list, SHOW the photo that will be used -- every time,
    # including when there is only one and nothing to choose. A caption
    # saying "chosen automatically" with no picture told you nothing
    # about what you were about to spend money on, and was reported as
    # the picker having disappeared. Past a handful this becomes a wall
    # of images, so a longer list keeps the compact form below.
    if len(plan) <= SHOW_PHOTOS_UPTO:
        st.markdown("**Reference photo**")
        st.caption(
            "This is what every image is generated from. Where there is more than "
            "one, the best-scoring is picked for you — worth a look on a multipack, "
            "where the case or box shot is usually right rather than a single-unit "
            "close-up."
        )
        for entry in plan:
            _photo_row(entry, multipack)
        return

    if not ambiguous:
        st.caption(f"Reference photo chosen automatically for all {len(plan)} product(s) — "
                   f"each had only one photo available.")
        return
    st.caption(
        f"Reference photos chosen automatically. **{len(ambiguous)} of {len(plan)}** have "
        f"more than one photo — worth a look, especially for a multipack, where the case "
        f"or box shot is usually the right one rather than a single-unit close-up."
        + (f" The other {single} had only one photo each." if single else "")
    )
    with st.expander(f"Choose the reference photo for {len(ambiguous)} product(s)",
                     expanded=len(ambiguous) <= 3):
        for entry in ambiguous:
            _photo_row(entry, multipack)




def _brand_rules_ui() -> None:
    """View, edit and add the brand rules that go into every prompt.

    The rules live in brand_rules.md -- a business artifact, editable in
    any text editor and shared with the team by the same push as
    everything else. This is the in-app way at the same file, so nobody
    has to find it on disk to correct a color.
    """
    from pipeline.shared import brand_rules

    st.caption(
        "Sent with every image this app generates, and used for the color of "
        "the drawn dimension and feature overlays. A brand with nothing "
        f"recorded here inherits **{brand_rules.DEFAULT_BRAND}**'s rules."
    )
    known = brand_rules.known_brands()
    pick = st.selectbox(
        "Brand", known + ["+ Add a brand…"], key="br_pick",
        help="Everything not listed falls back to "
             f"{brand_rules.DEFAULT_BRAND}.")

    adding = pick == "+ Add a brand…"
    name = st.text_input("Brand name", key="br_name") if adding else pick

    # Detect from a product photo -- the answer is already in the
    # picture, so this beats typing a hex code from memory.
    st.markdown("**Read it off a product photo**")
    st.caption(
        "Pick a product of this brand: the wordmark's exact spelling and the "
        "lettering are read from the photo, and the brand color is MEASURED "
        "from the wordmark's own pixels rather than guessed. Check it before "
        "saving — the photo is the evidence."
    )
    products = load_all_products()
    opts = [s for s in products
            if not name or (products[s].get("brand") or "").lower() == name.lower()] \
        or list(products)
    d1, d2 = st.columns([3, 2])
    with d1:
        src = st.selectbox("Product photo to read", opts, key="br_src",
                           format_func=lambda s: f"{products[s].get('title', s)[:60]}")
    with d2:
        st.write("")
        if st.button("Read the branding", key="br_detect",
                     disabled=not os.environ.get("ANTHROPIC_API_KEY"),
                     help="One call, about 2 cents."):
            try:
                from pipeline.shared import brand_detect
                path = _overlay_hero_path(src, products[src])
                with st.spinner("Reading the wordmark…"):
                    st.session_state["br_found"] = brand_detect.detect_brand_style(
                        Image.open(path).convert("RGB"),
                        products[src].get("brand") or name)
                st.rerun()
            except Exception as e:
                st.error(f"Couldn't read it: {e}")

    found = st.session_state.get("br_found")
    prefill_prose, prefill_settings = "", {}
    if found:
        from pipeline.shared import brand_detect
        mc = found.get("measured_color") or {}
        f1, f2 = st.columns([3, 1])
        with f1:
            st.markdown(
                f"Wordmark **{found.get('wordmark') or '—'}** · "
                f"{found.get('typeface') or 'lettering not readable'}")
            if mc.get("hex"):
                st.markdown(
                    f"Color **{mc['hex']}** measured from "
                    f"{found.get('color_from', 'the photo')} "
                    f"(model called it *{found.get('color_name', '?')}*)")
            else:
                st.caption("No strong color found — this product's branding "
                           "may be printed in black, gray or metal.")
        with f2:
            if mc.get("hex"):
                st.color_picker("Measured", mc["hex"], key="br_swatch",
                                disabled=True, label_visibility="collapsed")
        prefill_prose, prefill_settings = brand_detect.as_markdown(found)

    parsed = brand_rules._parse()
    current = parsed.get(brand_rules._match(name) or "", {}) if name else {}
    prose = st.text_area(
        "Rules for this brand", key=f"br_prose_{name}",
        value=prefill_prose or current.get("prose", ""), height=170,
        help="Plain markdown. These exact words go into every prompt, so write "
             "them as instructions.")
    s1, s2 = st.columns(2)
    cur_set = current.get("settings", {})
    with s1:
        accent = st.text_input(
            "Accent color (hex)", key=f"br_accent_{name}",
            value=prefill_settings.get("accent_color")
                  or cur_set.get("accent_color", "#C81E1E"),
            help="Used for the arrows and callout text on the drawn overlays.")
    with s2:
        font = st.text_input(
            "Font family", key=f"br_font_{name}",
            value=cur_set.get("font_family", "DejaVu Sans, Arial, Helvetica"),
            help="Tried in order; the first one installed is used.")

    if st.button("Save these rules", key="br_save", type="primary",
                 disabled=not (name or "").strip()):
        settings = {}
        if accent.strip():
            settings["accent_color"] = accent.strip()
        if font.strip():
            settings["font_family"] = font.strip()
        brand_rules.upsert_brand(name, prose, settings)
        st.session_state.pop("br_found", None)
        st.success(f"Saved. **{name}** now applies to every image generated "
                   f"for that brand.")
        st.rerun()


def _brand_rules_menu() -> None:
    """The same editor as a header menu item, next to system status.

    Streamlit's own top-right hamburger only accepts Get help / Report a
    bug / About via `menu_items` -- it cannot host a custom action -- so
    this is a popover placed on the same header line instead.
    """
    with st.popover("🎨 Brand settings"):
        _brand_rules_ui()



@st.cache_data(show_spinner=False)
def _sheet_rows(sheet_path: str) -> list:
    """What the batch reader actually finds in an uploaded sheet."""
    try:
        cfg = batch_runner.BatchConfig(sheet=sheet_path)
        return batch_runner.load_sheet_skus(cfg)
    except Exception:
        return []



def _parse_batch_slice(text: str) -> tuple[int, int, str | None]:
    """"all" / "25" / "20-30" -> (offset, limit, error).

    One box instead of a radio plus a number plus a range mode. The
    numbers are 1-based positions in what is STILL TO DO (after
    already-approved products are skipped), so "20-30" is the 20th to
    the 30th of those, inclusive -- eleven products.

    Returns (0, 0) for "everything", and an error string rather than
    raising, so a half-typed range is a message instead of a crash.
    """
    t = (text or "").strip().lower()
    if not t or t in {"all", "everything", "0", "all that are left"}:
        return 0, 0, None
    m = re.fullmatch(r"(\d+)\s*[-–to]+\s*(\d+)", t)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if a < 1:
            return 0, 0, "A range starts at 1 — there is no product 0."
        if b < a:
            return 0, 0, f"That range runs backwards: {a} is after {b}."
        return a - 1, b - a + 1, None
    if re.fullmatch(r"\d+", t):
        return 0, int(t), None
    return 0, 0, f"Couldn't read \"{text}\" — use all, a number like 25, or a range like 20-30."


def _sheet_looks_multipack(sheet_path: str) -> bool:
    """Does this spreadsheet's own data say it is a multipack list?

    Same signal `_sheet_category_mismatch` warns on -- most rows naming
    a pack size -- used here to pick the right default instead of only
    complaining about the wrong one afterwards.
    """
    if not sheet_path:
        return False
    rows = _sheet_rows(sheet_path)
    if not rows:
        return False
    return sum(1 for r in rows if r.get("pack_quantities")) > len(rows) * 0.5


def _sheet_category_mismatch(sheet_path: str, category: str) -> str | None:
    """A sheet that does not match the chosen image set.

    Cheap to get wrong and expensive to discover afterwards: a multipack
    list run as lifestyle silently ignores every pack size, and a
    single-product list run as multipack builds everything at the
    fallback size.
    """
    if not sheet_path:
        return None
    rows = _sheet_rows(sheet_path)
    if not rows:
        return None
    with_packs = sum(1 for r in rows if r.get("pack_quantities"))
    if category == "lifestyle" and with_packs > len(rows) * 0.5:
        return (f"**This looks like a multipack list.** {with_packs} of "
                f"{len(rows)} rows name a pack size, but you have chosen the "
                f"lifestyle set — those pack sizes will be ignored and each "
                f"product will get dimensions, features, scale and two scenes "
                f"instead. Switch to **Multipack** if that is not what you meant.")
    if category == "multipack" and with_packs == 0:
        return (f"**This looks like a single-product list.** None of the "
                f"{len(rows)} rows names a pack size, so every one would be "
                f"built at the fallback size below. Switch to **Lifestyle** if "
                f"you meant the normal image set.")
    return None


def _confirm_facts_panel(skus: list, category: str, overlays: str) -> int:
    """Ask about facts that would otherwise be guessed, before a run.

    Scoped deliberately to what the run will actually make and to facts
    that would print something false or silently skip an image -- see
    image_facts.blocking_facts. Asking about everything uncertain came
    to 423 questions for this catalog; this is typically a handful.

    Returns how many are still unconfirmed, so the caller can say so
    without blocking the run: a measurement nobody has is a real state,
    and refusing to generate the OTHER four images because of it would
    be worse than proceeding and skipping the two that need it.
    """
    from pipeline.images import image_facts as pf

    if category != "lifestyle":
        return 0
    wanted = ["dimensions", "scale"]
    rows = []
    for sku in skus[:60]:                      # a form, not a report
        try:
            prod = batch_runner.resolve_product(sku)
        except Exception:
            continue
        if not prod:
            continue
        for fact in pf.blocking_facts(prod["details"], wanted):
            rows.append((sku, prod.get("title") or sku, fact))
    if not rows:
        return 0

    with st.expander(f"⚠ {len(rows)} product(s) need a measurement confirmed", expanded=False):
        st.caption(
            "These numbers get printed onto the dimensions and scale images, so a "
            "wrong one becomes a false claim on a listing photo. Where nothing is "
            "on file those two images are skipped rather than invented — the other "
            "images are unaffected either way."
        )
        for sku, title, fact in rows:
            st.markdown(f"**{title[:70]}**  ·  `{sku}`")
            if fact.confidence == "missing":
                st.caption("No measurement on file, from ProductHub or the product's own text.")
            else:
                st.caption(f"On file: `{fact.value}` — from **{fact.source}**, which "
                           f"this project has seen be wrong (an LLM once read a "
                           f"1.25in gusset as a product's size).")
            c1, c2, c3 = st.columns([1, 1, 1])
            longest = c1.text_input("Longest side (in)", key=f"cf_l_{sku}")
            other = c2.text_input("Other side (in)", key=f"cf_o_{sku}")
            if c3.button("Confirm", key=f"cf_go_{sku}"):
                try:
                    vals = {}
                    if longest.strip():
                        vals["height"] = float(longest)
                    if other.strip():
                        vals["length"] = float(other)
                    if vals:
                        pf.confirm(sku, "real_dimensions", vals)
                        load_all_products.clear()
                        st.success(f"Recorded for {sku}.")
                        st.rerun()
                    else:
                        st.warning("Enter at least the longest side.")
                except ValueError:
                    st.warning("Numbers only, in inches.")
            st.divider()
    return len(rows)



def page_generate():
    """
    One place to make images, at any scale.

    Three tabs used to do this -- one for a few products, one for
    multipacks, one for a spreadsheet -- which made "generate 3" and
    "generate 300" feel like different jobs when they are the same job.
    Everything now runs as a background process, so a single product and
    a whole sheet behave identically and the results land in the same
    place. Redoing one image lives in Review, where you are already
    looking at the image you want redone.
    """
    st.title("Generate Images")
    st.caption(
        "Enter products, choose what to make, and it runs in the background — closing "
        "this tab doesn't stop it. Everything lands in Review; nothing is ever promoted "
        "to a product's real image slot automatically."
    )

    st.subheader("1 · Which products?")
    typed = st.text_area(
        "Northwind SKUs / item numbers and/or Amazon ASINs",
        key="g_typed", on_change=_close_review_dialog, placeholder="24380494, B08512NSMW  633757",
        help="Separated by commas or spaces; the two can be mixed. Products that have "
             "never been used here work the same as ones that have.",
    )
    skus = [t for t in re.split(r"[,\s]+", typed or "") if t.strip()]
    up = st.file_uploader("…or upload a spreadsheet", type=["xlsx", "xls", "ods", "csv"],
                          key="g_sheet", on_change=_close_review_dialog,
                          help="Sheet, header row and identifier column are detected "
                               "automatically.")
    sheet_path = ""
    if up is not None:
        staged = ROOT / "batch_runs" / "_sheets"
        staged.mkdir(parents=True, exist_ok=True)
        # Named by CONTENT, not by the clock. A timestamped name meant
        # every single rerun wrote another copy of the same upload --
        # 975 copies and 535 MB of one spreadsheet -- and, because the
        # parse cache is keyed on the path, it also re-read the whole
        # multi-sheet workbook on every interaction.
        raw = up.getvalue()
        digest = hashlib.md5(raw).hexdigest()[:10]
        sheet_path = str(staged / f"{digest}_{up.name}")
        if not Path(sheet_path).exists():
            Path(sheet_path).write_bytes(raw)
        st.caption(f"Using **{up.name}**.")

        # Show what was actually read, and let rows be deselected before
        # anything is spent. A spreadsheet used to go straight into a
        # run with nothing on screen to confirm which products it found
        # or what pack sizes it read -- so a misread column was only
        # visible afterwards, in the images.
        rows = _sheet_rows(sheet_path)
        if rows:
            labels = []
            for r in rows:
                ident = r.get("identifier", "")
                qty = r.get("pack_quantities") or []
                labels.append(f"{ident}" + (f"  ·  pack {', '.join(map(str, qty))}"
                                            if qty else "  ·  no pack size in sheet"))
            st.markdown(f"**{len(rows)} product(s) read from the sheet.**")
            # A preview, not a tick-list. Ticking boxes does not scale to
            # hundreds of rows, and it is the wrong tool anyway: how MANY
            # to do is the "this time" control below, and which to skip is
            # handled by skipping what is already approved.
            with st.expander(f"Check what was read ({len(rows)} rows)"):
                import pandas as pd
                prev = pd.DataFrame([
                    {"Identifier": r.get("identifier", ""),
                     "Pack sizes": ", ".join(map(str, r.get("pack_quantities") or []))
                                   or "—",
                     "From sheet": r.get("sheet", "")}
                    for r in rows])
                st.dataframe(prev, width="stretch", hide_index=True, height=260)
                st.caption(
                    "To work through only some of them, use **how many this time** "
                    "below rather than picking rows — it takes the next N that "
                    "still need doing, so repeating the run continues the list."
                )
            # Drop specific products by SKU, for the occasional exception.
            drop_raw = st.text_input(
                "Leave out specific products (optional)", key="g_sheet_drop",
                placeholder="SKUs or ASINs, comma separated",
                help="For the odd row you know is wrong. Everything else in the "
                     "sheet is used.")
            drop = {d.strip().lower() for d in re.split(r"[,\s]+", drop_raw or "")
                    if d.strip()}
            if drop:
                kept = [r for r in rows
                        if str(r.get("identifier", "")).lower() not in drop]
                skus = list(dict.fromkeys(
                    skus + [r["identifier"] for r in kept]))
                sheet_path = ""
                st.caption(f"Leaving out {len(rows) - len(kept)}; "
                           f"using the other {len(kept)}.")
        else:
            st.warning("Couldn't read any products from that sheet.")

    if not skus and not sheet_path:
        st.info("Enter some SKUs or ASINs, or upload a spreadsheet, to continue.")
        # A run in flight has to stay visible -- and cancellable -- even
        # when the form is empty. Coming back to this tab with nothing
        # typed used to hide the progress panel and the Cancel button
        # along with it.
        _render_run_status()
        _render_batch_history()
        return

    st.subheader("2 · What should it make?")
    _CAT_OPTS = ["Lifestyle — dimensions, features, scale, background scene, in-use",
                 "Multipack — a pack hero image per pack size"]
    # A sheet whose rows carry pack sizes IS a multipack list, so start
    # on Multipack rather than making someone notice the mismatch
    # warning and switch. Written into session state before the radio is
    # created -- a keyed widget ignores `index=` once it has state -- and
    # only ONCE per uploaded sheet, so it is a starting point and not an
    # override that fights a deliberate choice on every rerun.
    if sheet_path:
        _seen = st.session_state.get("_g_cat_sheet")
        if _seen != sheet_path:
            st.session_state["_g_cat_sheet"] = sheet_path
            if _sheet_looks_multipack(sheet_path):
                st.session_state["g_category"] = _CAT_OPTS[1]
    category = st.radio(
        "Which set of images?", _CAT_OPTS,
        key="g_category", label_visibility="collapsed",
    )
    category = "lifestyle" if category.startswith("Lifestyle") else "multipack"
    _mismatch = _sheet_category_mismatch(sheet_path, category)
    if _mismatch:
        st.warning(_mismatch)
    pack_sizes = [2]
    max_packs = 0
    badge = "auto"          # only a multipack carries one; see the control below
    if category == "multipack":
        # BOTH pack controls live here, together. They were split --
        # this one at the top and a "Pack sizes per product" cap buried
        # in Options -- and read as the same setting twice. They are
        # genuinely different questions, so the fix is to put them side
        # by side and name them for what they each decide, not to drop
        # one.
        pc1, pc2 = st.columns(2)
        with pc1:
            raw = st.text_input(
                "Pack sizes to build", value="2", key="g_packs",
                help="One or several, e.g. 2, 3, 6 — an image is made for each. A "
                     "spreadsheet's own pack-size column wins where it has one; this "
                     "is what gets used for any row where it doesn't.")
            pack_sizes = [n for n in (int(m) for m in re.findall(r"\d+", raw or ""))
                          if n >= 2] or [2]
            # NOT a question for whoever is running this: the right
            # answer follows from the image itself. A badge exists to
            # state a count the picture cannot -- so it is drawn exactly
            # when fewer units are shown than the pack holds, and left
            # off when every unit is on screen, where it would be added
            # text restating something already visible (and Amazon
            # prohibits added text on a MAIN image). Since the stacking
            # work of 2026-10-19 a pack of up to 24 is usually shown in
            # full, so most images now correctly carry none.
            #
            # `--badge never|always` survives on the CLI for a one-off.
            badge = "auto"
        with pc2:
            if sheet_path:
                max_packs = int(st.number_input(
                    "Most sizes to take from any one row", 0, 20, 0, key="g_maxpacks",
                    help="0 = every size the sheet lists. That column often names five "
                         "or more candidates and each becomes its own image, so this "
                         "is the biggest multiplier on a multipack run — 122 products "
                         "is 913 images at every size, 253 at two."))
        if sheet_path:
            rows = _sheet_rows(sheet_path)
            n_missing = sum(1 for r in rows if not r.get("pack_quantities"))
            if n_missing:
                st.warning(
                    f"{n_missing} of {len(rows)} row(s) give no pack size, so they "
                    f"will use **{', '.join(str(n) for n in pack_sizes)}**. The other "
                    f"{len(rows) - n_missing} use their own.")
            else:
                st.caption("Every row names its own pack size, so the left-hand box "
                           "is only a fallback and won't be used.")

    # Two real choices, framed by what happens to the PRODUCT rather
    # than by which vendor is called. "replicate" and "builtin" were
    # never a meaningful choice for anyone using this: for overlays and
    # multipacks they are the same code and the same image at the same
    # (zero) cost, and the only difference was whether background/in-use
    # scenes could be made at all. Collapsed into one option that always
    # can.
    #
    # AI LEADS FOR BOTH, and for a multipack that reverses what this
    # file said a few hours earlier. The reversal is on evidence, and
    # the earlier number was wrong because it conflated two models:
    #
    #   AI multipacks a reviewer decided, before gpt-image-2.5-sunburst
    #   became the default on 2026-10-02:   3 approved / 688 rejected
    #   after it:                          51 approved /  75 rejected
    #
    # 0.4% against 40%. Quoting the pooled "93% rejected" as if it
    # described the current model was misleading, and it is corrected
    # here rather than quietly dropped.
    #
    # The other half is what tiling actually looks like on a wide pack.
    # A case of water is landscape with its branding running the full
    # width, so the 0.28 horizontal overlap that makes a stack read as a
    # stack covers "PURIFIED WATER" and the "24 pack" badge on every
    # unit except the last in each row -- nothing is off-canvas and the
    # audit passes, it just looks wrong. Compositing guarantees the
    # printing is real; it does not guarantee you can SEE it.
    _gen_labels = {
        "Redraw the product with AI": "openai",
        "Paste in the real product photo": "composite",
        "Just give me the prompts": "prompts-only",
    }
    # The default FOLLOWS THE CATEGORY, because the trade-off is not the
    # same for both. A multipack is real product photos on white, so
    # compositing adds nothing to go wrong and removes three whole
    # classes of defect; a lifestyle image pastes the product into a
    # GENERATED scene, where the composite's halo and lighting-match
    # problems bite and AI still leads.
    #
    # Evidence for the multipack half is a real reviewer's verdicts
    # (the creative team Coose, 2026-10-21): 118 AI-generated multipack images over
    # 22 SKUs, 38% approved. 23 of the 72 rejections were packaging
    # iconography the model redrew wrongly, 9 the wrong unit count, 5
    # inconsistent unit sizes, 17 a badge floating in white space --
    # and the compositor makes the first three impossible while showing
    # all N removes the badge.
    #
    # Written on a CATEGORY CHANGE only, guarded by the last category,
    # so it is a starting point and not an override that fights a
    # deliberate choice on every rerun. Same mechanism as the sheet ->
    # category default above.
    # Reverted 2026-10-21: AI is the default for multipacks too -- the
    # composite's tiled identical units looked artificial to the user,
    # who accepted AI's garbled fine print in exchange.
    _cat_default = "Redraw the product with AI"
    if st.session_state.get("_g_backend_cat") != category:
        st.session_state["_g_backend_cat"] = category
        st.session_state["g_backend"] = _cat_default
    if st.session_state.get("g_backend") not in _gen_labels:
        st.session_state["g_backend"] = _cat_default
    backend = _gen_labels[st.selectbox(
        "How should the product look?", list(_gen_labels), key="g_backend",
        help=(
            "**Redraw the product with AI** — one coherent photograph of the "
            "whole stack or scene. The only option that can misspell your "
            "branding, so the printed text is worth a look.\n\n"
            "**Paste in the real product photo** — your actual photograph is "
            "used, so logos and printed text are exactly right. For a "
            "multipack that means the same photo tiled once per unit, which "
            "is flawless on branding but can hide it: on a wide pack the "
            "overlap covers everything but the last unit in each row."
        ),
    )]

    with st.expander("Options"):
        c1, c2 = st.columns(2)
        with c1:
            quality = st.selectbox("OpenAI quality", ["low", "medium", "high"], index=1,
                                   key="g_quality",
                                   help="Changes rendering effort and cost ($0.009 / "
                                        "$0.034 / $0.133). It does NOT make a "
                                        "regenerated brand logo trustworthy — tested.")
            attempts = st.number_input(
                "Tries per image", 1, 6, 2, key="g_attempts",
                help="A failed image is regenerated, giving up early if the same problem "
                     "comes back twice.")
        with c2:
            if category == "lifestyle":
                ov = st.radio(
                    "Dimensions, features and scale images only",
                    ["AI-generated", "Drawn here from the real photo"],
                    index=0, key="g_overlays", horizontal=False,
                    help="This covers those three images only. The background and "
                         "in-use scenes follow the main choice above.",
                )
                overlays = "ai" if ov.startswith("AI") else "builtin"
            else:
                overlays = "builtin"
            cost_cap = st.number_input("Stop after spending ($)", 1.0, 5000.0, 250.0,
                                       step=25.0, key="g_cap")
            email = st.text_input("Email me when it finishes", key="g_email",
                                  placeholder="name\@northwind.example")
            if email and not os.environ.get("SMTP_HOST"):
                st.caption("⚠️ No SMTP_HOST configured — the report is still written to disk.")
        if overlays == "ai" and category == "lifestyle":
            st.caption(
                "⚠️ Dimensions, features and scale are measurements and callouts, not "
                "photography. A real test had the AI version stack a depth measurement "
                "under the height arrow, implying a product nearly twice its size. Drawn "
                "here they're computed from the photo and the real specs — and free."
            )
        _ml = batch_runner.machine_limits()
        auto_workers = st.checkbox(
            "Work out how many to run at once automatically", value=True, key="g_autow",
            help=f"This machine: {_ml['cpus']} CPUs, {_ml['ram_gb']} GB RAM. How many API "
                 f"calls run at once tunes itself during the run.")
        workers = "auto" if auto_workers else st.number_input(
            "Products at a time", 1, 32, 8, key="g_workers")
        skip_done = st.checkbox(
            "Skip anything already approved", value=True, key="g_skipdone",
            help="Approved IMAGES are skipped, not just wholly-finished products "
                 "— so a product with four of five signed off only makes the "
                 "fifth. Rejected and unreviewed ones are tried again; those are "
                 "exactly what a rerun is for.")
        # NOT a question either: measured, and only one answer holds
        # the size it is asked for. The prompt says 17% of the frame
        # width and overlapping the packs; four real runs on 2026-10-13
        # came back at 20.4%, 21.3%, 21.7% and 22.4%, every one floating
        # clear of the product, where drawing it is exactly 17.1% every
        # time, free and instant. `--stamp llm` survives on the CLI.
        # Drawn ON the top-right unit (2026-10-23, the design the creative team's team
        # and the platform lead approved): a plain red "N / PACK" circle, a quarter of
        # that unit's width, in empty packaging near its right edge. A
        # vision call finds the spot; the circle itself is drawn, so its
        # size and wording are exact. `--stamp llm` survives on the CLI.
        stamp = "drawn"
        cutout = st.checkbox(
            "Cut the product out instead of pasting its photo on a white patch",
            value=False, key="g_cutout",
            help="Background & in-use only, and only with 'Use the real product "
                 "photo'. The old way pastes the whole hero photo as a rectangle "
                 "and paints white around it to hide the seam — that white patch "
                 "covers 26-53%% of the scene and is what washes out nearby props. "
                 "This cuts the product out with a trained model (BiRefNet) and "
                 "pastes only the product, so the scene stays intact. Adds about "
                 "10 seconds the first time a photo is used, then it is cached.")
        st.caption(
            f"Images are checked by **{ai_validate.MODEL}**, about "
            f"${sum(ai_validate.cost_per_image()):.3f} per fully-checked image — more "
            f"than generating one costs. Set `VALIDATION_MODEL` in .env to try a cheaper "
            f"one, but run `test_validation_model.py` against it first: it compares a "
            f"candidate on images whose right answer is already known."
        )

    # "Take the NEXT N that still need doing" is about working through a
    # long list over several sittings, which is a spreadsheet's problem.
    # A hand-typed list is already the exact set someone wants, so
    # slicing it means nothing -- and the smallest slice on offer (10) is
    # bigger than most typed lists, which is how this surfaced: one typed
    # SKU shown beside options for 10/25/50/100.
    #
    # Reset the stored limit rather than just hiding the control. Leaving
    # a stale 25 from an earlier spreadsheet in session state would
    # silently cut a typed list down to 25 with nothing on screen saying
    # so -- a worse bug than the one being fixed.
    offset = 0
    if up is not None:
        # One box, three answers. A radio plus a number plus a range
        # mode would be three controls for one decision; "all", "25" and
        # "20-30" all read naturally as answers to the same question,
        # and a range is what lets a long sheet be split between people.
        slice_raw = st.text_input(
            "How many this time?", value="all", key="g_howmany",
            help="all · a number like 25 · a range like 20-30.\n\n"
                 "A plain number takes the NEXT N still to do, so pressing go "
                 "again another day continues the list. A range takes those "
                 "positions in the still-to-do list (20-30 is eleven products), "
                 "which is how two people split one sheet without overlapping.")
        offset, limit, slice_err = _parse_batch_slice(slice_raw)
        if slice_err:
            st.warning(slice_err + "  Using everything for now.")
    else:
        limit = 0
    st.session_state["g_limit"] = limit
    st.session_state["g_offset"] = offset

    if category == "lifestyle" and backend == "composite":
        st.caption(
            "⚠️ Background and in-use scenes will paste the real photo into a "
            "generated scene. Branding stays exact, but the product may look "
            "like it is floating above the surface. Choose **Redraw the product "
            "with AI** if a natural-looking scene matters more than exact "
            "printed text."
        )

    _batch_progress(skus, sheet_path, category, pack_sizes,
                    st.session_state.get("g_skipdone", True))

    if backend == "prompts-only":
        _render_prompts_only(skus, category, pack_sizes)
        _render_batch_history()
        return

    cfg_kwargs = dict(
        sheet=sheet_path, skus=skus, category=category, backend=backend,
        overlays=overlays, quality=quality, attempts=int(attempts),
        limit=int(limit) or None, offset=int(offset),
        cost_cap=float(cost_cap), notify_email=email or None,
        workers=workers, pack_sizes=pack_sizes, max_pack_sizes=int(max_packs),
        skip_done=bool(skip_done),
        cutout=bool(cutout),
        stamp=stamp,
        badge=badge,
        # Automatic, so nobody has to notice it. A multipack run
        # redraws a unit photo that has a loose serving-suggestion
        # sample beside the pack, proof-reads the redraw against the
        # original, and uses it only if every printed word still reads
        # correctly. `--no-unit-cleanup` on the CLI turns it off.
        unit_cleanup=True,
    )

    _unconfirmed = _confirm_facts_panel(skus, category, overlays)

    st.subheader("3 · The plan")
    if skus:
        plan = _resolve_plan_cached(tuple(skus))
        unresolved = [p["identifier"] for p in plan if not p["photos"]]
        if unresolved:
            # Per-identifier, because the reason genuinely differs: a
            # Northwind item number needs ProductHub, an ASIN needs Keepa, and
            # "we asked and it doesn't exist" is a different answer from
            # "we couldn't ask".
            by_ident = {p["identifier"]: p for p in plan}
            for ident in unresolved:
                row = by_ident.get(ident) or {}
                reason = _lookup_unavailable_reason(ident)
                if reason:
                    msg = reason
                elif row.get("found"):
                    # The product IS there; only its photos are not. A
                    # different answer, and a different thing to do about
                    # it, from "no such product".
                    msg = (f"found — **{row.get('title') or ident}** — but no usable "
                           f"photo came back, so there is nothing to generate from.")
                    if row.get("error"):
                        msg += f" ({row['error']})"
                elif _looks_like_asin(ident):
                    msg = ("no product found for that ASIN. ASINs are looked up through "
                           "Keepa; a brand-new listing may not be there yet.")
                else:
                    msg = ("no product or photo found. Check the identifier; some "
                           "northwind.example products genuinely aren't in ProductHub's API even "
                           "though the website has them.")
                st.warning(f"**{ident}** — {msg}")
        plan = [p for p in plan if p["photos"]]
        if not plan:
            _render_batch_history()
            return
        _photo_choices(plan, category == "multipack")

    est, err = _batch_estimate(cfg_kwargs)
    if err:
        st.error(f"Couldn't read that list: {err}")
        _render_batch_history()
        return

    a, b, c, d = st.columns(4)
    a.metric("Products", f"{est['products']:,}")
    b.metric("Images", f"{est['images']:,}")
    c.metric("Cost", f"${est['cost_min']:,.2f}–${est['cost_max']:,.2f}")
    d.metric("Time", f"{est['hours_min_parallel']:.1f}–{est['hours_max_parallel']:.1f} h")
    st.caption(
        f"{est['images_per_product']:.1f} images per product, {est['ai_images']:,} of them "
        f"AI-generated. The lower figure is everything passing first time; the upper one "
        f"is every image needing all {int(attempts)} tries — validation runs on each "
        f"attempt, so a failing image costs more than a passing one."
    )
    # Nudge rather than silently cap: dropping pack sizes the business
    # actually listed would be a worse default than showing the
    # multiplier and letting someone choose.
    if est["images"] > 300:
        bits = []
        if category == "multipack" and not max_packs:
            bits.append("capping **pack sizes per product** in Options — many sheet rows "
                        "list five or more candidates, and each is its own image")
        if not limit:
            bits.append("running **the first 20 products** first, which proves the sheet "
                        "was read correctly for a couple of dollars")
        if bits:
            st.info("That's a big run. Worth considering: " + "; and ".join(bits) + ".")
    if est["cost_max"] > cost_cap:
        st.warning(
            f"The upper estimate (${est['cost_max']:,.2f}) is above the ${cost_cap:,.2f} "
            f"cap, so a run where lots of images need retries would stop partway. Raise "
            f"the cap if you want it to finish regardless."
        )

    stale = [(d, s) for d, s in _active_runs(include_stale=True) if s.get("_stale")]
    if stale:
        sc1, sc2 = st.columns([2, 6])
        with sc1:
            if st.button(f"Clear {len(stale)} stalled run(s)", key="g_clear_stale"):
                st.success(f"Cleared {_clear_stale_runs()}.")
                st.rerun()
        with sc2:
            st.caption(
                f"{len(stale)} run(s) still say 'running' but have written nothing "
                f"for over {RUN_STALE_MINUTES} minutes — their process is almost "
                f"certainly gone. They are not counted below."
            )

    active = _active_runs()
    if active:
        st.warning(
            f"**{len(active)} run(s) already going** ("
            + ", ".join(f"{d.name}: {s.get('done', 0)}/{s.get('total', 0)} products"
                        for d, s in active)
            + "). Starting another adds to the same API budget and competes for the same "
              "rate limit. Stop one below if it isn't what you wanted."
        )
    # Prompts for the SAME plan, at any size. The "Just give me the
    # prompts" generator is capped at five products because it renders
    # each one for copying; this just writes them all out, so it works
    # for a whole sheet.
    with st.expander("…or save the prompts instead of generating"):
        st.caption(
            "Builds every prompt this run would send and writes them to files "
            "plus one spreadsheet, tagged with SKU and ASIN. Nothing is "
            "generated and nothing is spent — use it to run them elsewhere, or "
            "to see exactly what would be asked for."
        )
        if st.button("Build and save the prompts", key="g_save_prompts"):
            _save_plan_prompts(cfg_kwargs, category, pack_sizes)

    if email:
        if os.environ.get("SMTP_HOST"):
            st.caption(f"✅ A finished-notification will go to **{email}** via "
                       f"`{os.environ['SMTP_HOST']}`.")
        else:
            st.warning(
                f"**No email will be sent.** An address is set ({email}) but "
                f"`SMTP_HOST` is not configured, so the notification is skipped "
                f"— the run still writes its report and everything lands in "
                f"Review. Add SMTP_HOST / SMTP_USER / SMTP_PASSWORD to `.env` "
                f"to switch it on."
            )

    _plan_mismatch = _sheet_category_mismatch(sheet_path, category)
    if _plan_mismatch:
        st.error("⚠️ " + _plan_mismatch)

    confirmed = st.checkbox("Yes — start generating", key="g_confirm")
    if st.button("Generate", type="primary", disabled=not confirmed, key="g_go"):
        # A run is a separate process told only this command line, so a
        # setting missing from it reverts to the default with nothing
        # said -- which is how a requested 10-pack came back as the
        # default 2-pack. Refuse rather than spend real money and time
        # on settings that are not the ones on screen.
        _drift = _launch_args_cover_config(cfg_kwargs)
        if _drift:
            st.error("Not starting — these settings would not reach the run:\n\n"
                     + "\n".join(f"- {d}" for d in _drift))
            _render_batch_history()
            return
        _launch_batch(cfg_kwargs)
        st.session_state["g_watching"] = True
        # Watch runs that start from NOW. Picking "the newest state.json"
        # showed the PREVIOUS run's finished state for the first minutes
        # of a new one, because state.json is not written until the run
        # has something to report -- which is how a 17-product run kept
        # announcing "Done. 10 images".
        st.session_state["g_watch_after"] = time.time() - 5
        st.rerun()

    _render_run_status()
    _render_batch_history()


def _ack_finished_run() -> None:
    """Visiting Review Images is the acknowledgement the banner asks for.

    The "Done -- they're waiting in Review Images" banner has one job:
    send you there. Once you have been, it is spent, but it used to sit
    on the Generate tab until someone found the Dismiss button, which
    reads as the app failing to notice what you just did.

    Only clears a FINISHED run. A run still in flight keeps its progress
    bar and its Cancel button, which is the one case where popping over
    to Review and back must not throw the controls away.
    """
    if not st.session_state.get("g_watching"):
        return
    after = st.session_state.get("g_watch_after", 0)
    try:
        runs = [p for p in (ROOT / "batch_runs").glob("*/state.json")
                if p.parent.stat().st_mtime >= after]
        if not runs:
            return
        runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        if json.loads(runs[0].read_text()).get("phase") != "running":
            st.session_state["g_watching"] = False
    except Exception:
        pass            # never let a status nicety break the Review page


def _render_run_status() -> None:
    """Says plainly whether the work is still going or finished.

    The run is a background process, so without this the only evidence
    it had finished was images quietly appearing in another tab --
    reported as "I don't know if it is done". It refreshes itself while
    a run is in flight rather than relying on someone knowing to reload.
    """
    if not st.session_state.get("g_watching"):
        return
    after = st.session_state.get("g_watch_after", 0)
    runs = [p for p in (ROOT / "batch_runs").glob("*/state.json")
            if p.parent.stat().st_mtime >= after]
    if not runs:
        st.divider()
        st.info("**Starting…** the run is spinning up; this will show progress "
                "as soon as it reports in.")
        try:
            time.sleep(3)
            st.rerun()
        except Exception:
            pass
        return
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    try:
        state = json.loads(runs[0].read_text())
    except Exception:
        return

    st.divider()
    done, total = state.get("done", 0), state.get("total", 0)
    imgs, imgs_total = state.get("images_done", 0), state.get("images_total", 0)
    if state.get("phase") == "running":
        st.info("**Working…** it keeps going if you close this tab.")
        st.progress(min(1.0, (imgs / imgs_total) if imgs_total else 0.0),
                    text=f"{imgs} of about {imgs_total} images"
                         + (f" · {state.get('current')}" if state.get("current") else ""))
        st.caption(f"{done} of {total} products finished · "
                   f"about ${state.get('cost', 0):,.2f} so far")
        # Cancel, right where the progress is -- it used to live only in
        # the run-history list further down, which is not where you are
        # looking when you decide to stop something.
        run_dir = runs[0].parent
        sc1, sc2 = st.columns([2, 6])
        with sc1:
            if (run_dir / "STOP").exists():
                st.button("Stopping…", disabled=True, key="g_stopping")
            elif st.button("Cancel this run", key="g_stop_now"):
                (run_dir / "STOP").write_text("canceled from the app\n")
                st.rerun()
        with sc2:
            if (run_dir / "STOP").exists():
                st.caption("Asked to stop — it finishes the image it is on, then "
                           "writes its report. Everything already made is kept.")
            else:
                st.caption("Finishes the image it is on, then stops and writes its "
                           "report. Nothing already generated is lost.")
        # Refreshes itself, so "is it done yet" never needs a manual reload.
        try:
            time.sleep(4)
            st.rerun()
        except Exception:
            pass
    else:
        st.success(
            f"**Done.** {imgs or done} image(s) across {total} product(s) in "
            f"{state.get('elapsed_sec', 0)/60:.1f} minutes, about "
            f"${state.get('cost', 0):,.2f}. They're waiting in **Review Images** — "
            f"nothing has been published until you approve it there."
        )
        st.caption(f"Run {runs[0].parent.name}")
        # No "take me there" button: st.tabs has no API to select a tab
        # programmatically, and a button that silently does nothing is
        # worse than a sentence telling you where to click.
        st.caption("Open the **Review Images** tab at the top to go through them.")
        if st.button("Dismiss", key="g_dismiss"):
            st.session_state["g_watching"] = False
            st.rerun()



def _save_prompts_ui(collected: list, category: str, pack_sizes: list) -> None:
    """Build every prompt for the chosen products and keep them.

    Saved as files AND offered as one spreadsheet, because the two get
    used differently: a file per prompt is what you paste into Copilot,
    the sheet is what you hand to someone else or keep as a record of
    what was asked for. Each is tagged with the SKU and ASIN so it can
    be matched back to a product later.
    """
    if not collected:
        return
    st.divider()
    st.subheader("Save these prompts")
    st.caption(
        "Writes one text file per prompt under `prompts/`, and gives you the "
        "same set as a spreadsheet. Nothing is generated and nothing is spent."
    )
    if not st.button("Build and save the prompts", key="po_save", type="primary"):
        return

    from pipeline.images import batch_runner as B
    rows, written = [], 0
    out_dir = ROOT / "prompts" / f"{datetime.now():%Y%m%d_%H%M%S}"
    cfg = B.BatchConfig(sheet="", category=category, backend="openai",
                        overlays="ai", pack_sizes=list(pack_sizes))
    runner = B.Runner(cfg, B.BATCH_ROOT / "_prompts_only")
    runner.say = lambda *_a: None
    for entry in collected:
        ident = entry["ident"]
        product = B.resolve_product(ident)
        if not product:
            continue
        det = product.get("details", {}) or {}
        asins = det.get("amazon_asins") or []
        types = (["background_setting", "in_use"] if category == "lifestyle"
                 else [f"multipack_{q}pack_clean" for q in pack_sizes])
        for image_type in types:
            qty = None
            m = re.search(r"multipack_(\d+)pack", image_type)
            if m:
                qty = int(m.group(1))
            try:
                text = runner._prompt_for(product, image_type, pack_quantity=qty)
            except Exception as e:
                text = f"(could not build: {e})"
            if not text:
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            fp = out_dir / f"{ident}_{image_type}.txt"
            fp.write_text(text)
            written += 1
            rows.append({
                "SKU": det.get("item_number") or ident,
                "ASIN": ", ".join(asins) if isinstance(asins, list) else str(asins or ""),
                "Product": product.get("title", ""),
                "Image": image_type,
                "Prompt": text,
                "Saved to": str(fp.relative_to(ROOT)),
            })
    if not rows:
        st.warning("Nothing to save — none of those products resolved.")
        return
    st.success(f"Saved {written} prompt file(s) to `{out_dir.relative_to(ROOT)}`.")
    import io as _io

    import pandas as pd
    df = pd.DataFrame(rows)
    buf = _io.BytesIO()
    try:
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            df.to_excel(xl, index=False, sheet_name="Prompts")
        data, name, mime = (buf.getvalue(), f"prompts_{datetime.now():%Y%m%d_%H%M}.xlsx",
                            "application/vnd.openxmlformats-officedocument."
                            "spreadsheetml.sheet")
    except Exception:
        data, name, mime = (df.to_csv(index=False).encode(),
                            f"prompts_{datetime.now():%Y%m%d_%H%M}.csv", "text/csv")
    st.download_button(f"⬇ Download all {len(rows)} prompts (Excel)", data=data,
                       file_name=name, mime=mime, key="po_dl")
    st.dataframe(df[["SKU", "ASIN", "Image", "Saved to"]],
                 width="stretch", hide_index=True)



def _batch_progress(skus: list, sheet_path: str, category: str,
                    pack_sizes: list, skip_done: bool) -> None:
    """How much of this list is already done, and what this run will take.

    The thing that makes a long list workable across several sittings:
    it counts what has been approved already rather than assuming a run
    starts from the top, so "do 50" means the next 50 outstanding, not
    the first 50 in the file.
    """
    try:
        cfg = batch_runner.BatchConfig(
            sheet=sheet_path or "", skus=list(skus), category=category,
            pack_sizes=list(pack_sizes))
        items = ([{"identifier": s, "pack_quantities": list(pack_sizes)} for s in skus]
                 if skus else batch_runner.load_sheet_skus(cfg))
    except Exception:
        return
    if not items:
        return
    todo, done = (batch_runner.split_done(
        items, category,
        batch_runner.LIFESTYLE_TYPES if category == "lifestyle" else [])
        if skip_done else (items, []))
    limit = int(st.session_state.get("g_limit", 0) or 0)
    offset = int(st.session_state.get("g_offset", 0) or 0)
    sliced = todo[offset:]
    this_run = min(len(sliced), limit) if limit else len(sliced)

    pct = len(done) / len(items) if items else 0
    st.progress(pct, text=f"{len(done)} of {len(items)} product(s) approved so far")
    if not todo:
        st.success("Everything on this list is already approved — nothing left to do.")
        return
    after = len(todo) - this_run - offset
    st.caption(
        f"**This run: {this_run} product(s).** {len(todo)} still need doing"
        + (f" (skipping the first {offset})" if offset else "")
        + (f"; {after} would be left for next time." if after
           else (" — the rest of the list." if offset else " — all of them."))
        + ("" if skip_done else "  (Skip is off, so already-approved products "
                                "will be redone.)")
    )


def _render_prompts_only(skus: list[str], category: str, pack_sizes: list[int]) -> None:
    """The run-it-yourself path: prompts to paste into Copilot/ChatGPT,
    and a box to upload what comes back. Kept for a handful of products
    at a time -- it is inherently manual, so a spreadsheet of hundreds
    is the wrong shape for it."""
    if not skus:
        st.info("Prompts are for working through a few products by hand — enter SKUs "
                "above rather than uploading a sheet.")
        return
    if len(skus) > 5:
        st.warning(f"Showing the first 5 of {len(skus)} — prompts are meant for a few at "
                   f"a time. Use one of the other generators for the rest.")
        skus = skus[:5]
    if category == "lifestyle":
        st.caption(
            "Prompts cover the two scene images (background and in-use). Dimensions, "
            "features and scale aren't prompts — they're drawn here from the photo and "
            "the real specs, so pick any other generator to have those made too."
        )
    products = load_all_products()
    collected: list[dict] = []
    for ident in skus:
        target = _resolve_lifestyle_target(
            _match_sku_in_local_data(ident, products), ident, products, "po")
        if not target:
            st.warning(f"Couldn't resolve {ident}.")
            continue
        collected.append({"ident": ident, "target": target})
        st.divider()
        st.subheader(target["title"])
        hero = target.get("unopened_path") or target.get("opened_path")
        if hero and Path(hero).exists():
            _show_reference_photo(Path(hero), f"po_hero_{ident}")
        if category == "lifestyle":
            _render_lifestyle_types(target, which="both",
                                    reference_location="at the top of this product's section")
        else:
            for qty in pack_sizes:
                st.markdown(f"### {qty}-pack")
                common = dict(
                    brand=target["details"].get("brand", "Northwind"),
                    small_pack_threshold=suggest_small_pack_threshold(target["details"]),
                    representative_count=suggest_representative_count(
                        target["details"], pack_quantity=qty),
                )
                # Same fork the batch runner makes: when one unit is
                # already a case, a bundle means cases, not the loose
                # contents. See multipack.detect_unit_pack_size.
                unit_pack = detect_unit_pack_size(target["title"], target["details"])
                if unit_pack:
                    st.caption(f"One unit of this product is already a {unit_pack}-count "
                               f"pack, so a {qty}-pack means {qty} of those.")
                    result = build_bundle_multipack_prompt(
                        target["title"], qty, unit_pack_size=unit_pack, **common)
                else:
                    result = build_multipack_prompt(target["title"], qty, **common)
                _prompt_and_upload_section(
                    f"po{qty}", target["key"], 1, "Main",
                    f"multipack_{qty}pack_clean", result.clean_hero_prompt,
                    reference_image_path=Path(hero) if hero else None,
                    product_title=target["title"],
                    reference_location="at the top of this product's section")
                if result.sticker_rollover_prompt:
                    _prompt_and_upload_section(
                        f"po{qty}", target["key"], 3, "Sticker",
                        f"multipack_{qty}pack_sticker", result.sticker_rollover_prompt,
                        reference_image_path=Path(hero) if hero else None,
                        product_title=target["title"],
                        reference_location="at the top of this product's section")

    _save_prompts_ui(collected, category, pack_sizes)


@st.cache_data(show_spinner=False)
def _batch_estimate_cached(key: str, cfg_json: str) -> tuple[dict | None, str]:
    """Cached on the exact settings, so the estimate refreshes when
    something changes but a sheet isn't re-parsed on every rerun."""
    cfg_kwargs = json.loads(cfg_json)
    try:
        cfg = batch_runner.BatchConfig(**cfg_kwargs)
        if cfg.skus:
            rows = [{"identifier": s, "pack_quantities": list(cfg.pack_sizes)}
                    for s in cfg.skus]
        else:
            rows = batch_runner.load_sheet_skus(cfg)
        if cfg.limit:
            rows = rows[:cfg.limit]
        return batch_runner.estimate(cfg, rows), ""
    except Exception as e:
        return None, str(e)


def _batch_estimate(cfg_kwargs: dict) -> tuple[dict | None, str]:
    payload = json.dumps(cfg_kwargs, sort_keys=True, default=str)
    return _batch_estimate_cached(payload, payload)



def _save_plan_prompts(cfg_kwargs: dict, category: str, pack_sizes: list) -> None:
    """Write out the prompts for everything in the current plan.

    Uses the same resolution and prompt-building the run itself would,
    so what lands in the file is exactly what would have been sent --
    not an approximation of it.
    """
    import io as _io

    import pandas as pd

    from pipeline.images import batch_runner as B

    cfg = B.BatchConfig(**cfg_kwargs)
    try:
        items = ([{"identifier": s, "pack_quantities": list(pack_sizes)}
                  for s in cfg.skus] if cfg.skus else B.load_sheet_skus(cfg))
    except Exception as e:
        st.error(f"Couldn't read the product list: {e}")
        return
    if cfg.skip_done:
        items, _done = B.split_done(
            items, category, B.LIFESTYLE_TYPES if category == "lifestyle" else [])
    if cfg.limit:
        items = items[:cfg.limit]
    if not items:
        st.info("Nothing left to build prompts for.")
        return

    runner = B.Runner(cfg, B.BATCH_ROOT / "_prompts_only")
    runner.say = lambda *_a: None
    out_dir = ROOT / "prompts" / f"{datetime.now():%Y%m%d_%H%M%S}"
    rows, unresolved = [], 0
    bar = st.progress(0.0, text="Building prompts…")
    for i, item in enumerate(items, 1):
        ident = item["identifier"]
        product = B.resolve_product(ident)
        if not product:
            unresolved += 1
            bar.progress(i / len(items)); continue
        det = product.get("details", {}) or {}
        asins = det.get("amazon_asins") or []
        if category == "lifestyle":
            types = list(B.LIFESTYLE_TYPES)
        else:
            sizes = item.get("pack_quantities") or list(pack_sizes)
            types = [f"multipack_{q}pack_clean" for q in sizes]
        for image_type in types:
            m = re.search(r"multipack_(\d+)pack", image_type)
            try:
                text = runner._prompt_for(
                    product, image_type,
                    pack_quantity=int(m.group(1)) if m else None)
            except Exception as e:
                text = f"(could not build: {e})"
            if not text:
                continue                    # drawn here, so there is no prompt
            out_dir.mkdir(parents=True, exist_ok=True)
            fp = out_dir / f"{ident}_{image_type}.txt"
            fp.write_text(text)
            rows.append({
                "SKU": det.get("item_number") or ident,
                "ASIN": ", ".join(asins) if isinstance(asins, list) else str(asins or ""),
                "Product": product.get("title", ""),
                "Image": image_type,
                "Prompt": text,
                "Saved to": str(fp.relative_to(ROOT)),
            })
        bar.progress(i / len(items), text=f"{i} of {len(items)} product(s)…")
    bar.empty()
    if not rows:
        st.warning("No prompts to save — the chosen images are all drawn here "
                   "rather than generated from a prompt.")
        return
    st.success(f"Saved {len(rows)} prompt(s) for {len(items) - unresolved} product(s) "
               f"to `{out_dir.relative_to(ROOT)}`."
               + (f" {unresolved} could not be resolved." if unresolved else ""))
    df = pd.DataFrame(rows)
    buf = _io.BytesIO()
    try:
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            df.to_excel(xl, index=False, sheet_name="Prompts")
        data, name, mime = (buf.getvalue(),
                            f"prompts_{datetime.now():%Y%m%d_%H%M}.xlsx",
                            "application/vnd.openxmlformats-officedocument."
                            "spreadsheetml.sheet")
    except Exception:
        data, name, mime = (df.to_csv(index=False).encode(),
                            f"prompts_{datetime.now():%Y%m%d_%H%M}.csv", "text/csv")
    st.download_button(f"⬇ Download all {len(rows)} prompts", data=data,
                       file_name=name, mime=mime, key="g_plan_prompts_dl")


def _launch_args_cover_config(cfg_kwargs: dict) -> list[str]:
    """Settings the form collected that `_launch_batch` would not send.

    The run is a separate process, so the argument list is the ONLY
    thing it is told -- a setting left out of it reverts to the CLI
    default silently, and the page still looks right because the
    estimate and the plan read `cfg_kwargs` directly. Three had been
    dropped that way (`pack_sizes`, `offset`, `cutout`), the first of
    which quietly turned a requested 10-pack into a 2-pack.

    Rather than compare flag spellings, this round-trips for real:
    build the command, parse it back with batch_runner's own parser,
    and report any field that does not survive. Fields the UI does not
    collect (the sheet-parsing overrides, which it auto-detects) are
    not its business and are skipped.
    """
    from pipeline.images import batch_runner
    argv = _launch_batch_args(cfg_kwargs)[2:]        # drop python + script
    try:
        parsed = batch_runner.build_config(argv)
    except Exception as e:                            # pragma: no cover
        return [f"could not parse the command back: {e}"]
    skip = {"sheet", "id_column", "sheet_name", "header_row", "refinements"}
    out = []
    for k, want in cfg_kwargs.items():
        if k in skip or not hasattr(parsed, k):
            continue
        got = getattr(parsed, k)
        if k == "limit":
            want = want or 0
            got = got or 0
        if list(want) != list(got) if isinstance(want, list) else want != got:
            out.append(f"{k}: sent {got!r}, form had {want!r}")
    return out


def _launch_batch_args(cfg_kwargs: dict) -> list[str]:
    """The exact command a run is launched with -- separated from
    launching it so `_launch_args_cover_config` can check the real
    thing rather than a copy that could drift from it."""
    args = [sys.executable, "-m", "pipeline.images.batch_runner",
            "--category", cfg_kwargs["category"], "--backend", cfg_kwargs["backend"],
            "--overlays", cfg_kwargs["overlays"], "--quality", cfg_kwargs["quality"],
        # Without this the UI could not set it and the run silently used
        # the CLI default -- the same shape as the --stamp bug on
        # 2026-10-13, where a default living in three places meant the
        # form always won and a changed default never reached a run.
        "--badge", cfg_kwargs.get("badge", "auto"),
            "--attempts", str(cfg_kwargs["attempts"]),
            "--cost-cap", str(cfg_kwargs["cost_cap"]),
            "--workers", str(cfg_kwargs.get("workers", "auto")),
            "--max-pack-sizes", str(cfg_kwargs.get("max_pack_sizes", 0)),
            # Every setting the form collects has to be named here or it
            # silently reverts to the CLI default -- the run is a separate
            # process and this list is the only thing it is told. Three
            # were missing: --pack-sizes (so "10" built a 2-pack, the
            # default), --offset (so a "20-30" range always started at the
            # beginning) and --cutout (so the checkbox did nothing). The
            # failure is silent in every case, which is why it survived:
            # the estimate and the plan above both read cfg_kwargs and
            # looked right. `_launch_args_cover_config` is a test that
            # this list and `cfg_kwargs` cannot drift apart again.
            "--pack-sizes", ",".join(str(n) for n in
                                     (cfg_kwargs.get("pack_sizes") or [2])),
            "--offset", str(cfg_kwargs.get("offset", 0))]
    if cfg_kwargs.get("cutout"):
        args.append("--cutout")
    if cfg_kwargs.get("stamp"):
        args += ["--stamp", str(cfg_kwargs["stamp"])]
    if not cfg_kwargs.get("skip_done", True):
        args.append("--no-skip-done")
    if not cfg_kwargs.get("unit_cleanup", True):
        args.append("--no-unit-cleanup")
    if cfg_kwargs["sheet"]:
        args += ["--sheet", cfg_kwargs["sheet"]]
    if cfg_kwargs["skus"]:
        args += ["--skus", ",".join(cfg_kwargs["skus"])]
    if cfg_kwargs["limit"]:
        args += ["--limit", str(cfg_kwargs["limit"])]
    if cfg_kwargs["notify_email"]:
        args += ["--notify-email", cfg_kwargs["notify_email"]]
    return args


def _launch_batch(cfg_kwargs: dict) -> int:
    """Starts batch_runner.py as a detached process and returns its pid."""
    args = _launch_batch_args(cfg_kwargs)
    log = ROOT / "batch_runs"
    log.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        args, cwd=str(ROOT), stdout=(log / "launcher.log").open("a"),
        stderr=subprocess.STDOUT, start_new_session=True)
    return proc.pid


def _render_batch_history() -> None:
    """Past and running batches, at the BOTTOM and collapsed -- they're
    reference, not the thing you came to this page to do."""
    runs = sorted((ROOT / "batch_runs").glob("*/state.json"), reverse=True) \
        if (ROOT / "batch_runs").exists() else []
    if not runs:
        return
    states = []
    for f in runs[:20]:
        try:
            states.append((f.parent, json.loads(f.read_text())))
        except Exception:
            continue
    if not states:
        return
    running = [s for _d, s in states if s.get("phase") == "running"]
    st.divider()
    label = (f"Previous runs ({len(states)})"
             + (f" — {len(running)} still running" if running else ""))
    with st.expander(label, expanded=bool(running)):
        for run_dir, state in states:
            done, total = state.get("done", 0), state.get("total", 0)
            is_running = state.get("phase") == "running"
            with st.container(border=True):
                # .get throughout: a state file from an older version,
                # or one caught before it was complete, must not take
                # the whole page down with a KeyError.
                _cfg = state.get("config") or {}
                st.markdown(
                    f"**{run_dir.name}** · {_cfg.get('category', '?')} · "
                    f"{_cfg.get('backend', '?')}"
                    + ("  — 🔄 running" if is_running else "  — ✅ finished"))
                img_done = state.get("images_done", 0)
                img_total = state.get("images_total", 0)
                if img_total:
                    st.progress(
                        min(1.0, img_done / img_total),
                        text=f"{img_done} of about {img_total} images "
                             f"({done} of {total} products finished)"
                             + (f" · currently {state.get('current')}" if is_running else ""))
                elif total:
                    st.progress(min(1.0, done / total),
                                text=f"{done} of {total} products"
                                     + (f" · currently {state.get('current')}"
                                        if is_running else ""))
                if is_running:
                    if (run_dir / "STOP").exists():
                        st.caption("Stopping — it finishes the image it's on, then writes "
                                   "its report.")
                    elif st.button("Stop this run", key=f"brstop_{run_dir.name}"):
                        (run_dir / "STOP").write_text("requested from the app\n")
                        st.rerun()
                a, b, c = st.columns(3)
                a.metric("Spent (est.)", f"${state.get('cost', 0):,.2f}")
                b.metric("API calls", f"{state.get('api_calls', 0):,}")
                c.metric("Elapsed", f"{state.get('elapsed_sec', 0)/60:.1f} min")
                if state.get("concurrency"):
                    hits = state.get("rate_limit_hits", 0)
                    st.caption(
                        f"{state['concurrency']} API calls in flight"
                        + (f" · backed off {hits} time(s) after the provider rate-limited"
                           if hits else " · no rate limiting so far"))
                manifest, report = run_dir / "manifest.csv", run_dir / "report.html"
                cols = st.columns(3)
                if manifest.exists():
                    with cols[0]:
                        st.download_button("⬇ Results (CSV)", manifest.read_bytes(),
                                           file_name=f"{run_dir.name}_manifest.csv",
                                           mime="text/csv", key=f"brdl_{run_dir.name}")
                    rows = list(csv.DictReader(manifest.read_text().splitlines()))
                    counts: dict[str, int] = {}
                    for r in rows:
                        counts[r["status"]] = counts.get(r["status"], 0) + 1
                    with cols[1]:
                        st.caption(" · ".join(f"{v} {k}" for k, v in sorted(counts.items())))
                if report.exists():
                    with cols[2]:
                        st.caption(f"Full report: `{report}`")
        if running:
            st.caption("This is a snapshot — refresh to update it.")


# One image can be filed under any of 72 distinct `image_type` strings
# (57 of them multipack variants of the same thing), plus the older
# numbered forms a promoted slot uses -- "4_dimensions" alongside
# "dimensions", and "_ai" suffixes. A flat list of 72 is not a filter,
# so these fold into the families a reviewer actually thinks in.
_IMAGE_FAMILIES = (
    ("dimensions",        "Dimensions",        ("dimension",)),
    ("features",          "Features",          ("feature",)),
    ("scale",             "Scale comparison",  ("scale",)),
    ("background",        "Background scene",  ("background",)),
    ("in_use",            "In-use",            ("in_use", "in-use")),
    ("hero",              "Hero photo",        ("hero",)),
    ("multipack_clean",   "Pack shot",         ()),
    ("multipack_sticker", "Quantity sticker",  ()),
)
_FAMILY_LABEL = {k: lab for k, lab, _ in _IMAGE_FAMILIES}


def _image_family(image_type: str) -> str:
    """Which family one raw image_type belongs to.

    Multipack is decided first and on the word "pack", because a pack
    shot's type carries no other family word -- and a sticker variant
    has to split off from the clean one, since the count badge is the
    thing most worth checking on it.
    """
    t = (image_type or "").lower()
    if "pack" in t:
        return "multipack_sticker" if "sticker" in t else "multipack_clean"
    for key, _lab, needles in _IMAGE_FAMILIES:
        if any(n in t for n in needles):
            return key
    return "other"


_LIFESTYLE_FAMILIES = ("dimensions", "features", "scale", "background",
                       "in_use", "hero", "other")
_MULTIPACK_FAMILIES = ("multipack_clean", "multipack_sticker")

# label -> the families it admits, or None for "no filter". The leading
# en dash marks a sub-item: Streamlit's selectbox has no option groups,
# and with eleven options the nesting is worth showing.
_IMG_TYPE_FILTER = {
    "Everything":            None,
    "All lifestyle":         frozenset(_LIFESTYLE_FAMILIES),
    "– Dimensions":          frozenset({"dimensions"}),
    "– Features":            frozenset({"features"}),
    "– Scale comparison":    frozenset({"scale"}),
    "– Background scene":    frozenset({"background"}),
    "– In-use":              frozenset({"in_use"}),
    "– Hero photo":          frozenset({"hero"}),
    "All multipack":         frozenset(_MULTIPACK_FAMILIES),
    "– Pack shot":           frozenset({"multipack_clean"}),
    "– Quantity sticker":    frozenset({"multipack_sticker"}),
}


def page_review_queue():
    # The standing explanation moved into the title's own tooltip. It is
    # true, and worth being able to read, but it is background: it was
    # six lines of prose above every visit to a screen whose whole job
    # is to get through a queue.
    st.title(
        "Review Images",
        help="Every image generated through this app (Dimensions/Features/Scale "
             "saves, Background & In-Use Images runs, and anything uploaded back "
             "after running a prompt in Copilot/ChatGPT/etc.) is logged here. "
             "Approve or reject each one and leave feedback — rejected feedback "
             "is automatically offered as an addendum the next time that SKU's "
             "prompt is built (see the Multipack page), without changing the "
             "underlying prompt template.")
    # Getting here IS the acknowledgement the Generate tab's "Done --
    # they're waiting in Review Images" banner asks for, so stop showing
    # it. A run still in flight keeps its progress and Cancel button.
    _ack_finished_run()
    if _reviewer_mode():
        st.caption(
            "Go through each image and Approve or Reject it, with a note where "
            "it helps. When you are done, use **Send back decisions** to "
            "download one small CSV and return that — nothing else is needed, "
            "and you can stop and resume whenever you like.")
        # Asked for once, kept for the session. The offline HTML page
        # shipped without this and every decision came back anonymous,
        # which is useless when several reviewers split one batch.
        st.text_input(
            "Your name", key="rq_reviewer_name", placeholder="e.g. Priya K",
            help="Stamped on every decision you send back, so a question about "
                 "one can go to the right person. Nothing else uses it.")
        if not str(st.session_state.get("rq_reviewer_name", "")).strip():
            st.caption("⚠️ Add your name above before sending decisions back.")

    # Rendered BEFORE the view switch, so it shows in EITHER arrangement.
    # It sat after the switch for one revision, which meant filling a slot
    # in the by-product view completed in total silence -- the third time
    # this file has produced that bug, so: a confirmation must be rendered
    # on a path that every branch reaches.
    flash = st.session_state.pop("rq_flash", None)
    if flash:
        st.success(flash)

    all_records = review.load_all_records()
    products = load_all_products()
    total = sum(len(v) for v in all_records.values())
    if total == 0:
        st.info("Nothing recorded yet — generate or upload something on another page first.")
        return

    def _sku_display(key: str, rec) -> str:
        """A real item number where one exists. Locally-curated products
        are keyed by a slug (8in_scissors), which is this project's own
        filing, not something anyone can look up."""
        det = (products.get(key) or {}).get("details", {})
        return str(det.get("item_number") or key)

    def _display_name(key: str) -> str:
        """Real product name for a review key, so the queue isn't a list of
        bare identifiers. Local catalog first; for a multipack (which has
        no product_data entry) fall back to the name recoverable from its
        own stored prompt, same source `_multipack_rows` uses."""
        if key in products:
            return products[key].get("title", "") or ""
        # Recorded at generation time -- the only reliable source for a
        # product the batch resolved live and never wrote locally.
        for r in all_records.get(key, []):
            if getattr(r, "product_title", ""):
                return r.product_title
        for r in all_records.get(key, []):
            m = _MP_TITLE_RE.search(r.prompt_text or "")
            if m:
                return m.group(1).strip()
        matched = _match_sku_in_local_data(key.split("__")[-1], products)
        return products[matched].get("title", "") if matched else ""

    # Search matters now that batch runs can put thousands of images in
    # here -- a dropdown of every product stops being usable long before
    # that. Free text is matched against the product name, the review key
    # (sku / item number / ASIN) and the image type, so "scissors",
    # "24380494" and "dimensions" all find things.
    # A bulk-select button lower down the page can ask for a filter
    # change, so that what you selected is what the table shows. It has
    # to be applied here, BEFORE the selectboxes exist -- setting a
    # widget's session_state key after it has been instantiated raises.
    for widget_key, pending_key in (("rq_status", "_rq_status_next"),
                                    ("rq_ai", "_rq_ai_next")):
        if pending_key in st.session_state:
            st.session_state[widget_key] = st.session_state.pop(pending_key)

    untracked = _untracked_live_images()
    if untracked:
        uc1, uc2 = st.columns([2, 6])
        with uc1:
            if st.button(f"Show {len(untracked)} untracked image(s)", key="rq_track",
                         help="Images already sitting in a product's slot that were "
                              "never recorded here. This adds them to the queue so "
                              "they can be judged like everything else."):
                n = _track_live_images(untracked)
                st.success(f"Added {n} image(s) to the queue.")
                st.rerun()
        with uc2:
            st.caption(
                f"{len(untracked)} image(s) are live in a product's slot but have no "
                f"record here, so they never appear below — most were promoted "
                f"before this log existed."
            )

    # Which run produced it. A batch drops its output into a queue
    # holding thousands of records, where it is effectively invisible --
    # this is how a run's work gets reviewed as the set it actually is.
    _runs = {}
    for _recs in all_records.values():
        for _r in _recs:
            bid = getattr(_r, "batch_id", "") or ""
            if bid:
                _runs[bid] = _runs.get(bid, 0) + 1
    _run_opts = ["any"] + [f"{b}  ({n})" for b, n in sorted(_runs.items(), reverse=True)]

    # The filter CONTROLS are rendered at the BOTTOM of the page now
    # (`_filter_bar` below), which they were asked to be. What makes
    # that possible is that a widget's value can be read out of session
    # state before the widget itself exists -- the same pattern the
    # page-size and page controls on the table already use. The
    # constraint that comes with it: every default has to be set HERE
    # with setdefault, and the widgets created later must NOT also pass
    # an explicit default, or Streamlit warns that a value was both
    # defaulted and set through the Session State API.
    for _k, _v in (("rq_search", ""), ("rq_imgtype", "Everything"),
                   ("rq_status", "pending"), ("rq_ai", "any"),
                   ("rq_reason", "any"), ("rq_run", "any")):
        st.session_state.setdefault(_k, _v)
    # A remembered run can disappear (its records filtered away, or a
    # different store opened), and a selectbox whose session value is
    # not one of its options raises rather than falling back.
    if st.session_state["rq_run"] not in _run_opts:
        st.session_state["rq_run"] = "any"
    if st.session_state["rq_imgtype"] not in _IMG_TYPE_FILTER:
        st.session_state["rq_imgtype"] = "Everything"

    query = str(st.session_state["rq_search"]).strip().lower()
    img_choice = st.session_state["rq_imgtype"]
    fam_filter = _IMG_TYPE_FILTER[img_choice]
    status_filter = st.session_state["rq_status"]
    ai_filter = st.session_state["rq_ai"]
    # A passed image carries no failure reasons at all, so leaving the
    # reason filter live there would guarantee an empty list for a
    # reason nobody could see. Reset before the widget is created.
    reason_off = ai_filter == "passed the check"
    if reason_off:
        st.session_state["rq_reason"] = "any"
    reason_filter = st.session_state["rq_reason"]
    run_choice = st.session_state["rq_run"]
    run_filter = "" if run_choice == "any" else run_choice.split("  (")[0]

    def _filter_bar(rows: list, rule: bool = True) -> None:
        """Search and the five filters, plus what they currently match.

        `rule` draws the separating line. It earns its place under the
        table, where it marks the end of the rows; above the board it
        sits between the view switch and the filters and divides
        nothing, so that caller turns it off.

        At the bottom because that is where you are when you finish a
        page and want to change what you are looking at -- and because
        six controls above every visit pushed the actual work below the
        fold. Two balanced rows of three, grouped by the question being
        asked: "what am I looking at" then "what did the automatic check
        say, and which run produced it".
        """
        if rule:
            st.divider()
        f0, f1, f2 = st.columns([3, 2.4, 2])
        with f0:
            st.text_input(
                "Search", key="rq_search",
                placeholder="Product name, item number or ASIN")
        with f1:
            # Grouped rather than flat because there are 72 raw
            # image_type values, 57 of them multipack variants; see
            # _image_family. Labels are deliberately STATIC, with no
            # counts: the To do page sets this filter by name to jump
            # straight into a view, and a label that moved with the data
            # would break that link.
            st.selectbox(
                "Image type", list(_IMG_TYPE_FILTER), key="rq_imgtype",
                help="Pick one kind of picture to judge a class at a time. "
                     "Lifestyle images are the six per-product pictures (hero, "
                     "dimensions, features, scale, background, in-use); multipack "
                     "images are the pack shots, split from the quantity-sticker "
                     "variants because the badge is the thing worth checking on "
                     "those.")
        with f2:
            st.selectbox("Status", ["pending", "approved", "rejected", "all"],
                         key="rq_status",
                         help="Your own verdict, not the automatic check's. "
                              "Defaults to pending — the images still waiting "
                              "on a decision.")

        g0, g1, g2 = st.columns([3, 2.4, 2])
        with g0:
            st.selectbox(
                "AI check", ["any", "failed the check", "passed the check",
                             "not checked"], key="rq_ai",
                help="Filter by the automatic review's verdict — the fastest way "
                     "to find what a batch run flagged.")
        with g1:
            # Kept, and worth keeping: failures cluster hard (measured
            # 2026-10-05 -- 73% of them are printed text), and judging
            # one cause at a time is the difference between a class
            # decision and 1,100 individual ones. The To do page links
            # straight in here.
            st.selectbox(
                "Reason for failure", ["any"] + REASON_TAGS + ["other"],
                key="rq_reason", disabled=reason_off,
                help="Why the automatic check rejected it. Only applies to "
                     "failures, so this is grayed out when AI check is set "
                     "to passed.")
        with g2:
            st.selectbox(
                "Batch run", _run_opts, key="rq_run",
                help="Newest first. Pick a run to see only what it produced — "
                     "the fastest way to check a batch you just started.")
            # The list is built from the RECORDS, so a run with no
            # records cannot appear here however well it ran -- which
            # reads as the filter being broken rather than as the data
            # not being there.
            #
            # Deliberately does NOT name a cause. There are several and
            # they look identical from this screen: the run produced no
            # images, it wrote to a different store (a shell with its
            # own REVIEW_DATA_DIR), or the records predate `batch_id`.
            # Only the last is repairable, and asserting it when it is
            # one of the other two sends someone to fix the wrong thing.
            if len(_run_opts) == 1 and any((ROOT / "batch_runs").glob("*/manifest.csv")):
                st.caption(
                    "⚠️ Batches have been run here, but none of these images says "
                    "which run made it, so there is nothing to pick. "
                    "`python backfill_batch_ids.py` reports why — and repairs it "
                    "if the cause is records written before this app recorded the "
                    "run.")

        n_products = len({d["_sku"] for d in rows})
        ec1, ec2 = st.columns([5, 2])
        with ec1:
            st.caption(
                f"Showing {len(rows)} of {total} images across {n_products} product(s).")
        with ec2:
            if rows and _reviewer_mode():
                st.download_button(
                    f"⬇ Send back {len(rows)} decision(s)", _decisions_csv(rows),
                    file_name=f"decisions_{datetime.now():%Y%m%d_%H%M}.csv",
                    mime="text/csv", width="stretch", key="rq_decisions",
                    type="primary",
                    help="Your Approve/Reject calls and notes as a small CSV. "
                         "Send this one file back — it is all that is needed. "
                         "Images you have not decided yet come back as pending "
                         "and are left alone, so downloading part-way through "
                         "is safe.")
            elif rows:
                xl = _review_excel(rows)
                if xl:
                    st.download_button(
                        f"⬇ Export these {len(rows)} to Excel", xl,
                        file_name=f"review_{datetime.now():%Y%m%d_%H%M}.xlsx",
                        mime=("application/vnd.openxmlformats-officedocument."
                              "spreadsheetml.sheet"),
                        width="stretch", key="rq_export",
                        help="Everything matching the filters, across every page "
                             "— product title, item number, ASIN, brand, category "
                             "and dimensions alongside each image's status, verdict "
                             "and reviewer note. The image path is relative, so it "
                             "resolves inside whatever copy of the output folder you "
                             "have. It is a report: decisions are still made here, "
                             "not in the sheet.")
        if not _reviewer_mode():
            # Building packages and importing other reviewers' decisions
            # are coordinator jobs; a reviewer sends one CSV back instead.
            _send_to_reviewers_ui(rows, products)


    def _ai_state(r) -> str:
        """The SAME verdict the detail panel shows.

        This used to trust `overall_passed` on its own, so an image the
        panel listed real problems for -- a wrong unit count, fabricated
        content, garbled printed text -- could still read "passed" in the
        table. `_ai_verdict` collects those reasons, and any reason means
        it failed.
        """
        ar = r.ai_review
        if not ar:
            return "not checked"
        ok, reasons = _ai_verdict(ar)
        if reasons:
            return "failed the check"
        return "failed the check" if ok is False else "passed the check"

    def _reason_ok(r) -> bool:
        if reason_filter == "any":
            return True
        ar = r.ai_review or {}
        return reason_filter in _ai_reason_tags(ar) if ar else False

    def _matches(sku: str, r) -> bool:
        # NB: neither the AI-check filter NOR the status filter is
        # applied here. Both are applied to the built row list instead,
        # so the selection scopes can still see the rows they hide --
        # "select every approved" has to work while the table is showing
        # pending, and it still has to respect the workflow, run and
        # search filters, which is why those DO belong in here.
        if fam_filter is not None and _image_family(r.image_type) not in fam_filter:
            return False
        if run_filter and (getattr(r, "batch_id", "") or "") != run_filter:
            return False
        if not query:
            return True
        haystack = " ".join([
            sku.lower(), (_display_name(sku) or "").lower(),
            (r.image_type or "").lower(), (r.source or "").lower(),
        ])
        return all(word in haystack for word in query.split())

    matching = {sku: [r for r in recs if _matches(sku, r)]
                for sku, recs in all_records.items()}
    matching = {k: v for k, v in matching.items() if v}

    # A table, not a list of expanders. At batch scale the queue holds
    # thousands of rows and the question is "which ones need me?" --
    # that is a scanning and sorting problem, and a table answers it in
    # one screen where a stack of expanders needs a scroll per image.
    # Click a row to see the image and act on it.
    # Built WITHOUT the AI-check filter applied, then narrowed below.
    # The verdict shortcuts need to count and select from the wider set:
    # deriving them from the already-narrowed list meant that once you
    # filtered to "failed", the "passed" shortcut read (0) and was
    # disabled, with no way back to it.
    flat_any = []
    for sku, recs in matching.items():
        name = _display_name(sku) or sku
        for r in recs:
            ai = _ai_state(r)
            flat_any.append({
                "Product": name,
                "SKU": _sku_display(sku, r),
                "Image": r.image_type,
                "Review": {"pending": "⏳ pending", "approved": "✅ approved",
                           "rejected": "⚠️ rejected"}.get(r.status, r.status),
                "AI check": {"passed the check": "✅ passed",
                             "failed the check": "❌ failed",
                             "not checked": "—"}[ai],
                "Generated": _local_time(r.created_at),
                "How": r.source,
                "_sku": sku, "_rec": r,
            })
    # Newest first. Worst-first was the earlier default, on the theory
    # that failures are what someone is here for -- but a batch lands
    # hundreds of rows at once and the question in practice is "what did
    # the run I just started produce", which is a chronological one. The
    # AI-check filter above is the better way to get to failures.
    flat_any.sort(key=lambda d: d["Generated"], reverse=True)
    # Status applied here rather than inside _matches, so the status
    # selection scopes below can reach rows the Show filter hides.
    flat_all = ([d for d in flat_any if d["_rec"].status == status_filter]
                if status_filter != "all" else flat_any)

    _AI_LABEL = {"failed the check": "❌ failed", "passed the check": "✅ passed",
                 "not checked": "—"}
    flat = ([d for d in flat_all if d["AI check"] == _AI_LABEL[ai_filter]]
            if ai_filter != "any" else flat_all)
    # Applied after, like the AI filter and for the same reason: the
    # verdict shortcuts above still need to see the rows it hides.
    if reason_filter != "any":
        flat = [d for d in flat if _reason_ok(d["_rec"])]

    if not flat:
        st.info("Nothing matches those filters.")
        # The filters have to render on this path too: they are the only
        # way back from a combination that matches nothing, and a bare
        # "nothing matches" with no controls under it is a dead end.
        _filter_bar(flat)
        return


    # Two ways to work, for two different questions. The board is the
    # default because it is where the backlog actually is -- 3,209
    # images generated here, 19 approved -- and it puts the picture,
    # its reference, the verdict and the decision on one screen with
    # nothing behind a click. The table is for the other question,
    # "which of these needs me?": scanning, sweeping a whole failure
    # category, bulk-deciding.
    #
    # A third option, "One at a time", rebuilt the board out of
    # Streamlit widgets. It was removed 2026-10-09: once the board
    # itself worked it was a second, rougher implementation of the same
    # screen, and keeping two meant every change had to be made twice.
    # Nothing was lost with it -- the pieces it arranged
    # (`_review_header` / `_review_stage` / `_review_side` /
    # `_review_checks_and_redo`, and through them `promote_to_slot`)
    # are all still reached by the table's own detail dialog.
    layout = st.radio(
        "How to review", ["Review board", "Table"],
        horizontal=True, key="rq_layout", label_visibility="collapsed",
        help="Review board: the offline Review.html page itself, running "
             "in here and writing straight to the queue. "
             "Table: scan a long list and bulk-decide.")
    if layout == "Review board":
        # ONE filter area, at the top, where the board's own header
        # filters used to be -- they are hidden in here (see review_ui)
        # precisely so there is only one set to reason about. The table
        # below keeps its filters at the bottom, next to its pager.
        _filter_bar(flat, rule=False)
        _review_board(flat, products)
        # After the board, deliberately: if it applied decisions it has
        # already rerun and we never get here, so the dialog is never
        # opened on a run whose render is about to be thrown away.
        _open_selected_dialog(flat, products)
        return

    # Real rows rather than st.dataframe: the grid's row-selection
    # control cannot be removed (it is drawn on a canvas by the Glide
    # editor -- the shipped frontend has testids for the frame and its
    # menus, none for a selection column) and there is no API option
    # either. Building the rows means the selection is ours: a real
    # checkbox per row, a thumbnail, and the failure reason on the spot.
    # Chosen at the bottom, read here: the rows have to be sliced before
    # either control exists. "All" is a real option but a costed one --
    # every row is ~5 widgets plus a thumbnail decode, so the bottom
    # control states the measured number rather than letting someone
    # discover it.
    st.session_state.setdefault("rq_pagesize", "50")
    size_choice = str(st.session_state["rq_pagesize"])
    page_size = len(flat) if size_choice == "All" else int(size_choice)
    page_size = max(1, page_size)
    pages = max(1, (len(flat) + page_size - 1) // page_size)
    page = 1
    # Same rule as the filter selectboxes: a button further down can ask
    # to jump back to page 1, and that has to land before the widget is
    # created or Streamlit raises. Note the widget takes NO explicit
    # default -- passing one while also writing the key produces
    # Streamlit's "created with a default value but also had its value
    # set via the Session State API" warning, and the session value is
    # the one that should win here.
    if "_rq_page_next" in st.session_state:
        st.session_state["rq_page"] = st.session_state.pop("_rq_page_next")
    st.session_state.setdefault("rq_page", 1)
    if st.session_state["rq_page"] > pages:
        st.session_state["rq_page"] = 1        # filter shrank the list
    # The picker itself is rendered BELOW the table now, so the value has
    # to be read from state here -- the rows cannot be sliced by a widget
    # that has not been created yet. Clamped above, so it is always a
    # legal value for the number_input created later with this same key.
    page = int(st.session_state["rq_page"])
    shown_rows = flat[(page - 1) * page_size: page * page_size]

    sel = st.session_state.setdefault("rq_sel", set())
    # Reconcile the remembered selection with this page's checkboxes
    # before anything reads it. The header square (drawn with the table
    # header, above the rows) needs it, and so did the Approve/Reject
    # bar when that lived above the rows -- reading the ticks only as
    # each row was drawn left the count one interaction stale, so a
    # freshly ticked box still said "Approve 0".
    for d in shown_rows:
        path = d["_rec"].file_path
        k = _tick_key(path)
        if k in st.session_state:
            # A plain if/else, NOT `sel.add(x) if cond else sel.discard(x)`.
            # Streamlit's magic displays the value of any bare expression
            # statement, and both set methods return None -- so the
            # one-liner printed a `None` chip on every row of the page.
            if st.session_state[k]:
                sel.add(path)
            else:
                sel.discard(path)
        else:
            st.session_state[k] = path in sel

    # Six columns, not eight, with small gaps: the SKU now sits under
    # the product name instead of claiming its own column, and the two
    # icon columns are narrow. Reported as "a lot of space", which was
    # mostly wide gaps between many thin columns.
    # Streamlit adds a fullscreen control to every image it renders, and
    # on a row thumbnail that control can only ever expand the THUMBNAIL
    # -- which is what "maximise shows the thumbnail, not the image"
    # was, twice. Hidden here (scoped to this table via the container
    # key, so images everywhere else keep theirs) and replaced with the
    # ⤢ button in each row, which opens the full-size dialog.
    st.markdown("""
    <style>
    .st-key-rq_table [data-testid="stFullScreenFrame"] button { display: none !important; }
    .st-key-rq_table [data-testid="stElementToolbar"]      { display: none !important; }
    </style>
    """, unsafe_allow_html=True)

    _cols = [0.6, 0.8, 0.6, 5.1, 2.6, 1.9, 2.2, 1.9, 3.4]
    # Columns built from the container itself rather than inside a
    # `with` block, so both the header and every row land inside it
    # without re-indenting the whole loop.
    table = st.container(key="rq_table")
    _select_all_banner(table, shown_rows, flat, sel)
    hdr = table.columns(_cols, vertical_alignment="center", gap="small")
    _selection_header(hdr[0], shown_rows, sel)
    for col, label in zip(hdr[1:], ("", "", "Product", "Image", "Review",
                                    "AI check", "Generated", "File")):
        col.markdown(f"**{label}**" if label else "")

    for i, d in enumerate(shown_rows):
        rec = d["_rec"]
        key = rec.file_path
        c = table.columns(_cols, vertical_alignment="center", gap="small")
        with c[0]:
            # The label is real (screen readers need one) but hidden --
            # an empty string makes Streamlit warn, and a visible one
            # put the word "select" beside every tick. No `value=`: the
            # state was set above, and passing both warns.
            st.checkbox(f"Select {d['Image']} for {d['SKU']}",
                        key=_tick_key(key), label_visibility="collapsed",
                        on_change=_close_review_dialog)
        with c[1]:
            try:
                mt = (ROOT / key).stat().st_mtime
            except OSError:
                mt = 0.0
            thumb = _row_thumbnail(key, mt)
            if thumb:
                st.image(thumb, width=44)
        with c[2]:
            # Ours, not Streamlit's: its fullscreen control on an image
            # can only expand the thumbnail it was given. This opens the
            # dialog, which shows the real file.
            if st.button("⤢", key=f"rqmax_{page}_{i}", type="tertiary",
                         help="Open the full-size image"):
                st.session_state["rq_selected"] = key
                st.rerun()
        with c[3]:
            label = d["Product"] or d["_sku"]
            if len(label) > 58:
                label = label[:57].rstrip(" ,-") + "…"
            # One element, one line. A separate SKU caption underneath
            # made every row two lines tall, which is the opposite of
            # what "a lot of space" was asking for.
            if st.button(f"{label}  ·  {d['SKU']}", key=f"rqrow_{page}_{i}",
                         type="tertiary", use_container_width=True,
                         help=f"{d['Product']}\n\nOpen it full size, with the AI review "
                              f"and the controls"):
                st.session_state["rq_selected"] = key
                st.rerun()
        c[4].caption(d["Image"])
        c[5].caption(d["Review"])
        with c[6]:
            # The reason a check failed, right on the row. It was only
            # visible after opening the image, which meant opening each
            # one to find out what was wrong with it.
            if d["AI check"].startswith("❌"):
                why = _failure_reason(rec)
                # Not use_container_width: a stretched button centers its
                # label, so "failed" sat mid-column while "passed" (a
                # caption) sat hard left, and the column read as ragged.
                st.button("❌ failed ⓘ", key=f"rqwhy_{page}_{i}", type="tertiary",
                          help=why or "No reason recorded.")
            else:
                st.caption(d["AI check"])
        c[7].caption(d["Generated"])
        with c[8]:
            # The path, so a file can be found on disk or pasted
            # elsewhere. Not an <a href="file://…"> link: browsers block
            # navigating to file:// from an http page, so it would look
            # like a link and do nothing. The ⤢ button opens it here,
            # and the dialog has a download.
            short = key if len(key) <= 42 else "…" + key[-41:]
            st.markdown(
                f'<span title="{key}" style="font-size:0.72rem;'
                f'font-family:ui-monospace,monospace;opacity:.75;'
                f'word-break:break-all">{short}</span>',
                unsafe_allow_html=True)

    # Below the table, in the order the work happens: page through the
    # rows, tick what you want, then decide. Approve/Reject used to sit
    # above the table, which meant scrolling back up past everything you
    # had just looked at to act on it.
    st.divider()
    pc0, pc1, pc2 = st.columns([1.3, 1.6, 5.1], vertical_alignment="center")
    with pc0:
        if pages > 1:
            # Same key as the clamp above, which is what lets the rows be
            # sliced before this widget exists. No explicit default: it is
            # written programmatically (the "jump back to page 1" after a
            # selection), and passing both triggers Streamlit's "created
            # with a default value but also had its value set via the
            # Session State API" warning.
            st.number_input(f"Page (1–{pages})", 1, pages, key="rq_page")
    with pc1:
        st.selectbox("Rows per page", ROWS_PER_PAGE, key="rq_pagesize",
                     help="How many rows to render at once. Every row is a "
                          "thumbnail plus several controls, so this is the one "
                          "setting on the page that genuinely costs time — see "
                          "the note beside it before choosing All.")
    with pc2:
        if pages > 1:
            st.caption(f"Page {page} of {pages} · {len(flat)} images match. "
                       f"Your selection is remembered across pages, so Approve "
                       f"and Reject below act on all of it, not just this page.")
        else:
            st.caption(f"Showing all {len(flat):,} matching image(s).")
        if size_choice != "All" and len(flat) > page_size:
            st.caption(_page_size_note(len(flat)))

    _bulk_actions(sel, products)

    if not _open_selected_dialog(flat, products):
        st.caption("Click a product name to open it full size.")

    # Last on the page, both ways round -- see `_filter_bar`.
    _filter_bar(flat)



def _review_by_product(products: dict, all_records: dict, sku: str | None = None) -> None:
    """All of one product's lifestyle images on one screen.

    The list view answers "which image needs me?"; this answers "is this
    PRODUCT ready?", which is a different question and the one asked for
    as "combine all lifestyle images as one tab and tick off that the
    individual ones are done". Each slot shows whatever would actually
    ship -- the file in the product's slot if there is one, otherwise
    the newest attempt -- so what you tick is what a listing would use.
    """
    every = sorted(set(products) | {k for k in all_records
                                    if not k.startswith("multipack")})
    if not every:
        st.info("Nothing generated yet.")
        return

    # Products with a decision actually waiting come first, fewest slots
    # remaining before more -- finishing a product that needs one more
    # choice is worth more than starting one that needs six. Without this
    # the picker was an alphabetical list of everything, which gave no
    # clue where the work was.
    ready = _ready_slots()
    waiting = sorted((s for s in every if s in ready),
                     key=lambda s: (len(ready[s]), s))
    options = waiting + [s for s in every if s not in ready]

    def _label(s: str) -> str:
        d = products.get(s) or {}
        title = d.get("title") or next(
            (r.product_title for r in all_records.get(s, []) if r.product_title), "")
        num = (d.get("details", {}) or {}).get("item_number") or s
        base = f"{num} — {title[:48]}" if title else str(num)
        n = len(ready.get(s, []))
        return f"{base}  ·  {n} slot{'s' if n != 1 else ''} to fill" if n else base

    if waiting:
        n_slots = sum(len(v) for v in ready.values())
        st.caption(
            f"**{n_slots} slots** across **{len(waiting)} products** already have a "
            "generated image that nobody has chosen yet — those products are listed "
            "first, closest to finished at the top. Choosing costs nothing; it only "
            "decides between pictures that already exist."
        )

    if sku is None:
        sku = st.selectbox("Product", options, index=None, key="rbp_pick",
                           format_func=_label, placeholder="Type to search…")
    if not sku:
        st.caption("Pick a product to see its whole set.")
        return

    recs = all_records.get(sku, [])
    by_slot: dict = {}
    for stem, label in LIFESTYLE_SLOTS:
        live = find_output_image(sku, stem)
        short = stem.split("_", 1)[-1]
        mine = [r for r in recs if r.image_type in (stem, short)]
        mine.sort(key=lambda r: r.created_at, reverse=True)
        rec = next((r for r in mine if live and r.file_path == str(
            live.relative_to(ROOT))), mine[0] if mine else None)
        by_slot[stem] = (label, live, rec)

    done = sum(1 for _l, live, rec in by_slot.values()
               if live and rec and rec.status == "approved")
    st.progress(done / len(LIFESTYLE_SLOTS),
                text=f"{done} of {len(LIFESTYLE_SLOTS)} approved")

    cols = st.columns(3)
    for i, (stem, (label, live, rec)) in enumerate(by_slot.items()):
        with cols[i % 3]:
            with st.container(border=True):
                status = ("✅ approved" if rec and rec.status == "approved"
                          else "⚠️ rejected" if rec and rec.status == "rejected"
                          else "⏳ not reviewed" if rec else "— not made")
                st.markdown(f"**{label}** · {status}")
                path = live or (ROOT / rec.file_path if rec else None)
                if path and Path(path).exists():
                    st.image(str(path), width="stretch")
                    st.caption("in the product's slot" if live
                               else "an attempt, not filed as the chosen image")
                else:
                    st.caption("No image yet.")
                if rec and Path(ROOT / rec.file_path).exists():
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Approve", key=f"rbp_ok_{sku}_{stem}",
                                     type="primary" if rec.status != "approved" else "secondary",
                                     disabled=rec.status == "approved"):
                            review.set_feedback(sku, rec.file_path, status="approved")
                            src = ROOT / rec.file_path
                            if slot_for(rec.image_type) and src.exists():
                                promote_to_slot(sku, rec.image_type, src)
                            st.rerun()
                    with b2:
                        if st.button("Reject", key=f"rbp_no_{sku}_{stem}",
                                     disabled=rec.status == "rejected"):
                            review.set_feedback(sku, rec.file_path, status="rejected")
                            st.rerun()


_SOURCE_NOTES = {
    "producthub":         ("ProductHub's own structured fields", "trustworthy", None),
    "confirmed":      ("confirmed by a person here", "trustworthy", None),
    "title":          ("read off the product's own title", "trustworthy", None),
    "dims":           ("derived from this project's curated photo-axis dims",
                       "derived", "Magnitude-sorted, so which number is which axis is a guess."),
    "llm_from_text":  ("an AI reading the product's description",
                       "check it", "This has been wrong here: it once read a 1.25in gusset "
                                   "depth as a wallet's size, and returned 14.0 and 8.0 where "
                                   "the titles said 13.12 and 7.25."),
    "bullets":        ("a regex over the bullets", "check it", None),
    "unverified":     ("on file, origin not recorded", "unknown",
                       "Nothing records where this came from, so it cannot be vouched for."),
}


def _provenance_panel(sku: str, details: dict, kinds: list) -> None:
    """Say where each number came from, right where it is being confirmed.

    Without this, the curation form pre-fills a value and a reviewer has
    no way to tell a figure from ProductHub's own fields from one an AI read
    out of prose -- and this project has a real case of the latter being
    wrong. Provenance is what makes "Confirm" a check rather than a
    rubber stamp.
    """
    from pipeline.images import image_facts as pf

    rows = []
    if "dimensions" in kinds:
        f = pf.real_dimensions_fact(details)
        label, verdict, warn = _SOURCE_NOTES.get(
            f.source, (f.source, "unknown", None))
        rows.append(("Measurements", f.value or "— none on file —",
                     label if f.value else "nothing to draw from", verdict, warn))
    if "brand" in kinds:
        confirmed = (details.get("confirmed_facts") or {}).get("brand_printed")
        rows.append((
            "Brand", details.get("brand") or "—",
            "confirmed as printed on the product" if confirmed
            else "the catalog's SELLING brand",
            "trustworthy" if confirmed else "unknown",
            None if confirmed else
            "This says who sells it, not what is printed on it. A Northwind record "
            "book's cover reads only 'Record / 3 column'. Image checks compare "
            "against the reference photo and never assume it is printed."))
    if "features" in kinds:
        feats = details.get("features") or []
        anchored = [f for f in feats if isinstance(f, dict) and f.get("anchor")]
        srcs = {f.get("anchor_source") or "unrecorded" for f in anchored}
        rows.append((
            "Feature callouts",
            f"{len(anchored)} of {len(feats)} point at a spot on the photo",
            ", ".join(sorted(srcs)) if anchored else "none placed yet",
            "trustworthy" if srcs == {"human"} else ("unknown" if anchored else "derived"),
            "Anchors placed before this was tracked are marked 'unrecorded' — it is "
            "not known whether a person or the AI proposer put them there."
            if "unrecorded" in srcs else None))

    if not rows:
        return
    icon = {"trustworthy": "✅", "derived": "➗", "check it": "⚠️", "unknown": "❓"}
    with st.expander("Where these came from", expanded=False):
        for name, value, origin, verdict, warn in rows:
            st.markdown(f"{icon.get(verdict,'•')} **{name}** — `{value}`")
            st.caption(f"Source: {origin}")
            if warn:
                st.caption(f":orange[{warn}]")



def _review_curation(sku: str, image_type: str) -> None:
    """
    The two things a person can fix about an image that no amount of
    regenerating will: the measurements it draws, and where its feature
    callouts point.

    These live here now rather than on a generation page because this is
    where the problem is visible -- you are looking at a dimensions
    image with no line on it, or a callout pointing at the wrong part.
    Fix it, then use Redo just below, which is the whole loop.
    """
    stem = slot_for(image_type)
    try:
        _prod = batch_runner.resolve_product(sku)
        if _prod:
            _provenance_panel(sku, _prod.get("details", {}),
                              ["dimensions", "brand"] if stem in ("4_dimensions", "7_scale_comparison")
                              else (["features", "brand"] if stem == "5_features" else []))
    except Exception:
        pass   # provenance is context, never a reason to block the fix below
    if stem not in ("4_dimensions", "7_scale_comparison", "5_features"):
        return
    products = load_all_products()
    details = (products.get(sku) or {}).get("details")
    if details is None:
        live = _fetch_live_any(sku)
        if not live:
            return
        details = live.get("details", {})

    hero_path = _overlay_hero_path(sku, details) or find_output_image(sku, "1_hero_unopened")
    if hero_path is None:
        try:
            cands = batch_runner.candidate_photos(sku)
            hero_path = cands[0] if cands else None
        except Exception:
            hero_path = None
    if hero_path is None:
        return
    hero = Image.open(hero_path).convert("RGB")

    if stem in ("4_dimensions", "7_scale_comparison"):
        _dimension_curation_ui(sku, details, hero)
    else:
        _feature_anchor_ui(sku, details, hero)
    st.caption("Changed something? Use **Redo this image** below to rebuild it.")


def _redo_one_image(sku: str, image_type: str, backend: str, attempts: int,
                    refinements: list | None = None, of_path: str = "",
                    base_image: str = "") -> None:
    """One image, regenerated and re-checked -- the same pipeline a batch
    uses, so a redo is held to exactly the same standard and logged the
    same way.

    `refinements` is the running list of "change this" notes from the
    reviewer. It is prepended to nothing and appended to everything:
    the prompt becomes brand rules + the original description + every
    change asked for so far, in order. Kept on our side because the
    Images API has no conversation to resume -- and because doing it
    this way works the same for Replicate.
    """
    st.session_state.pop("rq_redo_result", None)   # never mix a new run with an old result
    product = batch_runner.resolve_product(sku)
    if not product:
        st.error(f"Couldn't resolve {sku} — no product or photo found.")
        return
    notes = list(refinements or [])
    if base_image and (ROOT / base_image).exists():
        # Only one image is ever attached, so building on the last
        # attempt means sending THAT instead of the hero photo. The
        # model has to be told which it is getting, or it treats a
        # finished overlay as a bare product shot and draws a second
        # set of callouts on top of the first.
        product = dict(product, hero_path=str(ROOT / base_image))
        notes.insert(0, "The attached image is YOUR OWN previous attempt, not a plain "
                        "product photo. Keep it exactly as it is apart from the "
                        "changes listed below — do not add a second set of callouts, "
                        "arrows or labels on top of the ones already there.")
    cfg = batch_runner.BatchConfig(
        sheet="", skus=[sku], category="lifestyle", backend=backend,
        overlays="builtin" if backend == "builtin" else "ai",
        attempts=attempts, cost_cap=50.0,
        refinements=notes)
    run_dir = batch_runner.BATCH_ROOT / f"redo_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    runner = batch_runner.Runner(cfg, run_dir)
    runner.say = lambda *_a: None
    with st.spinner(f"Regenerating {image_type}…"):
        try:
            row = batch_runner._do_one(runner, review, product, {"identifier": sku},
                                       image_type, lambda *_a: None)
        except Exception as e:
            if batch_runner.is_out_of_credit(e):
                who = ("OpenAI (image generation)"
                       if backend in ("openai", "replicate") else "Anthropic (image checking)")
                st.error(
                    f"Out of API credit — nothing was generated. Top up **{who}** and "
                    f"try again. The two providers bill separately, so check which one.")
                st.caption(f"Provider said: {str(e)[:180]}")
            else:
                st.error(f"Redo failed: {e}")
            return
    # Remembered rather than drawn here and then lost. A result drawn
    # inline only exists during the run in which "Redo it" was clicked,
    # so any button inside it is delivered to a widget that no longer
    # exists on the next run -- which is why the first version of the
    # "open it at the top" button did nothing at all. Stored, the block
    # survives reruns and its buttons work.
    st.session_state["rq_redo_result"] = {
        "for": of_path, "row": row, "cost": float(runner.cost),
    }
    # The note is now part of the new attempt's history; empty the box.
    st.session_state[f"redo_clear_note_{of_path}"] = True
    st.rerun()


def _redo_generators(image_type: str) -> dict:
    """Which generators can actually make THIS image, in plain words.

    The picker used to be the raw internal names -- openai / replicate /
    builtin -- offered for every image type regardless of whether they
    do anything. Two were misleading: `builtin` on a background or
    in-use scene has no implementation and silently records a skip, and
    `replicate` on an overlay is identical to `openai` because both
    route to the AI overlay path. What is genuinely on offer depends on
    the image type, so the list does too.
    """
    t = (image_type or "").lower()
    drawn = ("Draw it here — no AI, free, instant", "builtin")
    ai = ("Redraw the product with AI", "openai")
    real = ("Paste in the real product photo", "composite")
    if t in batch_runner.OVERLAY_TYPES or t.lstrip("0123456789_") in (
            "dimensions", "features", "scale_comparison"):
        # Computed from the real photo and the real measurements, so it
        # cannot invent a number or a stray mark. Offered first for that
        # reason, not just because it's free.
        return dict([drawn, ai])
    if t.startswith("multipack") or t.startswith("bundle"):
        return dict([("Exact composite of the real photo — no AI", "composite"), ai])
    return dict([ai, real])          # background / in-use scenes


def _render_redo_result(of_path: str) -> None:
    """The last redo made from THIS image, if there is one."""
    res = st.session_state.get("rq_redo_result")
    if not res or res.get("for") != of_path:
        return
    row = res["row"]
    icon = {"passed": "✅", "failed": "⚠️", "skipped": "—"}.get(row["status"], "•")
    st.success(f"{icon} New attempt: {row['status']} "
               f"({row['attempts']} tr{'y' if row['attempts'] == 1 else 'ies'}, "
               f"about ${res['cost']:.2f}). It's in this queue now.")
    if row.get("path") and (ROOT / row["path"]).exists():
        # Switch the dialog over to the new attempt rather than leaving
        # it as a thumbnail down here: at the top it gets the full-size
        # render, the zoom controls, the download and its own AI check,
        # which is what you need to actually judge it. An option, not
        # automatic -- the old one is worth comparing against first.
        if st.button("⤢  View it full size",
                     key=f"redo_open_{row['path']}", type="primary",
                     help="Shows the image just made at full size, with the zoom "
                          "controls and its own check. The one you were looking at "
                          "stays in the queue."):
            st.session_state["rq_selected"] = row["path"]
            st.session_state.pop("rq_redo_result", None)
            st.rerun()
        st.image(str(ROOT / row["path"]), width=320)
    if row.get("note"):
        st.caption(row["note"])


_SLOT_FOR_IMAGE_TYPE = {
    "dimensions": "4_dimensions", "4_dimensions": "4_dimensions",
    "features": "5_features", "5_features": "5_features",
    "scale": "7_scale_comparison", "7_scale_comparison": "7_scale_comparison",
    "background_setting": "3_background_setting",
    "in_use": "6_in_use",
}


def slot_for(image_type: str) -> str | None:
    """The product's real, final image slot for this kind of image, or
    None for something that has no canonical slot (a multipack hero
    belongs to the multipack listing, not to the base product)."""
    t = (image_type or "").replace("_ai", "")
    return _SLOT_FOR_IMAGE_TYPE.get(t)


def promote_to_slot(sku: str, image_type: str, src: Path) -> tuple[Path | None, Path | None]:
    """
    Copies an approved candidate into the product's real output slot,
    backing up whatever was there.

    This is the pipeline's actual endpoint, and it was briefly
    unreachable: the only code that wrote a real slot lived in the
    per-image tab that the 2026-09-21 interface merge removed, which
    left Approve setting a label and touching nothing on disk. Approval
    is the moment an image becomes the product's image, so it belongs
    here, next to the decision.
    """
    stem = slot_for(image_type)
    if not stem:
        return None, None
    out_dir = output_dir_for(sku)
    out_dir.mkdir(parents=True, exist_ok=True)
    backup = _backup_current_overlay(sku, stem)
    dest = out_dir / f"{stem}.png"
    Image.open(src).convert("RGB").save(dest)
    return dest, backup


def _display_name_for(key: str, products: dict) -> str:
    """Product name for a review key, outside page_review_queue's own
    closure so the detail renderer can use it too."""
    if key in products:
        return products[key].get("title", "") or ""
    recs = review.load_all_records().get(key, [])
    for r in recs:
        if getattr(r, "product_title", ""):
            return r.product_title
    for r in recs:
        m = _MP_TITLE_RE.search(r.prompt_text or "")
        if m:
            return m.group(1).strip()
    matched = _match_sku_in_local_data(key.split("__")[-1], products)
    return products[matched].get("title", "") if matched else ""


def _reference_path_for(sku: str, r=None, live: bool = True):
    """Path of the real photo an image was generated FROM, or None.

    The reference used to live in its own collapsed panel below the
    result; the magnifier puts it beside the result instead, which is
    where a comparison actually wants it, so only the lookup is needed
    now. Resolved
    the way the GENERATOR resolved it -- honoring any photo override a
    human set -- rather than guessed, so what is shown is what was
    actually used. In reviewer mode it never resolves live: that reaches
    ProductHub, and a reviewer has no VPN.
    """
    # 1. What the generator recorded it actually used.
    rec_ref = getattr(r, "reference_path", "") if r is not None else ""
    if rec_ref:
        p = Path(rec_ref) if Path(rec_ref).is_absolute() else ROOT / rec_ref
        if p.exists():
            return p
    # 2. Older records: a multipack was built from the chosen pack photo
    #    (or its cleaned copy), not the catalog's first photo.
    #    Filesystem-only, so it works in reviewer mode with no VPN.
    if r is not None and "pack" in (getattr(r, "image_type", "") or ""):
        try:
            mp = batch_runner.multipack_source_photo({"sku": sku, "details": {}})
            if mp and Path(mp).exists():
                return Path(mp)
        except Exception:
            pass
    ref = None
    # `live=False` for anything that runs per ROW: resolving reaches
    # ProductHub and can trigger paid photo picking, and doing it for every
    # row of the review board timed the page out (over 180s, 2026-10-21).
    if live and not _reviewer_mode():
        try:
            product = batch_runner.resolve_product(sku)
            ref = Path(product["hero_path"]) if product else None
        except Exception:
            ref = None
    if ref is None or not Path(ref).exists():
        ref = _source_photo_for(sku)
    return ref if (ref and Path(ref).exists()) else None


@st.cache_data(show_spinner=False, max_entries=2000)
def _row_thumbnail(rel_path: str, _mtime: float = 0.0, size: int = 132) -> bytes | None:
    """A JPEG for the list row: shown at 44px, but generated at 900.

    Two constraints pulling opposite ways. It has to be cached and small
    to draw, because the alternative is decoding a 2000x2000 PNG per row
    on every rerun -- fifty of those is seconds of work for thumbnails
    the size of a stamp. But it is rendered through `st.image`, which
    puts a fullscreen control on every image, and at 112px that control
    expanded a blurry postage stamp -- which reads as the app failing to
    load the real picture.

    Settled, after going round this twice: the thumbnail stays SMALL
    and Streamlit's own fullscreen control is hidden on these rows (CSS
    on `stFullScreenFrame`, its real testid), because that control can
    only ever expand the thumbnail -- at 112px a blurry stamp, at 900px
    still not the real file. Expanding it was never going to show the
    actual image.

    The maximise button next to each row is ours, and it opens the
    dialog, which renders the real file at full resolution with zoom and
    a download. So the control that exists does what it says.
    """
    p = ROOT / rel_path
    if not p.exists():
        return None
    try:
        im = Image.open(p).convert("RGB")
        im.thumbnail((size, size), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        return buf.getvalue()
    except Exception:
        return None


def _failure_reason(rec) -> str:
    """One line saying why a check failed, for the row tooltip."""
    ar = rec.ai_review or {}
    ok, reasons = _ai_verdict(ar)
    if reasons:
        return " · ".join(reasons[:3])
    return (ar.get("summary") or "")[:300]




def _untracked_live_images() -> list:
    """Live numbered images with no review record.

    An image that reached a product's slot by Approve was COPIED there,
    and older ones predate the review log entirely -- so the files exist
    and are the ones a listing would use, but nothing in Review knows
    about them and they cannot be judged there.
    """
    known = {r.file_path for recs in review.load_all_records().values()
             for r in recs}
    out = []
    for f in sorted((ROOT / "output").glob("*/[1-8]_*.png")):
        rel = str(f.relative_to(ROOT))
        if rel not in known:
            out.append((f.parent.name, rel, f))
    return out


def _track_live_images(items: list) -> int:
    """Give each one a review record so it appears in the queue.

    Recorded as `promoted` and left PENDING: these are the images
    currently in use, and whether they are good is exactly the question
    being asked -- marking them approved would assume the answer.
    """
    products = load_all_products()
    n = 0
    for sku, rel, f in items:
        try:
            review.record_generation(
                sku, image_type=f.stem, source="promoted",
                prompt_text="already in the product's slot before review tracking "
                            "existed — no prompt recorded",
                file_path=rel,
                product_title=(products.get(sku) or {}).get("title", ""))
            n += 1
        except Exception:
            pass
    return n


def _close_review_dialog() -> None:
    """Ticking a row means you are SELECTING, not asking to view it.

    The dialog flag was only ever cleared by its own Close button, so
    dismissing the dialog any other way -- clicking outside it, Escape --
    left the flag set, and it then reopened on the NEXT interaction,
    including every checkbox click. A callback on the tick is exact:
    inferring it by diffing tick state across renders also fired on the
    render that merely CREATES those keys, which stopped the maximise
    button opening anything at all.
    """
    st.session_state.pop("rq_selected", None)
    st.session_state.pop("rq_redo_result", None)


def _tick_key(file_path: str) -> str:
    """The session key for one row's tick, derived from the IMAGE, not
    from its position in the table.

    Keying by page and row index (`rqsel_1_0`) aliased state onto the
    wrong record: change the filter and row 0 is a different image, but
    it inherits whatever the previous occupant's tick was. That is why
    "Select all failed" appeared to select nothing -- the ticks it set
    were promptly overwritten by whatever the old row 0..49 had been.
    Keyed by file path, a tick always belongs to the image it was made
    on, whatever page or filter it later appears under.
    """
    return "rqsel_" + hashlib.md5(file_path.encode()).hexdigest()[:12]


def _set_row_ticks(paths) -> None:
    """Make the ticks say exactly `paths`, and nothing else.

    Written into session_state directly rather than left to each
    checkbox's `value=` argument. A widget with a key ignores `value=`
    once it has state, so the selection has to be expressed as state --
    and passing both would raise Streamlit's "created with a default
    value but also had its value set via the Session State API" warning
    on every row. Safe here because the bulk bar draws before the row
    checkboxes, so none of them has been instantiated yet this run.
    """
    wanted = {_tick_key(p) for p in paths}
    for k in [k for k in st.session_state if k.startswith("rqsel_")]:
        if k not in wanted:
            del st.session_state[k]
    for k in wanted:
        st.session_state[k] = True


def _clear_row_ticks() -> None:
    """Untick every row checkbox.

    Clearing the remembered set alone was not enough: each tick also
    lives in session_state under its own widget key, and the page
    reconciles the set FROM those keys on the next run -- so everything
    silently came back ticked right after being approved.
    """
    _set_row_ticks(())


ROWS_PER_PAGE = ["25", "50", "100", "200", "All"]

# Measured 2026-10-06 against the real 1,680-row pending queue, rather
# than guessed: every row is a thumbnail plus ~3.7 widgets (6,157 of
# them on screen at "All"), and the thumbnail is decoded once and then
# cached by path+mtime. So the first view of a large page is dominated
# by that decode and later clicks are not:
#
#     50 rows    0.4s warm
#   1,680 rows  30.6s the first time, 2.5s per click after
#
# Server-side only. The browser also has to fetch one thumbnail per row,
# which this measurement cannot see, so treat these as a floor.
_COLD_MS_PER_ROW = 18.0
_WARM_MS_PER_ROW = 1.3
_FIXED_S = 0.35


def _page_size_note(total: int) -> str:
    cold = _FIXED_S + total * _COLD_MS_PER_ROW / 1000
    warm = _FIXED_S + total * _WARM_MS_PER_ROW / 1000
    return (f"Showing all {total:,} at once takes about {cold:.0f}s the first "
            f"time and ~{warm:.1f}s per click after — each row is a thumbnail "
            f"and several controls.")


def _page_square_changed(shown: tuple) -> None:
    """The header square: tick or untick every row on this page."""
    sel = st.session_state.setdefault("rq_sel", set())
    if st.session_state.get("rq_hdr_all"):
        sel.update(shown)
    else:
        sel.difference_update(shown)
    _set_row_ticks(sel)


def _selection_header(cell, shown_rows: list, sel: set) -> None:
    """The square at the top of the tick column. That is the whole control.

    It briefly had a scope dropdown beside it (this page / failed /
    passed / approved / rejected / everything shown). That was
    redundant once the filters above the table were named for what they
    do: "select all failed" is AI check = failed then select what is
    shown, and approved/rejected are the Status filter. Two selectors
    expressing the same thing is worse than one, and the dropdown was
    squeezed so narrow by the tick column that it rendered as "S..".

    What the square alone cannot say is "everything matching, not just
    this page" -- that is `_select_all_banner`, which appears only when
    the distinction actually exists.
    """
    shown = tuple(d["_rec"].file_path for d in shown_rows)
    # The square mirrors the page's own state, so a selection made
    # elsewhere (the banner, or a bulk action clearing it) shows up here
    # too. Written into state before the widget is created -- a keyed
    # widget ignores value= once it has state. On the run where the
    # square itself was clicked the callback has already updated `sel`,
    # so the two agree and nothing is overwritten.
    all_page = bool(shown) and all(p in sel for p in shown)
    if st.session_state.get("rq_hdr_all") != all_page:
        st.session_state["rq_hdr_all"] = all_page
    cell.checkbox(
        "Select every image on this page", key="rq_hdr_all",
        on_change=_page_square_changed, args=(shown,),
        label_visibility="collapsed",
        help=f"Select all {len(shown)} image(s) on this page. To select every "
             f"image matching the filters, use the link that appears above "
             f"the table once a page is selected.")


def _select_all_banner(container, shown_rows: list, flat: list, sel: set) -> None:
    """"All 50 on this page are selected — select all 1,680 matching".

    The one thing the square genuinely cannot express, offered only at
    the moment it is meaningful: when the whole page is selected and
    there is more beyond it. Modeled on the mail-client pattern because
    it is the one people already know, and because it keeps the normal
    case (select some rows, act) free of any extra control at all.
    """
    shown = [d["_rec"].file_path for d in shown_rows]
    if not shown or not all(p in sel for p in shown):
        return
    everything = [d["_rec"].file_path for d in flat]
    if len(everything) <= len(shown):
        return

    c1, c2 = container.columns([5, 2], vertical_alignment="center")
    if len(sel) >= len(everything):
        c1.caption(f"All **{len(everything)}** images matching the filters are "
                   f"selected — not just this page.")
        if c2.button("Clear selection", key="rq_selnone", type="tertiary",
                     use_container_width=True):
            sel.clear()
            _clear_row_ticks()
            st.rerun()
    else:
        c1.caption(f"All **{len(shown)}** images on this page are selected.")
        if c2.button(f"Select all {len(everything)} matching", key="rq_selall",
                     type="tertiary", use_container_width=True):
            sel.clear()
            sel.update(everything)
            _set_row_ticks(sel)
            st.rerun()


def _bulk_actions(sel: set, products: dict) -> None:
    """Approve or reject everything selected, in one go.

    Going through a batch one image at a time is the actual work; most
    of a run is fine and wants waving through. Approving still writes
    each product's real image slot, so it is the same action as the
    single one, just repeated -- not a weaker shortcut.

    This used to carry five "Select ..." buttons as well, which made the
    bar two rows of controls doing two different jobs. Selecting now
    happens in one place -- the tick column's own header, see
    `_selection_header` -- so this is purely "what do I do with the
    selection", and the row lists it needed for those counts are gone
    from the signature.
    """
    # Shadow keys, kept deliberately. Streamlit drops a widget's state
    # if a rerun aborts before that widget is instantiated, and this bar
    # once sat below controls that ended in st.rerun(): a typed note
    # vanished, and worse, a deliberately-unticked "file it as the
    # chosen image" quietly re-ticked itself and filed images someone
    # had opted out of filing. The selection controls now sit BELOW
    # these two rather than above, so that specific ordering is gone --
    # but these are plain session values that nothing collects, so they
    # keep the guarantee for free whatever moves next.
    st.session_state.setdefault("_rq_promote", True)
    st.session_state.setdefault("_rq_note", "")

    d0, d1, d2, d3 = st.columns([3.6, 3.4, 1.6, 1.6])
    with d0:
        note = st.text_input("Note (optional)", key="rq_bulk_note",
                             value=st.session_state["_rq_note"],
                             label_visibility="collapsed",
                             placeholder="Optional note to attach to all of them")
        st.session_state["_rq_note"] = note
    with d1:
        promote = st.checkbox(
            "Approving also saves it as the product's final image",
            value=st.session_state["_rq_promote"], key="rq_bulk_promote",
            help="Nothing is sent to Amazon or published anywhere — this is all "
                 "local. With this on, approving copies the picture over this "
                 "product's final file for that slot (e.g. "
                 "output/<sku>/4_dimensions.png), which is the copy handed off "
                 "when a listing is put together; the file it replaces is kept "
                 "as a backup. With it off, approving only records your verdict.")
        st.session_state["_rq_promote"] = promote
    # Both become primary the moment anything is selected -- these are
    # the only two things you can do next, and a selection with no
    # emphasised action to act on it reads as a dead end.
    emphasis = "primary" if sel else "secondary"
    with d2:
        if st.button(f"Approve {len(sel)}", type=emphasis, disabled=not sel,
                     key="rq_bulk_ok", use_container_width=True):
            _apply_bulk(sel, "approved", note, promote, products)
    with d3:
        if st.button(f"Reject {len(sel)}", type=emphasis, disabled=not sel,
                     key="rq_bulk_no", use_container_width=True):
            _apply_bulk(sel, "rejected", note, False, products)
    if sel:
        st.caption(f"{len(sel)} selected. Approve or Reject applies to all of them, "
                   f"including any on other pages.")


def _apply_bulk(sel: set, status: str, note: str, promote: bool, products: dict) -> None:
    by_path = {}
    for sku, recs in review.load_all_records().items():
        for r in recs:
            by_path[r.file_path] = (sku, r)
    done, promoted, failed = 0, 0, []
    for path in sorted(sel):
        entry = by_path.get(path)
        if not entry:
            failed.append(path)
            continue
        sku, r = entry
        try:
            review.set_feedback(sku, path, status=status, feedback=note or None)
            done += 1
            if status == "approved" and promote and slot_for(r.image_type):
                src = ROOT / path
                if src.exists():
                    promote_to_slot(sku, r.image_type, src)
                    promoted += 1
        except Exception as e:
            failed.append(f"{path} ({e})")
    sel.clear()
    _clear_row_ticks()
    msg = f"{status.capitalize()} {done} image(s)"
    if promoted:
        msg += f", {promoted} saved as their product's final image"
    msg += "."
    if failed:
        msg += f" {len(failed)} could not be updated: {failed[:3]}"
    # Stashed rather than shown here: st.success() immediately before an
    # st.rerun() never reaches the screen, because the rerun aborts the
    # script on the spot. The page renders this on the way back in.
    st.session_state["rq_flash"] = msg
    st.rerun()


def _open_selected_dialog(flat: list, products: dict) -> bool:
    """Open the full-image dialog for `rq_selected`, if anything is picked.

    Shared by the table (a row's name or its maximise button) and the
    board ("Open full size" on the generated image), so one click means
    the same thing in both: the same picture, prompt, verdict, decision
    and Redo. Returns False when nothing is selected, so the caller can
    say so in its own words.
    """
    wanted = st.session_state.get("rq_selected")
    if not wanted:
        return False
    chosen = next((d for d in flat if d["_rec"].file_path == wanted), None)
    if chosen is None:
        # Not in the filtered list -- but still a real image someone
        # asked to see. This happens the moment a redo finishes: the new
        # attempt is `pending`, so a queue filtered to anything else
        # would silently refuse to open it. An explicit selection should
        # outrank the filter.
        for _sku, _recs in review.load_all_records().items():
            hit = next((x for x in _recs if x.file_path == wanted), None)
            if hit:
                chosen = {"_sku": _sku, "_rec": hit}
                break
    if chosen is None:
        return False
    _open_review_dialog(chosen["_sku"], chosen["_rec"], products)
    return True


@st.dialog("Review image", width="large", on_dismiss=_close_review_dialog)
def _open_review_dialog(sku: str, r, products: dict) -> None:
    """The detail as a modal rather than a panel at the bottom of the
    page. With hundreds of rows, "click a row, then scroll past all of
    them to see the picture" is a long trip for something you do once
    per image -- and the list stays where it was when the dialog
    closes, instead of the page jumping."""
    _render_review_detail(sku, r, products)


def _cutout_verdict_control(sku: str, r) -> None:
    """Let a reviewer mark the learned cut-out as wrong for this product.

    Lives here rather than in a pre-run form because this is the only
    place the EVIDENCE is: a rendered cut-out. Three automatic detectors
    for a bad cut were tried and all failed -- a correct tight cut and a
    cut that kept only a printed graphic are the same shape to every
    mask-only signal -- so a human looking at the image is the check.
    """
    from pipeline.images import image_facts as pf

    if r.image_type not in ("background_setting", "in_use"):
        return
    try:
        prod = batch_runner.resolve_product(sku)
    except Exception:
        return
    if not prod:
        return
    det = prod.get("details", {})
    if det.get("cutout") is False:
        st.caption("🚫 Cut-out is turned OFF for this product — it uses the "
                   "rectangle path. Its images are unaffected by the learned mask.")
        return
    with st.expander("Is the product itself cut out correctly?"):
        st.caption(
            "Only about the PRODUCT's own edges — whether any part of it was "
            "dropped or a printed graphic kept instead. Scene, lighting and "
            "placement are separate. Marking it wrong makes every future run "
            "use the rectangle path for this product."
        )
        if st.button("The product is cut wrong — stop using the cut-out here",
                     key=f"cutbad_{sku}_{r.file_path}"):
            pf.confirm(sku, "cutout", False)
            load_all_products.clear()
            st.success(f"Recorded. {sku} will use the rectangle path from now on.")
            st.rerun()



def _review_board(flat: list, products: dict) -> None:
    """The offline Review.html page, rendered in the app and wired to the queue.

    Not a restyling of Streamlit's widgets: it is that page's own HTML,
    CSS and JS, taken from `review_package._HTML` at build time (see
    review_ui) so the two cannot drift. Its keyboard shortcuts, lens
    and strip work exactly as they do offline -- the additions are that
    every save is posted back here, so a decision reaches `review.py`
    rather than only that browser's localStorage, and that an approval
    can also file the image as the product's chosen one.

    FOUR things differ from the offline page, all through `CFG` (see
    review_package) rather than a fork of the file:

      * its own Status / Workflow selects are hidden, because
        Streamlit's filters above already choose which rows it gets and
        two sets of filters over one list is what made the screen
        confusing;
      * Download results is hidden -- the Excel export above covers it,
        and offline that button is the only way to save at all, which
        is not true in here;
      * the product's details sit under the picture instead of in the
        side column, which leaves the decision at the top of it;
      * the "inside this package folder" path chips are dropped: there
        is no package, the files are in `output/`.
    """
    try:
        from pipeline.review import review_ui
    except Exception as e:                      # pragma: no cover
        st.error(f"Review board unavailable: {e}")
        return

    rows = _package_rows(flat, products)

    # Filing is a separate act from judging, and the board has no room
    # of its own to ask: its header is the real Review.html's, which
    # knows nothing about this project's output slots. One tick for the
    # whole board, sharing `_rq_promote` with the table's bulk bar so
    # the two cannot disagree about what Approve does.
    st.session_state.setdefault("_rq_promote", True)
    # Not offered to a reviewer: their `output/` is a copy inside a
    # package, so filing an image there writes a file nobody will ever
    # read. Their decisions come back as a CSV and the filing happens on
    # this side -- the same division the rest of reviewer mode draws.
    if _reviewer_mode():
        st.caption(
            "Approve / Reject is recorded as you go; send the decisions back "
            "with the button above when you are done."
        )

    # The tick is rendered INSIDE the board, in its own header, which is
    # the only way it can share a line with the name field and the
    # counter -- a Streamlit checkbox is a block above the frame and
    # cannot sit beside anything in it. Its value therefore arrives with
    # the payload rather than being read here, and `_rq_promote` (shared
    # with the table's bulk bar) is updated from that.
    show_tick = not _reviewer_mode()

    # A decided row stops matching every Status filter except "all", so
    # it vanishes from the next render -- which already moves the next
    # image under the same index. The page needs to know, or it steps
    # forward as well and skips one.
    leaves = st.session_state.get("rq_status", "pending") != "all"
    # A STABLE key, deliberately. Keying on the row count would remount
    # the component every time a decision moved a row out of the filter
    # -- losing its position and scroll on the very action that caused
    # it. Replays of the last value are handled by the stamp below.
    payload = review_ui.review_board(
        rows, key="review_board",
        promote=bool(st.session_state["_rq_promote"]) and show_tick,
        rows_leave_on_decide=leaves)
    # The component REPLAYS its last value on every rerun, so a payload
    # being present says nothing about whether anything just happened.
    # Everything below that acts on one has to ask this first.
    stamp = payload.get("at") if payload else None
    fresh = bool(stamp) and st.session_state.get("_rb_last") != stamp

    # "Open full size" on the generated image posts the row's key
    # instead of navigating to the file, so it opens the SAME dialog the
    # table's maximise button does -- the picture, the prompt, the
    # verdict, the decision and Redo. Written to `rq_selected`, the key
    # the table already uses, so one selection means one thing and
    # `_close_review_dialog` clears it on Escape or click-outside.
    #
    # Only on a FRESH post. Acting on a replay re-set the key on every
    # rerun, including the one that follows dismissing the dialog -- so
    # closing it immediately reopened it, and because each reopen
    # restarts the render it showed as an empty dialog that kept coming
    # back. Opening is still attempted on every run, so the dialog stays
    # put while an unrelated rerun happens.
    if fresh and payload.get("detail"):
        st.session_state["rq_selected"] = payload["detail"]
    # NOT opened here. This function can end in st.rerun() (below, once
    # decisions are applied), and a modal opened earlier in a run that
    # then reruns is ABANDONED mid-render -- the browser gets the dialog
    # shell with no body, and gets it again on every subsequent post.
    # The caller opens it instead, after this returns, so it is only
    # ever opened on a run that actually finishes rendering.
    if not payload:
        return
    # Same guard for the decisions: set_feedback would otherwise rewrite
    # every file on each replay for no change.
    if stamp and not fresh:
        return
    st.session_state["_rb_last"] = stamp

    # Authoritative: what the tick was set to in the browser at the
    # moment this was posted.
    promote = bool(payload.get("promote")) and show_tick
    st.session_state["_rq_promote"] = promote

    def _promote(row: dict):
        if not promote or not slot_for(row.get("image_type", "")):
            return None
        src = row.get("src")
        if not src or not Path(src).exists():
            return None
        dest, _backup = promote_to_slot(row["_sku"], row["image_type"], Path(src))
        return dest

    res = review_ui.apply_decisions(payload, rows, review, promote=_promote)
    if not (res["applied"] or res["conflict"] or res["moved"]):
        return
    bits = []
    if res["moved"]:
        bits.append(" ".join(res["moved"]))
    if res["applied"]:
        msg = f"Saved {len(res['applied'])} decision(s) to the queue"
        if res["promoted"]:
            msg += (f", {len(res['promoted'])} saved as their product's "
                    f"final image")
        bits.append(msg + ".")
    for c in res["conflict"]:
        bits.append(f"Could not save {c['key']}: {c['error']}")
    # Through rq_flash and a rerun, for two separate reasons. The
    # message: st.success() immediately before st.rerun() never renders.
    # The rerun: everything that counts rows -- "Showing N of M", the
    # Export button's own number, and the rows this board was handed --
    # was computed BEFORE these decisions were applied, so without it a
    # decided image stays in the carousel and every count on the page is
    # one behind until something else happens to trigger a redraw.
    st.session_state["rq_flash"] = " ".join(bits)
    # Deciding closes the dialog. Streamlit's dialog is a BLOCK in the
    # element tree and stays open on the frontend until a COMPLETE run
    # produces a tree without it -- a run ending in st.rerun() never
    # does. Leaving the key set here is what left an open block with no
    # body on screen.
    st.session_state.pop("rq_selected", None)
    st.rerun()


def _review_header(sku: str, r, products: dict) -> None:
    """What this image is, and a way through to the whole product.

    Its own function because the two layouts need it in different
    places: the modal stacks it above the picture, the one-at-a-time
    view runs it full width above both columns. Identical content
    either way."""
    # Centered, so "Open product" sits on the title's own line rather
    # than at the top of its column beside a taller heading.
    head_l, head_r = st.columns([4, 1], vertical_alignment="center")
    with head_l:
        st.subheader(_display_name_for(sku, products) or sku)
        st.caption(f"{sku} · {r.image_type} · {r.source} · {_local_time(r.created_at)}")
    with head_r:
        if st.button("Open product", key=f"rqprod_{sku}_{r.created_at}",
                     help="Everything for this product on one screen — "
                          "its other images and its listing copy."):
            _close_review_dialog()
            open_product(sku)


def _review_stage(sku: str, r) -> None:
    """Just the picture (and its reference), with both downloads.

    Split out so the modal can stack it above the details while the
    one-at-a-time view puts it beside them -- the layout differs, what
    is shown must not."""
    path = ROOT / r.file_path
    if path.exists():
        ref_path = _reference_path_for(sku, r)
        panes = [(str(path), "Generated")]
        if ref_path and Path(ref_path).exists():
            panes.append((str(ref_path),
                          "Reference photo — the real product this was made from"))
        # The standing "hover either image to magnify" paragraph is gone:
        # it was a line of instructions under every picture, every visit.
        # The lens announces itself on hover and its own readout carries
        # the explanation as a tooltip.
        shown = _lens_compare(panes)
        if not shown:
            _image_with_zoom(str(path), f"rq_{sku}_{r.created_at}")

        # One column per pane, matching the lens's own grid, so each
        # button sits directly under that pane's − / + bar. No
        # `width="stretch"`: the default is "content", which sizes the
        # button to its label and leaves it hard left, beside the +
        # rather than stretched across the picture. A second nested
        # column would have been one level too many -- Streamlit allows
        # columns inside columns only once, and `stage` + `dcols`
        # already spends that.
        #
        # These serve the REAL file. The obvious alternative -- a link
        # inside the lens bar itself, truly beside the + -- could only
        # ever hand over the display copy, because what the iframe
        # holds is a re-encoded JPEG (0.75MB against the original's
        # 3.8MB, which is why it is re-encoded at all). Downloading
        # something that looks like the asset but is not would be the
        # worse failure.
        dcols = st.columns(len(panes))
        with dcols[0]:
            st.download_button(
                "⬇ Save", data=path.read_bytes(),
                file_name=path.name,
                mime=f"image/{path.suffix.lstrip('.').replace('jpg', 'jpeg')}",
                key=f"rqdl_{sku}_{r.created_at}",
                help=f"Save `{path.name}` — the real file, not the on-screen "
                     "copy. Opens in Preview, Photoshop or anything else.")
        if len(panes) > 1:
            rp_ = Path(ref_path)
            with dcols[1]:
                st.download_button(
                    "⬇ Save", data=rp_.read_bytes(),
                    file_name=rp_.name,
                    mime=f"image/{rp_.suffix.lstrip('.').replace('jpg', 'jpeg')}",
                    key=f"rqdlref_{sku}_{r.created_at}",
                    help=f"Save `{rp_.name}` — the real product photo this was "
                         "generated from. If it is the wrong one (a single-unit "
                         "close-up where the box or case shot was needed, say), "
                         "change it on the Generate tab and redo the image; the "
                         "choice is remembered for later runs.")
    else:
        st.warning(f"File missing on disk: {r.file_path}")



def _review_checks_and_redo(sku: str, r, products: dict) -> None:
    """The automatic check and Redo as ONE block at the foot of the
    screen. They are the same job -- what is wrong, and doing something
    about it -- and splitting them put half in a column and half under
    the fold."""
    with st.container(border=True):
        _review_ai_check(sku, r, products)
        _review_redo(sku, r)


def _review_ai_check(sku: str, r, products: dict) -> None:
    """What the automatic check said, or the button to run it.

    Lives at the bottom beside Redo rather than in the detail column:
    the two belong together -- the check tells you what is wrong, Redo
    is what you do about it -- and neither is part of making the call,
    which is why the decision sits at the top instead.
    """
    if r.ai_review:
        st.markdown("**AI first-pass review** (Anthropic vision)")
        _render_ai_result(r.ai_review)
        return
    if r.source not in ("replicate", "manual_upload"):
        return
    st.markdown("**AI first-pass review** (Anthropic vision)")
    st.caption("Not run on this image yet.")
    if not st.button("Run AI first-pass review", key=f"airev_{sku}_{r.file_path}"):
        return
    # `path` was never defined in the function this block used to live
    # in -- a real NameError waiting for the first person to press this
    # button on an unchecked image, left behind when the picture and the
    # details were split into two functions. Resolved here from the
    # record, which is where it should have come from.
    img_path = ROOT / r.file_path
    hero_path = find_output_image(sku, "1_hero_unopened")
    if not hero_path:
        st.error("No local hero photo to use as a reference for this SKU.")
    elif not _warn_if_missing_env("ANTHROPIC_API_KEY",
                                  "running the AI first-pass review"):
        pass
    elif not img_path.exists():
        st.error(f"File missing on disk: {r.file_path}")
    else:
        with st.spinner("Calling Claude..."):
            try:
                ai_result = _run_full_check(
                    hero_path, Image.open(img_path), sku, r.image_type,
                    products.get(sku, {}).get("title", sku),
                )
                review.set_ai_review(sku, r.file_path, ai_result)
                st.rerun()
            except Exception as e:
                st.error(f"AI review failed: {e}")


def _review_redo(sku: str, r) -> None:
    """Regenerate this one image, with the reviewer's notes carried forward.

    Its own function so it can sit at the END of the screen -- below the
    picture, its downloads and the decision -- rather than in the middle
    of the details. It is the thing you reach for only after deciding the
    image is wrong, so it reads better last.
    """
    # Redo lives here rather than back on the Generate tab: this is
    # where you are when you decide an image is wrong, and the settings
    # that produced it are already known.
    # Hidden for a reviewer: Redo resolves the product (ProductHub, so VPN)
    # and spends real OpenAI/Anthropic credit. Judging is their job;
    # regenerating is not, and must not be one click away.
    if not _reviewer_mode():
        with st.expander("Redo this image, with changes"):
            st.caption(
                "Regenerates just this one image and files the new attempt here too. "
                "The old one is kept — nothing is overwritten."
            )

            # The running conversation for this image. Carried on the
            # record, so it survives a restart and travels with the lineage:
            # each regenerate copies the history forward and appends the new
            # note, and the prompt becomes brand rules + the original
            # description + every change asked for so far.
            history = list(getattr(r, "refinements", None) or [])
            if history:
                st.markdown("**Changes asked for so far**")
                for i, note in enumerate(history, 1):
                    st.markdown(f"{i}. {note}")
                hc1, hc2 = st.columns([3, 1])
                with hc2:
                    if st.button("Start over", key=f"redo_clr_{sku}_{r.file_path}",
                                 help="Drop the accumulated changes and go back to the "
                                      "original description."):
                        st.session_state[f"redo_reset_{r.file_path}"] = True
                        st.rerun()
                if st.session_state.pop(f"redo_reset_{r.file_path}", False):
                    history = []
            if st.session_state.get(f"redo_cleared_{r.file_path}"):
                history = []

            # The note has been consumed -- it is part of the new attempt's
            # history now. Leaving it in the box reads as "not sent yet" and
            # invites sending it a second time. Cleared before the widget is
            # created, which is the only moment its value can be reset.
            if st.session_state.pop(f"redo_clear_note_{r.file_path}", False):
                st.session_state.pop(f"redo_note_{sku}_{r.file_path}", None)

            new_note = st.text_area(
                "What should change?", key=f"redo_note_{sku}_{r.file_path}",
                placeholder="e.g. make the callout text larger, and move the ruler "
                            "further from the product",
                help="Plain English. It is added to the list above and sent with every "
                     "later attempt, so changes build up rather than replacing each other.")

            rc1, rc2 = st.columns([3, 1])
            with rc1:
                gens = _redo_generators(r.image_type)
                # Default to whatever made the one on screen, so "redo"
                # means redo rather than quietly switching method.
                was = {"deterministic": "builtin", "composite": "composite",
                       "replicate": "composite"}.get(r.source, "openai")
                labels = list(gens)
                idx = next((i for i, l in enumerate(labels) if gens[l] == was), 0)
                redo_backend = gens[st.selectbox(
                    "How should it be made?", labels, index=idx,
                    key=f"redo_be_{sku}_{r.file_path}",
                    help="Dimensions, features and scale can be drawn here from the real "
                         "photo and the real measurements — no AI, nothing invented, and "
                         "no cost. The AI version is better looking but can add marks or "
                         "numbers that aren't real.")]
            with rc2:
                redo_tries = st.number_input(
                    "Tries", 1, 6, 3, key=f"redo_n_{sku}_{r.file_path}",
                    help="Each retry is told exactly what the check objected to, so a "
                         "second go is a corrected go rather than another roll of the "
                         "dice. It stops early if the same fault comes back anyway.")

            # Exactly one image is ever attached to a request. Which one is a
            # real choice, and the safe default is not the obvious one:
            # every attempt built from the original photo is anchored to the
            # product's real appearance, whereas redrawing a redrawn image
            # compounds the errors this project has measured repeatedly --
            # brand text degrades each time the product is regenerated.
            # Building on the last attempt is the right call for a layout
            # change ("bigger callouts"), not for anything about the product.
            base_choice = "The original product photo"
            prev_exists = bool(r.file_path and (ROOT / r.file_path).exists())
            if prev_exists and redo_backend != "builtin":
                base_choice = st.radio(
                    "Start from",
                    ["The original product photo", "The image above (build on it)"],
                    key=f"redo_base_{sku}_{r.file_path}", horizontal=True,
                    help="Only one image is sent with the prompt. The original photo "
                         "keeps the product's real branding and color anchored every "
                         "time. Building on the last attempt is better for a layout "
                         "change, but each redraw degrades printed text a little more.",
                )
            st.caption(
                "Sent with every attempt: the brand rules, the original description, "
                f"and all {len(history) + (1 if new_note.strip() else 0)} change(s) "
                "asked for so far — changes build up, they don't replace each other. "
                "One image is attached: "
                + ("the previous attempt." if base_choice.startswith("The image")
                   else "the original product photo.")
            )

            brand = (load_all_products().get(sku, {}).get("brand")
                     or r.product_title.split()[0] if r.product_title else None)
            st.caption(
                f"The {brand or 'brand'} rules from `brand_rules.md` are sent with every "
                f"attempt — edit that file to change them for every image this app makes."
            )
            if st.button("Redo it", key=f"redo_go_{sku}_{r.file_path}", type="primary"):
                notes = history + ([new_note.strip()] if new_note.strip() else [])
                _redo_one_image(sku, r.image_type, redo_backend, int(redo_tries),
                                notes, of_path=r.file_path,
                                base_image=(r.file_path if base_choice.startswith("The image")
                                            else ""))
            _render_redo_result(r.file_path)


def _review_decision(sku: str, r) -> None:
    """The note and the yes/no -- the only thing on this screen that
    actually moves an image out of the queue.

    Rendered FIRST in the side column, beside the picture rather than
    below a column of detail, so deciding never needs a scroll. The
    verdict, prompt and curation controls follow underneath: they are
    what you read when the answer is not obvious, which is the
    smaller case."""
    feedback_text = st.text_area("Feedback", value=r.feedback or "", key=f"fb_{sku}_{r.file_path}")

    stem = slot_for(r.image_type)
    promote = False
    if stem:
        current = find_output_image(sku, stem)
        promote = st.checkbox(
            f"On approval, make this the product's {stem}.png",
            value=True, key=f"prom_{sku}_{r.file_path}",
            help=("Replaces the current one, keeping a backup you can restore below."
                  if current else "This slot is empty, so nothing is replaced."),
        )
        if current:
            with st.expander("What's in that slot now"):
                st.image(str(current), width=260)
                st.caption(str(current.relative_to(ROOT)))
    else:
        st.caption(
            f"`{r.image_type}` has no slot on the base product — a multipack hero belongs "
            f"to the multipack listing, so approving it records the decision without "
            f"overwriting anything."
        )

    # Two narrow columns rather than halves: at columns(2) each button
    # sat at the left of its own half, so Reject started in the middle
    # of the dialog with a chasm between them. 1:1:3 keeps them
    # adjacent and moderately sized whatever the dialog's real width.
    c1, c2, _c3 = st.columns([1, 1, 3])
    with c1:
        if st.button("Approve", key=f"approve_{sku}_{r.file_path}",
                     type="primary", width="stretch"):
            review.set_feedback(sku, r.file_path, status="approved", feedback=feedback_text or None)
            msg = "Approved."
            if promote and stem:
                src = ROOT / r.file_path
                if src.exists():
                    dest, backup = promote_to_slot(sku, r.image_type, src)
                    msg = f"Approved and saved as {dest.relative_to(ROOT)}"
                    if backup:
                        msg += f" (previous version kept at {backup.relative_to(ROOT)})"
                else:
                    msg = f"Approved, but the file is missing: {r.file_path}"
            # Deciding is the end of this image's business, so the modal
            # closes rather than reopening on the same picture. The message
            # goes through rq_flash because st.success() immediately before
            # st.rerun() never renders -- the rerun aborts the script first,
            # a bug this file has already shipped once.
            st.session_state["rq_flash"] = msg
            _close_review_dialog()
            st.rerun()
    with c2:
        if st.button("Reject", key=f"reject_{sku}_{r.file_path}", width="stretch"):
            review.set_feedback(sku, r.file_path, status="rejected", feedback=feedback_text or None)
            st.session_state["rq_flash"] = "Rejected."
            _close_review_dialog()
            st.rerun()


def _review_prompt(r) -> None:
    """What this image was asked for, labeled honestly per source.

    A "prompt" only exists for AI-generated images. For the
    deterministic ones this field holds the real inputs the overlay was
    drawn from -- calling that a prompt was misleading, so it is
    labeled for what it actually is per source.

    Two things were deliberately removed here, both measured dead
    against the real 3,219-record store rather than judged by eye:

    * `Version: <hash> · seed: <n>`. **seed was None on every one of
      the 3,219 records** -- nothing ever passes it to
      `record_generation`, and the OpenAI Images API has no seed
      parameter at all, so that half could only ever print "None".
      `prompt_version` was read in exactly one place: that caption.
      Nothing filters, groups or compares by it, and there is no index
      to look a hash up in, so it was an opaque 10-char string beside
      text the reviewer can read in full.
    * The 600-character cap on the gist. It truncated **47% of real
      pending prompts**, so almost half the time it was a teaser that
      forced the click it existed to avoid. The gist is now shown
      whole; the expander's job is only the standard preamble.
    """
    drawn = r.source == "deterministic"
    note = ("Generated internally by this tool's own drawing code — no AI "
            "prompt involved. These are the real inputs it was drawn from:")
    # Show the part that differs per image, not the first N characters:
    # 1,520 of the 1,643 pending prompts open with the SAME brand-rules
    # preamble, so a leading-characters preview would read identically
    # on every row and tell a reviewer nothing. What varies is the scene
    # instruction after it, which the builder separates with a blank
    # line. Measured across the real queue: this leaves 0 of 1,643 still
    # starting with the preamble, median 580 characters.
    title = "Input info" if drawn else "See the full prompt, including the standard brand rules"
    if not drawn and r.prompt_text:
        parts = [x.strip() for x in r.prompt_text.split("\n\n") if x.strip()]
        gist = ("\n\n".join(parts[1:])
                if len(parts) > 1 and parts[0].lower().startswith("constraints")
                else r.prompt_text.strip())
        st.markdown("**What it was asked for**")
        st.caption(gist)
    with st.expander(title):
        if drawn:
            st.caption(note)
        st.code(r.prompt_text or "(nothing recorded)", language=None,
                wrap_lines=True)


def _review_side(sku: str, r, products: dict) -> None:
    """Everything that is neither the picture, the heading, nor the
    bottom block: the decision itself first, then the multipack count
    to check, the prompt, and the curation controls."""
    _review_decision(sku, r)
    st.divider()

    # For a multipack, the single most important thing to check is the
    # number of units -- so say what it was asked for, rather than
    # leaving someone to decode it from the image type.
    _qty = re.search(r"multipack_(\d+)pack", r.image_type or "")
    if _qty:
        n = int(_qty.group(1))
        try:
            from pipeline.images import batch_runner as _br
            det = (products.get(sku) or {}).get("details", {}) or {}
            # How it was MADE decides the count, not a default. Since
            # 2026-10-19 the deterministic compositor stacks a big pack
            # in receding rows and shows every unit, where a prompted
            # one still gets a representative group -- so asking without
            # saying which would tell a reviewer to expect 3 units in an
            # image that correctly shows 20.
            _photo = _source_photo_for(sku)
            shown, representative = _br.multipack_plan(
                det, n, stacked=(r.source or "") != "openai",
                photo_aspect=_br._aspect_of(str(_photo)) if _photo else None)
        except Exception:
            shown, representative = n, False
        if not representative:
            st.info(f"**Should show exactly {n} units.** Count them — this is "
                    f"below the point where a representative group is allowed.")
        else:
            st.info(f"**A {n}-pack, shown as {shown}.** At this size the image shows a "
                    f"representative group of {shown} units rather than all {n}, so {shown} "
                    f"is the right count here — what has to be right is the badge, which "
                    f"must read **{n}-Pack**.")
    _review_prompt(r)
    if r.feedback:
        st.caption(f"Existing feedback: {r.feedback}")

    if not _reviewer_mode():
        _review_curation(sku, r.image_type)
        _cutout_verdict_control(sku, r)



def _render_review_detail(sku: str, r, products: dict) -> None:
    """One image in full, stacked -- used by the modal."""
    _review_header(sku, r, products)
    _review_stage(sku, r)
    _review_side(sku, r, products)
    _review_checks_and_redo(sku, r, products)


# ------------------------------------------------------------- Curated Content



def _load_cache_selection(sku: str) -> dict | None:
    # Candidates come from the llm_cache file; the reviewer's pick/edit/
    # decision is merged in from whichever backend is active (file when
    # USE_DATASTORE is off, Postgres when on). See copy_sheet dispatch.
    from pipeline.copy import copy_sheet
    return copy_sheet.load_copy(sku)


def _save_cache_selection(sku: str, index: int, feedback: str,
                          status: str | None = None,
                          reviewer: str = "") -> None:
    """Record the human's pick + feedback (+ optional approve/reject).

    With the datastore off this writes the fields onto the same cache file
    amazon_title_generator.py uses, beside the candidates. With it on the
    decision is stamped with the signed-in user and kept with history in
    Postgres, and the candidates stay in the file. copy_sheet routes it.
    """
    from pipeline.copy import copy_sheet
    copy_sheet.save_selection(sku, index, feedback, status, reviewer)


@st.cache_data(show_spinner="Reading the workbook…", max_entries=8)
def _copy_tabs(sheet_path: str) -> list[dict]:
    from pipeline.copy import copy_sheet
    return copy_sheet.read_tabs(sheet_path)


COPY_RUNS = ROOT / "curated_listings" / "copy_runs"
COPY_SLICE = 20


def _shift_copy_range(step: int, n: int) -> None:
    """Previous / Next: move From and To by the current range's size."""
    a = int(st.session_state.get("cc_from", 1))
    b = int(st.session_state.get("cc_to", COPY_SLICE))
    size = max(1, b - a + 1)
    a = min(max(1, a + step * size), n)
    st.session_state["cc_from"] = a
    st.session_state["cc_to"] = min(a + size - 1, n)


def _copy_from_workbook() -> tuple[list[str], list[dict], dict] | None:
    """Upload the workbook, pick a tab, pick rows From..To.

    The tab NAME says what is missing ("No Title", "No bullets"), so it
    is shown against each tab; an images tab is pointed at Generate
    Images. Rows are picked as From and To (2026-11-04: a single "1-20"
    box below a text area was not found, and the page opened on a fixed
    priority list instead of the workbook). Returns (skus, rows, meta).
    """
    from pipeline.copy import copy_sheet
    up = st.file_uploader("The workbook (the ProductHub export, e.g. Missing content.xlsx)",
                          type=["xlsx", "xls", "ods", "csv"], key="cc_sheet")
    if up is None:
        return None
    staged = ROOT / "batch_runs" / "_sheets"
    staged.mkdir(parents=True, exist_ok=True)
    raw = up.getvalue()                          # named by CONTENT, so a rerun
    digest = hashlib.md5(raw).hexdigest()[:10]   # does not write another copy
    sheet_path = str(staged / f"{digest}_{up.name}")
    if not Path(sheet_path).exists():
        Path(sheet_path).write_bytes(raw)
    bad = copy_sheet.check_complete(sheet_path)
    if bad:
        st.error(bad)
        return None

    tabs = _copy_tabs(sheet_path)
    for t in tabs:
        if t["purpose"] == "images":
            st.info(f"Tab **{t['tab']}** ({len(t['rows']):,} products) needs images — "
                    "upload this file on **Images → Generate** for those.")
    copy_tabs = [t for t in tabs if t["purpose"] != "images"]
    if not copy_tabs:
        return None
    labels = [f"{t['tab']} — {len(t['rows']):,} products, "
              f"{copy_sheet.PURPOSE_LABEL[t['purpose']]}" for t in copy_tabs]
    pick = st.radio("Which tab?", labels, key="cc_tab")
    tab = copy_tabs[labels.index(pick)]
    if not tab["id_column"]:
        st.error("Couldn't find a SKU column in that tab.")
        return None

    # Agreed with the content lead and the platform lead, 2026-10-27: only "intent to sell = Y"
    # rows are ready for content; N rows are not yet. The ProductHub export
    # carries the flag as "Intent to Sell Marketplaces" (Y/N).
    tab_rows = tab["rows"]
    its_col = next((c for c in (tab_rows[0] if tab_rows else {})
                    if c.strip().lower() == "intent to sell marketplaces"), None)
    only_y = False
    if its_col:
        n_y = sum(1 for r in tab_rows if str(r.get(its_col, "")).strip().upper() == "Y")
        only_y = st.checkbox(f"Only intent to sell = Yes ({n_y:,} of {len(tab_rows):,})",
                             value=True, key="cc_its",
                             help="Products marked N in Intent to Sell Marketplaces are "
                                  "not ready for content yet, so they are left out.")
        if only_y:
            tab_rows = [r for r in tab_rows
                        if str(r.get(its_col, "")).strip().upper() == "Y"]
    n = len(tab_rows)
    if not n:
        st.warning("No products left in that tab.")
        return None

    # Clamped BEFORE the widgets exist: switching to a shorter tab must
    # not leave a stored To beyond the new end, which a bounded
    # number_input refuses.
    for k, default in (("cc_from", 1), ("cc_to", min(COPY_SLICE, n))):
        v = st.session_state.get(k, default)
        st.session_state[k] = min(max(1, int(v)), n)
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
    c1.number_input("From row", min_value=1, max_value=n, step=1, key="cc_from")
    c2.number_input("To row", min_value=1, max_value=n, step=1, key="cc_to")
    c3.button("◀ Previous", key="cc_prev", on_click=_shift_copy_range, args=(-1, n),
              width="stretch")
    c4.button("Next ▶", key="cc_next", on_click=_shift_copy_range, args=(1, n),
              width="stretch")
    a, b = int(st.session_state["cc_from"]), int(st.session_state["cc_to"])
    if b < a:
        st.error(f"To row ({b}) is before From row ({a}).")
        return None
    rows = tab_rows[a - 1: b]
    st.caption(f"Rows {a}–{b} of {n:,} in **{tab['tab']}**"
               + (" (counting only intent to sell = Yes)" if only_y else ""))
    return ([r["_id"] for r in rows], rows,
            {"tab": tab["tab"], "purpose": tab["purpose"], "range": f"{a}-{b}",
             "file": up.name})


def _copy_from_typed() -> tuple[list[str], list[dict], dict] | None:
    typed = st.text_area(
        "Northwind SKUs or Amazon ASINs", key="cc_typed",
        placeholder="24380494, B08512NSMW  633757",
        help="Separated by commas, spaces or new lines; the two can be mixed.")
    # An ASIN or item number becomes the catalog SKU it belongs to, the
    # same match batch_copy makes, so its existing copy is found.
    products = load_all_products()
    seen, ids = set(), []
    for i in re.split(r"[,\s]+", typed or ""):   # de-duplicated, order kept
        i = (_match_sku_in_local_data(i, products) or i) if i else i
        if i and i not in seen:
            seen.add(i)
            ids.append(i)
    if not ids:
        return None
    return ids, [], {"tab": "typed", "purpose": "copy",
                     "range": f"{len(ids)} typed", "file": ""}


def _copy_run_form(skus: list[str], rows: list[dict], meta: dict) -> None:
    """Options, cost, and the button that starts batch_copy.py in the
    background (the same runner for a workbook slice and typed SKUs)."""
    from pipeline.copy import amazon_title_generator as atg
    st.subheader("2 · Write the copy")
    done = sum(1 for s in skus if os.path.exists(atg._cache_path(s)))
    c1, c2, c3 = st.columns(3)
    desc = c1.checkbox("Also write a description", value=False, key="cc_desc",
                       help="Doubles the calls. Titles and bullets are written either way.")
    # Web research enriches a workbook row (copy_enrich); a typed catalog
    # product has no row to add it to, so the option is only offered here.
    web = c2.checkbox("Search the web for product details", value=False, key="cc_web",
                      disabled=not rows,
                      help="For products whose record is thin. Each fact comes with the "
                           "page it was found on, for the reviewer to check. About "
                           "$0.25-0.30 a product on top of the writing. Workbook rows "
                           "only.")
    redo = c3.checkbox(f"Rewrite the {done} already written", value=False, key="cc_redo",
                       disabled=not done,
                       help="Fetches fresh data and writes them again.")
    todo = len(skus) if redo else len(skus) - done
    web_cost = 0.28 * todo if web else 0.0
    lo, hi = todo * 2 * 0.03, todo * 4 * 0.03
    # Seconds a product, measured 2026-11-04: 52 s with a description
    # (titles, bullets, retries, claim check). Without one is estimated
    # at 35 s, since the description is one of about four calls.
    secs = 55 if desc else 35
    if desc:
        lo, hi = lo * 1.5, hi * 1.5
    if web:
        secs += 30
    lo, hi = lo + web_cost, hi + web_cost
    st.caption(
        f"{len(skus)} product(s), {done} already written. "
        + (f"About **${lo:.2f}–${hi:.2f}** and **{max(1, round(todo * secs / 60))} min** "
           f"for the {todo} to write. Runs in the "
           "background, so you can leave this page." if todo else
           "Nothing to write."))
    st.caption("Built from **ProductHub** (live), the product's **Amazon listing** via "
               "Keepa (by ASIN, or by UPC when there is none), and the workbook row "
               "for anything missing. Search terms come from Amazon Search Query "
               "Performance in Snowflake when the product has a Northwind Amazon "
               "listing, otherwise from competitor titles. Needs the VPN.")

    # One run at a time: a second click mid-run would start another
    # batch_copy over the same products.
    busy = _copy_run_active()
    if busy:
        st.caption("A run is going; see its progress below. Start the next one "
                   "when it finishes.")
    if st.button(f"Write copy for {todo} product(s)", type="primary",
                 key="cc_run_go", disabled=todo == 0 or busy):
        if rows:
            from pipeline.copy import copy_sheet
            copy_sheet.stage(rows)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run = COPY_RUNS / stamp
        run.mkdir(parents=True, exist_ok=True)
        (run / "skus.txt").write_text("\n".join(skus))
        (run / "meta.json").write_text(json.dumps({**meta, "skus": skus}))
        args = [sys.executable, "-u", "-m", "pipeline.copy.batch_copy", "--file", str(run / "skus.txt"),
                "--out", str(run / "report.csv")]
        if not desc:
            args.append("--no-description")
        if redo:
            args.append("--force")
        if web:
            args.append("--web")
        log = open(run / "log.txt", "w")
        proc = subprocess.Popen(args, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        (run / "pid").write_text(str(proc.pid))
        st.session_state["cc_run_dir"] = str(run)
        st.rerun()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _live_copy_run() -> Path | None:
    """The newest copy run still writing, whoever started it."""
    try:
        runs = sorted(COPY_RUNS.iterdir(), reverse=True)
    except Exception:
        return None
    for run in runs[:20]:
        try:
            total = len(json.loads((run / "meta.json").read_text())["skus"])
            done = 0
            if (run / "report.csv").exists():
                done = max(0, len((run / "report.csv").read_text().strip().splitlines()) - 1)
            if _pid_alive(int((run / "pid").read_text())) and done < total:
                return run
        except Exception:
            continue
    return None


def _copy_run_active() -> bool:
    """Is the run this session started still writing?"""
    rd = st.session_state.get("cc_run_dir")
    try:
        run = Path(rd)
        total = len(json.loads((run / "meta.json").read_text())["skus"])
        done = 0
        if (run / "report.csv").exists():
            done = max(0, len((run / "report.csv").read_text().strip().splitlines()) - 1)
        return _pid_alive(int((run / "pid").read_text())) and done < total
    except Exception:
        return False


_KW_LABEL = {"sqp": "Amazon search data (SQP)", "smartscout": "SmartScout",
             "brand_analytics": "Amazon search terms (Brand Analytics)",
             "ads": "shopper searches (Northwind ads)",
             "competitor": "competitor titles", "none": "none"}


def _copy_status_rows(skus: list[str]) -> list[dict]:
    """One row per product: written or not, what the keywords came from,
    what the claim check found, and where review stands."""
    import csv

    from pipeline.copy import amazon_title_generator as atg
    # Claim flags and the keyword source live in each run's report, not
    # the copy cache. The newest report that mentions a product wins.
    rep: dict = {}
    for f in sorted(COPY_RUNS.glob("*/report.csv")):
        try:
            for r in csv.DictReader(open(f)):
                rep[r["sku"]] = r
        except Exception:
            pass
    out = []
    for sku in skus:
        r = rep.get(sku) or {}
        try:
            res = json.loads(Path(atg._cache_path(sku)).read_text())
        except Exception:
            res = None
        if res:
            status = "written"
        else:
            status = {"not found": "not found", "skipped": "skipped",
                      "error": "failed"}.get(r.get("status"), "not written yet")
        cands = (res or {}).get("candidates") or []
        src = r.get("keyword_source") or ((res or {}).get("audit") or {}).get("keyword_source")
        kws = r.get("keywords")
        kw = _KW_LABEL.get(src, src or "")
        if kw and kws and kws != "0":
            kw += f", {kws} terms"
        from pipeline.copy import copy_sheet
        out.append({
            "SKU": sku,
            "Status": status,
            "Top title": cands[0].get("title", "") if cands else "",
            "Search terms from": kw,
            "Not in product data": copy_sheet.claims_text(r) if res else "",
            "Review": ((res or {}).get("approval_status") or "waiting") if res else "",
            "Problem": r.get("note", ""),
        })
    return out


@st.fragment(run_every=5)
def _copy_results(skus: list[str], meta: dict) -> None:
    """Progress of the latest run, then where every chosen product stands."""
    from pipeline.copy import copy_sheet
    st.subheader("3 · Results")
    rd = st.session_state.get("cc_run_dir")
    running, now_sku = False, None
    if rd and Path(rd).exists():
        run = Path(rd)
        rmeta = json.loads((run / "meta.json").read_text())
        total = len(rmeta["skus"])
        rep = []
        if (run / "report.csv").exists():
            import csv
            rep = list(csv.DictReader(open(run / "report.csv")))
        done = len(rep)
        pid = int((run / "pid").read_text()) if (run / "pid").exists() else 0
        running = bool(pid) and _pid_alive(pid) and done < total
        # Measured from this run, not assumed: the up-front figure was
        # 20-40 s a product and a real run took 52 s (2026-11-04).
        started = (run / "pid").stat().st_mtime if (run / "pid").exists() else time.time()
        end = max([started] + [p.stat().st_mtime for p in (run / "report.csv",)
                               if p.exists()]) if not running else time.time()
        mins = (end - started) / 60
        spent = sum(int(r.get("attempts") or 0) + 1 + (1 if r.get("description_bytes") else 0)
                    for r in rep if r.get("status") == "ok") * 0.03
        what = f"{rmeta['tab']} {rmeta['range']}"
        if running:
            now_sku = rmeta["skus"][done]
            left = (f"about {max(1, round(mins / done * (total - done)))} min left, "
                    f"about ${spent / done * total:.2f} for the run" if done
                    else "the time left shows once the first one is done")
            st.progress(done / max(1, total),
                        text=f"Writing {what}: {done} of {total} done · {mins:.0f} min "
                             f"so far · {left} · about ${spent:.2f} spent so far")
        else:
            st.caption(f"Last run — {what}: {done} of {total} done in {mins:.0f} min, "
                       f"about ${spent:.2f}.")
    table = _copy_status_rows(skus)
    if running:
        run_skus = set(rmeta["skus"])
        for r in table:
            if r["SKU"] == now_sku and r["Status"] != "written":
                r["Status"] = "writing now…"
            elif r["SKU"] in run_skus and r["Status"] == "not written yet":
                r["Status"] = "waiting"
    # Tall enough for every row: an inner scroll hid the rows already
    # written above the fold (2026-11-04).
    st.dataframe(table, hide_index=True, width="stretch",
                 height=min(36 * (len(table) + 1) + 3, 1200),
                 column_config={
                     "Status": st.column_config.TextColumn(
                         help="written · writing now… · waiting (in this run) · not "
                              "written yet · not found (no record in ProductHub, Keepa or "
                              "the workbook) · skipped (ProductHub marks it not for use) · "
                              "failed (see Problem)"),
                     "Top title": st.column_config.TextColumn(
                         width="large", help="The first of the 75-character candidates. "
                                             "Pick or edit under Review copy."),
                     "Search terms from": st.column_config.TextColumn(
                         help="Amazon search data (SQP): what shoppers typed for this "
                              "product's own listing. Shopper searches (Northwind ads): "
                              "searches for this TYPE of product. Competitor titles: "
                              "common words in similar listings. None: written from "
                              "the product's details only."),
                     "Not in product data": st.column_config.TextColumn(
                         width="large", help="What the copy says that the product "
                                             "data does not back up. ⚠ = serious. "
                                             "Check these first under Review copy."),
                     "Review": st.column_config.TextColumn(
                         help="From Review copy: waiting, approved or rejected."),
                     "Problem": st.column_config.TextColumn(
                         help="Why a product was skipped or failed, when it was."),
                 })
    written = [r["SKU"] for r in table if r["Status"] == "written"]
    if not written:
        return
    c1, c2 = st.columns(2)
    if c1.button(f"Review these {len(written)} under Review copy", type="primary",
                 key="cc_to_review", width="stretch"):
        # Switched from the page body, not from inside this fragment.
        st.session_state["cr_only"] = written
        st.session_state["cc_go_review"] = True
        st.rerun(scope="app")
    import io as _io

    import pandas as pd
    buf = _io.BytesIO()
    pd.DataFrame(copy_sheet.results_rows(skus, meta["purpose"])).to_excel(
        buf, index=False, sheet_name="Copy")
    c2.download_button(
        f"Download as a spreadsheet ({len(written)} written)", buf.getvalue(),
        file_name=f"copy_{meta['tab'].replace(' ', '_')}_"
                  f"{meta['range'].replace(' ', '_')}.xlsx",
        key="cc_dl", width="stretch")


def _sheet_product(identifier: str) -> dict | None:
    """A product read from an uploaded ProductHub sheet (copy_sheet.stage):
    the row IS the record, so no lookup and no VPN. Enriched from
    ProductHub + Keepa (copy_enrich) beats the row alone."""
    try:
        ef = ROOT / "curated_listings" / "enriched" / f"{identifier}.json"
        if ef.exists():
            en = json.loads(ef.read_text())
            if en.get("title"):
                return {"title": en["title"], "details": en["details"]}
        from pipeline.copy import copy_sheet
        staged = copy_sheet.staged_product(identifier)
        if staged and staged.get("title"):
            return staged
    except Exception:
        pass
    return None


def _curated_resolve(identifier: str, products: dict) -> tuple[str, dict] | None:
    """Local catalog first (free), then live. Returns (sku, product)."""
    if identifier in products:
        return identifier, products[identifier]
    match = _match_sku_in_local_data(identifier, products)
    if match:
        return match, products[match]
    staged = _sheet_product(identifier)
    if staged:
        return identifier, staged
    try:
        from pipeline.images import batch_runner
        live = batch_runner.resolve_product(identifier)
    except Exception:
        live = None
    if live and live.get("title"):
        return identifier, {"title": live["title"], "details": live.get("details", {})}
    return None


# ------------------------------------------- Keyword evidence for copy
#
# Two real sources, in order of authority:
#   1. sqp_data/keyword_mapping.json -- real Amazon Search Query
#      Performance volume for this catalog's own listings. Authoritative,
#      because it is what shoppers actually typed.
#   2. competitor_data/<category>.csv -- real competitor titles fetched
#      from Keepa. Word frequency across them is a much weaker signal
#      than real search volume, so everything derived from it is
#      labeled as such wherever it is shown.
#
# Measured coverage, so nothing here overclaims: 5 of 143 products have
# real SQP rows (the export was filtered to the Northwind brand), and 10
# have a category matching one of the 5 competitor files. The rest have
# neither -- which this page now says, rather than quietly generating
# keyword-blind as it did before.
from pipeline.keywords import smartscout_import
from pipeline.providers import fetch_live_listings

SQP_KEYWORD_MAP = os.path.join("sqp_data", "keyword_mapping.json")
COMPETITOR_DIR = "competitor_data"


@st.cache_data(show_spinner=False)
def _smartscout_keywords() -> dict:
    """{sku: [{"term", "avg_rank", "latest_rank"}, ...]} -- keywords this
    ASIN already RANKS for, from SmartScout via smartscout_import.py.

    A relevance signal, not a demand one: there is no search volume in
    it, so these rows carry no `weekly_volume` and none is invented
    from the rank. Ordered best-rank-first by the importer.
    """
    try:
        return {sku: e.get("keywords") or []
                for sku, e in (smartscout_import.load() or {}).items()}
    except Exception:
        return {}


def _sqp_keywords() -> dict:
    """{sku: [{"term", "weekly_volume"}, ...]} -- real search volume."""
    try:
        with open(SQP_KEYWORD_MAP) as f:
            return json.load(f)
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def _competitor_rows(stem: str) -> list[dict]:
    """One competitor_data/<stem>.csv as rows, or []. An "asin:<ASIN>"
    stem is that product's own competitors (competitors.py)."""
    if stem.startswith("asin:"):
        from pipeline.providers import competitors as _comp
        return [r for r in ((_comp.load(stem[5:]) or {}).get("competitors") or [])
                if r.get("title")]
    path = os.path.join(COMPETITOR_DIR, f"{stem}.csv")
    try:
        with open(path, newline="") as f:
            return [r for r in csv.DictReader(f) if r.get("title")]
    except Exception:
        return []


def _competitor_bullets(stem: str) -> list[dict]:
    """Real competitor BULLETS for a category, best sales rank first.

    From competitor_data/bullets/<stem>.json, written by
    fetch_keepa_competitors.py --bullets-only. Topic reference for the
    generator, never a source of attributes: they belong to a different
    product. Measured across the five category files, 74 of 75
    competitors have bullets and their median length is 198 characters
    against our generated median of 128, which is what they are here to
    close.
    """
    if stem.startswith("asin:"):            # this product's own competitors
        from pipeline.providers import competitors as _comp
        return _comp.bullets_for(stem)
    path = os.path.join(COMPETITOR_DIR, "bullets", f"{stem}.json")
    try:
        with open(path) as f:
            d = json.load(f)
    except Exception:
        return []
    return [p for p in (d.get("products") or []) if p.get("bullets")]


def _competitor_file_for(category: str) -> str | None:
    """Which competitor file covers this category, if any.

    Matched on the category NAME rather than a hand-kept sku list, so a
    newly-onboarded product in a covered category picks it up on its
    own. Verified against all 66 real categories: 10 match and every one
    of those 10 is correct (scissors -> scissors, STANDARD VIEW BINDERS
    and binder -> view_binder, notebook -> meeting_notebook, letter
    holder -> letter_holder, wall file -> wall_file_holder), with no
    false positives. The 5-character floor keeps a very short category
    from matching loosely.
    """
    cat = re.sub(r"[^a-z]+", "", (category or "").lower())
    if len(cat) < 5:
        return None
    try:
        stems = [os.path.splitext(f)[0] for f in os.listdir(COMPETITOR_DIR)
                 if f.endswith(".csv")]
    except Exception:
        return None
    for stem in sorted(stems):
        norm = re.sub(r"[^a-z]+", "", stem.lower())
        if norm in cat or cat in norm:
            return stem
    return None


def _competitor_source_words(stem: str | None) -> str:
    """Where the competitor titles came from, for a reader."""
    if (stem or "").startswith("asin:"):
        from pipeline.providers import competitors as _comp
        return _comp.describe(stem)
    return f"Keepa search, {stem}" if stem else "none"


def _keyword_evidence(sku: str, data: dict) -> dict:
    """What keyword evidence exists for this product, and where from.

    Returns {"keywords": [{"term","weekly_volume"}...], "source":
    "sqp"|"competitor"|"none", "competitor_titles": [...],
    "competitor_file": str|None}.

    Competitor titles are resolved independently of the keyword source:
    they are structural reference material for the prompt (how real
    listings in this category are ordered), which is useful even when
    real SQP volume is available for the keywords themselves.
    """
    details = data.get("details") or {}
    # This product's OWN competitors first, keyed by its ASIN. The
    # category CSV behind `_competitor_file_for` is a fallback: it was
    # built from a keyword query someone typed per category, and on
    # 2026-10-14 that query picked the minority variant three times out
    # of four (a "hard floor" chair-mat query against a catalog that
    # is 6-of-8 carpet). An ASIN needs no guess -- see competitors.py.
    try:
        from pipeline.providers import competitors as _comp
        own_rows, own_src = _comp.rows_for(details, title=data.get("title") or "")
    except Exception:
        own_rows, own_src = [], "none"
    stem = _competitor_file_for(details.get("category") or "")
    rows = _competitor_rows(stem) if stem else []
    if own_rows:
        rows = own_rows
        stem = own_src                      # e.g. "asin:B08512NSMW"
    titles = [r["title"] for r in rows]

    # The real SQP export has unrecoverable mojibake in a few terms
    # ("8âinch"); repaired here because these go straight into the
    # title prompt, where the model could reproduce it in a real title.
    sqp = [{**k, "term": amazon_listing.clean_keyword_term(k.get("term", ""))}
           for k in (_sqp_keywords().get(sku) or [])]
    # An AMBIGUOUS attribution is dropped rather than used, and that is
    # the whole reason this tier is not a plain short-circuit any more.
    # A brand-view export carries no ASIN column, so sqp_import has to
    # attribute each query by token overlap -- and on the real export 52
    # of the 74 attributable queries matched more than one product (three
    # Northwind wall files share "wall file holder", 3,134/mo, and the query
    # names no variant). Those rows are a guess, SQP outranks every other
    # tier, and the tier underneath it is ASIN-specific rank data. So an
    # ambiguous guess reaching a title would beat a signal that is
    # actually about this product. Unambiguous rows -- an ASIN-view
    # export, or a brand-view query only one product can claim -- are
    # unaffected.
    firm = [k for k in sqp if not k.get("ambiguous")]
    if firm:
        return {"keywords": firm, "source": "sqp", "competitor_titles": titles,
                "competitor_file": stem,
                "sqp_dropped_ambiguous": len(sqp) - len(firm)}
    # Third tier, between real SQP volume and competitor-title frequency:
    # keywords this ASIN genuinely ranks for. Stronger than competitor
    # frequency (Amazon itself associates the listing with the term) and
    # weaker than SQP (no demand figure), so it sits between them and the
    # panel labels it as such. Covers far more of the catalog than SQP,
    # whose export is brand-filtered to 17 of 143 products.
    ss = _smartscout_keywords().get(sku) or []
    if ss:
        return {"keywords": ss, "source": "smartscout",
                "competitor_titles": titles, "competitor_file": stem,
                "sqp_dropped_ambiguous": len(sqp)}
    # Fourth tier: Amazon-wide searches on which this product, or the
    # best sellers in its Amazon category, are among the three products
    # shoppers clicked most (Brand Analytics). Tied to real products, so
    # above the ad terms, which match by product type only and have
    # nothing where Northwind does not advertise (speakers, laptops).
    try:
        from pipeline.keywords import brand_analytics
        ba = brand_analytics.for_product(data)
    except Exception:
        ba = []
    if ba:
        return {"keywords": ba, "source": "brand_analytics",
                "competitor_titles": titles, "competitor_file": stem}
    # Fifth tier: what shoppers typed when a Northwind ad showed, matched
    # to the product by its type. The only real search data for a new
    # product, which has no SQP of its own (0 of 26 workbook ASINs,
    # 2026-11-04). Not specific to this product, so below the per-ASIN
    # tiers; real searches, so above competitor-title word counts.
    try:
        from pipeline.keywords import ad_search_terms
        ads = ad_search_terms.for_product(data)
    except Exception:
        ads = []
    if ads:
        return {"keywords": ads, "source": "ads", "competitor_titles": titles,
                "competitor_file": stem}
    if rows:
        kws = amazon_listing.derive_keywords_from_competitor_titles(rows)
        # Only words that are also true of THIS product. Unfiltered, the
        # Retrobox speaker's list led with "waterproof", "renewed",
        # "ipx7" and "yellow" from the category's best sellers
        # (2026-11-06) -- a keyword list the writer is told to work in.
        try:
            from pipeline.keywords import ad_search_terms
            have = set(ad_search_terms._words(ad_search_terms.product_text(data)))
        except Exception:
            have = set()
        if have:
            kws = [k for k in kws
                   if all(w in have for w in ad_search_terms._words(k.get("term", "")))]
        return {"keywords": kws,
                "source": "competitor", "competitor_titles": titles,
                "competitor_file": stem}
    return {"keywords": [], "source": "none", "competitor_titles": titles,
            "competitor_file": stem}


def _keyword_terms(ev: dict) -> list[str]:
    """Just the terms, most important first.

    `curate_title` and `_build_user_prompt` take plain strings --
    `curate_title` calls `.lower()` on each, so handing them the
    {"term", "weekly_volume"} dicts the keyword files hold raises
    AttributeError. The dicts stay in `ev` because the attribution
    panel needs the importance figures.
    """
    # Two orderings in one key, because the tiers measure different
    # things: SQP/competitor rows rank by volume (higher first) and have
    # no avg_rank, while SmartScout rows have no volume and rank by
    # position (LOWER first). Stated explicitly -- it previously worked
    # only because `sorted` is stable and the importer had already
    # ordered them, which a later edit could silently undo.
    def _demand(k: dict) -> int:
        # Whichever volume field this tier carries. SQP is weekly,
        # SmartScout is monthly -- never summed or compared across
        # tiers, and safe to read together here because one product's
        # keywords always come from exactly ONE source.
        for f in ("weekly_volume", "search_volume_monthly"):
            if k.get(f) is not None:
                return k[f]
        return 0

    # A row carrying this product's OWN engagement is already ranked
    # better than demand can rank it, so leave it alone. The Snowflake
    # SQP rows know how the ASIN itself performs on each query, and
    # re-sorting them by raw volume throws that away: for the Northwind
    # scissors it puts "scissors" first (286,920 volume, 292
    # impressions, ONE click -- a generic term it does not compete on)
    # ahead of "Northwind scissors" (11 clicks). Volume says what people
    # search; engagement says what THIS product wins.
    if any(k.get("clicks") is not None or k.get("purchases") is not None
           for k in ev["keywords"]):
        return [k["term"] for k in ev["keywords"] if k.get("term")]

    # Demand first where known, then rank. Reading only weekly_volume
    # here silently reverted SmartScout rows to rank order and put a
    # 399/mo term ahead of a 7,449/mo one -- the importer had sorted
    # them correctly and this re-sort undid it.
    ranked = sorted(ev["keywords"],
                    key=lambda k: (0 if _demand(k) else 1,
                                   -_demand(k),
                                   k.get("avg_rank") if k.get("avg_rank") is not None
                                   else 0))
    return [k["term"] for k in ranked if k.get("term")]


def _shared_asin_skus(sku: str, asin: str) -> list[str]:
    """Other catalog SKUs pointing at the SAME Amazon listing.

    Real and not rare: 8in_scissors and 8in_scissors_white both resolve
    to B08512NSMW, because that item is a black/white ASSORTED 2-pack --
    one Amazon listing, two internal SKUs. Writing separate copy for
    both is duplicated effort at best and contradictory at worst, so it
    is worth saying on screen rather than discovering at submission.
    """
    out = []
    for other in sorted(os.listdir(fetch_live_listings.OUT_DIR)) \
            if os.path.isdir(fetch_live_listings.OUT_DIR) else []:
        if not other.endswith(".json"):
            continue
        o = fetch_live_listings.load(other[:-5])
        if o and o.get("asin") == asin and o.get("sku") != sku:
            out.append(o["sku"])
    return out


def _title_keyword_diff(sku: str, title: str, ev: dict) -> None:
    """Why this title: the search terms it gains and drops against the live title, strongest
    first (amazon_listing.compare_titles). Approving on evidence rather than "sounds fine",
    and the before/after the content lead's A/B test needs."""
    kws = ev.get("keywords") or []
    if not kws or not title:
        return
    live = (fetch_live_listings.load(sku) or {}).get("title") or ""
    d = amazon_listing.compare_titles(title, live, kws)
    fmt = lambda xs: ", ".join(f"**{x['term']}**" + (f" ({x['strength']})" if x["strength"] else "")
                               for x in xs[:6]) + (f" and {len(xs) - 6} more" if len(xs) > 6 else "")
    src = _KW_LABEL.get(ev.get("source"), ev.get("source"))
    head = (f"Why this title: it contains {d['new_covers']} of {len(kws)} search terms ({src})"
            + (f"; the live title contains {d['old_covers']}." if live else "."))
    (st.warning if d["dropped"] and len(d["dropped"]) >= len(d["gained"]) else st.info)(
        head
        + (f"  \n{'Gains' if live else 'Covers'}: {fmt(d['gained'])}." if d["gained"] else "")
        + (f"  \nDrops: {fmt(d['dropped'])}." if d["dropped"] else ("  \nDrops nothing the live title had."
                                                                 if live else ""))
        + (f"  \nIn neither: {fmt(d['missed'])}." if d["missed"] else ""))


def _live_vs_proposed(sku: str, data: dict, result: dict,
                      candidates: list, ev: dict) -> None:
    """What is live on Amazon now, beside what we are proposing.

    141 of 143 products already have an ASIN, so for nearly everything
    here the job is an UPDATE, not a new listing -- which makes "live vs
    proposed" the question, not "pick 1 of 3 drafts". Live content comes
    from fetch_live_listings.py (Keepa /product).

    One finding this panel exists to keep visible: 19 of the first 20
    live titles measured are ALREADY under 75 characters, so for those
    the proposal is a KEYWORD improvement and not a compliance fix.
    Presenting it as a compliance migration would misdescribe the work.
    """
    live = fetch_live_listings.load(sku)
    if not live:
        st.caption("No live Amazon listing on file for this product. Run "
                   "`python fetch_live_listings.py " + sku + "` to fetch it, "
                   "and this becomes a live-vs-proposed comparison instead of "
                   "a blank-page draft.")
        return

    lt = live.get("title") or ""
    over = len(lt) > amazon_listing.TITLE_MAX_CHARS
    st.markdown("**Live on Amazon now**")
    st.code(lt or "(no title returned)", language=None)
    bits = [f"{len(lt)} chars", f"ASIN {live.get('asin')}"]
    if live.get("monthly_sold") is not None:
        bits.append(f"~{live['monthly_sold']}/mo sold")
    st.caption(" · ".join(bits))

    if over:
        st.error(f"**This live title is {len(lt)} characters — over Amazon's "
                 f"{amazon_listing.TITLE_MAX_CHARS}-character limit.** Replacing "
                 f"it is a compliance fix, not just an improvement.")
    else:
        st.info(f"This live title already fits the "
                f"{amazon_listing.TITLE_MAX_CHARS}-character limit, so a change "
                f"here is a **keyword improvement**, not a compliance fix — "
                f"judge it on whether it earns more search coverage.")

    shared = _shared_asin_skus(sku, live.get("asin") or "")
    if shared:
        st.warning(f"**This ASIN is also mapped to {', '.join(shared)}.** One "
                   f"Amazon listing, several internal SKUs — copy approved here "
                   f"applies to all of them, so don't write them separately.")

    stored = (data.get("title") or "").strip()
    if stored and stored != lt.strip():
        with st.expander("Our stored title differs from what is live"):
            st.caption("Stored in product_data (what the generator was given):")
            st.code(stored, language=None)
            st.caption("Live on Amazon:")
            st.code(lt, language=None)
            det = data.get("details") or {}
            sc, lc = (det.get("color") or ""), (live.get("color") or "")
            if sc and lc and sc.lower() != lc.lower():
                st.warning(f"Color disagrees too: stored **{sc}**, live **{lc}**. "
                           f"Worth resolving in the source data — a color is a "
                           f"real search term.")

    if live.get("item_highlights"):
        st.markdown("**Live Item Highlights**")
        st.caption(live["item_highlights"])

    if live.get("bullets"):
        with st.expander(f"Live bullets ({len(live['bullets'])}) — used as "
                         f"source for the copy"):
            st.caption("Already published by Northwind on this ASIN, so the "
                       "generator may restate it and both claim checks treat "
                       "it as supported. It carries attributes the internal "
                       "record often omits — on this product, \"vertical\" "
                       "and \"space-saving\" exist only here.")
            for b in live["bullets"]:
                st.write(f"- {b}")

    at, atk = live.get("amazon_type") or "", live.get("amazon_type_keyword") or ""
    if at or atk:
        st.caption(f"Amazon classifies this as **{at}** "
                   f"(`{atk}`) — its own product type, which governs which "
                   f"browse nodes and search terms the listing can appear "
                   f"under. A wrong type is a discoverability problem no title "
                   f"change can fix.")

    # Which keywords each candidate picks up that the LIVE title misses.
    # This is the whole argument for a change, so it is computed rather
    # than asserted.
    kws = [k for k in (ev.get("keywords") or []) if isinstance(k, dict)]
    def _vol(k):
        for f in ("search_volume_monthly", "weekly_volume"):
            if k.get(f) is not None:
                return k[f]
        return None
    scored = [k for k in kws if _vol(k)]
    if scored and candidates:
        unit = "mo" if any("search_volume_monthly" in k for k in scored) else "wk"
        live_l = lt.lower()
        rows = []
        for i, c in enumerate(candidates, 1):
            t = (c.get("title") or "").lower()
            gained = [k for k in scored
                      if k["term"] in t and k["term"] not in live_l]
            rows.append({"Candidate": i,
                         f"Searches/{unit} the live title misses":
                             sum(_vol(k) for k in gained),
                         "Terms gained": ", ".join(k["term"] for k in gained) or "—"})
        st.markdown("**What each candidate adds over the live title**")
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("Exact-phrase match against the live title, counted only for "
                   "terms with a volume figure on file — so it is a floor, not a "
                   "total.")
    st.divider()


def _keyword_evidence_panel(ev: dict) -> None:
    """Say which keywords went in and how much to trust them."""
    src = ev["source"]
    kws = ev["keywords"]
    if src == "sqp":
        st.success(f"**Keywords from real Amazon search volume** — "
                   f"{len(kws)} term(s) for this product's own listings.")
    elif src == "smartscout":
        st.info(f"**Keywords this listing already ranks for** — {len(kws)} term(s) "
                f"from SmartScout's organic search ranks. Amazon itself associates "
                f"this ASIN with them, so relevance is real — but there is **no "
                f"search-volume figure** in this source, so the ordering is by "
                f"average rank, not by demand.")
    elif src == "brand_analytics":
        own = sum(1 for k in kws if k.get("own_listing"))
        st.info(f"**Keywords from Amazon's own search data** — {len(kws)} term(s) "
                f"from Brand Analytics on which "
                + (f"this listing ({own}) or " if own else "")
                + "the best sellers in its Amazon category are among the three "
                "products shoppers click most. Covers all of Amazon. The figure "
                "is Amazon's search frequency rank (1 = most searched), not a "
                "search volume.")
    elif src == "ads":
        st.info(f"**Keywords from real shopper searches for this type of product** — "
                f"{len(kws)} term(s) shoppers typed when a Northwind ad showed "
                f"(Sponsored Products search term report, Snowflake). Not specific "
                f"to this product, and the figures are Northwind' own ad impressions "
                f"and purchases, not total search volume.")
    elif src == "competitor":
        st.warning(f"**No search-volume data for this product.** Keywords were "
                   f"derived from {len(ev['competitor_titles'])} real competitor "
                   f"titles ({_competitor_source_words(ev['competitor_file'])}) — a weaker signal than "
                   f"real search volume. Treat the ordering as a hint, not a fact.")
    else:
        st.info("**No keyword data for this product.** Neither real search volume "
                "nor competitor titles are on file for its category, so the copy "
                "was written from the product's own attributes alone.")

    if kws:
        unit = {"sqp": "weekly searches",
                "smartscout": "monthly searches where known, else average "
                              "organic rank in the Rank column",
                }.get(src, "mentions across competitor titles")
        rows = []
        for k in kws[:15]:
            if isinstance(k, dict):
                if src == "brand_analytics":
                    rows.append({"Term": k.get("term", ""),
                                 "Amazon search rank": k.get("search_rank"),
                                 "Clicked": ("this listing" if k.get("own_listing")
                                             else f"{k.get('clicked')} best seller(s)"),
                                 "Click share": f"{(k.get('click_share') or 0):.0%}"})
                    continue
                if src == "ads":
                    rows.append({"Term": k.get("term", ""),
                                 "Ad impressions": k.get("impressions"),
                                 "Clicks": k.get("clicks"),
                                 "Purchases": k.get("purchases")})
                    continue
                if src == "smartscout":
                    # Two columns on purpose: demand and position are
                    # different facts and a title needs both. The term
                    # with the best rank is often NOT the one worth
                    # leading with -- see smartscout_import's note.
                    rows.append({"Term": k.get("term", ""),
                                 "Importance": k.get("search_volume_monthly"),
                                 "Avg rank": k.get("avg_rank")})
                else:
                    rows.append({"Term": k.get("term", ""),
                                 "Importance": k.get("weekly_volume", 0)})
            else:
                rows.append({"Term": str(k), "Importance": None})
        with st.expander(f"The {len(kws)} term(s) that went in, most important first"):
            if src == "smartscout":
                st.caption(f"Importance = {unit}. Ordered by demand where it is "
                           "known, then by rank. A blank Importance means no "
                           "volume figure is on file for that exact term — not "
                           "that nobody searches it.")
            elif src == "ads":
                st.caption("Ranked by purchases, then clicks, then impressions, "
                           "over the last 12 months of the ad report.")
            elif src == "brand_analytics":
                st.caption("This listing's own terms first, then by search rank "
                           "(lower = searched more), best of the last 4 weekly "
                           "reports. Click share = the clicked product's share of "
                           "all clicks on that search. Only terms whose every word "
                           "is in this product's data.")
            elif any(r.get("Importance", 0) is None for r in rows):
                st.caption("Listed in the order they were given to the generator, "
                           "most important first. The importance figures are not "
                           "stored on older records.")
            else:
                st.caption(f"Importance = {unit}.")
            st.dataframe(rows, hide_index=True, width="stretch")
    if ev["competitor_titles"]:
        with st.expander(f"{len(ev['competitor_titles'])} real competitor titles "
                         f"given to the generator as structural reference"):
            st.caption(f"From: {_competitor_source_words(ev.get('competitor_file'))}.")
            st.caption("Supplied so candidates follow how real listings in this "
                       "category are ordered. The generator is told not to copy "
                       "wording or borrow an attribute that is not true of this "
                       "product.")
            for t in ev["competitor_titles"]:
                st.write(f"- {t}")
    cbull = _competitor_bullets(ev.get("competitor_file") or "")
    if cbull:
        shown = cbull[:5]
        n = sum(len(c.get("bullets") or []) for c in shown)
        with st.expander(f"{n} real competitor bullets from {len(shown)} "
                         f"listings, given as topic reference"):
            st.caption("What a buyer in this category expects a bullet to "
                       "cover, and how long one runs. The generator is told "
                       "explicitly never to take an attribute, material, "
                       "certification, included accessory or measurement "
                       "from these — those belong to a different product.")
            for c in shown:
                st.markdown(f"**{c.get('brand') or 'competitor'}**")
                for b in (c.get("bullets") or [])[:5]:
                    st.write(f"- {b}")


def _live_copy_panel(sku: str) -> None:
    """The product's own live Amazon copy, which is now claim-check source.

    Worth showing at the point of review: a reviewer reading a bullet
    that says "space-saving vertical storage" needs to see that the
    phrase comes from Northwind' own published listing rather than from
    the model. 20 of 141 products have a live listing on disk, so the
    absent case is the common one and says so.
    """
    live = amazon_listing.load_live_copy(sku)
    bs = live.get("bullets") or []
    # The title alone is not worth a panel: it adds ~60 characters and
    # none of the benefit framing this is here to surface. 141 products
    # have a live listing on disk but only 20 carry bullets, so this is
    # the common case.
    if not bs and not live.get("item_highlights"):
        st.caption("No live Amazon bullets on file for this product, so the "
                   "copy is written from the internal record alone. "
                   "`python fetch_live_listings.py " + sku + "` fetches them "
                   "(1 Keepa token).")
        return
    with st.expander(f"Live Amazon copy for this ASIN — {len(bs)} bullets, "
                     f"used as source"):
        st.caption("Already published by Northwind on this exact ASIN, so the "
                   "generator may restate it and the claim checks treat it "
                   "as supported. It carries attributes the internal record "
                   "often omits.")
        if live.get("item_highlights"):
            st.write(f"**Item highlight:** {live['item_highlights']}")
        for b in bs:
            st.write(f"- {b}")


def _score_line(score: dict) -> str:
    """The self-reported scores as a readable line.

    These were rendered with st.json, which puts a raw object on screen
    for four numbers -- the reviewer here is judging copy, not reading a
    payload.
    """
    nice = {"keyword_value": "keyword value", "compliance_fit": "compliance",
            "readability": "readability", "risk_flags": "risk"}
    bits = []
    for k, v in score.items():
        if isinstance(v, (int, float)):
            bits.append(f"{nice.get(k, k.replace('_', ' '))} {v:g}")
    return " · ".join(bits)


def _content_validation(sku: str, data: dict, result: dict, candidates: list) -> None:
    """Three checks on the generated copy, in order of certainty.

    Split on purpose. Specs-missing and fabricated-numbers are exact and
    free, so they run every time. Unsupported qualitative claims need a
    real model call -- the business stakeholders' own example was a
    bullet calling a product "moisture-free" with nothing in its data
    saying so, which no string test can catch -- so that one is a button
    with its cost on it.
    """
    chosen = candidates[0] if candidates else {}
    bullets = result.get("bullets", [])
    details = data.get("details", {})
    st.markdown("**Does the copy match the product data?**")

    # 1. Specs the product data knows and the copy never states. A
    # dimensions overlay can be perfect and still unreadable on a phone
    # at thumbnail size, so the copy has to carry the numbers too.
    try:
        from pipeline.copy.amazon_listing import check_specs_in_copy
        spec = check_specs_in_copy(
            details, title=chosen.get("title", ""), bullets=bullets,
            description=result.get("description", ""))
        if not spec["checked"]:
            st.caption("No measurable specs recorded for this product yet.")
        elif spec["missing"]:
            st.warning(
                "Not stated anywhere in the copy — a shopper cannot get these "
                "from the pictures:\n\n"
                + "\n".join(f"- **{m['spec']}** — product data has "
                             f"“{m['from the product data']}”"
                             for m in spec["missing"]))
        else:
            st.success(f"All {spec['checked']} measurable spec(s) appear in the "
                       f"copy: {', '.join(spec['present'])}.")
    except Exception as e:
        st.caption(f"(spec check unavailable: {e})")

    # 1b. Style rules for bullets (content team, 2026-11-02): no all caps,
    # no abbreviations, no fabric content / care / country of origin.
    try:
        from pipeline.copy.amazon_listing import check_bullet_style
        style = check_bullet_style(bullets, details.get("brand", ""))
        if style:
            st.warning("Breaks the bullet style rules (no all caps, no "
                       "abbreviations, no fabric content, care instructions or "
                       "country of origin):\n\n"
                       + "\n".join(f"- Bullet {v['bullet']}: **{v['rule']}**: "
                                    f"“{v['found']}”" for v in style))
        elif bullets:
            st.success("Bullets follow the style rules.")
    except Exception as e:
        st.caption(f"(style check unavailable: {e})")

    # 1c. Restricted claims and other companies' trademarks (the content lead, 2026-11-06).
    try:
        from pipeline.copy.amazon_listing import check_restricted_claims
        parts = {"Title": chosen.get("title", ""), "Item Highlights": chosen.get("item_highlights", ""),
                 **{f"Bullet {i + 1}": b for i, b in enumerate(bullets)}}
        rc = check_restricted_claims(parts, details, data.get("title", ""))
        if rc:
            st.warning("Restricted claims or another company's trademark:\n\n"
                       + "\n".join(f"- {v['where']}: “{v['found']}”, {v['rule']}" for v in rc))
        elif bullets:
            st.success("No restricted claims or other companies' trademarks.")
    except Exception as e:
        st.caption(f"(claims check unavailable: {e})")

    # 2. Numbers the copy states and the product data does not. Exact,
    # free, and measured at zero false positives across every real
    # cached product -- so it is reported as a finding, not a maybe.
    try:
        from pipeline.copy.amazon_listing import check_claims_against_data
        num = check_claims_against_data(
            details, title=chosen.get("title", ""), bullets=bullets,
            description=result.get("description", ""),
            product_title=data.get("title", ""))
        if num["unsupported"]:
            st.error(
                "**Numbers in the copy that the product data does not state.** "
                "Check each against the real product before using it:\n\n"
                + "\n".join(f"- **{u['number']}** in {u['where']} — “{u['context']}”"
                             for u in num["unsupported"]))
        elif num["checked"]:
            st.success(f"Every one of the {num['checked']} number(s) in the copy "
                       f"appears in the product data.")
    except Exception as e:
        st.caption(f"(number check unavailable: {e})")

    # 3. The judgement half.
    key = f"cc_claims_{sku}"
    st.caption(
        "A fabricated QUALITY — “moisture-free”, “FSC certified”, an audience the "
        "data never names — cannot be caught by a text match. That check is one "
        "Anthropic call, about 2 cents. Measured: it catches invented properties, "
        "certifications and audiences every time, and it flagged a real "
        "contradiction inside one product's own data. It does NOT reliably catch a "
        "plausible extra item added to a list the data already gives, and a "
        "borderline call can differ between runs — so a clean verdict is not proof.")
    if st.button("Check the claims against the product data", key=f"{key}_btn"):
        if _warn_if_missing_env("ANTHROPIC_API_KEY", "checking claims"):
            with st.spinner("Checking every claim against the real attributes…"):
                try:
                    st.session_state[key] = amazon_title_generator.check_claims_supported(
                        data, title=chosen.get("title", ""),
                        item_highlights=chosen.get("item_highlights", "") or "",
                        bullets=bullets, description=result.get("description", ""))
                except Exception as e:
                    st.error(f"Claim check failed: {e}")

    claims = st.session_state.get(key)
    if claims:
        bad = claims.get("unsupported_claims", [])
        if not bad:
            st.success("No unsupported claims found — " + (claims.get("summary") or ""))
        else:
            st.error(f"**{len(bad)} claim(s) the product data does not support.**")
            for c in bad:
                sev = (c.get("severity") or "").lower()
                mark = {"high": "🔴", "medium": "🟠"}.get(sev, "🟡")
                st.markdown(f"{mark} **{c.get('where', '?')}** — “{c.get('phrase', '')}”")
                if c.get("why"):
                    st.caption(c["why"])


# Common product color words, for the relevance check in _backend_terms.
# Color is the one attribute where a wrong backend term is both easy to
# detect deterministically and genuinely harmful: a shopper searching
# "pink notebook" who is shown a black one is a bad match, and Amazon's
# own guidance is that this field carry relevant terms.
_COLOR_WORDS = {
    "black", "white", "blue", "red", "green", "yellow", "pink", "purple",
    "gray", "grey", "brown", "orange", "silver", "gold", "clear", "beige",
    "navy", "teal", "ivory", "cream", "tan", "smoke", "bronze", "copper",
    "maroon", "burgundy", "turquoise", "lavender", "charcoal",
}


def _color_contradictions(terms: str, data: dict) -> list[str]:
    """Color words in the terms that this product's own data never states.

    Deliberately a WARNING, not a filter, and that is the whole point.
    Measured 2026-10-12 on the five products with real SQP data, the
    flagged words come from two different places and only one of them is
    the generator's fault:

      - the competitor top-up borrowing a color from another product
        ("pink" on a black notebook) -- genuinely wrong, cheap to drop;
      - the real SQP terms themselves ("smoke", "clear" on the black
        wall file), which are real sibling VARIANTS of the same product
        line, attributed to this sku by the brand-view export's
        documented ambiguity (it has no ASIN column, so 70% of its
        attributable queries matched more than one product).

    Filtering would silently hide the second kind, which is a real
    data-quality finding about the keyword source. And it could remove a
    CORRECT term: 8in_scissors' own record says color "gray" and never
    mentions black or white, while this project's own notes record item
    24380494 as a black/white assorted 2-pack. Nothing here can
    adjudicate that, so it is reported for a human who can.
    """
    det = data.get("details") or {}
    own = " ".join([
        str(det.get("color", "")), data.get("title", ""),
        str(det.get("category", "")),
        " ".join(str(f.get("text") if isinstance(f, dict) else f)
                 for f in det.get("features", []) or []),
    ]).lower()
    return [w for w in terms.split()
            if w in _COLOR_WORDS and w not in own]


def _backend_terms(ev: dict, result: dict, data: dict | None = None) -> dict:
    """The backend search-terms field, computed fresh on every render.

    Deliberately not cached: it is deterministic and free (a rank-and-
    pack over the keyword data, no model call -- see
    amazon_listing.generate_backend_search_terms for why that field
    should NOT be an LLM call), so computing it live keeps it true to
    whatever keyword data and candidates are on disk right now instead
    of pinning a stale string.

    Fed the UNION of every candidate's title plus the bullets, which is
    what the generator's own docstring asks for while a human has still
    to pick: a word only in a losing candidate is then excluded too, so
    the terms stay valid whichever candidate wins, and they do not
    shuffle under the reviewer as they click between candidates. The
    cost is being slightly conservative, which is the right direction
    for a field whose whole purpose is to carry what the visible copy
    does NOT.
    """
    out = {"terms": "", "notes": [], "warnings": [], "source": ev["source"],
           "keywords": ev["keywords"], "topped_up": 0,
           "color_flags": []}
    if not ev["keywords"]:
        return out
    titles = " ".join(c.get("title", "") for c in result.get("candidates", []))
    bullets = result.get("bullets", [])
    visible = titles + " " + " ".join(bullets)
    try:
        from pipeline.copy.amazon_listing import BACKEND_SEARCH_TERMS_MAX_BYTES as LIMIT
        from pipeline.copy.amazon_listing import (
            check_backend_search_terms,
            derive_keywords_from_competitor_titles,
            generate_backend_search_terms,
        )
        terms, notes = generate_backend_search_terms(ev["keywords"], visible)

        # Top up the remaining bytes from competitor-title vocabulary.
        #
        # Measured 2026-10-12 across all five products with real SQP
        # data: this field came out at 4-58 of its 249 bytes. Not a
        # defect -- the dedup rule working -- but the cause is a real
        # interaction worth naming. The SQP export carries only ~8 terms
        # per product, and the title/bullet generator is handed those
        # SAME terms as priority keywords, so it puts them into the
        # VISIBLE copy, which then makes them ineligible here. The two
        # fields compete for one thin pool, and the hidden one loses.
        #
        # Competitor-derived vocabulary is the right filler specifically
        # here, and only here: this field is never shown, Amazon indexes
        # it as a bag of words, and a plausible word that nobody
        # searches costs nothing. That is not true of a title, which is
        # why the visible copy still uses the stronger signal alone.
        # Real SQP always packs FIRST so the highest-value terms are
        # never crowded out, and the two run as separate calls rather
        # than one merged ranking -- competitor frequency counts and
        # real weekly search volume are different units, and sorting
        # them together would interleave them as if they were not.
        spare = LIMIT - len(terms.encode("utf-8")) - 1
        if ev["source"] == "sqp" and spare > 8:
            rows = (_competitor_rows(ev["competitor_file"])
                    if ev.get("competitor_file") else [])
            extra_kw = derive_keywords_from_competitor_titles(rows) if rows else []
            if extra_kw:
                more, more_notes = generate_backend_search_terms(
                    extra_kw, visible + " " + terms, max_bytes=spare)
                if more:
                    terms = (terms + " " + more).strip()
                    out["topped_up"] = len(more.split())
                notes += more_notes

        out["terms"], out["notes"] = terms, notes
        first = (result.get("candidates") or [{}])[0].get("title", "")
        out["warnings"] = check_backend_search_terms(terms, first, bullets)
        if len(terms.encode("utf-8")) > LIMIT:
            out["warnings"].append(
                f"{len(terms.encode('utf-8'))} bytes, over the {LIMIT}-byte limit")
        if data:
            out["color_flags"] = _color_contradictions(terms, data)
    except Exception as e:
        out["warnings"] = [f"could not generate: {e}"]
    return out


def _backend_terms_section(bt: dict) -> None:
    """Amazon's hidden keyword field, shown as its own field.

    Worth being explicit, because the two are easy to conflate: these
    are NOT part of the description. Amazon indexes this field but never
    shows it, and its own guidance is that it must not repeat the
    visible title and bullets -- which is exactly what
    generate_backend_search_terms dedupes against. Putting these words
    into the description instead would be keyword stuffing in copy a
    shopper reads, and would also make this field redundant.
    """
    st.markdown("**Backend search terms** (hidden from shoppers)")
    if not bt["keywords"]:
        st.caption("No keyword data for this product, so there is nothing to "
                   "rank. These terms come from real search data, not from the "
                   "model — see the keyword panel above.")
        return

    used = len(bt["terms"].encode("utf-8"))
    limit = 249
    if bt["terms"]:
        st.code(bt["terms"], language=None, wrap_lines=True)
    else:
        st.caption("Every available term is already covered by the visible "
                   "title and bullets, so this field would add nothing.")

    st.progress(min(used / limit, 1.0),
                text=f"{used} of {limit} bytes")
    # No "most of the field is empty" caption here, deliberately. An
    # earlier version warned below 50% and told the reviewer to check the
    # skipped list -- and measured across every product with copy, that
    # branch could never fire (the real range is 144-199 of 249 bytes
    # once the top-up runs) and its advice was empty anyway: all 90 real
    # skips carry the SAME reason, "already covered by the visible title
    # or an earlier term". There is nothing to act on, so the byte figure
    # above and the expander below say everything true that can be said.

    src = {"sqp": "ranked by real Amazon search volume",
           "competitor": "derived from competitor titles — weaker signal than "
                         "real search volume"}.get(bt["source"], bt["source"])
    st.caption(f"Ordered highest-value first, {src}.")

    for w in bt["warnings"]:
        st.warning(w)
    if bt.get("color_flags"):
        st.warning(
            "**Color words this product's own data never states:** "
            + ", ".join(f"“{w}”" for w in bt["color_flags"])
            + ". Worth trimming before use — they come either from a "
              "competitor's product or from a sibling color variant that "
              "the keyword data attributed to this one. Left in rather than "
              "removed automatically, because for some products the color "
              "really is right and the product record is the thing that is "
              "incomplete.")
    if bt["notes"]:
        with st.expander(f"Why {len(bt['notes'])} term(s) were left out "
                         f"(this is why the field is shorter than the limit)"):
            for n in bt["notes"]:
                st.caption(f"- {n}")


def _description_section(sku: str, desc: dict) -> None:
    """The long-form description, with its real byte budget."""
    st.markdown("**Description**")
    text = desc.get("description", "")
    if not text:
        st.caption("Not generated yet.")
        return
    st.write(text)
    used = len(text.encode("utf-8"))
    st.progress(min(used / 2000, 1.0), text=f"{used} of 2000 bytes")
    for w in desc.get("warnings", []):
        st.warning(w)
    aud = desc.get("audit") or {}
    if aud:
        bits = [f"Generated {aud['generated_at']}" if aud.get("generated_at") else "",
                f"model {aud['model']}" if aud.get("model") else "",
                f"keywords: {aud.get('keyword_source') or 'none'}"]
        st.caption(" · ".join(b for b in bits if b))
    else:
        st.caption("⚠️ This description was generated before it could see the "
                   "keyword data, so it was written blind to the real search "
                   "terms. Force regenerate to rewrite it with them.")


def _src_links(sources: list[dict]) -> str:
    out = []
    for src in sources:
        lab = src.get("label") or "source"
        url = src.get("url") or ""
        out.append(f"[{lab}]({url})" if url.startswith("http") else lab)
    return ", ".join(out)


def _product_facts_panel(sku: str, data: dict, *, allow_research: bool = True) -> None:
    """Facts from the web and from data sheets, for a reviewer to choose.

    Sources often disagree (the UVBrite bottle: stainless steel vs
    aluminum, micro-USB vs USB-C), and handing all of it to the copy
    generator lets it pick a side silently. So each attribute shows every
    value found with where it came from, and the reviewer picks one or
    leaves it out. Only the picks reach the generator (product_facts.apply).
    A value in conflict defaults to "Leave out" so nothing disputed goes
    in by default.
    """
    f = product_facts.load(sku)
    res = f.get("research") or {}
    sheets = f.get("datasheets") or []
    n_conf = len(product_facts.confirmed_facts(f)) if f.get("saved_at") else 0
    label = "Product facts: web search and data sheets"
    if f.get("saved_at"):
        label += f" · {n_conf} confirmed"
    elif res.get("attributes"):
        label += " · waiting for a reviewer"
    with st.expander(label, expanded=(bool(res.get("attributes")) and not f.get("saved_at"))
                     or bool(st.session_state.get(f"pf_flash_{sku}"))):
        st.caption(
            "Find facts about this product online or in a manufacturer's data "
            "sheet, then choose which values are right. Only the values you "
            "choose are used to write the copy.")

        # ---- data sheets
        st.markdown("**Data sheets**")
        for s_ in sheets:
            c1, c2 = st.columns([6, 1])
            with c1.popover(f"📄 {s_['name']} ({len(s_['text']):,} characters)"):
                st.text(s_["text"][:5000])
            if c2.button("Remove", key=f"pf_rm_{sku}_{s_['name']}"):
                product_facts.remove_datasheet(sku, s_["name"])
                st.rerun()
        up = st.file_uploader(
            "Add a data sheet (PDF, Excel, CSV, text, web page saved as HTML, or a "
            "photo of the packaging)",
            type=["pdf", "xlsx", "xls", "csv", "txt", "md", "html", "htm",
                  "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True, key=f"pf_up_{sku}")
        if up and st.button("Add these data sheets", key=f"pf_add_{sku}"):
            for u in up:
                try:
                    product_facts.add_datasheet(sku, u.name, u.getvalue())
                except Exception as e:
                    st.error(f"{u.name}: could not read it ({e})")
            st.rerun()
        if sheets:
            st.caption("A data sheet is used in full when the copy is written, "
                       "and its values appear in the table below after "
                       "**Find product facts**.")

        # ---- research
        if allow_research:
            st.markdown("**Find product facts**")
            web = st.checkbox("Search the web too", value=True, key=f"pf_web_{sku}")
            cost = product_facts.COST_WEB if web else product_facts.COST_SHEET_ONLY
            can = web or sheets
            st.caption(
                (f"About ${cost:.2f}. " if can else "")
                + ("Searches by UPC and part number first, then by name, and "
                   "groups what it finds by attribute with every source."
                   if web else "Reads the data sheets above (no web search)."
                   if sheets else "Turn on web search or add a data sheet first."))
            if st.button("Find product facts", key=f"pf_go_{sku}", disabled=not can):
                if _warn_if_missing_env("ANTHROPIC_API_KEY", "finding product facts"):
                    with st.spinner("Searching and reading sources…"):
                        try:
                            product_facts.research(sku, data, web=web)
                        except Exception as e:
                            st.error(f"That failed: {e}")
                    st.rerun()

        # ---- the decision
        attrs = res.get("attributes") or []
        picks = {}
        if not attrs and res:
            st.info("No facts found for this exact product. "
                    + (res.get("notes") or ""))
        if attrs:
            st.markdown("**Choose the right value for each attribute**")
            st.caption(
                f"Matched on: {res.get('match_basis') or 'unknown'} · found "
                f"{res.get('at', '')[:16].replace('T', ' ')}"
                + (" · web and data sheets" if res.get("web") else " · data sheets only"))
            if res.get("notes"):
                st.info(res["notes"])
            st.caption("Check the match before trusting anything: a page about a "
                       "different size or color can look like this product.")
            prev = f.get("selected") or {}
            for i, a in enumerate(attrs):
                conflict = bool(a.get("conflict"))
                had = a["name"] in prev
                was = prev.get(a["name"]) or []
                if isinstance(was, str):
                    was = [] if was == product_facts.OMIT else [was]
                st.markdown(f"**{a['name']}**" + (
                    "  ⚠️ sources disagree: tick the one that is right" if conflict else ""))
                ticked = []
                for j, v in enumerate(a["values"]):
                    # Agreed values start ticked; disputed ones start
                    # unticked, so nothing contested goes in by default.
                    default = (v["value"] in was) if had else not conflict
                    if st.checkbox(
                            f"{v['value']}  —  {_src_links(v['sources'])}",
                            value=default,
                            key=f"pf_pick_{sku}_{res.get('at', '')}_{i}_{j}"):
                        ticked.append(v["value"])
                if conflict and len(ticked) > 1:
                    st.warning("More than one disputed value is ticked; the copy "
                               "would state both.")
                picks[a["name"]] = ticked
        typed = st.text_area(
            "Add a fact by hand (one per line, as Attribute: value)",
            value="\n".join(f"{k}: {v}" for k, v in (f.get("typed") or {}).items()),
            key=f"pf_typed_{sku}", height=80)
        if st.button("Use these facts", type="primary", key=f"pf_save_{sku}"):
            tf = {}
            for line in typed.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    if k.strip() and v.strip():
                        tf[k.strip()] = v.strip()
            ff = product_facts.load(sku)
            ff["typed"] = tf
            product_facts.save(sku, ff)
            product_facts.save_selection(
                sku, picks, str(st.session_state.get("rq_reviewer_name", "") or ""))
            st.session_state[f"pf_flash_{sku}"] = True
            st.rerun()
        if st.session_state.pop(f"pf_flash_{sku}", False):
            st.success("Saved. These facts are used the next time the copy is written.")
        if f.get("saved_at"):
            st.caption(f"Last saved {f['saved_at'].replace('T', ' ')}"
                       + (f" by {f['reviewer']}" if f.get("reviewer") else ""))


def _save_copy_edit(sku: str, edited: dict | None) -> None:
    """Write (or with None, remove) the reviewer's hand edit on the copy,
    beside the candidates it started from. The generated copy is never
    overwritten, so the edit can always be compared or undone. Routed by
    copy_sheet to the file or the datastore (see _save_cache_selection)."""
    from pipeline.copy import copy_sheet
    copy_sheet.save_edit(sku, edited)


def _copy_edit_panel(sku: str, data: dict, ev: dict, pickable: list[dict],
                     picked_idx: int, result: dict, existing: dict) -> None:
    """Fix the copy by hand, with the search terms beside it and the same
    free checks the generated copy gets, re-run on every change.

    Asked for 2026-11-04 on the Retrobox Mini: both candidates kept the
    color and each dropped a different key feature, and the only way to
    fix it was to regenerate and hope.
    """
    details = data.get("details") or {}
    brand = details.get("brand", "") or ""
    picked = pickable[picked_idx] if 0 <= picked_idx < len(pickable) else {}
    ed = existing.get("edited") or {}
    base = {"title": picked.get("title", ""),
            "item_highlights": picked.get("item_highlights", "") or "",
            "bullets": list(result.get("bullets") or [])}
    keys = {"title": f"ce_title_{sku}", "ih": f"ce_ih_{sku}",
            "b": [f"ce_b{i}_{sku}" for i in range(amazon_listing.BULLET_COUNT)]}

    def _fill(src: dict) -> None:
        st.session_state[keys["title"]] = src.get("title", "")
        st.session_state[keys["ih"]] = src.get("item_highlights", "")
        bl = list(src.get("bullets") or [])
        for i, k in enumerate(keys["b"]):
            st.session_state[k] = bl[i] if i < len(bl) else ""

    # Filled once, BEFORE the widgets exist: a keyed widget ignores
    # value= once it has state, so this is the only way to seed it.
    if keys["title"] not in st.session_state:
        _fill(ed or base)

    label = ("✏️ Edit the copy" + (f" — edited by {ed.get('by') or 'a reviewer'} "
                                  f"{(ed.get('at') or '')[:10]}" if ed else ""))
    with st.expander(label, expanded=bool(ed)):
        title = st.session_state[keys["title"]]
        have = set(amazon_listing._norm_words(title + " " + " ".join(
            st.session_state[k] for k in keys["b"])))
        rows = []
        for k in (ev.get("keywords") or [])[:15]:
            term = k.get("term", "") if isinstance(k, dict) else str(k)
            ws = amazon_listing._norm_words(term)
            in_title = bool(ws) and all(w in set(amazon_listing._norm_words(title))
                                        for w in ws)
            in_copy = bool(ws) and all(w in have for w in ws)
            fig = (k.get("purchases"), k.get("clicks"), k.get("impressions")) \
                if isinstance(k, dict) else (None, None, None)
            rows.append({"Search term": term,
                         "In title": "✓" if in_title else "",
                         "In bullets": "✓" if in_copy and not in_title else "",
                         "Purchases": fig[0], "Clicks": fig[1],
                         "Impressions / volume": fig[2] if fig[2] is not None else
                         (k.get("weekly_volume") if isinstance(k, dict) else None),
                         "Amazon search rank": (k.get("search_rank")
                                                if isinstance(k, dict) else None)})
        if rows and all(r["Amazon search rank"] is None for r in rows):
            for r in rows:
                r.pop("Amazon search rank")
        if rows and ev.get("source") == "brand_analytics":
            for r in rows:
                for c in ("Purchases", "Clicks", "Impressions / volume"):
                    r.pop(c)
        if rows:
            st.caption(f"Search terms ({_KW_LABEL.get(ev.get('source'), ev.get('source'))}), "
                       "best first. ✓ updates as you edit.")
            st.dataframe(rows, hide_index=True, width="stretch",
                         height=min(36 * (len(rows) + 1) + 3, 400))
        else:
            st.caption("No search terms on file for this product.")
        left = amazon_listing.features_left_out(
            title, [c.get("title", "") for c in pickable])
        if left:
            st.caption("The candidates also mention: " + ", ".join(left))

        st.button("Start again from the picked candidate", key=f"ce_reset_{sku}",
                  on_click=_fill, args=(base,),
                  help=f"Candidate {picked_idx + 1}, as picked above.")

        def _count(text: str, limit: int, soft: int | None = None) -> None:
            n = len(text)
            if n > limit:
                st.error(f"{n}/{limit} characters: {n - limit} over.")
            elif soft and n > soft:
                st.caption(f"{n}/{limit} characters (aim is {soft}).")
            else:
                st.caption(f"{n}/{limit} characters.")

        title = st.text_input("Title", key=keys["title"])
        _count(title, amazon_listing.TITLE_MAX_CHARS)
        for w in amazon_listing.check_title_compliance(title, brand=brand or None):
            st.warning(w)
        for b in amazon_listing.check_bullet_style([title], brand=brand):
            st.warning(f"Title: {b['rule']} — {b['found']}")

        ih = st.text_area("Item Highlights", key=keys["ih"], height=70)
        _count(ih, amazon_listing.ITEM_HIGHLIGHTS_MAX_CHARS)

        bullets = []
        for i, k in enumerate(keys["b"]):
            b = st.text_area(f"Bullet {i + 1}", key=k, height=90)
            bullets.append(b)
            _count(b, amazon_listing.BULLET_HARD_LIMIT_CHARS,
                   amazon_listing.BULLET_SOFT_LIMIT_CHARS)
        for b in amazon_listing.check_bullet_style(bullets, brand=brand):
            st.warning(f"Bullet {b['bullet']}: {b['rule']} — {b['found']}")
        for v in amazon_listing.check_restricted_claims(
                {"Title": title, "Item Highlights": ih,
                 **{f"Bullet {i + 1}": b for i, b in enumerate(bullets)}},
                details, data.get("title", ""), brand):
            st.warning(f"{v['where']}: “{v['found']}”, {v['rule']}")
        num = amazon_listing.check_claims_against_data(
            details, title=title, bullets=bullets, product_title=data.get("title", ""))
        for u in num.get("unsupported") or []:
            st.warning(f"The number **{u.get('number')}** in the {u.get('where')} is "
                       f"not in the product data: “{u.get('context', '')}”")

        changed = {"title": title, "item_highlights": ih,
                   "bullets": [b for b in bullets if b.strip()]}
        same = (changed["title"] == base["title"]
                and changed["item_highlights"] == base["item_highlights"]
                and changed["bullets"] == [b for b in base["bullets"] if b.strip()])
        c1, c2, _ = st.columns([1, 1, 2])
        if c1.button("Save edit", key=f"ce_save_{sku}", type="primary", disabled=same,
                     help="Kept beside the generated copy, which is not changed. "
                          "Approve below to use it."):
            _save_copy_edit(sku, {**changed,
                                  "from_candidate": picked_idx,
                                  "by": st.session_state.get(f"cc_who_{sku}", "") or "",
                                  "at": datetime.now().isoformat(timespec="seconds")})
            st.session_state[f"cc_flash_{sku}"] = (
                "Edit saved. Approve below to hand over the edited copy.")
            st.rerun()
        if ed and c2.button("Discard edit", key=f"ce_drop_{sku}",
                            on_click=_fill, args=(base,)):
            _save_copy_edit(sku, None)
            st.session_state[f"cc_flash_{sku}"] = "Edit discarded; the candidate is used."
            st.rerun()


def _curated_review_for(sku: str, data: dict) -> None:
    """Read, pick and approve copy that already exists.

    The review half of what used to be one page. Split out 2026-10-19:
    generating costs money and needs the SQP import in the right order,
    while reviewing costs nothing and is someone else's job entirely --
    so a reviewer should not have to walk past a spend button to reach
    it, and should not have to know which SKUs to type.

    This reverses an earlier call in this file, which argued against a
    split on VOLUME (10 products with copy against 3,099 image records,
    so no backlog to queue). That reasoning still holds and is not the
    reason this changed: the split is about two different people doing
    two different jobs, which volume says nothing about.
    """
    _product_facts_panel(sku, data, allow_research=False)
    data = product_facts.apply(sku, data)
    result = st.session_state.get(f"cc_result_{sku}")
    if result is None:
        result = _load_cache_selection(sku)
        if result is None:
            st.caption("No copy generated for this product yet — write it under "
                       "**Listing content → Generate copy**.")
            return
        st.session_state[f"cc_result_{sku}"] = result
    _cp = amazon_title_generator._cache_path(sku)
    if product_facts.changed_at(sku) > (os.path.getmtime(_cp) if os.path.exists(_cp) else 0):
        st.warning("The product facts changed after this copy was written. To "
                   "rewrite it: **Listing content → Generate copy**, type this SKU, "
                   "tick **Rewrite the 1 already written**, and run.")
    ev = _keyword_evidence(sku, data)

    st.caption("Loaded from cache" if result.get("cached") else "Freshly generated")

    # What produced the copy on screen -- read from the stored audit, not
    # recomputed, so it stays true even once the keyword files move on.
    aud = result.get("audit") or {}
    if aud:
        used = {"keywords": (aud.get("keyword_details")
                             or aud.get("keywords_used") or []),
                "source": aud.get("keyword_source") or "none",
                "competitor_titles": aud.get("competitor_titles_used") or [],
                # Today's competitor file only if competitors were used:
                # otherwise copy written with none showed bullets
                # fetched since (2026-11-06).
                "competitor_file": (ev["competitor_file"]
                                    if aud.get("competitor_titles_used")
                                    or aud.get("competitor_bullets_used") else None)}
        _keyword_evidence_panel(used)
        bits = [f"Generated {aud['generated_at']}" if aud.get("generated_at") else "",
                f"model {aud['model']}" if aud.get("model") else "",
                f"marketplace {aud['marketplace']}" if aud.get("marketplace") else ""]
        st.caption(" · ".join(b for b in bits if b))
        if aud.get("user_prompt"):
            with st.expander("The exact prompt this copy was written from"):
                st.caption("Stored at generation time, not rebuilt from today's "
                           "code — the rules change, and this is what applied.")
                st.markdown("**What the model was told about this product**")
                st.code(aud["user_prompt"], language=None, wrap_lines=True)
                if aud.get("system_prompt"):
                    st.markdown("**The standing rules it was given**")
                    st.code(aud["system_prompt"], language=None, wrap_lines=True)
        def _terms(items):
            return {(k.get("term") if isinstance(k, dict) else str(k)) for k in items}
        if (_terms(used["keywords"]) != _terms(ev["keywords"])
                or bool(used["competitor_titles"]) != bool(ev["competitor_titles"])):
            now = ", ".join(b for b in (
                f"{len(ev['keywords'])} keywords from {_KW_LABEL.get(ev['source'], ev['source'])}"
                if ev["keywords"] else "",
                f"{len(ev['competitor_titles'])} competitor titles" if ev["competitor_titles"] else "")
                if b) or "less"
            st.caption(f"⚠️ Newer data is on file than this copy was written from "
                       f"(now: {now}). To use it: **Listing content → Generate copy**, "
                       f"type this SKU, tick **Rewrite**, and run.")
    else:
        st.caption("This cached result predates keyword attribution, so there is no "
                   "record of what went into it. Force regenerate to get one.")
        _keyword_evidence_panel(ev)

    candidates = result.get("candidates", [])
    _live_vs_proposed(sku, data, result, candidates, ev)

    def _render_candidates(cands, offset=0):
        for i, c in enumerate(cands):
            t = c.get("title", "")
            budget = c.get("budget", amazon_listing.TITLE_MAX_CHARS)
            # The whole title: cutting it at 64 made full 74-character
            # titles read as broken ("... P-3 Secur", 2026-11-04).
            with st.expander(f"Candidate {offset + i + 1}  ·  {len(t)}/{budget} chars"
                             f"  ·  {t}"):
                st.write(f"**Title** ({len(t)}/{budget} chars): {t}")
                if c.get("item_highlights"):
                    st.write(f"**Item Highlights**: {c['item_highlights']}")
                m = c.get("measured") or {}
                if m:
                    kw = m.get("keyword_coverage")
                    at = m.get("attribute_coverage")
                    bits = []
                    if kw is not None:
                        bits.append(f"**{kw:.0%}** of search demand covered")
                    if at is not None:
                        bits.append(f"**{at:.0%}** of key attributes present")
                    st.markdown("Measured · " + " · ".join(bits))
                    if m.get("keywords_covered"):
                        st.caption("Search terms in this title: "
                                   + ", ".join(m["keywords_covered"][:6]))
                    if m.get("keywords_missed"):
                        st.caption("Missed: " + ", ".join(m["keywords_missed"][:6]))
                    if m.get("attributes_missing"):
                        st.caption("Attributes not in this title: "
                                   + ", ".join(m["attributes_missing"]))
                    for issue in m.get("readability_issues") or []:
                        st.warning(f"Reads badly — {issue}")
                # Free and read at display time, so copy written before the
                # check existed gets it too.
                # 75-character tier only: the long titles have room for
                # everything, so there it only lists trivia.
                left = amazon_listing.features_left_out(
                    t, [o.get("title", "") for o in cands]) \
                    if budget <= amazon_listing.TITLE_MAX_CHARS else []
                if left:
                    spare = budget - len(t)
                    fits = [f for f in left if len(f) + 2 <= spare]
                    msg = (f"Leaves out what the other candidates include: "
                           f"**{', '.join(left)}** ({spare} characters spare")
                    if fits:
                        st.warning(msg + f"; room for {', '.join(fits)}).")
                    else:
                        st.caption("⚠️ " + msg + "). Edit it below to choose "
                                   "what to keep.")
                rd = c.get("reads") or {}
                if rd.get("reads_well") is True:
                    st.caption("Reads properly — checked for grammar, "
                               "contradictions and attributes attached to the "
                               "wrong part.")
                elif rd.get("reads_well") is False:
                    st.error("Does not read properly — " + str(rd.get("problem")))
                if c.get("score_breakdown"):
                    line = _score_line(c["score_breakdown"])
                    if line:
                        st.caption("The model's own scores (self-reported, not "
                                   "verified) — " + line)
                if c.get("retained_terms"):
                    st.caption("Kept: " + ", ".join(c["retained_terms"]))
                if c.get("dropped_terms"):
                    st.caption("Dropped: " + ", ".join(c["dropped_terms"]))
                for w in c.get("warnings", []):
                    st.warning(w)

    def _by_measured(cs):
        # Strongest first -- on MEASURED coverage, never the model's own
        # score. Stable, so candidates without a measurement (anything
        # cached before this existed) keep their original order.
        return sorted(cs, key=lambda c: -((c.get("measured") or {}).get(
            "keyword_coverage") or 0))

    st.markdown(f"**Within Amazon's stated {amazon_listing.TITLE_MAX_CHARS} characters**")
    st.caption("Ordered by how much real search demand each one covers — measured "
               "against the SQP/SmartScout terms above, not the model's own opinion.")
    _render_candidates(_by_measured(candidates))

    longs = result.get("long_candidates") or []
    if longs:
        st.markdown(f"**At the older {amazon_listing.TITLE_LEGACY_MAX_CHARS}-character "
                    "allowance**")
        st.caption("Amazon's 75-char rule is real policy but is **not being "
                   "enforced on live listings** — measured 2026-10-20: 52% of "
                   "competitor titles in our categories are over 75 (median 82, "
                   "longest 206), and 10% of our own are (median 66). Our titles "
                   "are shorter than our competitors'. These also go to Walmart "
                   "and Target, whose limits are far longer, and Books/Music/"
                   "Video/DVD keep the old allowance. Untested: whether an UPDATE "
                   "to a live ASIN is accepted over 75 — every long title we can "
                   "date was listed before the rule.")
        _render_candidates(_by_measured(longs), offset=len(candidates))

    st.markdown("**Bullets**")
    for b in result.get("bullets", []):
        st.write(f"- {b}")
    for w in result.get("warnings", []):
        st.warning(w)

    # The description lives in its own cache, so it has to be read
    # separately and merged in before the checks below run. That merge is
    # the point: _content_validation has always passed
    # description=result.get("description") to all three checks, and the
    # title/bullet cache has no such key -- measured 2026-10-12, 0 of 11
    # cached products carried one -- so the largest block of visible copy
    # in the listing was being checked as an empty string. Merging here
    # is safe: _save_cache_selection re-reads the file from disk and
    # writes only its own keys, so this never reaches the title cache.
    desc = st.session_state.get(f"cc_desc_{sku}")
    if desc is None and os.path.exists(
            amazon_title_generator._description_cache_path(sku)):
        try:
            with open(amazon_title_generator._description_cache_path(sku)) as f:
                desc = st.session_state[f"cc_desc_{sku}"] = json.load(f)
        except Exception:
            desc = None
    if desc:
        _description_section(sku, desc)
        result = dict(result, description=desc.get("description", ""))

    _backend_terms_section(_backend_terms(ev, result, data))

    _content_validation(sku, data, result, candidates)

    if not candidates:
        return

    existing = _load_cache_selection(sku) or {}

    flash = st.session_state.pop(f"cc_flash_{sku}", None)
    if flash:
        st.success(flash)

    status = existing.get("approval_status")
    if status == "approved":
        who = existing.get("reviewed_by") or "someone"
        st.success(f"**Approved** by {who} on "
                   f"{(existing.get('reviewed_at') or '')[:16]}.")
    elif status == "rejected":
        who = existing.get("reviewed_by") or "someone"
        st.error(f"**Rejected** by {who} on "
                 f"{(existing.get('reviewed_at') or '')[:16]}. "
                 f"Force regenerate to write new candidates.")

    # BOTH tiers are pickable, numbered continuously, so the index that
    # gets saved still means "the Nth candidate shown". The label states
    # the budget, because choosing a 200-char title for an Amazon
    # listing is a mistake the picker should make visible rather than
    # allow silently.
    pickable = list(candidates) + list(longs)
    labels = []
    for i, c in enumerate(pickable):
        t = c.get("title", "")
        b = c.get("budget", amazon_listing.TITLE_MAX_CHARS)
        tag = ("within Amazon's 75" if b <= amazon_listing.TITLE_MAX_CHARS
               else f"{b}-char — over Amazon's stated limit, which is not "
                    f"currently enforced on live listings")
        labels.append(f"{i + 1}. [{len(t)}/{b}, {tag}] {t[:72]}")
    default_idx = existing.get("selected_candidate_index", 0)
    if default_idx >= len(pickable):
        default_idx = 0
    picked_idx = st.radio("Pick the best candidate", list(range(len(pickable))),
                          format_func=lambda i: labels[i], index=default_idx,
                          key=f"cc_best_pick_{sku}")
    _title_keyword_diff(sku, (existing.get("edited") or {}).get("title") or pickable[picked_idx].get("title", ""), ev)
    _copy_edit_panel(sku, data, ev, pickable, picked_idx, result, existing)
    feedback = st.text_area("Feedback (optional)", value=existing.get("review_feedback", ""),
                            key=f"cc_feedback_{sku}")
    reviewer = st.text_input("Your name", value=existing.get("reviewed_by", "") or _signed_in_user(),
                             key=f"cc_who_{sku}",
                             help="Recorded with the decision, so an approval can "
                                  "be traced to a person.")
    c1, c2, c3, _c4 = st.columns([1, 1, 1, 2])
    with c1:
        if st.button("Approve", key=f"cc_approve_{sku}", type="primary"):
            _save_cache_selection(sku, picked_idx, feedback, "approved", reviewer)
            st.session_state[f"cc_flash_{sku}"] = (
                ("Approved your edited copy. " if existing.get("edited") else
                 f"Approved candidate {picked_idx + 1}. ") + "Nothing is sent anywhere — "
                "this is recorded locally and exported from the bottom of this page.")
            st.rerun()
    with c2:
        if st.button("Reject", key=f"cc_reject_{sku}"):
            _save_cache_selection(sku, picked_idx, feedback, "rejected", reviewer)
            st.session_state[f"cc_flash_{sku}"] = "Rejected, with your note attached."
            st.rerun()
    with c3:
        if st.button("Save, undecided", key=f"cc_save_{sku}"):
            _save_cache_selection(sku, picked_idx, feedback)
            st.session_state[f"cc_flash_{sku}"] = "Pick and note saved, no decision recorded."
            st.rerun()


def _curated_export_rows() -> list[dict]:
    """Every product with generated copy, as flat rows for hand-off.

    Covers the whole cache rather than the products on screen: the point
    of the export is to hand over the approved set, which is not the same
    as whatever someone happens to be looking at.
    """
    products = load_all_products()
    rows = []
    for path in sorted(Path(amazon_title_generator.CACHE_DIR).glob("*.json")):
        sku = path.stem
        # One Amazon listing, two internal SKUs: export the owner's copy
        # only. Without this the sheet carries two rows for one ASIN with
        # two different titles, which is the contradiction the ownership
        # field exists to prevent. The variant's cache stays on disk.
        owner = ((products.get(sku) or {}).get("details")
                 or {}).get("listing_copy_sku")
        if owner and owner != sku:
            continue
        from pipeline.copy import copy_sheet
        res = copy_sheet.load_copy(sku)  # candidates from file + decision overlay
        if res is None:
            continue
        cands = res.get("candidates") or []
        # Fall back to the first candidate when nobody has picked yet --
        # otherwise every undecided row exports a blank title, which is
        # every row until someone works through the queue. The "Chosen
        # candidate" column says which it is and whether a human chose
        # it, so the sheet never implies a decision that was not made.
        # The reviewer's hand edit wins over the candidate it started from.
        from pipeline.copy import copy_sheet
        fin = copy_sheet.final_copy(res)
        aud = res.get("audit") or {}
        det = (products.get(sku) or {}).get("details", {}) or {}
        bullets = fin["bullets"]

        # The other two Amazon fields, each from where it really lives:
        # the description from its own cache file, the backend terms
        # recomputed (free, deterministic) rather than stored anywhere.
        desc_text = ""
        try:
            dp = Path(amazon_title_generator._description_cache_path(sku))
            if dp.exists():
                desc_text = json.loads(dp.read_text()).get("description", "")
        except Exception:
            pass
        backend, gained, dropped = "", "", ""
        try:
            ev = _keyword_evidence(sku, products.get(sku) or {})
            if ev["keywords"]:
                backend = _backend_terms(ev, res, products.get(sku) or {})["terms"]
                cmp_ = amazon_listing.compare_titles(
                    fin["title"], (fetch_live_listings.load(sku) or {}).get("title") or "", ev["keywords"])
                gained = ", ".join(x["term"] for x in cmp_["gained"])
                dropped = ", ".join(x["term"] for x in cmp_["dropped"])
        except Exception:
            pass

        rows.append({
            "SKU": det.get("item_number") or sku,
            "Product": (products.get(sku) or {}).get("title", "") or sku,
            "Brand": det.get("brand", ""),
            "ASIN": ", ".join(det.get("amazon_asins", []) or []),
            "Marketplace": aud.get("marketplace", "amazon"),
            "Status": res.get("approval_status") or "undecided",
            "Chosen candidate": ("" if not cands else
                                 f"{fin['index'] + 1} of {fin['count']}" if fin["picked"]
                                 else f"1 of {fin['count']} (nobody has chosen yet)"),
            "Edited by": fin["edited_by"],
            "Title": fin["title"],
            "Title chars": len(fin["title"]),
            "Item Highlights": fin["item_highlights"],
            **{f"Bullet {i + 1}": (bullets[i] if i < len(bullets) else "")
               for i in range(5)},
            "Description": desc_text,
            "Description bytes": len(desc_text.encode("utf-8")),
            "Backend search terms": backend,
            "Backend bytes": len(backend.encode("utf-8")),
            "Search terms the title gains": gained,
            "Search terms the title drops": dropped,
            "Keyword source": aud.get("keyword_source", "unrecorded"),
            "Keywords used": ", ".join(aud.get("keywords_used") or []),
            "Reviewed by": res.get("reviewed_by", ""),
            "Reviewed at": res.get("reviewed_at", ""),
            "Reviewer notes": res.get("review_feedback", ""),
            "Generated at": aud.get("generated_at", ""),
            "Model": aud.get("model", ""),
        })
    return rows


def _curated_export_bytes(rows: list[dict]) -> bytes | None:
    try:
        import pandas as pd
    except Exception:
        return None
    buf = io.BytesIO()
    from pipeline.copy import multipack_copy
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        pd.DataFrame(rows).to_excel(xl, index=False, sheet_name="Listing copy")
        mp = multipack_copy.handoff_rows()
        if mp:
            pd.DataFrame(mp).to_excel(xl, index=False, sheet_name="Multipack copy")
    return buf.getvalue()


def _sqp_status_line() -> None:
    """Where search terms come from, and how old they are.

    Replaces the Search Query Performance upload panel (2026-11-04).
    Snowflake carries the ASIN view, so the Seller Central export is no
    longer needed, and batch_copy.py pulls again when a run includes a
    product with a Northwind Amazon listing and the last pull is over
    sqp_snowflake.STALE_DAYS old.
    """
    from pipeline.providers import sqp_snowflake
    m = sqp_snowflake.load_meta()
    age = sqp_snowflake.age_days()
    c1, c2 = st.columns([5, 1], vertical_alignment="center")
    if m and age is not None:
        c1.caption(
            f"Amazon search data (SQP, from Snowflake): {m.get('terms', 0):,} terms for "
            f"{m.get('skus', 0)} products with a Northwind Amazon listing, pulled "
            f"{age} day(s) ago (data to {m.get('data_to', '?')}). Pulled again "
            f"automatically when a run needs it and it is over "
            f"{sqp_snowflake.STALE_DAYS} days old.")
    else:
        c1.caption("Amazon search data (SQP) has not been pulled from Snowflake yet. "
                   "The first run that needs it pulls it.")
    from pipeline.keywords import ad_search_terms, brand_analytics
    am = ad_search_terms.load_meta()
    bm = brand_analytics.load_meta()
    c1.caption(
        "Products with no SQP of their own (new products have none) use, in order: "
        "Amazon's Brand Analytics search terms where they or the best sellers in "
        "their Amazon category are among the most-clicked results"
        + (f" ({bm['terms']:,} terms, weeks {bm['data_from']} to {bm['data_to']})"
           if bm else " (not pulled yet)")
        + "; then shopper searches from Northwind' Sponsored Products ads, matched by "
        "product type"
        + (f" ({am['terms']:,} terms, {am['data_from']} to {am['data_to']})"
           if am else " (not pulled yet)")
        + "; then words from competitor titles.")
    if c2.button("Pull now", key="cc_sqp_pull", width="stretch",
                 help="Asks Snowflake for the latest 12 weeks. May open a sign-in "
                      "page in the browser."):
        with st.spinner("Pulling from Snowflake…"):
            st.info(sqp_snowflake.refresh_if_stale(0))
            st.info(ad_search_terms.refresh_if_stale(0))
            st.info(brand_analytics.refresh_if_stale(0))


def page_curated_content():
    if st.session_state.pop("cc_go_review", False):
        _goto("Review Copy")
    st.title("Generate copy")
    st.caption(
        "Choose products and start a run. It writes three title candidates, Item "
        "Highlights and five bullets per product (about 6–12 cents each) in the "
        "background. Read, pick and approve them under **Listing content → Review "
        "copy**. Nothing is published from here.")
    _sqp_status_line()

    st.subheader("1 · Choose products")
    src = st.radio("Products from", ["A workbook", "SKUs or ASINs I type"],
                   horizontal=True, key="cc_src")
    picked = _copy_from_workbook() if src == "A workbook" else _copy_from_typed()
    live = _live_copy_run()
    if live and not _copy_run_active():
        # A run this browser session did not start, or one it lost on a
        # page refresh: follow it rather than show nothing.
        st.session_state["cc_run_dir"] = str(live)
    if not picked:
        if live:
            rmeta = json.loads((live / "meta.json").read_text())
            st.info("A run is going. Its progress is below; choose products above "
                    "to start the next one when it finishes.")
            _copy_results(rmeta["skus"], rmeta)
        return
    skus, rows, meta = picked
    _copy_run_form(skus, rows, meta)
    _copy_results(skus, meta)


# ------------------------------------------------------------------- Main

_SLOT_LABEL = {
    "1_hero_unopened": "Hero (main)", "2_hero_opened": "Hero (opened)",
    "3_background_setting": "Background scene", "4_dimensions": "Dimensions",
    "5_features": "Features", "6_in_use": "In use",
    "7_scale_comparison": "Scale comparison",
}
# What a slot is called in a review record's image_type, so a slot can
# be matched to the candidates generated for it.
_SLOT_TYPE = {
    "3_background_setting": "background_setting", "4_dimensions": "dimensions",
    "5_features": "features", "6_in_use": "in_use", "7_scale_comparison": "scale",
}


def open_product(sku: str) -> None:
    """Drill into one product from anywhere.

    Writes the text box's own key, before the widget is created in the
    run that _goto triggers. Passing `value=` instead would be ignored
    once the widget has state, so arriving from a second product would
    silently show the first one.
    """
    st.session_state["prod_typed"] = sku
    _goto("Catalog")


def _source_photo_for(sku: str) -> Path | None:
    """The product's own photograph, wherever it actually lives.

    A product resolved live from ProductHub has NO files under
    `output/<sku>/` -- its photo sits in the ProductHub preview cache. The
    slot grid only ever asked `find_output_image`, so such a product
    showed "— none yet —" for every slot while the Generate tab happily
    displayed its picture. Reported on 82642 (the orange binder), whose
    photo is real and cached but whose output folder holds only
    candidates.

    Deliberately filesystem-only -- no network call -- so opening a
    product is never slow and never depends on VPN.
    """
    local = find_output_image(sku, "1_hero_unopened")
    if local:
        return local
    for name in (f"{sku}.jpg", f"{sku}_0.jpg"):
        p = _PRODUCTHUB_PREVIEW_CACHE_DIR / name
        if p.exists():
            return p
    for ext in (".jpg", ".jpeg", ".png"):
        p = ROOT / "images" / sku / f"hero_unopened{ext}"
        if p.exists():
            return p
    return None


def _render_product_detail(sku: str, data: dict) -> None:
    """Everything about ONE product on one screen.

    The app was organised by activity -- generate, review, write copy --
    but the work is organised by product: "217737's dimensions image is
    wrong" is one question about one thing, and answering it meant
    finding that product again in each of three places.

    This is also where listing copy belongs. It was asked whether copy
    review should sit in its own tab or in Review; the honest answer is
    neither, because "is this SKU finished?" covers its pictures and its
    words together.
    """
    details = data.get("details", {})

    st.header(data.get("title") or sku)
    bits = [f"Item {details.get('item_number') or sku}"]
    if details.get("brand"):
        bits.append(details["brand"])
    if details.get("category"):
        bits.append(details["category"])
    st.caption(" · ".join(bits))

    # ---------------- the product itself ----------------
    # Shown before the slot grid: this is the INPUT photo, not a chosen
    # output, so it is labeled as such rather than counted as a filled
    # slot. Without it, a ProductHub-resolved product looked like it had no
    # picture at all.
    photo = _source_photo_for(sku)
    pcol, dcol = st.columns([1, 2])
    with pcol:
        if photo:
            st.image(str(photo), width="stretch")
            if find_output_image(sku, "1_hero_unopened"):
                st.caption("Chosen hero image")
            else:
                st.caption("Product photo (the source used to generate from) "
                           "— no hero image has been chosen yet")
        else:
            st.caption("No product photo found on this machine.")
    with dcol:
        if details.get("description"):
            st.caption(str(details["description"])[:600])

        specs = []
        rd = details.get("real_dimensions") or {}
        if rd:
            order = ("length", "width", "height")
            parts = [f"{k.title()} {rd[k]}\u2033" for k in order if rd.get(k)]
            parts += [f"{k.title()} {v}\u2033" for k, v in rd.items() if k not in order]
            if parts:
                specs.append(("Dimensions", " \u00d7 ".join(parts)))
        for key, label in (("weight_lbs", "Weight"), ("color", "Color"),
                           ("model_number", "Model"), ("item_number", "Item number"),
                           ("category", "Category"), ("brand", "Brand")):
            if details.get(key):
                v = details[key]
                specs.append((label, f"{v} lb" if key == "weight_lbs" else str(v)))
        asins = details.get("amazon_asins") or []
        if asins:
            specs.append(("Amazon ASIN", ", ".join(map(str, asins))))
        if specs:
            st.markdown("**Specifications**")
            st.markdown("\n".join(f"- **{k}:** {v}" for k, v in specs))
        else:
            st.caption("No specifications on file for this product.")

    feats = details.get("features") or []
    if feats:
        with st.expander(f"Bullet points ({len(feats)})", expanded=False):
            for f in feats:
                txt = f.get("text") if isinstance(f, dict) else f
                anchored = isinstance(f, dict) and f.get("anchor")
                st.markdown(f"- {txt}" + ("  \u2003:gray[· pointed at a spot on the photo]"
                                          if anchored else ""))
    else:
        st.caption("No bullet points on file for this product.")

    records = review.load_records(sku) if hasattr(review, "load_records") else \
        review.load_all_records().get(sku, [])
    by_type = {}
    for r in records:
        by_type.setdefault(r.image_type, []).append(r)

    # ---------------- images ----------------
    # The whole set, with each slot's status and Approve/Reject in place.
    # This used to be a Review "mode", which was the wrong home: "which
    # image needs me?" is a queue question and belongs in Review, while
    # "is this PRODUCT ready?" is about one product and belongs here.
    st.subheader("Images")
    _review_by_product(load_all_products(), review.load_all_records(), sku=sku)

    c1, c2 = st.columns(2)
    if c1.button("Generate images for this product", type="primary", key="pp_gen"):
        st.session_state["g_typed"] = sku
        _goto("Generate Images")
    if c2.button("See every attempt in Review", key="pp_all"):
        st.session_state["rq_search"] = sku
        st.session_state["rq_status"] = "all"
        _goto("Review Images")

    # ---------------- copy ----------------
    st.subheader("Listing copy")
    _curated_review_for(sku, data)


def _curated_export_section() -> None:
    """The hand-off sheet. Lives with review because exporting is the
    last step of deciding, not of generating."""
    st.subheader("Hand it off")
    rows = _curated_export_rows()
    if not rows:
        st.caption("Nothing generated yet, so there is nothing to export.")
        return
    counts = collections.Counter(r["Status"] for r in rows)
    st.caption(
        f"{len(rows)} product(s) with copy — "
        f"{counts.get('approved', 0)} approved, {counts.get('rejected', 0)} rejected, "
        f"{counts.get('undecided', 0)} undecided; multipack pack sizes are on their own sheet. "
        "Pushing approved copy into ProductHub "
        "is not wired up: that needs the integration discussion with the platform lead, so this "
        "exports a sheet instead rather than pretending to publish."
    )
    data = _curated_export_bytes(rows)
    if data is None:
        st.caption("(pandas/openpyxl unavailable, so no sheet can be written)")
        return
    st.download_button("Download the listing copy as .xlsx", data=data,
                       file_name=f"listing_copy_{datetime.now():%Y%m%d}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument."
                            "spreadsheetml.sheet",
                       key="cr_export")


def _copy_review_rows() -> list[dict]:
    """Every product that HAS copy, newest first, with its review state."""
    import glob

    from pipeline.copy import copy_sheet
    rows = []
    for f in glob.glob(os.path.join("curated_listings", "llm_cache", "*.json")):
        sku = os.path.basename(f)[:-5]
        d = copy_sheet.load_copy(sku) or {}  # candidates from file + decision overlay
        if not d:
            continue
        rows.append({
            "sku": sku,
            "status": d.get("approval_status") or "undecided",
            "picked": d.get("selected_candidate_index"),
            "reviewer": d.get("reviewed_by") or "",
            "reviewed_at": d.get("reviewed_at") or "",
            "candidates": len(d.get("candidates") or []),
            "written_on": (d.get("audit") or {}).get("keyword_source") or "unrecorded",
            "when": os.path.getmtime(f),
        })
    rows.sort(key=lambda r: ({"undecided": 0, "rejected": 1, "approved": 2}
                             .get(r["status"], 0), -r["when"]))
    return rows


def _multipack_copy_review() -> None:
    """Copy for each pack size of a multipack family (multipack_copy.py): read, edit per pack,
    approve or reject the family. Saved on the family's own file, never over the generated text."""
    from pipeline.copy import multipack_copy as mc
    fams = mc.load_all()
    if not fams:
        st.info("No multipack copy written yet. It is written from the command line: "
                "`python multipack_copy.py --families 400`.")
        return
    flash = st.session_state.pop("mc_flash", None)
    if flash:
        st.success(flash)
    counts = collections.Counter(mc.status(r) for r in fams)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Families waiting on you", counts.get("undecided", 0))
    c2.metric("Approved", counts.get("approved", 0))
    c3.metric("Rejected", counts.get("rejected", 0))
    c4.metric("Pack sizes", sum(len(r["packs"]) for r in fams))
    f1, f2 = st.columns([2, 3])
    want = f1.selectbox("Show", ["waiting on you", "everything", "approved", "rejected",
                                 "with problems left"], key="mc_status")
    search = f2.text_input("Search SKU, ASIN or title", key="mc_search", placeholder="folders, 24559063")
    shown = []
    for r in fams:
        st_ = mc.status(r)
        if want == "waiting on you" and st_ != "undecided":
            continue
        if want in ("approved", "rejected") and st_ != want:
            continue
        if want == "with problems left" and not r.get("problems"):
            continue
        hay = " ".join([r["sku"], r.get("base_title", "")] + [c.get("asin", "") + " " + c["title"]
                                                              for c in r["packs"].values()])
        if search and search.lower() not in hay.lower():
            continue
        shown.append(r)
    st.caption(f"Showing {len(shown)} of {len(fams)} families. The code writes the pack phrase "
               "(\"2 boxes of 25 folders (50 folders total)\"), so the numbers are exact; check the wording. "
               "Bullets 2 to 5 are the single product's.")
    PAGE = 25
    page = 0
    if len(shown) > PAGE:
        page = st.number_input(f"Page (of {(len(shown) - 1) // PAGE + 1})", 1,
                               (len(shown) - 1) // PAGE + 1, 1, key="mc_page") - 1
    for r in shown[page * PAGE:(page + 1) * PAGE]:
        sku = r["sku"]
        st_ = mc.status(r)
        badge = {"approved": "✅", "rejected": "❌"}.get(st_, "⏳")
        packs = sorted(r["packs"], key=int)
        warn = " · ⚠ problems left" if r.get("problems") else ""
        with st.expander(f"{badge} {r.get('base_title') or sku}  ·  {sku}  ·  "
                         f"{', '.join(packs)} pack{warn}", expanded=len(shown) == 1):
            _multipack_family_review(mc, r)


def _multipack_family_review(mc, r: dict) -> None:
    sku = r["sku"]
    rv = r.get("review") or {}
    if mc.status(r) in ("approved", "rejected"):
        (st.success if mc.status(r) == "approved" else st.error)(
            f"**{mc.status(r).title()}** by {rv.get('by') or 'someone'} on {(rv.get('at') or '')[:16]}.")
    if r.get("problems"):
        st.warning("Problems the generator could not fix: " + "; ".join(r["problems"]))
    if r.get("notes"):
        st.caption("Notes: " + "; ".join(r["notes"]))
    st.caption(f"Single-product copy came from: {r.get('base_copy_from', '?')}. "
               f"Unit: {r['template'].get('unit_plural', '')}, "
               f"{next(iter(r['packs'].values())).get('contents', '')!s}")
    edits = {}
    one_pack = None
    if "1" in r["packs"] and r["packs"]["1"].get("live_title"):
        opts = ["keep", "family"]
        one_pack = st.radio(
            "Single-item (1 pack) title", opts, horizontal=True, key=f"mc_one_{sku}",
            index=opts.index(rv.get("one_pack", "keep")),
            format_func=lambda x: {"keep": "Keep its current title (recommended)",
                                   "family": "Switch to the family format"}[x],
            help="The single item has its own sales history and ranks on its current words. "
                 "The family format dropped words on 338 of 390 singles, and competitors "
                 "don't write '1 Pack' on the single. Keeping it adds the count when it's "
                 "missing and fits in 75 characters.")
        r = dict(r, review=dict(rv, one_pack=one_pack))
    for p in sorted(r["packs"], key=int):
        f = mc.final_pack(r, p)
        st.markdown(f"**{p} pack**" + (f" · [{f['asin']}](https://www.amazon.com/dp/{f['asin']})" if f["asin"] else
                                       " · no child ASIN yet")
                    + (" · edited" if f["edited"] else ""))
        if f["live_title"]:
            st.caption(f"Live title now: {f['live_title']}"
                       + (f" · {f['title_why']}" if p == "1" and f.get("title_why") else ""))
        t = st.text_input(f"Title ({p} pack)", f["title"], max_chars=200,
                          key=f"mc_t_{sku}_{p}" + (f"_{one_pack}" if p == "1" and one_pack else ""))
        h = st.text_area(f"Item Highlight ({p} pack)", f["item_highlights"], key=f"mc_h_{sku}_{p}", height=68)
        b = st.text_area(f"Bullet 1 ({p} pack)", f["bullets"][0], key=f"mc_b_{sku}_{p}", height=90)
        st.caption(f"{len(t)}/75 · {len(h)}/125 · {len(b)}/255 · add to search terms: "
                   + ", ".join(f["search_terms_add"]))
        probs = mc.check_pack(r, p, t, h, b)
        if probs:
            st.warning(" · ".join(probs))
        edits[p] = {"title": t, "item_highlights": h, "bullet1": b}
    with st.popover("Bullets 2 to 5 (the single product's)"):
        for x in next(iter(r["packs"].values()))["bullets"][1:]:
            st.markdown(f"- {x}")
    fb = st.text_area("Feedback (optional)", rv.get("feedback", ""), key=f"mc_fb_{sku}")
    who = st.text_input("Your name", rv.get("by", "") or _signed_in_user(), key=f"mc_who_{sku}",
                        help="Recorded with the decision.")
    c1, c2, c3, _ = st.columns([1, 1, 1, 2])
    for col, label, decision, kind in ((c1, "Approve", "approved", "primary"), (c2, "Reject", "rejected", "secondary"),
                                       (c3, "Save, undecided", None, "secondary")):
        if col.button(label, key=f"mc_{label[:4]}_{sku}", type=kind):
            if decision and not who.strip():
                st.warning("Add your name first, so the decision can be traced to a person.")
                continue
            mc.save_review(sku, decision, who.strip(), fb, edits, one_pack=one_pack)
            st.session_state["mc_flash"] = (f"{sku}: " + ({"approved": "approved", "rejected": "rejected"}
                                            .get(decision, "edits saved, no decision")) +
                                            ". Recorded locally; it goes out in the hand-off sheet below.")
            st.rerun()


def page_curated_review():
    """Read, pick and approve the copy. No generation, no spend."""
    st.title("Review copy")
    kind = st.radio("Copy for", ["Single products", "Multipack families"], horizontal=True,
                    key="cr_kind", label_visibility="collapsed")
    if kind == "Multipack families":
        st.caption("Copy for every pack size of our multipack families: the same title pattern "
                   "for each pack (\"…, 3 Pack, 75 Folders\"), an Item Highlight and first bullet per "
                   "pack. Edit any pack, then approve or reject the family. Nothing is published.")
        _multipack_copy_review()
        st.divider()
        _curated_export_section()
        return
    st.caption(
        "Everything that has copy written for it, undecided first. For each "
        "product: three title candidates with their scores, the Item Highlights, "
        "the five bullets, the description, what the copy claims that the product "
        "data does not support, and the exact prompt it came from. Pick a "
        "candidate and approve or reject it. Nothing here generates anything, "
        "costs anything, or is published anywhere."
    )

    rows = _copy_review_rows()
    if not rows:
        st.info("No copy has been generated yet. Write some under "
                "**Listing content → Generate copy**.")
        return

    # Arrived from Generate copy's "Review these": just that run's products.
    only = st.session_state.get("cr_only")
    if only:
        keep = set(only)
        rows = [r for r in rows if r["sku"] in keep]
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.info(f"Showing only the {len(rows)} product(s) from your last Generate "
                f"copy run. Opening this page from the sidebar shows everything.")
        if c2.button("Show all products", key="cr_all", type="primary", width="stretch"):
            del st.session_state["cr_only"]
            st.rerun()

    products = load_all_products()
    # Copy written from a workbook keeps its product record beside the
    # sheet, not in product_data. Reading only product_data hid 30 of 53
    # products with copy here as "no product data on file" (2026-11-04).
    for r in rows:
        if r["sku"] not in products:
            staged = _sheet_product(r["sku"])
            if staged:
                products[r["sku"]] = staged
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    c1, c2, c3 = st.columns(3)
    c1.metric("Waiting on you", counts.get("undecided", 0))
    c2.metric("Approved", counts.get("approved", 0))
    c3.metric("Rejected", counts.get("rejected", 0))

    f1, f2 = st.columns([2, 3])
    want = f1.selectbox("Show", ["waiting on you", "everything", "approved",
                                 "rejected"], key="cr_status")
    search = f2.text_input("Search product, SKU or title", key="cr_search",
                           placeholder="scissors, 24380494, binder")

    shown = []
    for r in rows:
        if want == "waiting on you" and r["status"] != "undecided":
            continue
        if want in ("approved", "rejected") and r["status"] != want:
            continue
        title = (products.get(r["sku"], {}) or {}).get("title") or ""
        if search and search.lower() not in f"{r['sku']} {title}".lower():
            continue
        shown.append((r, title))

    st.caption(f"Showing {len(shown)} of {len(rows)}")
    for r, title in shown:
        data = products.get(r["sku"])
        if data is None:
            st.warning(f"**{r['sku']}** has copy but no product data on file, so "
                       f"its claims cannot be checked. Skipped.")
            continue
        badge = {"approved": "✅", "rejected": "❌"}.get(r["status"], "⏳")
        with st.expander(f"{badge} {title or r['sku']}  ·  {r['sku']}",
                         expanded=len(shown) == 1):
            _curated_review_for(r["sku"], data)

    st.divider()
    _curated_export_section()


def _goto(page: str) -> None:
    """Jump to another page by its internal name.

    Call sites pass stable internal names ("Review Images"), not the
    labels shown in the sidebar, so renaming a nav label never breaks a
    jump. _NAV resolves them; it is built at the bottom of this file,
    after every page function exists.

    Previously this set a pending key and reran, because the old nav was
    an st.radio and writing a widget's key after instantiation raises.
    st.navigation has a real API for this, so the workaround is gone.
    """
    target = _NAV.get(page)
    if target is None:          # a typo'd name must not strand the user
        st.warning(f"No page called {page!r}.")
        return
    st.switch_page(target)


def page_catalog() -> None:
    """The catalog, and any single product within it.

    Product used to be its own nav entry, which meant you could
    navigate to a screen that was meaningless until you typed something
    -- its empty state literally read "Enter a product, or click one
    from the Dashboard or Review", i.e. a reachable dead end. As a
    drill-down from the catalog it keeps its own lookup box and loses
    the dead end: type a product and you get that product, type nothing
    and you get all of them.
    """
    st.title("Catalog")

    products = load_all_products()
    typed = st.text_input(
        "Open one product — Northwind SKU / item number or Amazon ASIN",
        key="prod_typed", placeholder="24380494",
        on_change=_close_review_dialog,
        help="Works whether or not the product has been used here before.")
    ident = (typed or "").strip()

    if ident:
        hit = _curated_resolve(ident, products)
        if hit:
            if st.button("← All products", key="cat_back"):
                st.session_state["prod_typed"] = ""
                st.rerun()
            _render_product_detail(*hit)
            return
        why = _lookup_unavailable_reason(ident)
        st.warning((why or f"No product found for “{ident}”.")
                   + " Showing the whole catalog below.")

    _render_catalog_table()


REVIEWER_MODE_KEY = "reviewer_only_mode"

# Reviewer-only mode can also be switched on from OUTSIDE the app, which is
# what lets `build_reviewer_app.py` ship a package that starts in it rather
# than relying on the recipient finding a checkbox in a popover. The
# session_state key still wins once a human touches the checkbox.
_REVIEWER_DEFAULT = os.environ.get("REVIEWER_ONLY", "").strip().lower() in (
    "1", "true", "yes", "on")


_PACK_UNITS_RE = re.compile(r"(\d+)\s*pack", re.I)


def _expected_units(image_type: str | None) -> str:
    """The unit count a multipack image must show, from its own type.

    `multipack_3pack_clean` -> "3". Stated to the reviewer because the
    count is the single most common real defect on a pack shot, and the
    one thing they cannot work out from the picture alone.
    """
    m = _PACK_UNITS_RE.search(image_type or "")
    return m.group(1) if m else ""


def _specs_pipe(details: dict) -> str:
    """Specifications as "Label: value | Label: value" for the package.

    Pipe-joined rather than JSON so the same string is readable in the
    .xlsx column and parseable by the HTML page. Real fields only -- a
    product with nothing on file gets an empty string, never invented
    values.
    """
    out = []
    rd = details.get("real_dimensions") or {}
    order = ("length", "width", "height")
    parts = [f"{k.title()} {rd[k]}in" for k in order if rd.get(k)]
    parts += [f"{k.title()} {v}in" for k, v in rd.items() if k not in order]
    if parts:
        out.append("Dimensions: " + " x ".join(parts))
    for key, label in (("weight_lbs", "Weight"), ("color", "Color"),
                       ("brand", "Brand"), ("category", "Category"),
                       ("model_number", "Model"), ("item_number", "Item number")):
        if details.get(key):
            v = details[key]
            out.append(f"{label}: {v} lb" if key == "weight_lbs" else f"{label}: {v}")
    asins = details.get("amazon_asins") or []
    if asins:
        out.append("Amazon ASIN: " + ", ".join(map(str, asins)))
    return " | ".join(out)


def _bullets_pipe(details: dict, limit: int = 8) -> str:
    out = []
    for f in (details.get("features") or [])[:limit]:
        txt = f.get("text") if isinstance(f, dict) else f
        txt = re.sub(r"<[^>]+>", "", str(txt or "")).strip()
        if txt and not txt.lower().startswith("http"):
            out.append(txt[:220])
    return " | ".join(out)


def _specs_for_sheet(details: dict) -> str:
    """Specifications for the one "Specifications" column.

    Deliberately NOT `_specs_pipe`: that one repeats brand, category,
    model and item number, each of which now has its own column, so it
    would say everything twice. This carries the measurable facts --
    dimensions, weight, color.

    Falls back to the product bullets when a product has no measurements
    at all, which is not rare (48 of 142 products have no dimensions on
    file). The fallback is prefixed "Features:" so the cell still says
    what it is holding rather than quietly meaning two different things.
    """
    out = []
    rd = details.get("real_dimensions") or {}
    order = ("length", "width", "height")
    parts = [f"{k.title()} {rd[k]}in" for k in order if rd.get(k)]
    parts += [f"{k.title()} {v}in" for k, v in rd.items() if k not in order]
    if parts:
        out.append("Dimensions: " + " x ".join(parts))
    for key, label in (("weight_lbs", "Weight"), ("color", "Color"),
                       ("material", "Material"), ("pack_quantity", "Pack quantity")):
        if details.get(key):
            val = details[key]
            out.append(f"{label}: {val}" + (" lb" if key == "weight_lbs" else ""))
    if out:
        return " | ".join(out)
    bullets = _bullets_pipe(details, limit=4)
    return f"Features: {bullets}" if bullets else ""


def _product_facts(sku: str, products: dict) -> dict:
    """The product-level fields, resolved once, for BOTH outputs.

    The spreadsheet and the offline review page have to agree -- a
    reviewer reading one and typing into the other is exactly where a
    mismatch becomes a wrong decision -- so they read the same function
    rather than each assembling their own version.

    Filesystem only (`products` is load_all_products()), so this works
    with no VPN, which is the point of the whole offline path.
    """
    data = products.get(sku) or {}
    det = data.get("details", {}) or {}
    asins = det.get("amazon_asins") or []
    return {
        "title": data.get("title") or "",
        "sku": str(det.get("item_number") or sku),
        "asin": ";".join(asins) if isinstance(asins, list) else str(asins or ""),
        "model_number": str(det.get("model_number") or ""),
        "brand": det.get("brand") or "",
        "category": det.get("category") or "",
        "specs": _specs_for_sheet(det),
        "bullets": _bullets_pipe(det),
    }


def _stamp_fields(file_path: str) -> dict:
    """`stamp` + `prestamp_src` for a row whose sticker can be moved."""
    try:
        from pipeline.images import stamp_edit
        st_ = stamp_edit.row_payload(file_path)
        info = stamp_edit.stamp_info(file_path) if st_ else None
    except Exception:
        return {}
    if not st_ or not info:
        return {}
    return {"stamp": st_, "prestamp_src": info["prestamp"]}


def _package_rows(rows: list[dict], products: dict) -> list[dict]:
    """Turn Review's on-screen rows into package rows.

    Everything a reviewer needs is resolved HERE, where VPN and the
    catalog are available, and written into the package -- which is the
    whole point: the offline app does no lookups at all.
    """
    out = []
    for d in rows:
        r = d["_rec"]
        sku = d["_sku"]
        ar = r.ai_review or {}
        ok, reasons = _ai_verdict(ar) if ar else (None, [])
        # The SAME fields the spreadsheet uses, from the same function:
        # the page and the sheet travel in one zip, and a reviewer
        # reading one while typing into the other is exactly where a
        # mismatch turns into a wrong decision.
        f = _product_facts(sku, products)
        out.append({
            "key": r.file_path,
            "product": f["title"] or r.product_title or sku,
            "sku": f["sku"],
            "asin": f["asin"],
            "model_number": f["model_number"],
            "brand": f["brand"],
            "category": f["category"],
            "specs": f["specs"],
            "bullets": f["bullets"],
            "image_type": r.image_type,
            # Not an Excel column (Image type already says it), but the
            # offline page's own Lifestyle/Multipack filter reads it --
            # dropping it from here silently matched nothing.
            "workflow": "multipack" if _is_multipack_type(r.image_type) else "lifestyle",
            "expected_units": _expected_units(r.image_type),
            "status": r.status,
            "note": r.feedback or "",
            "ai_verdict": ("not checked" if not ar
                           else "failed" if (reasons or ok is False) else "passed"),
            "ai_reasons": "; ".join(reasons)[:400],
            "src": ROOT / r.file_path,
            "reference_src": _reference_path_for(sku, r, live=False) or _source_photo_for(sku),
            # "Move stamp": the sticker's design and position, plus the
            # same frame without it, so the page can redraw it where the
            # reviewer clicks. Absent for images with no sticker.
            **_stamp_fields(r.file_path),
            # Not shown anywhere: `review.set_feedback` is keyed by sku,
            # so writing a decision back from the in-app board needs it.
            # The zip's own builders ignore unknown keys.
            "_sku": sku,
        })
    return out


def _export_zip(rows: list[dict], products: dict, dest: Path) -> dict:
    """One zip holding the Excel and the full-scale images it points at.

    Images are streamed straight from `output/` into the archive rather
    than copied to a staging folder first -- a full pending export is
    ~1.5 GB, so a copy-then-zip would move it twice for nothing.

    Laid out so the spreadsheet works the moment it is unzipped: images
    land at `images/<sku>/<file>` and the Excel's own `Image path`
    column is rewritten to match, so a reader opens review.xlsx and the
    paths beside each row resolve next to it.
    """
    import zipfile
    # Written to a file on disk, not held in memory (2026-10-27). A 609-image
    # zip is ~700 MB; kept as bytes in session state, every rerun of the
    # Review page re-registered it with Streamlit's media store, and a
    # download that took longer than the next rerun found its file deleted
    # ("File wasn't available on site"). On disk it is built once and
    # stays put.
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    path_map: dict[str, str] = {}
    written: set[str] = set()
    rows = [d for d in rows if d["_rec"].status != "rejected"]
    packaged = _package_rows(rows, products)
    missing = 0

    # STORED, not deflated: the payload is PNG/JPEG, already compressed, so
    # deflate spent minutes of CPU on several hundred MB to save ~1%.
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for d in rows:
            rec = d["_rec"]
            src = ROOT / rec.file_path
            if not src.exists():
                missing += 1
                continue
            arc = review_package._rel_image_name(rec.file_path)
            path_map[rec.file_path] = arc
            if arc not in written:
                z.write(src, arc)
                written.add(arc)

        xl = _review_excel(rows, path_map=path_map)
        if xl:
            z.writestr("review.xlsx", xl)

        # Always shipped, all four parts. A Review.html sent once cannot
        # pick up a later spreadsheet -- a page opened from a file://
        # folder is blocked from reading its sibling files, which is why
        # its data is written into the page when it is built -- so the
        # page travels with the data it describes, every time.
        # The same builders the folder package used, minus its copy
        # step: the images are already in the archive above, so only
        # the rows' image paths need to agree with them.
        refs: dict[str, str] = {}
        for r in packaged:
            key = r.get("key") or ""
            r["image"] = path_map.get(key, "")
            ref = r.get("reference_src")
            sku = r.get("sku") or "misc"
            if ref and Path(ref).exists():
                # Keyed by the PHOTO, not the sku: two images of one
                # product can be built from different photos.
                rk = str(ref)
                if rk not in refs:
                    arc = f"images/_reference/{sku}_{Path(ref).stem}{Path(ref).suffix.lower()}"
                    if arc not in written:
                        z.write(ref, arc)
                        written.add(arc)
                    refs[rk] = arc
                r["reference"] = refs[rk]
            else:
                r["reference"] = ""
            pre = r.get("prestamp_src")
            if pre and Path(pre).exists() and r["image"]:
                arc = r["image"].rsplit(".", 1)[0] + "__prestamp.png"
                if arc not in written:
                    z.write(pre, arc)
                    written.add(arc)
                r["prestamp"] = arc
            else:
                r.pop("stamp", None)
        payload = [{k: v for k, v in r.items()
                    if k not in ("src", "reference_src", "prestamp_src")} for r in packaged]
        pid = f"{datetime.now():%Y%m%d_%H%M%S}"
        z.writestr("Review.html", review_package._html(
            payload, package_id=pid, title="Review"))
        z.writestr("INSTRUCTIONS.md", review_package._instructions(len(payload), pid))

    tmp.replace(dest)
    return {"images": len(path_map), "missing": missing}


def _send_to_reviewers_ui(rows: list[dict], products: dict) -> None:
    """Export a zip to send out, and take reviewers' decisions back in.

    This replaced a "build a folder under review_packages/" step. A zip
    is what actually gets sent, and writing a 1.5 GB folder into the
    project first was a staging area nobody wanted.

    The import half is deliberately kept: without it a reviewer's CSV
    has nowhere to go, and the round trip is the point of sending
    anything at all.
    """
    with st.expander("Send to reviewers / bring decisions back"):
        # Rejected images never go out (asked for 2026-10-23): they are
        # already decided, and sending them asks a reviewer to look at
        # pictures we have thrown away. Filtered here, before the count,
        # the size and the zip, so all three describe the same set.
        n_all = len(rows)
        rows = [d for d in rows if d["_rec"].status != "rejected"]
        if n_all != len(rows):
            st.caption(f"Leaving out **{n_all - len(rows)}** rejected image(s).")
        total_mb = 0.0
        for d in rows:
            f = ROOT / d["_rec"].file_path
            if f.exists():
                total_mb += f.stat().st_size / 1e6
        st.caption(
            f"**{len(rows)}** images — exactly the rows the filters above are "
            f"showing — at roughly **{total_mb:,.0f} MB** of full-scale "
            f"originals. Images are already-compressed PNG/JPEG, so the zip "
            f"will be about that size: narrow the filters to send a batch "
            f"that can actually be delivered."
        )
        if total_mb > 400:
            st.warning(
                f"At ~{total_mb:,.0f} MB this is too big for email and awkward "
                f"even for SharePoint. Filter down — by Batch run, Image type "
                f"or Status — and send it in slices."
            )

        st.caption(
            "The zip holds **review.xlsx**, the full-scale **images**, "
            "**Review.html** (the page reviewers judge in, and set status and "
            "notes in) and **INSTRUCTIONS.md** — all four, every time. The "
            "page carries its data inside itself, because a page opened from "
            "a file:// folder is blocked from reading its sibling files, so a "
            "copy sent earlier could never pick up a newer spreadsheet."
        )

        if st.button("Build the zip", key="pk_zip", disabled=not rows, type="primary"):
            # The name is fixed HERE, once. It used to be computed on every
            # rerun from the current minute, so a download clicked after the
            # minute changed asked for a file Streamlit had already replaced.
            dest = REVIEW_ZIP_DIR / f"review_{datetime.now():%Y%m%d_%H%M%S}.zip"
            with st.spinner(f"Packing {len(rows)} images…"):
                try:
                    info = _export_zip(rows, products, dest)
                except Exception as e:
                    st.error(f"Could not build the zip: {e}")
                else:
                    st.session_state["pk_zip_path"] = str(dest)
                    st.session_state["pk_zip_info"] = info

        zpath = Path(st.session_state.get("pk_zip_path") or "")
        if zpath.name and zpath.exists():
            info = st.session_state.get("pk_zip_info", {})
            st.success(
                f"Packed **{info.get('images', 0)}** images"
                + (f" ({info['missing']} were missing from disk)"
                   if info.get("missing") else "")
                + f" — {zpath.stat().st_size / 1e6:,.0f} MB. Saved to `{zpath}`, "
                  "so it can be uploaded straight from there."
            )
            dl, rv = st.columns([1, 1])
            with dl:
                # on_click="ignore": clicking must not rerun the page. A rerun
                # mid-download is what deleted the file under the browser.
                with open(zpath, "rb") as fh:
                    st.download_button(
                        "⬇ Download the zip", fh, file_name=zpath.name,
                        mime="application/zip", key="pk_zip_dl",
                        on_click="ignore")
            with rv:
                if sys.platform == "darwin" and st.button(
                        "Show in Finder", key="pk_zip_reveal"):
                    subprocess.run(["open", "-R", str(zpath)], check=False)

        st.divider()
        st.markdown("**Bring reviewer decisions back**")
        st.caption(
            "Either the **CSV** Review.html downloads, or the **review.xlsx** "
            "from the zip with its Status / Reviewer notes columns filled in — "
            "both work, and several files merge."
        )
        ups = st.file_uploader("Decisions to import", type=["csv", "xlsx"],
                               accept_multiple_files=True, key="pk_results",
                               help="One file per reviewer is fine — they merge, "
                                    "last file winning per image.")
        if ups and st.button("Import these decisions", key="pk_import"):
            merged: dict[str, dict] = {}
            for up in ups:
                for res in review_package.read_results(up.getvalue()):
                    merged[res["key"]] = res        # last file wins per image
            if not merged:
                st.warning("No usable rows found. Expected the CSV Review.html downloads, "
                           "or review.xlsx with a Status filled in.")
            else:
                r = review_package.apply_results(list(merged.values()), review_mod=review)
                # Through rq_flash: st.success() right before st.rerun()
                # never renders, so the import used to finish in silence.
                msg = f"Applied {len(r['applied'])} decision(s)."
                if r.get("moved"):
                    msg += f" Redrew {len(r['moved'])} moved sticker(s)."
                if r["conflict"]:
                    msg += (f" {len(r['conflict'])} already had a different decision "
                            f"here and were left alone.")
                if r["unknown"]:
                    msg += f" {len(r['unknown'])} row(s) did not match any image."
                st.session_state["rq_flash"] = msg
                st.rerun()


def _decisions_csv(rows: list[dict]) -> bytes:
    """The reviewer's own decisions, in the shape `apply_results` reads.

    Deliberately exactly four columns -- key, status, note, reviewer --
    because `review_package.read_results` already parses that and
    `apply_results` already merges it with real conflict detection
    (applied / conflict / unchanged / unknown). Reusing that path means a
    reviewer running this app locally comes back through the same tested
    merge as one using the offline HTML page, rather than a second
    import route that would have to learn the same lessons again.

    NOT the Excel report: that one carries product details for reading
    and has 17 columns. This is the machine-readable round trip, and the
    `key` is the record's own relative file_path, which is what
    `apply_results` matches on.
    """
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["key", "status", "note", "reviewer",
                "stamp_x", "stamp_y", "stamp_size"])
    who = str(st.session_state.get("rq_reviewer_name", "") or "").strip()
    from pipeline.images import stamp_edit
    for d in rows:
        rec = d["_rec"]
        # A sticker moved in this copy travels back too; it is redrawn
        # from the unstamped frame on import, never trusted as pixels.
        info = stamp_edit.stamp_info(rec.file_path)
        mv = (info or {}).get("manual") or {}
        w.writerow([rec.file_path, rec.status, rec.feedback or "", who,
                    mv.get("cx", ""), mv.get("cy", ""), mv.get("diam", "")])
    # utf-8-sig: Excel mangles plain UTF-8 on open, and read_results
    # already strips the BOM.
    return buf.getvalue().encode("utf-8-sig")


def _review_excel(rows: list[dict], *, path_map: dict | None = None) -> bytes | None:
    """The rows currently on screen, as one .xlsx report.

    COLUMNS, and why these. The set was specified; two were added to it
    because without them the sheet cannot do its job:

      * **Image type** -- a product has six images (and a multipack
        several pack sizes), so without it every row of a product is
        indistinguishable from the others. It is also what the old
        "Image" column held, which is what the question about that
        column was really asking.
      * **Image path** -- the sheet is about a picture; with no path it
        cannot point at one. Relative, so it resolves wherever the
        reader has the files, and rewritten by `path_map` for the zip.

    DROPPED, and why: Workflow (lifestyle vs multipack is derivable from
    Image type, so it said the same thing twice), Run / Generated / Made
    by (batch id, timestamp and generator are our plumbing, not a
    reviewer's business -- and the image path's filename still carries a
    timestamp, so two attempts of the same type stay distinguishable),
    and Dimensions, folded into Specifications as asked.

    Review.html is still the better place to decide -- it shows the
    picture, the reference photo and a magnifier. But this sheet carries
    Status and Reviewer notes, so people DO fill it in, and "bring
    decisions back" accepts it as well as the page's CSV.
    """
    try:
        import pandas as pd
    except Exception:
        return None

    products = load_all_products()
    _cache: dict[str, dict] = {}

    def facts(sku: str) -> dict:
        if sku not in _cache:
            _cache[sku] = _product_facts(sku, products)
        return _cache[sku]

    out = []
    for d in rows:
        r = d["_rec"]
        sku = d.get("_sku", "")
        ar = r.ai_review or {}
        ok, reasons = _ai_verdict(ar) if ar else (None, [])
        f = facts(sku)
        out.append({
            "Product title": f["title"] or d.get("Product", "") or sku,
            "SKU": f["sku"],
            "ASIN": f["asin"],
            "Model number": f["model_number"],
            "Brand": f["brand"],
            "Category": f["category"],
            "Specifications": f["specs"],
            "Image type": r.image_type,
            "Status": r.status,
            "Reviewer notes": r.feedback or "",
            "AI check": ("not checked" if not ar
                         else "failed" if (reasons or ok is False) else "passed"),
            "AI validation reason": "; ".join(reasons)[:500],
            "Image path": (path_map or {}).get(r.file_path, r.file_path),
            # Who decided, and which record this row IS. Both exist so an
            # EDITED copy of this sheet can be sent back and imported --
            # the sheet carries Status and Reviewer notes, so it reads as
            # editable whatever the intended route is, and a sheet you can
            # fill in but not return is a trap. `key` is the record's own
            # path, hidden below because it is plumbing, not something to
            # read or type into.
            "Reviewer": "",
            "key": r.file_path,
        })
    df = pd.DataFrame(out)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="Review")
        ws = w.sheets["Review"]
        for i, col in enumerate(df.columns, start=1):
            letter = ws.cell(row=1, column=i).column_letter
            if col == "key":
                ws.column_dimensions[letter].hidden = True
                continue
            longest = int(df[col].astype(str).str.len().max() or 12)
            ws.column_dimensions[letter].width = min(60, max(12, longest + 2))
    return buf.getvalue()


def _reviewer_mode() -> bool:
    """Reviewer-only mode: judge images, change nothing else.

    Built for reviewers who have **no VPN** and should not spend money.
    It is not cosmetic tidying -- it removes the three controls that are
    the only things in Review which either reach the network or bill an
    account:

      * Redo          -- resolves the product (ProductHub, needs VPN) AND
                         spends real OpenAI/Anthropic credit.
      * Curation      -- writes product_data, and resolves live to create
                         an entry for a product that has none.
      * Cut-out verdict -- resolves the product to re-render a cut-out.

    The reference photo stays, because comparing against it is most of
    the job -- but in this mode it is found on the filesystem only
    (`_source_photo_for`), never resolved live, so it cannot hang or
    fail when ProductHub is unreachable.

    Approve, Reject, feedback, search, filters, the AI verdict and the
    Excel export all keep working: none of them touch the network.
    """
    return bool(st.session_state.get(REVIEWER_MODE_KEY, _REVIEWER_DEFAULT))


def _is_multipack_type(image_type: str | None) -> bool:
    """Is this record a pack shot rather than one of the six per-product
    lifestyle images?

    Decided on the image_type, not the review key: only 18 records sit
    under a `multipack__*` key (the old bundle_* ones), while **1,125**
    pack shots are filed under an ordinary product key with types like
    `multipack_2pack_clean` / `multipack_10pack_sticker`. Measured
    2026-10-06. No lifestyle type contains "pack", so the test is safe.
    """
    return "pack" in (image_type or "").lower()


def _ready_slots() -> dict[str, list[tuple[str, list]]]:
    """Empty image slots that ALREADY have a candidate waiting.

    {sku: [(slot_stem, [pending records]), ...]}

    This is the unit of work that actually finishes a product, and it is
    not the unit the flat Review queue uses. Measured 2026-10-06: 3,099
    records generated, 15 approved, 7 of 143 products complete -- while
    450 empty slots across 96 products already had a candidate sitting in
    the queue. The queue is ordered by arrival, so working it fills slots
    in essentially random order across products and nothing ever reads as
    finished. Grouping the same records by product turns ~1,038
    undifferentiated rows into ~96 bounded, completable tasks.
    """
    out: dict[str, list[tuple[str, list]]] = {}
    for sku, records in review.load_all_records().items():
        pending_by_type: dict[str, list] = {}
        for r in records:
            if r.status == "pending":
                pending_by_type.setdefault(r.image_type, []).append(r)
        if not pending_by_type:
            continue
        slots = []
        for stem, _label in LIFESTYLE_SLOTS:
            if find_output_image(sku, stem):
                continue                      # already chosen; not a decision
            cands = pending_by_type.get(_SLOT_TYPE.get(stem, ""), [])
            if cands:
                slots.append((stem, cands))
        if slots:
            out[sku] = slots
    return out



def page_home() -> None:
    """What needs a person, rather than what exists.

    The Dashboard answers "what has been made"; nothing answered "what
    do I do now". Measured on 2026-10-02: 3,099 review records, 15
    approved, and not one listing-copy candidate ever picked -- so the
    constraint on this pipeline is decision throughput, not generation,
    and the landing screen should open on the decisions.
    """
    st.title("To do")

    all_records = review.load_all_records()
    flat = [r for recs in all_records.values() for r in recs]
    pending = [r for r in flat if r.status == "pending"]

    def _failed(r) -> bool:
        """The SAME verdict Review shows, via the same function.

        A first version read `ai_review["passed"]`, a field that does
        not exist -- so this screen reported 0 failures while Review's
        own table showed plenty. Sharing `_ai_verdict` means the
        headline number here cannot drift from the queue it links to.
        """
        ar = r.ai_review or {}
        if not ar:
            return False
        ok, reasons = _ai_verdict(ar)
        return bool(reasons) or ok is False

    failed = [r for r in pending if _failed(r)]
    unchecked = [r for r in pending if not (r.ai_review or {})]

    caches = sorted(Path("curated_listings/llm_cache").glob("*.json")) \
        if Path("curated_listings/llm_cache").exists() else []
    from pipeline.copy import copy_sheet
    unpicked = []
    for f in caches:
        d = copy_sheet.load_copy(f.stem)  # candidates from file + decision overlay
        if d and d.get("candidates") and "selected_candidate_index" not in d:
            unpicked.append(f.stem)

    if not pending and not unpicked:
        st.success("Nothing is waiting. Everything generated has been decided on.")
        return

    _ready = _ready_slots()
    _ready_slot_count = sum(len(v) for v in _ready.values())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Slots ready to fill", _ready_slot_count,
              help="Empty image slots that already have a candidate waiting. "
                   "One decision each.")
    c2.metric("Failed the check", len(failed), help="Flagged by the automatic "
              "check — most likely to be genuinely wrong.")
    c3.metric("Waiting for a yes/no", len(pending))
    c4.metric("Copy with no pick", len(unpicked))

    st.divider()

    # Listed first deliberately. Measured 2026-10-06: 3,099 images
    # generated, 15 approved, 7 of 143 products finished -- while 450
    # empty slots already had a candidate waiting. Generation is not the
    # bottleneck; choosing is, and choosing per product is what actually
    # finishes one.
    if _ready_slot_count:
        with st.container(border=True):
            st.markdown(
                f"**{_ready_slot_count} slot(s) across {len(_ready)} product(s) "
                "are one decision from done.**")
            st.caption("Each empty slot already has a candidate. This is the "
                       "fastest way to finish a product, rather than working a "
                       "flat queue in arrival order.")
            if st.button("Fill these slots", key="home_go_fill", type="primary"):
                # Set before the jump: the radio is created in the run that
                # _goto triggers, and writing a widget's key after it has
                # been instantiated raises.
                st.session_state["rq_imgtype"] = "All lifestyle"
                st.session_state["rq_status"] = "pending"
                _goto("Review Images")

    if failed:
        with st.container(border=True):
            st.markdown(f"**{len(failed)} image(s) failed the automatic check** — "
                        "grouped by cause, because they cluster hard.")
            counts = collections.Counter()
            for r in failed:
                for t in _ai_reason_tags(r.ai_review or {}):
                    counts[t] += 1
            for tag, n in counts.most_common():
                c1, c2 = st.columns([3, 1])
                c1.write(f"**{n}** · {tag}")
                if c2.button("Review these", key=f"home_go_{tag.replace(' ', '_')}"):
                    st.session_state["rq_ai"] = "failed the check"
                    st.session_state["rq_status"] = "pending"
                    st.session_state["rq_reason"] = tag
                    _goto("Review Images")
            st.caption(
                "Judging one cause at a time beats going image by image — and some "
                "causes are a model limit rather than a bad roll. **Printed text** is "
                "the big one: every model tried here garbles small brand text, so "
                "that bucket is mostly about deciding whether the image is still "
                "usable, not about re-rolling it. A pass is not a quality rating "
                "either; the check is weakest on exactly that fine print.")
            if st.button("Review all failures", key="home_go_failed"):
                st.session_state["rq_ai"] = "failed the check"
                st.session_state["rq_status"] = "pending"
                st.session_state["rq_reason"] = "any"
                _goto("Review Images")

    if unchecked:
        with st.container(border=True):
            st.markdown(f"**{len(unchecked)} image(s) have never been checked or judged.**")
            if st.button("Open the queue", key="home_go_pending"):
                st.session_state["rq_status"] = "pending"
                _goto("Review Images")

    if unpicked:
        with st.container(border=True):
            st.markdown(f"**{len(unpicked)} product(s) have title/bullet candidates "
                        "nobody has chosen from.**")
            st.caption("Generated copy is not finished copy — a candidate has to be "
                       "picked before it means anything.")
            st.code(", ".join(unpicked[:12]) + ("  …" if len(unpicked) > 12 else ""))
            if st.button("Open Listing Content", key="home_go_copy"):
                _goto("Listing Content")

    st.caption("This screen is about decisions. **Catalog** shows coverage — "
               "what exists and what is still missing per product.")


# ---------------------------------------------------------------------------
# Data discrepancies: where our record, the live Amazon listing and the
# photo disagree (discrepancy_report.py). From the 2026-11-02 meeting with
# the content lead: flag conflicts for a person to resolve rather than letting the
# copy generator quietly pick a side. This is CONTENT accuracy -- the
# multipack listing checks (variations on the PDP, pack names, unit price)
# are a separate piece of work.
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _discrepancy_rows(stamp: tuple) -> tuple[list, list]:
    from pipeline.alerts import discrepancy_report as dr
    return dr.build(photo_cache_only=True)


def _discrepancy_stamp() -> tuple:
    """Changes whenever an input changes, so the cached build refreshes:
    product data, live listings and the photo-check cache."""
    from pipeline.alerts import discrepancy_report as dr
    out = []
    from pipeline.providers import amazon_snapshot
    snap = amazon_snapshot.latest()
    out.append((str(snap), snap.stat().st_mtime) if snap else ("", 0))
    for d in (dr.PRODUCT_DIR, dr.CACHE_DIR):
        try:
            out.append((len(list(d.iterdir())), max((f.stat().st_mtime for f in d.iterdir()), default=0)))
        except FileNotFoundError:
            out.append((0, 0))
    return tuple(out)


def page_discrepancies():
    from pipeline.alerts import discrepancy_report as dr
    st.title("Data discrepancies", help=(
        "Our product record, the live Amazon listing and the product photo, "
        "compared. Rule checks (handedness, color, pack count, brand, model "
        "number) are free and exact about WHAT disagrees. Photo findings come "
        "from an AI reading the picture, so check those by eye. Each finding has a "
        "suggested action (free rules: ProductHub is the record, so our agreeing sources win; "
        "printed text on the packaging beats a title). The decision is still the reviewer's."))
    msg = st.session_state.pop("dq_flash", None)
    if msg:
        st.success(msg)
    rows, checked = _discrepancy_rows(_discrepancy_stamp())
    dec = dr.load_decisions()

    unchecked = [c["sku"] for c in checked
                 if c["photo_found"] == "yes" and c["photo_checked"] != "yes"]
    decided = sum(1 for r in rows if dec.get(r["id"], {}).get("decision"))
    st.caption(f"{len(rows):,} discrepancies on {len({r['sku'] for r in rows}):,} products · "
               f"{decided:,} decided" + (f" · {len(unchecked)} photos not checked yet" if unchecked else ""))
    c = st.columns([3, 2, 1.4, 1.4])
    q = c[0].text_input("Search", placeholder="Search SKU, item number, ASIN or product",
                        key="dq_q", label_visibility="collapsed")
    attrs = sorted({r["attribute"] for r in rows})
    attr = c[1].selectbox("Attribute", ["any"] + attrs, key="dq_attr", label_visibility="collapsed",
                          format_func=lambda x: "Any attribute" if x == "any" else x)
    todo = c[2].checkbox("Not decided only", True, key="dq_todo")
    low = c[3].checkbox("Include low priority", False, key="dq_low")
    prio = ["high", "medium", "low"] if low else ["high", "medium"]
    found, state = "any", ("not decided" if todo else "any")

    ql = q.strip().lower()
    view = [r for r in rows
            if r.get("priority") in prio
            and (attr == "any" or r["attribute"] == attr)
            and (found == "any" or r["found_by"] == found)
            and (state == "any"
                 or (state == "decided") == bool(dec.get(r["id"], {}).get("decision")))
            and (not ql or ql in " ".join(str(r.get(k, "")) for k in
                                          ("sku", "item_number", "asin", "product")).lower())]

    if not view:
        st.info("Nothing matches those filters.")
    else:
        table = [{"Priority": r["priority"], "SKU": r["sku"], "Attribute": r["attribute"],
                  "Product": r["product"], "Suggested": r.get("suggested_decision", ""),
                  "Decision": dec.get(r["id"], {}).get("decision", "")} for r in view]
        st.markdown(f"**Discrepancies** · {len(view):,} · click one to review it")
        pick = st.dataframe(table, hide_index=True, on_select="rerun",
                            selection_mode="single-row", key="dq_table",
                            column_config={"Attribute": st.column_config.TextColumn(
                                               width=_text_px(r["attribute"] for r in view)),
                                           "Product": st.column_config.TextColumn(width="large")})
        sel = getattr(getattr(pick, "selection", None), "rows", None)
        if sel is None and isinstance(pick, dict):
            sel = (pick.get("selection") or {}).get("rows")
        if sel:
            _discrepancy_detail(view[sel[0]], dec.get(view[sel[0]]["id"], {}))

    st.divider()
    b = st.columns([2, 2, 3])
    with b[0]:
        path = dr.OUT_DIR / f"discrepancies_{datetime.now():%Y%m%d}.xlsx"
        if st.button("Build the spreadsheet", key="dq_xlsx",
                     help="Every finding with a photo thumbnail and the decisions made here."):
            dr.write_xlsx(rows, checked, path, decisions=dr.load_decisions())
            st.session_state["dq_xlsx_path"] = str(path)
        got = st.session_state.get("dq_xlsx_path")
        if got and Path(got).exists():
            st.download_button("Download it", Path(got).read_bytes(), file_name=Path(got).name,
                               key="dq_dl", on_click="ignore")
    with b[1]:
        if unchecked:
            cost = len(unchecked) * 0.02
            if not os.environ.get("ANTHROPIC_API_KEY"):
                st.caption("Photo check needs ANTHROPIC_API_KEY.")
            elif st.button(f"Check {len(unchecked)} photo(s) (about ${cost:.2f})", key="dq_run",
                           help="Runs in the background. Findings appear here as each "
                                "product finishes; refresh the page to see them."):
                log = dr.OUT_DIR / "photo_check.log"
                dr.OUT_DIR.mkdir(parents=True, exist_ok=True)
                subprocess.Popen(
                    [sys.executable, "-m", "pipeline.alerts.discrepancy_report", "--image",
                     "--skus", ",".join(unchecked)],
                    cwd=str(ROOT), stdout=open(log, "w"), stderr=subprocess.STDOUT,
                    start_new_session=True)
                st.session_state["dq_flash"] = (f"Checking {len(unchecked)} photo(s) in the "
                                                f"background. Refresh in a few minutes.")
                st.rerun()
        else:
            st.caption("Every product photo has been checked.")
    with b[2]:
        from pipeline.providers import amazon_snapshot
        snap = amazon_snapshot.latest()
        pulled = amazon_snapshot.load().get("pulled", "") if snap else ""
        st.caption("Amazon's side is its own catalog record and our listing's errors, "
                   "read from Snowflake (no Keepa). "
                   + (f"Pulled {pulled}." if pulled else "Not pulled yet."))
        if st.button("Refresh Amazon data from Snowflake", key="dq_amz",
                     help="About a minute, in the background. A browser window opens "
                          "for the Snowflake sign-in if the saved one has expired."):
            dr.OUT_DIR.mkdir(parents=True, exist_ok=True)
            subprocess.Popen([sys.executable, "-m", "pipeline.providers.amazon_snapshot"], cwd=str(ROOT),
                             stdout=open(dr.OUT_DIR / "amazon_snapshot.log", "w"),
                             stderr=subprocess.STDOUT, start_new_session=True)
            st.session_state["dq_flash"] = ("Refreshing Amazon data in the background. "
                                            "Reload this page in a minute or two.")
            st.rerun()


def _discrepancy_detail(r: dict, saved: dict) -> None:
    from pipeline.alerts import discrepancy_report as dr
    st.subheader(f"{r['product'] or r['sku']}")
    st.caption(f"SKU {r['sku']} · Item {r['item_number']} · ASIN {r['asin'] or '—'} · "
               f"{r['found_by']} · {r['priority']} priority")
    left, right = st.columns([1, 2])
    with left:
        if r.get("photo") and Path(r["photo"]).exists():
            st.image(r["photo"], width="stretch")
        else:
            st.caption("No photo on file.")
    with right:
        st.markdown(f"**{r['attribute']}** — {r['note']}")
        for k, v in r["values"].items():
            st.markdown(f"- **{k}:** {v}")
        if r.get("suggested_action"):
            st.info(f"**Suggested: {r.get('suggested_decision', '')}.** {r['suggested_action']}")
        rid = r["id"]
        cur = saved.get("decision", "") or r.get("suggested_decision", "")
        decision = st.selectbox("Decision", dr.DECISIONS,
                                index=dr.DECISIONS.index(cur) if cur in dr.DECISIONS else 0,
                                format_func=lambda x: x or "— choose —", key=f"dq_d_{rid}")
        correct = st.text_input("Correct value", saved.get("correct_value", ""),
                                key=f"dq_c_{rid}")
        notes = st.text_area("Notes", saved.get("notes", ""), key=f"dq_n_{rid}", height=80)
        if saved.get("reviewer"):
            st.caption(f"Last saved by {saved['reviewer']} at {saved.get('at', '')}")
        elif r.get("suggested_decision"):
            st.caption("The decision starts at the suggestion; nothing is recorded until you Save.")
        if st.button("Save", type="primary", key=f"dq_s_{rid}"):
            reviewer = (str(st.session_state.get("rq_reviewer_name", "") or "").strip()
                        or os.environ.get("USER", ""))
            dr.save_decision(rid, decision, correct, notes, reviewer, r)
            st.session_state["dq_flash"] = f"Saved: {r['sku']} · {r['attribute']}."
            st.rerun()


@st.cache_data(show_spinner=False)
def _multipack_data(stamp: str):
    from pipeline.alerts import multipack_listings as ml
    return ml.load(Path(stamp)) if stamp else None


def page_multipack_listings():
    from pipeline.alerts import multipack_listings as ml
    st.title("Multipack listings", help=(
        "Our virtual multipack families on Amazon (parents with seller SKU "
        "VIRTUALSKUSET_..._PARENT), checked for the reasons a pack goes "
        "missing from the selector or shows no price per unit. Read from "
        "Snowflake's daily listing and catalog reports. This finds the DATA "
        "problems behind those symptoms; it can't see the live page, so a "
        "listing whose data is all correct and still doesn't show needs Amazon."))
    msg = st.session_state.pop("mpl_flash", None)
    if msg:
        st.success(msg)
    pull = ml.latest_pull()
    data = _multipack_data(str(pull) if pull else "")
    if data is None:
        st.info("No data yet. Refresh from Snowflake below (about 5 minutes; a "
                "browser window opens for the Snowflake sign-in).")
        _multipack_refresh_button(ml)
        return

    with st.expander("Check only these ASINs (optional)"):
        st.caption("Paste ASINs, or upload a list (one per line or a column named ASIN). "
                   "Their whole families are checked, and any ASIN that is in no "
                   "multipack family is reported as not attached.")
        txt = st.text_area("ASINs", key="mpl_asins", height=80)
        up = st.file_uploader("Or a file", type=["txt", "csv", "xlsx"], key="mpl_up")
    only = re.findall(r"\bB0[A-Z0-9]{8}\b", (txt or "").upper())
    if up is not None:
        raw = up.getvalue()
        if up.name.lower().endswith(".xlsx"):
            import pandas as pd
            df = pd.read_excel(io.BytesIO(raw), dtype=str)
            raw = " ".join(df.fillna("").astype(str).values.ravel()).encode()
        only += re.findall(r"\bB0[A-Z0-9]{8}\b", raw.decode("utf-8", "ignore").upper())
    findings, checked = ml.build(data, sorted(set(only)) or None)
    dec = ml.load_decisions()

    decided = sum(1 for f in findings if dec.get(f["id"], {}).get("decision"))
    st.caption(f"Pulled {data.get('pulled', '?')} · {len(checked):,} multipack ASINs checked · "
               f"{len({f['asin'] or f['skus'] for f in findings}):,} with a problem · {decided:,} decided")
    c = st.columns([3, 2, 1.4, 1.4])
    q = c[0].text_input("Search", placeholder="Search ASIN, seller SKU, parent or product",
                        key="mpl_q", label_visibility="collapsed")
    chk = c[1].selectbox("Check", ["any"] + list(ml.PRIORITY), key="mpl_chk", label_visibility="collapsed",
                         format_func=lambda x: "Any problem" if x == "any" else x)
    todo = c[2].checkbox("Not decided only", True, key="mpl_todo")
    low = c[3].checkbox("Include low priority", False, key="mpl_low")
    prio = ["high", "medium", "low"] if low else ["high", "medium"]
    state = "not decided" if todo else "any"
    ql = q.strip().lower()
    view = [f for f in findings
            if f["priority"] in prio and (chk == "any" or f["check"] == chk)
            and (state == "any"
                 or (state == "decided") == bool(dec.get(f["id"], {}).get("decision")))
            and (not ql or ql in " ".join(f[k] for k in
                                          ("asin", "skus", "parent", "title", "parent_title")).lower())]
    if not view:
        st.info("Nothing matches those filters.")
    else:
        table = [{"Priority": f["priority"], "Problem": f["check"], "ASIN": f["asin"],
                  "Seller SKU": f["skus"], "Product": f["title"] or f["parent_title"],
                  "Decision": dec.get(f["id"], {}).get("decision", "")} for f in view]
        st.markdown(f"**Problems** · {len(view):,} · click one to review it")
        pick = st.dataframe(table, hide_index=True, on_select="rerun",
                            selection_mode="single-row", key="mpl_table",
                            column_config={"Problem": st.column_config.TextColumn(
                                               width=_text_px(f["check"] for f in view)),
                                           "Product": st.column_config.TextColumn(width="large")})
        sel = getattr(getattr(pick, "selection", None), "rows", None)
        if sel is None and isinstance(pick, dict):
            sel = (pick.get("selection") or {}).get("rows")
        if sel:
            _multipack_detail(view[sel[0]], dec.get(view[sel[0]]["id"], {}), data)

    st.divider()
    b = st.columns([2, 2, 3])
    with b[0]:
        path = ml.OUT_DIR / f"multipack_listings_{datetime.now():%Y%m%d}.xlsx"
        if st.button("Build the spreadsheet", key="mpl_xlsx",
                     help="Every finding, with the decisions made here."):
            ml.OUT_DIR.mkdir(parents=True, exist_ok=True)
            ml.write_xlsx(findings, checked, path, ml.load_decisions(), data.get("pulled", ""))
            st.session_state["mpl_xlsx_path"] = str(path)
        got = st.session_state.get("mpl_xlsx_path")
        if got and Path(got).exists():
            st.download_button("Download it", Path(got).read_bytes(), file_name=Path(got).name,
                               key="mpl_dl", on_click="ignore")
    with b[1]:
        _multipack_refresh_button(ml)


def _multipack_refresh_button(ml) -> None:
    if st.button("Refresh from Snowflake", key="mpl_pull",
                 help="Runs in the background, about 5 minutes. A browser window "
                      "opens for the Snowflake sign-in if the saved one has expired."):
        ml.OUT_DIR.mkdir(parents=True, exist_ok=True)
        log = ml.OUT_DIR / "multipack_pull.log"
        subprocess.Popen([sys.executable, "-m", "pipeline.alerts.multipack_listings", "--pull"],
                         cwd=str(ROOT), stdout=open(log, "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
        st.session_state["mpl_flash"] = ("Refreshing from Snowflake in the background. "
                                         "Reload this page in about 5 minutes.")
        st.rerun()


def _multipack_detail(f: dict, saved: dict, data: dict) -> None:
    from pipeline.alerts import multipack_listings as ml
    st.subheader(f["title"] or f["parent_title"] or f["asin"] or f["skus"])
    st.caption(f"ASIN {f['asin'] or '—'} · seller SKU {f['skus'] or '—'} · "
               f"{f['check']} · {f['priority']} priority")
    st.markdown(f["detail"])
    if f["parent"]:
        st.markdown(f"**Family:** {f['parent_title'] or ''} (parent {f['parent']}, "
                    f"theme {f['theme'] or '—'})")
        sib = [r for r in data["listings"] if f["parent"] in ml._rel(r.get("rel"))["parents"]
               or r["asin"] == f["asin"]]
        st.dataframe([{"ASIN": r["asin"], "Seller SKU": r.get("skus"),
                       "Option": r.get("style_name") or r.get("size_name")
                       or ml._n(r.get("number_of_items")),
                       "Status": r.get("status"), "Price": r.get("price"),
                       "Unit count": ml._n(r.get("unit_count")),
                       "Unit type": r.get("unit_type") or "",
                       "Package qty": ml._n(r.get("package_qty"))} for r in sib],
                     hide_index=True)
    if f["asin"]:
        st.markdown(f"[Open on Amazon](https://www.amazon.com/dp/{f['asin']})")
    rid = f["id"]
    cur = saved.get("decision", "")
    decision = st.selectbox("Decision", ml.DECISIONS,
                            index=ml.DECISIONS.index(cur) if cur in ml.DECISIONS else 0,
                            format_func=lambda x: x or "— choose —", key=f"mpl_d_{rid}")
    notes = st.text_area("Notes", saved.get("notes", ""), key=f"mpl_n_{rid}", height=80)
    if saved.get("by"):
        st.caption(f"Last saved by {saved['by']} at {saved.get('at', '')}")
    if st.button("Save", type="primary", key=f"mpl_s_{rid}"):
        by = (str(st.session_state.get("rq_reviewer_name", "") or "").strip()
              or os.environ.get("USER", ""))
        ml.save_decision(rid, decision, notes, by)
        st.session_state["mpl_flash"] = f"Saved: {f['asin'] or f['skus']} · {f['check']}."
        st.rerun()


_ALERT_FIX_HELP = {
    "images": "Opens the product's images here: review what we have, or make a compliant main image.",
    "copy": "Opens the product's copy on Review copy, where Edit the copy checks the limits as you type.",
    "data": "Opens the product's conflicts on Data discrepancies, and its copy.",
    "variation": "Opens the family on Multipack listings and its pack copy.",
    "price": "Opens the price benchmark with this SKU filled in.",
}


def _jump(page: str, **state) -> None:
    """Set the target page's filters, then go there. Set before the jump: the widgets are
    created in the run the switch triggers."""
    for k, v in state.items():
        st.session_state[k] = v
    _goto(page)


@st.fragment(run_every=15)
def _alert_benchmark(item: str, own_brand: bool) -> None:
    """The SKU's latest benchmark on the alert card, or a button that runs one here. Re-checks every
    15 s, so a run started from the card shows its result without reloading the page."""
    from pipeline.pricing import price_benchmark as pb
    running = next((r for r in _bench_runs()[:10] if _bench_state(r) == "running"
                    and (r / "skus.csv").exists() and (r / "skus.csv").read_text().split() == ["SKU", item]), None)
    found = pb.latest_for(item)
    if found:
        st.markdown("- " + _md(pb.card_line(found, own_brand)))
    if running:
        st.info(f"Benchmarking {item}, started {json.loads((running / 'meta.json').read_text())['started'][11:]}. "
                "It takes a few minutes; the result appears here when it's done.")
        return
    if st.button("Benchmark it again" if found else "Benchmark its price", key=f"la_bench_{item}",
                 help="Runs the price benchmark for this SKU in the background (a few minutes, some Keepa "
                      "tokens, 1 to 2 cents of Claude). The result shows here and on Pricing > Price benchmark."):
        newrun = BENCH_RUNS / datetime.now().strftime("%Y%m%d_%H%M%S")
        newrun.mkdir(parents=True, exist_ok=True)
        (newrun / "skus.csv").write_text(f"SKU\n{item}")
        _bench_launch(newrun, f"alert {item}", [str(newrun / "skus.csv"), "--target", "8"],
                      {"skus": 1, "kind": "sku list", "target": 8, "search": True})
        st.info(f"Benchmarking {item}, started just now. It takes a few minutes; the result appears here "
                "when it's done.")


def _alert_fix_panel(a: dict, la) -> None:
    """One alert: what Amazon said, what to do, and buttons to the page that fixes it."""
    code, what, who = la.action(a)
    area = la.fix_area(a)
    item, asin, ssku = la.item_number(a), a.get("asin") or "", a["sku"]
    products = load_all_products()
    key = _match_sku_in_local_data(item, products) if item else None
    with st.container(border=True):
        accts = a.get("accounts") or []
        st.markdown(f"**{a['label']}** · {ssku}" + (f" · item {item}" if item and item != ssku else "")
                    + (f" · {asin}" if asin else "")
                    + (f" · {'account' if len(accts) == 1 else 'accounts'} {', '.join(accts)}" if accts else ""))
        if a.get("product"):
            st.caption(a["product"])
        what, facts = la.brief(a, photo_shown=area == "images")
        st.caption(("ProductHub: " if a["kind"] == "listing_failed" else "Amazon: ") + _md(la._amazon_says(a["detail"])))
        st.info(f"**What to do:** {_md(what)}")
        for line in facts:
            st.markdown("- " + _md(line))
        if area == "price" and item:
            _alert_benchmark(item, bool(a.get("own_brand")))
        if area == "images":
            pics = st.columns(4)
            if a.get("main_image"):
                pics[0].image(a["main_image"], width=200, caption="Amazon's main image now")
            else:
                pics[0].caption("Amazon shows no main image for it.")
            small = lambda u: u.split("?")[0] + "?wid=400&hei=400&fmt=jpeg"
            if a.get("producthub_main"):
                pics[1].image(small(a["producthub_main"]), width=200, caption="ProductHub's main image for Amazon")
            for j, u in enumerate((a.get("producthub_more") or [])[:2]):
                pics[2 + j].image(small(u), width=200, caption=f"ProductHub, image {j + 2}")
            ours = find_output_image(key, "1_hero_unopened") if key else None
            if ours and not a.get("producthub_main"):
                pics[1].image(str(ours), width=200, caption="Our product photo (hero)")
        b = st.columns(4)
        i = 0

        def btn(label, page, help_=None, **state):
            nonlocal i
            if b[i % 4].button(label, key=f"la_fix_{i}", help=help_ or _ALERT_FIX_HELP.get(area),
                               use_container_width=True):
                _jump(page, **state)
            i += 1

        if area == "images" and item:
            btn("Open the product", "Catalog", prod_typed=item)
            if key:
                btn("Review its images", "Review Images", rq_search=key, rq_status="all")
            btn("Make new images", "Generate Images", g_typed=item)
        elif area == "copy" and item:
            if key:
                btn("Edit its copy", "Review Copy", cr_kind="Single products", cr_search=key,
                    cr_status="everything")
            btn("Write new copy", "Listing Content", cc_src="SKUs or ASINs I type", cc_typed=item)
        elif area == "data":
            rows, _ = _discrepancy_rows(_discrepancy_stamp())
            ids = {x.lower() for x in (asin, item) if x}
            hit = next((x for x in ids if any(x in " ".join(str(r.get(k, "")) for k in
                       ("sku", "item_number", "asin")).lower() for r in rows)), None)
            if hit:
                btn("See its discrepancies", "Data discrepancies", dq_q=hit,
                    dq_low=True, dq_attr="any", dq_todo=False)
            else:
                st.caption("No finding for it on Data discrepancies yet (the report covers the "
                           "products we have on file).")
            if key:
                btn("Edit its copy", "Review Copy", cr_kind="Single products", cr_search=key,
                    cr_status="everything")
        elif area == "variation":
            if asin:  # the page reports an ASIN in no multipack family as "not attached"
                btn("Check its family", "Multipack listings", mpl_asins=asin, mpl_q="",
                    mpl_low=True, mpl_chk="any", mpl_todo=False)
            from pipeline.copy import multipack_copy as mc
            fam = next((r for r in mc.load_all() if any(x and x in " ".join(
                [r["sku"]] + [c.get("asin", "") for c in r["packs"].values()])
                for x in (asin, item))), None)
            if fam:
                btn("Edit the pack copy", "Review Copy", cr_kind="Multipack families",
                    mc_search=fam["sku"], mc_status="everything")
        elif area == "price" and item:
            pass   # the benchmark has its own block above the buttons (_alert_benchmark)
        b[i % 4].link_button("Seller Central", "https://sellercentral.amazon.com/myinventory/inventory"
                             f"?searchField=all&searchTerm={ssku}", use_container_width=True,
                             help="Manage All Inventory, searched for this seller SKU. Switch Seller Central to "
                                  + (f"the {', '.join(a.get('accounts') or [])} account" if a.get("accounts")
                                     else "the right account") + " first, or the search finds nothing.")
        i += 1
        if asin:
            b[i % 4].link_button("Amazon page", f"https://www.amazon.com/dp/{asin}",
                                 use_container_width=True)
        if area in ("images", "copy") and not item:
            st.caption("No Northwind item number for this seller SKU, so it can't be opened here.")


def _md(t: str) -> str:
    """Text for st.markdown/st.info: a pair of $ signs would otherwise render as a math formula."""
    return str(t).replace("$", "\\$")


def _text_px(texts) -> int:
    """A column width in pixels that fits the longest text (about 8 px a character at the table's font)."""
    return min(560, max([len(str(t)) for t in texts] + [10]) * 8 + 24)


def page_listing_alerts():
    from pipeline.alerts import listing_alerts as la
    st.title("Listing alerts", help=(
        "What changed on our Amazon listings, from the daily listing and "
        "suppressed-listing reports already in Snowflake. Amazon's daily status "
        "flickers, so a change only counts when a listing was steady for "
        f"{la.WINDOW - la.HOLD} loads and then changed on the last {la.HOLD}. "
        "Listings that flicker every day are not alerted. This stands in for "
        "Amazon's push notifications until those are set up."))
    msg = st.session_state.pop("la_flash", None)
    if msg:
        st.success(msg)
    path = la.latest()
    if path is None:
        st.info("No alerts yet. Check now below (about a minute; a browser window "
                "opens for the Snowflake sign-in).")
        _listing_alerts_run_button(la)
        return
    res = json.loads(path.read_text())
    alerts = res["alerts"]
    if res.get("short_load"):
        st.warning("Today's load came in short, so listings missing from it are counted "
                   "but not listed one by one.")
    c = st.columns([2, 3, 1.3])
    teams = ["Content", "Pricing", "Not listed", "All"]
    tkey = {"Content": "content", "Pricing": "pricing", "Not listed": "listing"}
    n_team = {t: len(la.merge_same_asin([a for a in alerts if t == "All" or la.team(a) == tkey[t]]))
              for t in teams}
    team = c[0].segmented_control("Alerts", teams, default="Content",
                                  format_func=lambda t: f"{t} ({n_team[t]:,})",
                                  key="la_team", label_visibility="collapsed",
                                  help="Content: images, copy, attributes, variations. Pricing: prices, "
                                       "Buy Box and offers (the same split as the two spreadsheets). "
                                       "Not listed: ProductHub tried to list it on Amazon and couldn't "
                                       "(its Listing Fail tab), or the offer never attached to an ASIN "
                                       "(from its Live listing issues tab). Amazon's listing report has "
                                       "neither.") or "All"
    q = c[1].text_input("Search", placeholder="Search seller SKU, ASIN or product", key="la_q",
                        label_visibility="collapsed")
    has_brand = any("own_brand" in a for a in alerts)
    own_only = c[2].checkbox("Own brand only", has_brand, key="la_own", disabled=not has_brand,
                             help="Off shows national brands too.")
    kinds = [v[1] for v in la.KINDS.values()]
    alerts = la.merge_same_asin([a for a in alerts if team == "All" or la.team(a) == tkey[team]])
    own_n = sum(1 for a in alerts if a.get("own_brand"))
    high_own = sum(1 for a in alerts if a["priority"] == "high" and a.get("own_brand"))
    st.caption(f"Load of {res['today']} · {len(alerts):,} {'' if team == 'All' else team.lower() + ' '}alerts, "
               f"{own_n:,} own brand · {high_own} high priority own brand")
    if team in ("Not listed", "All") and la.listing_fail_note(res):
        st.caption(la.listing_fail_note(res))
    ql = q.strip().lower()
    view = [a for a in alerts if a["label"] in kinds and (not own_only or a.get("own_brand"))
            and (not ql or ql in f"{a['sku']} {a['asin']} {a['product']} {a.get('brand', '')}".lower())]
    if view:
        rank = {"high": 0, "medium": 1, "low": 2}
        view.sort(key=lambda a: (rank[a["priority"]], not a.get("own_brand"), a["kind"],
                                 la.action(a)[0], a["sku"]))
        groups = la.action_groups({"alerts": view})
        st.markdown("**Problems** · click one to see its listings")
        gsel = st.dataframe(
            [{"Priority": r["priority"], "Act or monitor": r["stage"],
              "Problem": la.short_problem(r["code"], r["label"]), "Listings": r["n"],
              "Own brand": r["own"],
              "All with this issue, week ago → now": la.trend_text(res, r["code"]) if r["stage"] == "Monitor" else ""}
             for r in groups],
            hide_index=True, on_select="rerun", selection_mode="single-row", key="la_groups",
            column_config={"Problem": st.column_config.TextColumn(width=_text_px(
                la.short_problem(r["code"], r["label"]) for r in groups))})
        rows_sel = gsel.selection.rows if gsel else []
        if rows_sel and rows_sel[0] < len(groups):
            g = groups[rows_sel[0]]
            view = [a for a in view if (a["priority"], a["label"], la.action(a)[0])
                    == (g["priority"], g["label"], g["code"])]
            st.info(f"**{la.short_problem(g['code'], g['label'])[:1].upper()}{la.short_problem(g['code'], g['label'])[1:]}**"
                    f" · {g['n']} listings\n\n**What to do:** {_md(g['action'])}"
                    + (f"\n\n**Monitor:** tickets are usually already open for these (or it waits on Amazon or the "
                       f"brand). Listings with this issue a week ago → now: {la.trend_text(res, g['code']) or 'not known'}."
                       if g["stage"] == "Monitor" else ""))
            st.caption("Click the row again to clear.")
        st.markdown(f"**Listings** · {len(view)} · click one to fix it")
        lsel = st.dataframe(
            [{"Priority": a["priority"], "Problem": la.short_problem(la.action(a)[0], a["label"]),
              "Seller SKU": a["sku"] + (f" +{len(a['offers']) - 1}" if len(a.get("offers") or []) > 1 else ""),
              "Account": ", ".join(a.get("accounts") or []), "ASIN": a["asin"], "Brand": a.get("brand", ""),
              "Product": a["product"]} for a in view],
            hide_index=True, on_select="rerun", selection_mode="single-row", key="la_table",
            column_config={"Problem": st.column_config.TextColumn(width=_text_px(
                               la.short_problem(la.action(a)[0], a["label"]) for a in view)),
                           "Product": st.column_config.TextColumn(width="large")})
        picked = lsel.selection.rows if lsel else []
        if picked and picked[0] < len(view):
            _alert_fix_panel(view[picked[0]], la)
    else:
        st.info("Nothing matches those filters.")
    st.divider()
    b = st.columns(3)
    for col, (label, f) in zip(b, (("Content spreadsheet", path.with_suffix(".xlsx")),
                                   ("Pricing spreadsheet", path.with_name(path.stem + "_pricing.xlsx")))):
        if f.exists():
            col.download_button(label, f.read_bytes(), file_name=f.name, key=f"la_dl_{f.stem}",
                                on_click="ignore")
    with b[2]:
        _listing_alerts_run_button(la)


def _listing_alerts_run_button(la) -> None:
    if st.button("Check now", key="la_run",
                 help="Reads the latest daily loads from Snowflake, about a minute."):
        la.OUT_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.Popen([sys.executable, "-m", "pipeline.alerts.listing_alerts"], cwd=str(ROOT),
                         stdout=open(la.OUT_DIR / "listing_alerts.log", "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)
        st.session_state["la_flash"] = ("Checking in the background. Reload this page in "
                                        "a minute or two.")
        st.rerun()


BENCH_RUNS = ROOT / "reports" / "_benchmark" / "runs"


def _bench_runs() -> list[Path]:
    try:
        return sorted((r for r in BENCH_RUNS.iterdir() if (r / "meta.json").exists()), reverse=True)
    except Exception:
        return []


def _bench_state(run: Path) -> str:
    """running / done / failed, from the pid and the output the run writes last."""
    meta = json.loads((run / "meta.json").read_text())
    if Path(meta["out"]).exists():
        return "done"
    try:
        if _pid_alive(int((run / "pid").read_text())):
            return "running"
    except Exception:
        pass
    return "failed"


@st.cache_data(ttl=60, show_spinner=False)
def _bench_tokens() -> int | None:
    from pipeline.pricing import price_benchmark as pb
    batch_runner._load_env()
    return pb.keepa_tokens()


def page_price_benchmark():
    from pipeline.pricing import price_benchmark as pb
    st.title("Price benchmark", help=(
        "Amazon price benchmark for the pricing team. For each Northwind SKU it finds "
        "attribute-matched Amazon competitors (from an existing match file if you give "
        "one, the Bungee and DataWeave price feeds, and a Keepa search), compares price "
        "per unit, and suggests a price range that never goes below our cost floor. "
        "Northwind price, PO cost and product facts come from ProductHub (VPN); product cost and "
        "cost to serve from the marketplace cost table, and feeds and our listings, from "
        "Snowflake (a browser window opens for the sign-in)."))
    msg = st.session_state.pop("pb_flash", None)
    if msg:
        st.success(msg)

    st.subheader("1. Choose SKUs")
    up = st.file_uploader("Excel or CSV with a column of Northwind SKUs", type=["xlsx", "xls", "csv"],
                          key="pb_file", help=(
                              "The column whose header says SKU is used (else the first column). "
                              "An optional column whose header says ASIN or competitor adds "
                              "competitors you already know. The existing match file (tab 'in') "
                              "works too: its matches are kept."))
    typed = st.text_area("Or type SKUs, one per line or comma-separated", key="pb_typed", height=80)
    inp, src = None, None
    if up is not None:
        tmp = BENCH_RUNS / "_upload"
        tmp.mkdir(parents=True, exist_ok=True)
        src = tmp / up.name
        src.write_bytes(up.getvalue())
        try:
            inp = pb.read_input(str(src))
        except Exception as e:
            st.error(f"Couldn't read that file: {e}")
    elif typed.strip():
        skus = list(dict.fromkeys(s for s in re.split(r"[\s,;]+", typed.strip())
                                  if re.fullmatch(r"[0-9A-Za-z]{3,20}", s)))
        inp = {"kind": "sku list", "skus": skus, "pairs": [], "matches": []}
    if inp is not None:
        if inp["kind"] == "match file":
            st.caption(f"Existing match file: **{len(inp['skus'])} SKUs**, "
                       f"{len(inp['matches'])} matches kept as a starting point.")
        else:
            col = f" from column '{inp['sku_column']}'" if inp.get("sku_column") else ""
            extra = (f", plus {len(inp['pairs'])} competitor ASINs from column "
                     f"'{inp['asin_column']}'" if inp["pairs"] else "")
            st.caption(f"**{len(inp['skus'])} SKU{'' if len(inp['skus']) == 1 else 's'}**{col}{extra}.")

    st.subheader("2. Start")
    default_name = (Path(up.name).stem if up is not None else "typed SKUs")[:60]
    with st.expander("Options"):
        c = st.columns([2, 2, 3])
        target = c[0].number_input("Competitors to look for per SKU", 3, 15, pb.TARGET, key="pb_target")
        search = c[1].checkbox("Search Amazon (Keepa) for more", True, key="pb_search",
                               help="Off: only the match file, your ASINs and the Bungee/DataWeave feeds.")
        name = c[2].text_input("Name in the file name", default_name, key=f"pb_name_{default_name}")
    st.caption(f"{int(target)} competitors per SKU, Keepa search {'on' if search else 'off'}, "
               f"file named '{name}'. Change these under Options.")
    busy = any(_bench_state(r) == "running" for r in _bench_runs()[:5])
    if inp is not None and inp["skus"]:
        est = pb.estimate_tokens(inp["skus"], int(target) if search else 0)
        left = _bench_tokens()
        wait = max(0, est - (left or 0)) / 15 / 60
        st.caption(f"About **{est:,} Keepa tokens**"
                   + (f"; {left:,} available now" if left is not None else "")
                   + (f", so about **{wait:.1f} hours** waiting on the refill (15 a minute)."
                      if wait >= 0.1 else ", so no waiting.")
                   + " Claude scoring costs roughly 1 to 2 cents a SKU.")
    if busy:
        st.caption("A benchmark is running; start the next one when it finishes.")
    if st.button("Start the benchmark", type="primary", key="pb_go",
                 disabled=busy or inp is None or not inp["skus"]):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run = BENCH_RUNS / stamp
        run.mkdir(parents=True, exist_ok=True)
        if src is not None:
            infile = run / src.name
            shutil.copy(src, infile)
        else:
            infile = run / "skus.csv"
            infile.write_text("SKU\n" + "\n".join(inp["skus"]))
        safe = re.sub(r'[\\/:*?"<>|]+', " ", name).strip() or "benchmark"
        args = [str(infile), "--target", str(int(target))] + ([] if search else ["--no-search"])
        _bench_launch(run, safe, args, {"skus": len(inp["skus"]), "kind": inp["kind"],
                                        "target": int(target), "search": search})
        st.session_state["pb_flash"] = ("Started. It runs in the background, so you can leave "
                                        "this page; progress shows below.")
        st.rerun()

    st.subheader("3. Runs")
    _bench_run_list()
    with st.expander("Bring back a reviewed workbook"):
        _bench_import_review(pb, busy)

    with st.expander("Matching rules: what must match for a competitor to count"):
        _bench_rules_editor(pb)


def _bench_launch(run: Path, name: str, args: list, meta: dict) -> None:
    """Start price_benchmark.py in the background for one run folder."""
    out = run / f"Amazon price benchmark - {name} - {datetime.now():%Y%m%d}.xlsx"
    (run / "meta.json").write_text(json.dumps({
        "name": name, "out": str(out), "started": datetime.now().isoformat(timespec="minutes"), **meta}))
    log = open(run / "log.txt", "w")
    proc = subprocess.Popen([sys.executable, "-u", "-m", "pipeline.pricing.price_benchmark", *args, "--name", name,
                             "--out", str(out)], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    (run / "pid").write_text(str(proc.pid))


def _bench_import_review(pb, busy: bool) -> None:
    """The team's Yes/No calls come back in their copy of the workbook: saved per SKU and
    competitor, kept for every later run, and given to the matcher as examples."""
    calls = pb.load_calls()
    n = sum(len(v) for v in calls.values())
    st.caption("Upload the workbook after the team has filled in 'Use as benchmark?'. Each Yes or No "
               "is kept for that SKU and competitor in every later run, and the No's with their "
               "reasons teach the matcher what not to match. "
               + (f"Saved so far: **{n} calls** on {len(calls)} SKUs." if n else "No calls saved yet."))
    up = st.file_uploader("Reviewed workbook", type=["xlsx"], key="pb_review_up")
    gathered = [r for r in _bench_runs() if _bench_state(r) == "done"
                and Path(json.loads((r / "meta.json").read_text())["out"]).with_suffix(".gathered.json").exists()]
    rebuild = None
    if gathered:
        meta = json.loads((gathered[0] / "meta.json").read_text())
        rebuild = st.checkbox(f"Then rewrite the latest run ({meta['name']}, {meta['started'].replace('T', ' ')}) "
                              "with these calls. Nothing is fetched, so it takes seconds and no Keepa "
                              "tokens.", True, key="pb_review_rebuild")
    if st.button("Save the team's calls", key="pb_review_go", disabled=up is None or busy):
        tmp = BENCH_RUNS / "_upload"
        tmp.mkdir(parents=True, exist_ok=True)
        src = tmp / up.name
        src.write_bytes(up.getvalue())
        try:
            got = pb.import_reviewed(str(src))
        except Exception as e:
            st.error(f"Couldn't read that workbook: {e}")
            return
        msg = (f"Saved {got['yes']} Yes and {got['no']} No"
               + (f", cleared {got['cleared']}" if got["cleared"] else "") + ".")
        if rebuild:
            meta = json.loads((gathered[0] / "meta.json").read_text())
            g = Path(meta["out"]).with_suffix(".gathered.json")
            run = BENCH_RUNS / datetime.now().strftime("%Y%m%d_%H%M%S")
            run.mkdir(parents=True, exist_ok=True)
            _bench_launch(run, f"{meta['name']} with team calls", [str(g), "--rebuild"],
                          {"skus": meta["skus"], "kind": "rebuild", "target": meta.get("target"),
                           "search": False})
            msg += " Rewriting the latest run with them; it shows below."
        st.session_state["pb_flash"] = msg
        st.rerun()


@st.fragment(run_every=10)
def _bench_run_list() -> None:
    runs = _bench_runs()
    if not runs:
        st.caption("No runs yet.")
        return
    for i, run in enumerate(runs[:10]):
        meta = json.loads((run / "meta.json").read_text())
        state = _bench_state(run)
        label = {"running": "Running", "done": "Done", "failed": "Stopped"}[state]
        with st.expander(f"{meta['name']} · {meta['skus']} SKUs · {meta['started'].replace('T', ' ')}"
                         f" · {label}", expanded=i == 0):
            logf = run / "log.txt"
            lines = [l for l in (logf.read_text(errors="ignore").splitlines() if logf.exists() else [])
                     if l.strip() and "warn" not in l.lower() and "Going to open" not in l]
            if state != "done":
                st.code("\n".join(lines[-8:]) or "Starting...", language=None)
                if state == "failed":
                    st.caption("It stopped before writing the Excel. The last lines above say why.")
                continue
            out = Path(meta["out"])
            st.download_button("Download the Excel", out.read_bytes(), file_name=out.name,
                               key=f"pb_dl_{run.name}", on_click="ignore", type="primary")
            res = out.with_suffix(".json")
            if res.exists():
                s = json.loads(res.read_text())["summary"]
                st.dataframe([{
                    "SKU": x["sku"], "Product": x["title"], "Northwind price": x["s_price"],
                    "Usable competitors": x["n_good"],
                    "Northwind vs median": f"{x['gap']:+.0f}%" if x["gap"] is not None else "",
                    "Median-based price": round(x["bench"], 2) if x["bench"] else None,
                } for x in s], hide_index=True,
                    column_config={"Product": st.column_config.TextColumn(width="large"),
                                   "Northwind price": st.column_config.NumberColumn(format="$%.2f"),
                                   "Median-based price": st.column_config.NumberColumn(format="$%.2f")})
                st.caption("The suggested range, cost floor and margins are in the Excel, where the "
                           "fee and margin inputs can be changed.")


def _bench_rules_editor(pb) -> None:
    lib = pb.load_rules()
    if not lib:
        st.caption("No rules yet; a run seeds them from the match file and drafts the rest.")
        return
    st.caption("What must match for a competitor to count, per product class. Classes from the "
               "existing match file use its rules; others are drafted by Claude and worth a check. "
               "Saving a change re-scores that class on the next run.")
    order = sorted(lib, key=lambda k: (lib[k].get("source") != "drafted by Claude", k.lower()))
    cls = st.selectbox("Class", order, key="pb_rules_cls",
                       format_func=lambda k: f"{k}  ({lib[k].get('source', '')})")
    rows = [{"Attribute": a, "Rank (5 = must match)": int(v.get("rank") or 0),
             "Exact value needed": v.get("threshold") == "=="}
            for a, v in sorted(lib[cls]["rules"].items(), key=lambda kv: -(kv[1].get("rank") or 0))]
    edited = st.data_editor(rows, num_rows="dynamic", hide_index=True, key=f"pb_rules_{cls}",
                            column_config={"Rank (5 = must match)": st.column_config.NumberColumn(
                                min_value=0, max_value=5, step=1)})
    if st.button("Save these rules", key=f"pb_rules_save_{cls}"):
        rules = {r["Attribute"].strip(): {"rank": int(r["Rank (5 = must match)"] or 0),
                                          "threshold": "==" if r["Exact value needed"] else "None"}
                 for r in edited if (r.get("Attribute") or "").strip()}
        lib = pb.load_rules()
        lib[cls] = {"rules": rules, "source": "edited",
                    "updated": datetime.now().date().isoformat()}
        pb.save_rules(lib)
        st.session_state["pb_flash"] = f"Saved the rules for {cls}. The next run re-scores it."
        st.rerun()



# Grouped sidebar navigation. Streamlit 1.50's st.navigation takes a
# {section: [pages]} mapping, so sub-menus are native -- no CSS against a
# guessed DOM, which this file has been burned by before.
#
# Still NOT st.tabs: tabs execute every page body on every rerun, which
# cost two real things -- a modal opened from Review reappeared on top of
# other pages (its body ran there too), and every click anywhere paid
# 1.12s to rebuild every page. One page per run is the point.
#
# The structure groups by ARTIFACT (images / copy) rather than by
# activity, because the old flat list mixed three axes at once --
# activity (generate/review), artifact (images/content) and scope (one
# product / whole catalog) -- which is what made six entries feel
# arbitrary.
#
# Deliberately NOT split: listing copy has no separate Review page.
# Measured 2026-10-02 -- 3,099 image records against 10 products with
# copy, and not one copy candidate ever picked. Generating copy and
# choosing it happen in one sitting on one screen, so a queue there
# would serve a backlog that does not exist.
_page_todo = st.Page(page_home, title="To do", url_path="to-do", default=True)
_page_catalog = st.Page(page_catalog, title="Catalog", url_path="catalog")
_page_generate = st.Page(page_generate, title="Generate", url_path="generate-images")
_page_review = st.Page(page_review_queue, title="Review", url_path="review-images")
_page_copy = st.Page(page_curated_content, title="Generate copy", url_path="generate-copy")
_page_copy_review = st.Page(page_curated_review, title="Review copy", url_path="review-copy")
_page_discrepancies = st.Page(page_discrepancies, title="Data discrepancies",
                              url_path="data-discrepancies")
_page_listing_alerts = st.Page(page_listing_alerts, title="Listing alerts",
                               url_path="listing-alerts")
_page_multipack_listings = st.Page(page_multipack_listings, title="Multipack listings",
                                   url_path="multipack-listings")
_page_price_benchmark = st.Page(page_price_benchmark, title="Price benchmark",
                               url_path="price-benchmark")

# Internal name -> page, for _goto. The names are the STABLE ones call
# sites already use, so renaming a sidebar label cannot break a jump.
_NAV = {
    "To do": _page_todo,
    "Catalog": _page_catalog,
    "Generate Images": _page_generate,
    "Review Images": _page_review,
    "Listing Content": _page_copy,
    "Review Copy": _page_copy_review,
    "Data discrepancies": _page_discrepancies,
    "Multipack listings": _page_multipack_listings,
    "Listing alerts": _page_listing_alerts,
    "Price benchmark": _page_price_benchmark,
}

def _signed_in_user() -> str:
    """The SSO-signed-in user for this session, or "" when identity isn't
    configured (local dev / the offline reviewer package). Resolved once per
    session from the request header (datastore.sso_user). Behind corporate
    sign-in this is authoritative: every decision is stamped with it no
    matter what a "Your name" field says (see datastore.current_actor)."""
    if "signed_in_user" not in st.session_state:
        try:
            from pipeline.data import datastore
            st.session_state["signed_in_user"] = datastore.sso_user() or ""
        except Exception:
            st.session_state["signed_in_user"] = ""
    return st.session_state["signed_in_user"]


# Guarded so this module can be imported without running the app, which
# is what lets each page be tested on its own: AppTest.switch_page only
# accepts FILE paths, so it cannot drive callable-based st.navigation
# pages, and the nav renders as a block rather than a widget. Streamlit
# executes the entrypoint with __name__ == "__main__", so this runs
# normally under `streamlit run` -- verified, not assumed.
if __name__ == "__main__":
    _reset_stale_session()    # drop UI state left over from a pre-restart session
    _render_system_status()   # top line, beside Streamlit's own Deploy control

    # Resolve the signed-in user once per session. Behind SSO it prefills the
    # reviewer-name fields and the datastore stamps every decision with it.
    _user = _signed_in_user()
    if _user:
        st.session_state.setdefault("rq_reviewer_name", _user)

    if _reviewer_mode():
        # Review is the ONLY page a reviewer gets. Generate spends real
        # money; To do, Catalog and Titles & copy all resolve products
        # live, which needs VPN they do not have. Hiding them is a safety
        # property, not tidying -- there is nothing here they could click
        # that would cost anything or fail for want of a network.
        _current = st.navigation([_page_review])
        with st.sidebar:
            st.divider()
            if _user:
                st.caption(f"Signed in as **{_user}** — stamped on every decision.")
            st.caption("Reviewer mode. Everything you need is in this folder — "
                       "no VPN, no logins, and nothing here spends money.")
    else:
        _current = st.navigation({
            "Overview": [_page_todo, _page_catalog],
            "Images": [_page_generate, _page_review],
            "Listing content": [_page_copy, _page_copy_review, _page_discrepancies,
                                _page_multipack_listings, _page_listing_alerts],
            "Pricing": [_page_price_benchmark],
        })
        with st.sidebar:
            st.divider()
            if _user:
                st.caption(f"Signed in as **{_user}** — stamped on every decision.")
            st.caption("Images and listing copy for Amazon marketplace listings — "
                       "generated here, or as prompts to run elsewhere and bring back.")
    # "Review these" narrows Review copy to one run's products for THAT
    # visit only. Kept in session state, it stuck: every later visit from
    # the sidebar showed the same one SKU (2026-11-06). Any other page
    # clears it, except the Generate copy run that is about to jump.
    if (_current is not _page_copy_review and getattr(_current, "title", "") != "Review copy"
            and not st.session_state.get("cc_go_review")):
        st.session_state.pop("cr_only", None)
    _current.run()
