"""The offline Review page, rendered INSIDE the Streamlit app.

Why a custom component rather than CSS over Streamlit's own widgets:
the ask was for the app's Review section to look exactly like
`Review.html` -- "frames, fonts, colors, divs". Streamlit cannot
actually produce that markup. Its selectbox is a BaseWeb widget, not a
`<select>`; its buttons take one accent color, not a green and a red;
its layout primitives are not `main{grid-template-columns:minmax(0,1fr)
340px}`. Restyling gets close and then stops, and calling the result
"exactly like" would be overclaiming.

So this renders the REAL page. Not a copy of it -- the HTML, CSS and JS
are taken from `review_package._HTML` at build time by targeted
substitution, so the offline package and the in-app view cannot drift
apart. Three things are changed and nothing else:

  1. ROWS arrive from Streamlit's own render event instead of being
     baked into a `<script type="application/json">` block, because the
     in-app list changes with the filters.
  2. Every save also posts the whole decision state back to Python, so
     a decision made here reaches `review.py` instead of only this
     browser's localStorage. The CSV button is left in place -- it is
     still the save for anyone running the offline copy.
  3. The page reports its own height, so Streamlit's iframe does not
     clip it.

Images are HARDLINKED into the component's static directory. The three
obvious alternatives are all wrong: a relative path out of the served
root is rejected by the static handler, a symlink that escapes it is
rejected the same way, and copying is ~1.5 GB for a full queue. A
hardlink is the same inode -- no copy, no disk, and the path resolves
inside root.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import streamlit.components.v1 as components

from pipeline.paths import REPO_ROOT
from pipeline.review import review_package
from pipeline.shared.lens import LENS_CSS, LENS_JS

ROOT = REPO_ROOT
_DIR = ROOT / ".review_component"
_IMG = _DIR / "images"

_COMPONENT = None


# ----------------------------------------------------------------- page

def _page_html() -> str:
    """`review_package._HTML`, with the three changes above and nothing else."""
    s = review_package._HTML

    # 1. Rows come from the render event, so both must be reassignable.
    s = s.replace(
        "const ROWS = JSON.parse(document.getElementById('data').textContent);",
        "let ROWS = [];")
    s = s.replace('const PID  = "__PID__";', 'let PID  = "inapp";')
    s = s.replace('<script id="data" type="application/json">__DATA__</script>', "")
    s = s.replace("<title>__TITLE__</title>", "<title>Review</title>")
    # The id was added later for CFG.heading, so the old
    # `<h1>__TITLE__</h1>` match had quietly become a no-op and the raw
    # placeholder was sitting in the served page -- invisible only
    # because the heading is hidden in-app.
    s = s.replace('<h1 id="hdg">__TITLE__</h1>', '<h1 id="hdg">Review</h1>')
    s = s.replace("__LENS_CSS__", LENS_CSS).replace("__LENS_JS__", LENS_JS)

    # 2+3. The shim. Appended, so the page above is untouched.
    return s + _SHIM


_SHIM = r"""
<script>
/* Streamlit's component protocol, spoken directly: the alternative is
   `streamlit-component-lib`, which needs a node build step this project
   has no reason to take on. The three message types are read straight
   out of the shipped frontend bundle, not guessed. */
const _send = (type, data) =>
  window.parent.postMessage(Object.assign({isStreamlitMessage: true, type}, data), "*");

let _h = 0;
function _reportHeight(){
  /* Deliberately NOT documentElement.scrollHeight, and not body's
     either. Both are floored at the VIEWPORT height -- and inside this
     iframe the viewport IS whatever height we last asked Streamlit
     for. Measuring them makes the frame a ratchet: it grows for a tall
     image and can never shrink again for a short one, leaving a blank
     band below the page. body's own border box is content-driven
     (margin:0, height auto), so it reports what is actually there. */
  const h = Math.ceil(document.body.getBoundingClientRect().height);
  if (h > 0 && Math.abs(h - _h) > 2) { _h = h; _send("streamlit:setFrameHeight", {height: h}); }
}
setInterval(_reportHeight, 250);

/* Re-measure the moment a different row is drawn, so the frame resizes
   with the click rather than up to 250ms later. The interval stays --
   images finish loading after render() returns and change the height
   again. */
const _origRender = render;
render = function(){ _origRender(); _reportHeight(); };

/* Remember which image is on screen, and come back to it. A Streamlit
   rerun can REMOUNT this iframe -- measured in Chrome: saving a moved
   sticker with the reference photo beside it reloaded the frame, which
   reset to image 1, so the image just edited vanished and the strip lost
   its place. In memory for an ordinary render event, localStorage for a
   remount. The index is the fallback for when the remembered row has
   just LEFT the list (a decision): the next image then sits at the same
   position, which is where a reviewer expects to land. */
let _curKey = null, _curIdx = 0;
try { _curKey = localStorage.getItem('rb_cur_key');
      _curIdx = parseInt(localStorage.getItem('rb_cur_idx') || '0', 10) || 0; } catch(e) {}
const _origRender2 = render;
render = function(){
  _origRender2();
  try {
    const l = visible(), r = l[Math.min(idx, l.length - 1)];
    if (r) { _curKey = r.key; _curIdx = idx;
             localStorage.setItem('rb_cur_key', r.key);
             localStorage.setItem('rb_cur_idx', String(idx)); }
  } catch(e) {}
};
function _refocus(){
  try {
    const l = visible();
    const j = _curKey ? l.findIndex(r => r.key === _curKey) : -1;
    idx = j >= 0 ? j : Math.min(_curIdx, Math.max(l.length - 1, 0));
  } catch(e) {}
}

/* Posting the WHOLE state, not a single decision, on purpose: it makes
   the message idempotent, so a dropped or repeated one cannot lose a
   call, and it lets Python own the merge against whatever review.py
   already holds. */
function _postState(detail){
  let who = "", promote = false;
  try { who = (document.getElementById('who') || {}).value || ""; } catch(e) {}
  try { promote = !!(document.getElementById('promote') || {}).checked; } catch(e) {}
  _send("streamlit:setComponentValue", {
    value: JSON.stringify({decisions: STATE, reviewer: who, promote: promote,
                           detail: detail || "", at: Date.now()}),
    dataType: "json",
  });
}

/* The "also save it as the final image" tick lives in the page's own
   header rather than as a Streamlit widget above the frame -- that is
   the only way it shares a line with the name and the counter. Posting
   on change keeps Python's copy of the setting current even when
   nobody decides anything afterwards; re-posting the same decisions is
   harmless, because apply_decisions skips a row whose status and note
   have not moved. */
(function(){
  const pc = document.getElementById('promote');
  if (pc) pc.onchange = _postState;
})();

const _origSave = save;
save = function(){ _origSave(); _postState(); };

/* The page's "Prompt & regenerate" button calls this. It posts the row
   key alongside the usual state, so the host can render the prompt and
   the Redo controls underneath the board for that row -- neither can
   live inside the frame (see the button's own comment). */
window._reviewDetail = function(key){ _postState(key); };

window.addEventListener("message", (e) => {
  if (!e.data || e.data.type !== "streamlit:render") return;
  const args = e.data.args || {};
  const incoming = args.rows || [];
  /* Re-seeding STATE from the rows every render would throw away an
     unsent edit; only rows we have never seen get an entry. */
  ROWS = incoming;
  ROWS.forEach(r => { if (!STATE[r.key]) STATE[r.key] = {status: r.status || 'pending',
                                                         note: r.note || ''}; });
  /* applyCfg() already ran once at load with the OFFLINE defaults, so
     re-run it here now the real settings have arrived. */
  if (args.cfg) { Object.assign(CFG, args.cfg); applyCfg(); }
  if (args.package_id) {
    PID = args.package_id;
    try { STATE = Object.assign(load(), STATE); } catch(err) {}
  }
  _refocus();
  render();
  _reportHeight();
});

/* Streamlit sets the iframe's `title` to the component's own name, which
   the browser then shows as a tooltip ("review_ui.review_board") over
   the page. There is no API to suppress it, and CSS cannot remove an
   attribute -- but the sandbox policy includes `allow-same-origin` and
   the component is served from the same host, so the frame can reach
   its own element and drop the attribute. Guarded: if a browser ever
   refuses, the tooltip comes back and nothing else breaks. */
try { if (window.frameElement) window.frameElement.removeAttribute("title"); }
catch (e) {}

_send("streamlit:componentReady", {apiVersion: 1});
_reportHeight();
</script>
"""


# --------------------------------------------------------------- images

def _sync_images(rows: list[dict]) -> list[dict]:
    """Hardlink every image a row needs into the served directory.

    Returns the rows with `image` / `reference` set to the relative
    paths the page expects. Rows are returned WITHOUT the `src` /
    `reference_src` Path objects, which are not JSON-serialisable.
    """
    _IMG.mkdir(parents=True, exist_ok=True)
    out = []
    for r in rows:
        d = {k: v for k, v in r.items()
             if k not in ("src", "reference_src", "prestamp_src")}
        for src_key, rel_key in (("src", "image"), ("reference_src", "reference"),
                                 ("prestamp_src", "prestamp")):
            src = r.get(src_key)
            if not src:
                d[rel_key] = ""
                continue
            src = Path(src)
            if not src.exists():
                d[rel_key] = ""
                continue
            rel = review_package._rel_image_name(
                r["key"] if src_key == "src"
                else f"output/{r.get('sku') or 'misc'}/{src.name}")
            dest = _DIR / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                try:
                    os.link(src, dest)
                except OSError:
                    # Different filesystem, or a platform without
                    # hardlinks. Copying one file is acceptable; copying
                    # the whole queue is what this avoids.
                    shutil.copy2(src, dest)
            # A moved sticker rewrites the candidate IN PLACE (same inode,
            # so the hardlink sees it), but the URL would not change and
            # the browser would keep showing the old picture. The file's
            # own mtime as a query string moves exactly when it changed.
            d[rel_key] = rel + (f"?v={int(src.stat().st_mtime)}"
                                if src_key == "src" else "")
        if not d.get("prestamp"):
            d.pop("stamp", None)
        out.append(d)
    return out


def clear_cache() -> None:
    """Drop the hardlink directory. Costs nothing -- they are links."""
    shutil.rmtree(_IMG, ignore_errors=True)


# ------------------------------------------------------------ component

def _component():
    """The declared component, with the page's own content hash in its NAME.

    The name is what sets the iframe's `src`
    (`/component/<module>.<name>/index.html`), and a Streamlit rerun does
    NOT reload an iframe whose src has not changed. So with a fixed name,
    an already-open tab keeps running whatever version of the page it
    loaded first -- a change here reaches it only if someone happens to
    refresh the browser, which is indistinguishable from the change not
    working. Hashing the content into the name makes the URL move
    whenever the page really changed, so the frame remounts on the next
    rerun and nothing else; an unchanged page keeps its URL and its
    scroll position.
    """
    global _COMPONENT
    if _COMPONENT is None:
        _DIR.mkdir(parents=True, exist_ok=True)
        html = _page_html()
        index = _DIR / "index.html"
        # Rewritten only when it actually changed, so a reload does not
        # churn the file Streamlit is serving.
        if not index.exists() or index.read_text(encoding="utf-8") != html:
            index.write_text(html, encoding="utf-8")
        stamp = hashlib.md5(html.encode("utf-8")).hexdigest()[:8]
        _COMPONENT = components.declare_component(
            f"review_board_{stamp}", path=str(_DIR))
    return _COMPONENT


def review_board(rows: list[dict], *, height: int = 900, key: str = "review_board",
                 promote: bool = True, rows_leave_on_decide: bool = True):
    """Render the board. Returns the parsed decision state, or None.

    `promote` is the initial state of the header's "also save it as the
    product's final image" tick; the value that comes BACK in the
    payload is the authoritative one.

    `rows_leave_on_decide` says whether a decided row stops matching the
    caller's own filter and so disappears from the next render. The page
    uses it to decide whether to step forward after a decision -- the
    list shifting under a fixed index already does that when it is
    true."""
    prepared = _sync_images(rows)
    pid = hashlib.md5(
        json.dumps([r["key"] for r in prepared], sort_keys=True).encode()
    ).hexdigest()[:10]
    raw = _component()(rows=prepared, package_id=pid, height=height,
                       cfg={"paths": False, "download": False,
                            "ownFilters": False, "detailsUnderImage": True,
                            "hints": False, "heading": False,
                            "positionProgress": True, "promoteTick": True,
                            "promoteOn": bool(promote), "stripTop": True,
                            "rowsLeaveOnDecide": bool(rows_leave_on_decide),
                            # A constant, not 72vh -- see applyCfg.
                            "stageMaxH": "700px",
                            # Same displayed height for both panes, so a
                            # generated image never renders as a thumbnail
                            # next to its reference photo. See the
                            # --pane-h note in review_package's applyCfg.
                            "paneH": "520px",
                            "hostDetail": True},
                       key=key, default=None)
    if not raw:
        return None
    try:
        return json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        return None


def apply_decisions(payload: dict, rows: list[dict], review_mod,
                    *, promote=None) -> dict:
    """Write back only what actually changed, and report conflicts.

    Deliberately the same three outcomes as
    `review_package.apply_results` -- applied / conflict / unchanged --
    for the same reason: silently overwriting one person's judgement
    with another's is the one thing this must not do.

    `promote`, when given, is called with the row dict for each image
    that was just approved and should return the slot file it wrote, or
    None. It exists because recording a verdict and FILING the image as
    the product's chosen one are two different things, and only the
    second actually moves the pipeline forward -- the per-image and
    bulk paths have both done it since 2026-10-06, and a board that
    only set a label would have been the quieter half of the same bug
    that once left Approve touching nothing on disk. Passed in rather
    than imported so this module stays free of `app`.
    """
    out = {"applied": [], "conflict": [], "unchanged": [], "promoted": [],
           "moved": []}
    by_key = {r["key"]: r for r in rows}
    who = (payload.get("reviewer") or "").strip()
    for key, d in (payload.get("decisions") or {}).items():
        row = by_key.get(key)
        if not row:
            continue
        # A moved sticker, applied before the decision logic below and
        # independently of it -- moving the stamp on a pending image is a
        # change worth saving even with no decision.
        mv = d.get("stamp")
        if mv:
            try:
                from pipeline.images import stamp_edit
                if stamp_edit.differs(key, mv):
                    m = stamp_edit.apply_move(key, mv["cx"], mv["cy"], mv["diam"],
                                              reviewer=who, source="app")
                    if m.get("ok"):
                        out["moved"].append(m.get("message", ""))
                    else:
                        out["conflict"].append({"key": key, "error": m.get("message")})
            except Exception as e:
                out["conflict"].append({"key": key, "error": f"could not move the sticker: {e}"})
        status, note = d.get("status", "pending"), (d.get("note") or "").strip()
        was_status, was_note = row.get("status", "pending"), (row.get("note") or "").strip()
        if status == was_status and note == was_note:
            out["unchanged"].append(key)
            continue
        if status == "pending":
            # Nothing to write: the reviewer has not decided it here.
            out["unchanged"].append(key)
            continue
        # The stored note already ends in "[name]" from a previous
        # save, and the board hands that whole string back. Appending
        # again would give "... [Gopi] [Gopi]" after every edit, so
        # strip exactly this reviewer's own suffix first -- not any
        # trailing bracket, which a real note could legitimately end in.
        if who and note.endswith(f"[{who}]"):
            note = note[: -len(f"[{who}]")].rstrip()
        final = f"{note} [{who}]" if (note and who) else (f"[{who}]" if who else note)
        try:
            review_mod.set_feedback(row["_sku"], key, status=status,
                                    feedback=final or None)
            out["applied"].append(key)
            if status == "approved" and promote is not None:
                # Its own try: the verdict is already written at this
                # point, so letting a filing failure fall into the
                # handler below would report a saved decision as a
                # failed one.
                try:
                    dest = promote(row)
                    if dest:
                        out["promoted"].append(str(dest))
                except Exception as e:
                    out["conflict"].append(
                        {"key": key,
                         "error": f"saved, but could not file it as the "
                                  f"chosen image: {e}"})
        except Exception as e:
            out["conflict"].append({"key": key, "error": str(e)})
    return out
