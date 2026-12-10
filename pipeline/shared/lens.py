"""
A magnifier lens, shared by the Streamlit Review page and the offline
`Review.html` so there is ONE implementation to get right.

Why a lens rather than more zoom steps: the thing reviewers actually
judge is whether printed text came out garbled ("NORTHWIMD" or
"Nortwind" for "Northwind"), and that is a question about a
40-pixel badge somewhere in a 2,500-pixel photo. Scaling the whole
image up to read it means scrolling to find the badge again; a lens
reads one spot without losing your place.

The detail that makes it work -- and the reason this is not just CSS
`transform: scale` on a thumbnail: the lens samples the image's own
NATURAL resolution, not the size it happens to be displayed at. A
2,500px photo fitted into a 600px column is being shown at 24%, so
sampling at 1:1 already magnifies roughly 4x and reveals real pixels
that were never on screen. Magnifying the *displayed* image instead
would just enlarge the downscaled version and invent nothing.

`image-rendering: pixelated` is deliberate for the same reason. Past
1:1 the honest thing is to show the real pixels, square and all;
smooth interpolation would draw plausible letter edges that are not in
the file, which is precisely the judgement being made here.

Zoom is therefore expressed as a multiple of NATURAL resolution, not of
what is on screen: 1x means true 1:1 pixels.
"""
from __future__ import annotations

LENS_CSS = """
.lenswrap{position:relative;display:inline-block;line-height:0;max-width:100%}
/* --pane-h gives every pane the SAME displayed height, so a small
   image is scaled UP to match a large one instead of sitting there as a
   thumbnail beside it. Without it `max-width:100%` only ever scales
   DOWN, so a 1024px generated image and a 2500px reference photo in the
   same comparison render at completely different sizes -- which is what
   a reviewer sees as "some images show as thumbnails".
   Unset by default, so the offline Review.html keeps `height:auto` and
   is unchanged by this. object-fit:contain keeps the aspect ratio if
   max-width clamps a wide image before the height is reached.
   Scaling the DISPLAY up costs nothing here: the lens samples
   naturalWidth, so hovering still reads true 1:1 pixels and the
   readout still reports the real ratio. */
.lenswrap img{max-width:100%;display:block;width:auto;
  height:var(--pane-h,auto);object-fit:contain}
.lenswrap .lens{position:absolute;display:none;pointer-events:none;
  border:2px solid rgba(0,0,0,.55);box-shadow:0 2px 14px rgba(0,0,0,.35),
  inset 0 0 0 1px rgba(255,255,255,.65);background-repeat:no-repeat;
  background-color:#fff;image-rendering:pixelated;z-index:40;border-radius:6px}
.lenswrap.round .lens{border-radius:50%}
.lenswrap .lenshint{position:absolute;left:50%;bottom:6px;transform:translateX(-50%);
  background:rgba(0,0,0,.62);color:#fff;font:11px/1.5 system-ui,sans-serif;
  padding:2px 8px;border-radius:99px;pointer-events:none;white-space:nowrap}
.lensbar{display:flex;align-items:center;gap:6px;margin-top:6px;
  font:12px system-ui,-apple-system,sans-serif;color:#5a5a66;flex-wrap:wrap}
.lensbar button{font:12px system-ui,sans-serif;padding:2px 9px;cursor:pointer;
  border:1px solid #d7d7de;background:#fff;border-radius:6px;color:#2a2a31}
.lensbar button:hover{background:#f4f4f7}
.lensbar b{font-variant-numeric:tabular-nums;min-width:2.6em;display:inline-block}
"""

# Self-contained: no libraries, nothing fetched, so it runs identically
# inside a `file://` page and inside a Streamlit component iframe.
LENS_JS = r"""
window.Lens = (function(){
  var SIZE = 240, ZOOMS = [1, 1.5, 2, 3, 4, 6], DEFAULT = 1;

  function attach(img, opts){
    opts = opts || {};
    if(img.dataset.lensOn === "1") return;
    img.dataset.lensOn = "1";

    var wrap = document.createElement('div');
    wrap.className = 'lenswrap' + (opts.round ? ' round' : '');
    img.parentNode.insertBefore(wrap, img);
    wrap.appendChild(img);

    var lens = document.createElement('div');
    lens.className = 'lens';
    lens.style.width = SIZE + 'px';
    lens.style.height = SIZE + 'px';
    wrap.appendChild(lens);

    var hint = document.createElement('div');
    hint.className = 'lenshint';
    hint.textContent = 'Hover to magnify';
    wrap.appendChild(hint);

    var zi = ZOOMS.indexOf(opts.zoom || DEFAULT);
    if(zi < 0) zi = ZOOMS.indexOf(DEFAULT);

    var bar = document.createElement('div');
    bar.className = 'lensbar';
    var out = document.createElement('button'); out.type='button'; out.textContent='−';
    out.title = 'Less magnification';
    var rd  = document.createElement('b');
    var inb = document.createElement('button'); inb.type='button'; inb.textContent='+';
    inb.title = 'More magnification';
    bar.appendChild(out); bar.appendChild(rd); bar.appendChild(inb);
    wrap.parentNode.insertBefore(bar, wrap.nextSibling);

    function label(){
      var z = ZOOMS[zi];
      rd.textContent = z + '×';
      // What the magnification actually IS on screen depends on how far
      // the image is already being downscaled to fit, and the true
      // figure is what a reviewer cares about -- but it was a line of
      // standing prose under every picture, so it lives in the
      // readout's own tooltip now rather than on screen.
      var disp = img.clientWidth || img.width;
      var nat = img.naturalWidth || disp;
      var tip = '1× = the image’s real pixels';
      if(nat && disp){
        tip += ' (' + ((nat / disp) * z).toFixed(1) + '× what you see here)';
      }
      rd.title = tip + '. Hover the picture to magnify; − / + change how much.';
      out.disabled = (zi === 0);
      inb.disabled = (zi === ZOOMS.length - 1);
    }
    out.onclick = function(){ if(zi>0){ zi--; label(); } };
    inb.onclick = function(){ if(zi<ZOOMS.length-1){ zi++; label(); } };

    function move(e){
      var rect = img.getBoundingClientRect();
      if(!rect.width || !rect.height) return;
      var x = e.clientX - rect.left, y = e.clientY - rect.top;
      if(x < 0 || y < 0 || x > rect.width || y > rect.height){ hide(); return; }
      lens.style.display = 'block';
      hint.style.display = 'none';

      var z = ZOOMS[zi];
      var bw = (img.naturalWidth  || rect.width)  * z;
      var bh = (img.naturalHeight || rect.height) * z;
      // Fraction of the way across the image, so the lens center shows
      // exactly what is under the cursor. Deliberately NOT clamped to
      // the edges: clamping looks tidier but would mean the center of
      // the lens stops matching the pointer near a border, which is
      // where a logo or a cut-off word often sits.
      var fx = x / rect.width, fy = y / rect.height;
      lens.style.backgroundImage = 'url("' + img.src + '")';
      lens.style.backgroundSize = bw + 'px ' + bh + 'px';
      lens.style.backgroundPosition =
        (-(fx * bw - SIZE / 2)) + 'px ' + (-(fy * bh - SIZE / 2)) + 'px';
      lens.style.left = (x - SIZE / 2) + 'px';
      lens.style.top  = (y - SIZE / 2) + 'px';
    }
    function hide(){ lens.style.display = 'none'; hint.style.display = ''; }

    img.addEventListener('mousemove', move);
    img.addEventListener('mouseenter', move);
    img.addEventListener('mouseleave', hide);
    wrap.addEventListener('mouseleave', hide);
    if(img.complete) label(); else img.addEventListener('load', label);
    label();
    return {label: label};
  }

  function attachAll(root, opts){
    var n = 0;
    var imgs = (root || document).querySelectorAll('img[data-lens]');
    for(var i = 0; i < imgs.length; i++){ attach(imgs[i], opts); n++; }
    return n;
  }
  return {attach: attach, attachAll: attachAll, SIZE: SIZE, ZOOMS: ZOOMS};
})();
"""


def standalone_html(panes: list[dict], *, height: int = 560) -> str:
    """One self-contained page showing `panes` side by side, each with a lens.

    Each pane: {"src": <url or data URI>, "caption": str}. Used by the
    Streamlit Review page through `components.html`, which renders into
    an iframe -- so the images have to be data URIs: an iframe has no
    access to the app's own media endpoint or the local filesystem.
    """
    cells = []
    for p in panes:
        cells.append(
            '<figure>'
            f'<img data-lens src="{p["src"]}" alt="">'
            f'<figcaption>{p.get("caption","")}</figcaption>'
            '</figure>'
        )
    return f"""<!doctype html>
<meta charset="utf-8">
<style>
  *{{box-sizing:border-box}}
  body{{margin:0;font:13px system-ui,-apple-system,"Segoe UI",sans-serif;color:#2a2a31;
        background:transparent}}
  .panes{{display:grid;grid-template-columns:repeat({len(panes)},minmax(0,1fr));
          gap:14px;align-items:start}}
  figure{{margin:0;text-align:center}}
  figcaption{{font-size:12px;color:#6a6a76;margin-top:5px}}
  .panes{{--pane-h:{max(height - 90, 160)}px}}
  img{{max-height:{max(height - 90, 160)}px;border-radius:7px;background:#fff;
       border:1px solid #e6e6ec}}
{LENS_CSS}
</style>
<div class="panes">{''.join(cells)}</div>
<script>{LENS_JS}
window.Lens.attachAll(document);
</script>"""
