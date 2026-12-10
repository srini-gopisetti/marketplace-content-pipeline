"""
Real, direct OpenAI Images API integration -- an alternative to the
manual "copy prompt into Copilot, upload result back" workflow every
other AI-generated image in this app uses. Added 2026-09-16 after the
user's own Copilot/Designer API access got stuck in a slow enterprise
procurement process; a personal OpenAI Platform API key (confirmed
with the business stakeholder as an acceptable prototype-only stopgap,
not a permanent arrangement) unblocks direct, in-app generation in the
meantime.

Model list and every parameter below is confirmed from the actually-
installed `openai` SDK (2.48.0) and live web research done before
writing this file, NOT from memory -- this project has been burned
before by trusting a remembered API shape over the real live one (see
CLAUDE.md's Replicate schema-verification history). The SDK enum lists
gpt-image-1, gpt-image-1-mini, gpt-image-2, gpt-image-2-2026-04-21,
gpt-image-1.5, chatgpt-image-latest, dall-e-2 and dall-e-3 -- but that
enum is not the whole story; see MODEL CHOICE below.

MODEL CHOICE, re-measured 2026-10-02. The SDK's `ImageModel` enum is
BEHIND what this account can actually reach: `client.models.list()`
returns gpt-image-2.5-flare and gpt-image-2.5-sunburst, neither of
which the installed SDK knows about. Both are callable through
`images.edit` with the same parameters. So do not take the enum as the
list of what is available -- ask the API.

Defaults to "gpt-image-2.5-sunburst" on measured evidence, not on the
vendor's description. Printed-text fidelity is this project's dominant
failure for any path that redraws the product (a 20-product pilot
failed 4 of 40 images on misbranding alone), so that is what was
tested: the same real production prompt and reference photo across
four models, scored by the zoomed branding check and then checked by
eye. Sunburst was the only model to render the sugar box's stylised
"PiCK Me UP PROVISIONS" and "TRUE CLEAR" correctly, and on the Perk
forks it rendered "100 COUNT" cleanly where gpt-image-1.5 produced
"OWNO". It is also cheaper than gpt-image-1.5 (~$0.029 vs ~$0.047
measured at medium) because it emits far fewer output tokens -- 439
against ~1,410 for the same image.

It is BETTER, not fixed. Two real limits measured on the same runs:
  * A repeat run on the water SKU still produced "TRUECLEAR" for
    "TRUE CLEAR" -- 2 of 3 runs correct, so this is not deterministic
    and a single clean result is not evidence.
  * The scissors' pivot-screw badge renders as an abstract mark on
    EVERY model tried, sunburst included. At ~40px in a 1024px frame
    there is no model here that reproduces it.

Worth knowing before trusting a verdict from the branding check on
this comparison: on the Perk forks it was wrong in BOTH directions at
once -- it failed sunburst's correct "perk" by misreading it as "pork"
(a misreading already on record in this project) and passed
gpt-image-1.5's genuinely garbled "OWNO". Zoom into the printed text
yourself; the field is a prompt to look, not an answer.

Exposed as a real parameter, not hardcoded, so this can be changed
without touching this function -- re-verify the live model list before
assuming any of these names are still current in a future session.

Uses the real `images.edit` endpoint, not `images.generate` -- every
prompt this project builds (multipack.py) explicitly says "utilizing
the attached asset as the real product reference," and `edit` is the
endpoint that actually accepts a reference image alongside the prompt;
`generate` has no image input at all.
"""
from __future__ import annotations

import base64
import io

from PIL import Image

DEFAULT_MODEL = "gpt-image-2.5-sunburst"

# Per-image cost for gpt-image-2.5-sunburst at 1024x1024, computed from
# the token usage the API actually returned on real calls (2026-10-02)
# rather than from a price list: image input 1,521 tokens + ~720 text,
# plus 439 output tokens at medium and 1,756 at high, priced at the
# published $8 / $5 / $30 per million for image-in / text-in / out.
# Medium and high are measured end to end ($0.0288-0.0291 and $0.0686);
# LOW is derived -- its 196 output tokens come from a real call, but at
# a smaller payload, so treat it as the least certain of the three.
#
# Unlike the old per-image price list this replaces, these INCLUDE the
# reference photo's own input cost, so a much larger or smaller hero
# shifts them slightly. Shown to a human before a paid call; never used
# to bill anything.
ESTIMATED_COST_PER_IMAGE = {"low": 0.022, "medium": 0.029, "high": 0.069}

# Measured wall-clock for gpt-image-2.5-sunburst (2026-10-02), not
# guesses: ten real medium-quality generations spanned 17.0-21.9s, and
# one high-quality call took 36.5s. LOW was not timed at a real payload,
# so it carries medium's range rather than a fabricated one. Per-call
# variance dominates, which is why these stay ranges.
TYPICAL_SECONDS = {"low": "15–25", "medium": "15–25", "high": "30–50"}


def _pil_to_openai_file(image: Image.Image, name: str = "reference.png") -> io.BytesIO:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    buf.name = name  # the SDK's multipart upload needs a filename to infer content type
    return buf


def generate_image(
    prompt: str,
    reference_image: Image.Image,
    *,
    model: str = DEFAULT_MODEL,
    quality: str = "medium",
    size: str = "1024x1024",
) -> Image.Image:
    """
    Real, live call to OpenAI's Images Edit API -- takes the same
    prompt text and reference photo this app already builds for the
    manual Copilot workflow, and generates the result directly instead
    of waiting for a human to paste it into a separate tool and bring
    the result back. Raises on any API failure rather than silently
    returning a placeholder -- a caller should surface the real error,
    never hide it behind a fabricated "success."

    `quality`: one of "low"/"medium"/"high"/"auto" (confirmed real
    values from the installed SDK) -- higher quality costs meaningfully
    more per `ESTIMATED_COST_PER_IMAGE` above; callers spending real
    money should show that cost and get explicit confirmation before
    calling this, not just default silently to "high".
    """
    from openai import OpenAI

    # An explicit timeout: without one a single hung request blocks its
    # worker indefinitely, which is what "it stops randomly in the
    # middle of a batch" looks like from outside. The retry wrapper in
    # batch_runner treats a timeout like any other transient failure.
    client = OpenAI(timeout=180.0, max_retries=2)
    result = client.images.edit(
        model=model,
        image=_pil_to_openai_file(reference_image),
        prompt=prompt,
        size=size,
        quality=quality,
    )
    b64 = result.data[0].b64_json
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
