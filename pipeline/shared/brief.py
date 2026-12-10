"""
Turns title + product details into the two things the generative backend
needs: a background/setting prompt and a usage/in-action prompt.

Rule-based for now so the prototype runs with zero external calls and zero
API cost. Swap _classify_context / _usage_prompt_for_category for an LLM
call (e.g. Claude) once you need this to generalize across the full ~2000
SKU catalog instead of a hardcoded category list -- the function
signatures below are the seam to do that without touching pipeline.py.
"""
from __future__ import annotations

COMMERCIAL_KEYWORDS = [
    "commercial", "office", "bulk", "case of", "janitorial", "industrial", "business",
]

# Category -> usage-scene template, for when a genuine "opened" hero photo
# is available. Extend this (or replace with an LLM call) to cover the full
# catalog.
USAGE_TEMPLATES = {
    "toilet paper": "a hand placing the roll onto a wall-mounted toilet paper holder",
    "glue": "glue being squeezed from the bottle onto a surface, a hand pressing two pieces together",
    "paper towels": "a hand tearing off a sheet from the roll to wipe up a spill on a countertop",
    "binder": "a hand opening the binder flat on a desk, papers organized inside on the D-rings",
    # Active hand/cutting framing was tried here by explicit request
    # (2026-08-25) and reverted -- confirmed on a real generation that
    # this pipeline's final compositing step (paste the real product
    # pixels back at their exact original position/rotation, always --
    # see backend.py -- deliberate, it's what keeps real branding from
    # getting garbled) makes a convincing hand-grip structurally
    # impossible: the model CAN add a hand somewhere in the generated
    # scene, but has no way to move/rotate the real scissors pixels to
    # actually align with it. The result had a hand floating near the
    # frame edge, nowhere near the handles, both finger holes empty --
    # not a prompt-wording problem, so don't just retry this with
    # different wording. A "mid-cut, blade tips inside a partial cut"
    # passive version was tried next -- didn't fail, but the cut never
    # rendered visibly either, so it read as just another plain "on
    # paper" shot. Landed on a different passive strategy instead, by
    # request: show USE VIA CONTEXT rather than the literal motion --
    # colorful cut-paper craft scraps scattered around the product imply
    # an in-progress project without needing the model to align anything
    # with the locked product pose.
    #
    # SUPERSEDED, same day: this string was written for the STANDARD
    # inpainting path (ReplicateBackend.generate(), called via pipeline.
    # run_pipeline). The actual final in_use image was produced by a
    # DIFFERENT function, backend.generate_scene_then_composite_product
    # -- see that function's docstring and CLAUDE.md's "backend.
    # generate_scene_then_composite_product" section for why (the
    # inpainting path's product-on-white-card bias couldn't be fixed by
    # prompting alone).
    #
    # SUPERSEDED AGAIN, same day: a wood-desk scene (even lighting-
    # matched via _match_lighting_to_reference) was replaced entirely by
    # the user's simpler, more direct fix -- make the SURFACE itself the
    # same pure white as the hero photo's own background (measured:
    # 255,255,255), instead of trying to color/lighting-match a
    # naturalistic wood texture to it. If the surface matches exactly,
    # there's no boundary to mismatch in the first place. Colorful craft
    # props (paper stars/hearts, colored pencils, washi tape) stay around
    # the EDGES of the frame for context; only the surface under/around
    # the product itself needs to be white.
    #
    # ARCHITECTURE CHANGE, same day: even with a matching white surface,
    # compositing kept surfacing new edge-level defects (holes with a
    # residual tint, jagged noise, local non-uniformity) because the
    # underlying method -- segment out just the product, paste that
    # organic/holed silhouette pixel-by-pixel -- kept exposing new ways
    # for a complex shape to disagree with its new surroundings. Fixed by
    # request: `generate_scene_then_composite_product` now pastes the
    # ENTIRE hero photo (product + its own already-correct white
    # background, exactly as photographed) as one simple rectangle,
    # instead of a segmented cutout -- see that function's docstring and
    # CLAUDE.md for the full account. `max_hole_area_frac`/mask-based
    # paste logic no longer applies to this path at all.
    #
    # Also needed, confirmed on a real render: explicit "keep away from
    # the center... spread evenly" wording -- without it, the model
    # sometimes clusters props densely on one side close enough to
    # visibly touch the pasted photo's rectangular edge. Even with this
    # wording, the exact layout is still seed-dependent (confirmed: seed
    # 42 clustered close on one real render, seed 7 spread evenly on
    # another, same prompt) -- if this ever needs regenerating, check the
    # actual result for a touching cluster before assuming the wording
    # alone guarantees clearance.
    #
    # SUPERSEDED, same day: the "colorful cut paper scraps... craft
    # project" framing above was dropped entirely after it repeatedly
    # (3 separate paid renders -- seed 7 with no anti-dup clause, seed 7
    # WITH an explicit anti-dup clause, seed 100 with the same clause)
    # fabricated a second, different pair of scissors into the scene
    # despite an explicit "do not duplicate" instruction each time. The
    # "craft/cutting project" genre itself appears to carry a strong,
    # seed-resistant trained association with "a cutting tool should be
    # visible in this scene" that the anti-duplication wording couldn't
    # override -- consistent with (and a text-to-image-model version of)
    # the "product on a white card" bias documented elsewhere in this
    # file/CLAUDE.md for the inpainting backend: some scene GENRES carry
    # a compositional prior strong enough that explicit negative
    # instructions don't reliably suppress it. Switched to a classroom-
    # desk framing (pencils, a small plant, a paper stack, a pencil
    # sharpener, colored paper) instead of "craft/cutting scraps" --
    # confirmed clean (no duplicate) on the first real render at this
    # new framing. Also stopped literally naming "scissors" in the size-
    # guidance sentence (uses "the product" instead) -- untested in
    # isolation whether that wording specifically contributed to the
    # duplication bias or the genre change alone fixed it, so don't
    # assume naming the product by name is safe to reintroduce without
    # checking.
    # A generic "sized realistically relative to the product" phrase
    # (still present in BACKGROUND_TEMPLATES's own comment history above)
    # turned out to be too weak on its own for THIS prompt -- confirmed
    # by measuring a real render: a pencil that should read close to the
    # product's own 8" length (a real pencil is ~7.5") measured only
    # ~5" in the composited image. Unlike background_prompt (which
    # already had explicit per-item inch numbers and got them right),
    # this one only had the generic sentence with no concrete anchor per
    # item -- fixed by adding the same kind of explicit numbers used
    # there.
    # "colorful construction paper" (a large flat sheet) was replaced
    # 2026-08-25 after it repeatedly overlapped the pasted product photo's
    # edge -- not a placement-instruction failure so much as a shape
    # problem: a large sheet has a long straight diagonal edge that
    # naturally extends toward the center even when its own corner starts
    # out in the "bare center" instruction's permitted outer zone, unlike
    # a compact object whose footprint stays contained near wherever it's
    # placed. Swapped for a small stack of sticky notes -- compact, no
    # long edge to reach inward -- at the user's direct request ("take
    # off the yellow paper and put some other object a little way so
    # there is no overlap") rather than continuing to tune clearance
    # wording around the paper sheet.
    # Redesigned again 2026-08-26 (still all compact props, still the
    # classroom-desk genre, still no hands/people) specifically to stop
    # looking like a reskinned background_setting -- the user pointed
    # out both scenes read as near-identical "product + nearby school
    # supplies" flat-lays, which is true: neither one actually signals
    # USE. Passive framing (no hand gripping/using the product) is kept
    # deliberately -- see the "Usage-prompt design guideline" note
    # elsewhere in CLAUDE.md, a hand would need to reconcile with the
    # hero photo's fixed camera-facing pose, which doesn't work. Instead
    # of nearby TOOLS (sticky notes, ruler), this swaps in small cut-
    # paper shapes with visibly jagged/fringed edges -- evidence the
    # product was just used, without depicting the act itself. Kept the
    # classroom genre (not "craft project"/"cutting scraps" wording)
    # deliberately -- that specific genre and wording combination was
    # confirmed earlier this session to trigger a duplicate-product
    # fabrication bias strong enough that an explicit anti-duplication
    # clause didn't reliably stop it; each cutout is also kept small
    # (~3-4in, explicit) rather than a full sheet, per the earlier
    # "large flat sheets overlap the product" shape-based finding.
    # Ruler REMOVED 2026-08-27, after this session repeatedly cycled
    # seeds chasing OTHER defects (contrast, duplication, box-artifacts)
    # while a structural one sat underneath the whole time: a ruler's
    # entire visual identity is dense, sequential printed numbers, which
    # this class of diffusion model reliably garbles (confirmed on the
    # actual promoted image: "10, 12, 31, 65, 31, 49, 36, 121" -- not a
    # real ascending sequence, just plausible-looking digit shapes). This
    # is NOT a seed-lottery problem the way the other defects were --
    # every single candidate generated for this prompt had garbled
    # ruler numbers, it just wasn't the thing being checked while other,
    # genuinely seed-dependent defects were being chased one at a time.
    # More seed cycling was never going to fix this; removing the prop
    # (replaced with a glue stick -- pairs naturally with the cut-paper/
    # scissors theme, no dense printed text to garble) does. If a future
    # prop choice for ANY category needs fine printed text/numbers to
    # read correctly (a tape measure, a labeled box, etc.), assume the
    # same structural risk applies and prefer a prop without that
    # requirement instead of relying on prompt wording or seed search.
    "scissors": (
        "a plain white classroom desk surface, pure white like white "
        "paper, with a few small cut-paper shapes -- snowflakes and "
        "stars with visibly jagged, fringed cut edges, evidence of a "
        "finished paper-cutting activity -- along with a glue stick in a "
        "colored plastic tube (such as purple or blue, not white or "
        "clear) and pencils, arranged naturally near the edges of the "
        "frame, "
        "flat-lay photography shot from directly above -- the props "
        "sized realistically relative to the product, which is 8 inches "
        "long: a standard pencil is roughly 7-7.5 inches, nearly as long "
        "as the product, a glue stick is roughly 3 inches long, "
        "noticeably shorter than the product, each cut-paper snowflake or "
        "star is a small, compact shape roughly 3-4 inches across, not a "
        "large flat sheet -- since the cut-paper shapes and the desk "
        "surface are both white, each shape must still read clearly "
        "against the surface, with a strong, clearly visible contact "
        "shadow directly beneath it, more pronounced than the shadow "
        "under the other props -- never blending invisibly into "
        "the white background -- every prop, including any pencils, "
        "must be a color that visibly contrasts against the white "
        "surface (never white, cream, or another near-white shade "
        "itself) so nothing blends invisibly into the background -- "
        "bright, even, neutral studio lighting like "
        "professional product photography, directly overhead -- every "
        "object, including the glue stick, pencils, and cut-paper shapes, "
        "casts only a soft, faint, minimal shadow directly beneath "
        "itself, not offset to any side -- no long, dark, or angled "
        "directional shadows on any object, no strong side lighting -- "
        "the entire desk surface itself is solid white, matching a "
        "white studio backdrop, no wood grain, no colored or textured "
        "surface in the center -- "
        "leave the entire central 80% of the frame (a square area "
        "centered in the frame) completely bare white, with no props "
        "overlapping it at all -- every prop must be a small, compact "
        "object (no large flat sheets of paper) positioned entirely "
        "within the outer border area of the frame, with generous clear "
        "space between each prop and the product in the center -- the "
        "cut-paper snowflakes and stars especially should sit close to "
        "the outer edges and corners of the frame, well away from the "
        "product, not scattered near the center -- spread evenly around "
        "all four edges, not clustered in one spot -- no "
        "text, logos, or watermarks on any objects, no people or hands "
        "in the scene, exactly one of the product in the frame -- do "
        "not add any other similar tools or duplicate copies of the "
        "product anywhere in the scene -- every prop rendered in sharp, "
        "crisp focus with clean solid edges, no motion blur, no "
        "ghosting, no faded or partially-transparent double image of "
        "any object -- props must not overlap or cross through each "
        "other, each one fully visible in its own clear space -- "
        "exactly one glue stick in the frame, do not add a second one "
        "or any other similar craft tool anywhere in the scene -- no "
        "rulers, measuring tools, or objects with dense printed numbers "
        "or fine text anywhere in the scene"
    ),
    # Added 2026-08-27, first real non-scissors product this session's
    # tuned templates have been extended to. The plain generic fallback
    # (no category entry at all) was tried first and confirmed
    # inadequate on a real render: no anti-duplication clause let a
    # second notebook appear in frame, no "no people/hands" clause let
    # an arm/sleeve appear, and no white-surface/lighting-match wording
    # produced a naturalistic living-room scene whose lighting and
    # colors clashed hard with the pasted product photo's flat white
    # background (a visible box/halo around the product). Built from
    # the same proven scaffolding already validated on the scissors
    # templates (plain white surface, anti-duplication, sharp-focus,
    # shadow-consistency, prop-contrast, no people/hands) rather than
    # re-deriving each fix from scratch. Differentiated from
    # BACKGROUND_TEMPLATES["notebook"] below deliberately, not just a
    # prop re-shuffle -- per the earlier scissors-session finding that
    # background_setting/in_use looking like reskins of each other
    # (same "product + nearby office items" concept) undersells the
    # "in use" framing. Swapped the ambient coffee-mug prop for a
    # highlighter and reading glasses -- evidence of active review/
    # note-taking rather than just objects nearby.
    # "office desk" framing dropped from this specific template (kept
    # in BACKGROUND_TEMPLATES's version below, which never showed this
    # problem) after confirming a real, structural bias: 7 of 7 in-use
    # candidates across many seeds and 2 rounds of anti-duplication
    # wording rendered an extra notebook/notepad/journal somewhere in
    # frame, despite explicit "only one notebook-like object" language.
    # Matches this session's established pattern (the scissors/ruler
    # duplication bias) -- an "office desk" scene has such a strong
    # trained association with a notebook/planner prop that stronger
    # negative wording alone didn't fix it at several fixed seeds; the
    # only reliable fix for a bias this strong was changing the scene
    # concept, not re-wording it. Prop count also cut to just one
    # (a pen) to minimize surface area for an unrelated object to
    # sneak in.
    # Props re-expanded 2026-08-27 (from the single-pen version that
    # fixed the duplicate-notebook bias) after confirming the "flat
    # surface" genre change -- not the reduced prop count -- was what
    # actually fixed that bias (re-tested with more props still using
    # this genre; see CLAUDE.md). Kept the same genre/framing, only
    # widened the prop list back toward what BACKGROUND_TEMPLATES
    # already uses.
    "notebook": (
        "a plain white flat surface, pure white like white paper, "
        "with a pen, a small potted plant, and a cup of coffee "
        "arranged naturally near the edges of the frame, flat-lay "
        "photography shot from directly above -- the props sized "
        "realistically relative to the product, which is 9.5 inches "
        "tall: a standard pen is roughly 5-6 inches, a coffee mug is "
        "roughly 3-4 inches tall, noticeably shorter than the product "
        "-- bright, "
        "even, neutral studio lighting like professional product "
        "photography, directly overhead -- every prop, including any "
        "pens, must be a color that visibly contrasts against the "
        "white surface (never white, cream, or another near-white "
        "shade itself) so nothing blends invisibly into the background "
        "-- every prop casts only a soft, faint, minimal shadow "
        "directly beneath itself, not offset to any side -- no long, "
        "dark, or angled directional shadows, no strong side "
        "lighting -- the entire surface itself is solid white, "
        "matching a white studio backdrop, no wood grain, no "
        "colored or textured surface in the center -- leave the "
        "entire central 80% of the frame (a square area centered in "
        "the frame) completely bare white, with no props overlapping "
        "it at all -- every prop must be positioned entirely within the "
        "outer border area of the frame, with generous clear space "
        "between each prop and the product in the center, spread "
        "evenly around all four edges, not clustered in one spot -- "
        "no text, logos, "
        "or watermarks on any objects, no people or hands in the "
        "scene, exactly one notebook in the "
        "frame -- CRITICAL: there must be only one notebook-like object "
        "anywhere in the entire image -- do not render any additional "
        "notebook, notepad, journal, planner, sketchbook, diary, or any "
        "other bound-paper object anywhere in the frame, not even "
        "partially visible, cropped at an edge, or in the background -- "
        "every other prop must be a genuinely different KIND of object "
        "(writing tools, a plant, a cup, eyewear), never another book "
        "or notebook-shaped item -- every prop rendered in sharp, crisp "
        "focus with clean solid edges, no motion blur, no ghosting, no "
        "faded or partially-transparent double image of any object -- "
        "props must not overlap or cross through each other, each one "
        "fully visible in its own clear space"
    ),
}

# Category -> usage-scene template for when NO genuine "opened" photo
# exists -- only describes what's visible on the closed/as-photographed
# product. Generation is backed by compositing (or masked inpainting) the
# real hero photo onto a generated scene, so it can only ever show the
# product in the state the source photo shows it in; a prompt describing
# an interior/open view with no real open photo to back it up forces the
# model to hallucinate that part of the product.
USAGE_TEMPLATES_CLOSED = {
    "toilet paper": "a hand placing the roll onto a bathroom shelf next to other supplies",
    "glue": "the glue stick placed on a desk within reach during a craft project",
    "paper towels": "the roll standing upright on a kitchen counter within reach",
    "binder": "the binder standing upright on a shelf among other organized files and binders, the same size and scale as the surrounding binders, no hands or people in the scene",
    "scissors": "the scissors resting closed on a desk among other office supplies, no hands or people in the scene",
    # Full-string override for generate_scene_then_composite_product,
    # same pattern as BACKGROUND_TEMPLATES/USAGE_TEMPLATES entries
    # elsewhere in this file -- a short generic phrase (like the other
    # entries in this dict) isn't enough for that function, which needs
    # a complete scene description. Added 2026-08-28 specifically
    # because the FIRST in_use attempt reused BACKGROUND_TEMPLATES
    # ["letter holder"] verbatim for both images -- same prompt, same
    # general "laptop corner + plant/coffee corner + mat" composition
    # every time regardless of seed, since the prompt itself fixes that
    # layout, not just the specific objects. The user correctly called
    # this out as "in use and background scenes both look the same"
    # even though the two promoted files were never literally identical
    # (different seeds, different specific objects) -- the STRUCTURE was
    # identical, which is what actually reads as "the same" at a glance.
    # This entry describes a genuinely different scene concept (mail
    # actively being sorted, not a general desk-context flat-lay) with
    # props on different sides of the frame than the background_setting
    # composition, matching how every other category in this file
    # (scissors, notebook) already gives background_setting and in_use
    # two DIFFERENT scene concepts, not one prompt reused for both.
    # TWO earlier attempts at this entry both failed, kept here as a
    # record so a future session doesn't retry either blindly:
    # (1) "showing a moment of actively sorting through the day's mail"
    # -- an office-desk setting with an explicit "no laptop, no
    # computer, no monitor" exclusion. Failed 3/3 seeds: a person's
    # legs/lap under the desk edge AND a laptop/monitor anyway, despite
    # both being explicitly excluded.
    # (2) Reasoned the trigger was the word "actively" implying a
    # person, so switched the whole GENRE from an office desk to a home
    # entryway mail table (envelopes, newspaper, a key bowl, a
    # succulent, light wood surface) -- this was WORSE, not better:
    # 3/3 new seeds showed a person's feet/shoes, a stool/bench, or
    # clothing fabric at the frame edge, AND a laptop still appeared in
    # 2 of the 3 despite an even more explicit exclusion list. Consistent
    # failure across 6 total candidates and 2 different genres/settings
    # is a strong signal this isn't about wording at all: real "flat-lay"
    # product photography (the exact phrase both prompts used) very
    # commonly and intentionally includes a person's feet/shoes as a
    # deliberate stylistic convention -- likely a genre-level trained
    # association strong enough that no amount of "no legs/feet/chair"
    # negative wording reliably overrides it once the scene setup (mail/
    # paper items, overhead angle) resembles that genre closely enough.
    # FIX, per explicit user direction after being shown this pattern
    # (asked before spending more paid generations chasing it further):
    # stop trying a different GENRE and just swap specific PROPS within
    # the same proven-safe structure BACKGROUND_TEMPLATES["letter
    # holder"] already uses successfully (same light gray fabric mat,
    # same safety clauses, same "flat-lay" wording) -- that exact
    # scaffolding has never once shown a person across any of its own
    # rounds, so the risk was never the mat/lighting/safety-clause
    # wording, only the entryway/mail-sorting CONCEPT layered on top of
    # it. Swapped the laptop for a smartphone (screen dark), the bound
    # notebook for a loose stack of letters (still thematically
    # relevant to a mail organizer), and the coffee mug for a glass of
    # water, to differ visually from background_setting without
    # introducing a new genre/concept for the model to associate with a
    # person.
    "letter holder": (
        "This photograph contains NO object anywhere in the frame that "
        "has its own raised base, pedestal, stand, or riser of any kind "
        "-- every single prop must be a simple, self-contained object "
        "that lies or sits flat directly on the mat with no separate "
        "support structure underneath or behind it (this rules out any "
        "computer monitor, desktop computer, iMac, monitor stand, "
        "picture frame stand, phone stand, or anything similar) -- a "
        "very light gray fabric desk "
        "mat, almost white but with a "
        "subtle visible woven texture, filling the entire frame edge to "
        "edge -- the desk mat surface is the only thing visible, no gap, "
        "edge, or underside of the desk visible anywhere in the frame, "
        "no floor, no legs, no knees, no lap, no part of a person's body "
        "visible anywhere, not even partially, not even at the very "
        "bottom or corners of the frame -- absolutely no chair, office "
        "chair, seat, stool, or any piece of furniture other than the "
        "desk mat itself visible anywhere in the frame, including at "
        "the very bottom edge or any corner -- also absolutely no "
        "computer monitor, desktop computer, iMac, or any computer "
        "screen of any kind anywhere in the frame, not even partially "
        "cropped at an edge -- shot in bright, "
        "even, neutral studio-quality lighting like professional product "
        "photography, directly overhead, flat-lay style -- this is a "
        "home ENTRYWAY console table where mail gets sorted when someone "
        "walks in the door, NOT a computer desk or workspace of any "
        "kind -- real entryway context visible near the edges of the "
        "frame: a smartphone lying "
        "flat with its screen dark/off, a small loose stack of letters "
        "and envelopes (not a bound notebook or journal), a clear glass "
        "of water, and a small potted plant, arranged naturally near the "
        "edges of the frame, all fully on top of the desk mat, sized "
        "realistically relative to the product, which is 7.1 inches wide "
        "and 5.2 inches tall: a smartphone is roughly 6 inches tall, the "
        "stack of letters is roughly 4x9.5 inches, a water glass is "
        "roughly 4-5 inches tall -- every object casts only a soft, "
        "faint, minimal shadow directly beneath itself, not offset to "
        "any side, tightly contained right under the object with no "
        "wide soft glow or halo effect extending out around any prop -- "
        "no long, dark, or angled directional shadows on any object, no "
        "strong side lighting or warm golden-hour tone -- use "
        "soft, filled studio lighting with real fill light so that dark "
        "or black objects (the smartphone screen, etc.) still show "
        "visible tonal detail and soft reflections, never a flat, pure, "
        "crushed black with zero detail -- "
        "leave the entire central 70% of the frame (a square area "
        "centered in the frame) free of any props overlapping it -- no "
        "text, logos, or watermarks on any objects, no people, hands, "
        "legs, or any body part in the scene, no chair or other "
        "furniture of any kind, no computer monitor or desktop computer "
        "of any kind, no object with its own base, pedestal, or stand, "
        "exactly one letter holder in the frame "
        "-- do not duplicate the product or add extra copies of it -- "
        "every prop rendered in sharp, crisp focus with clean solid "
        "edges, no motion blur, no ghosting -- props must not overlap "
        "or cross through each other, each one fully visible in its "
        "own clear space -- FINAL REMINDER: absolutely no object with "
        "its own raised base, pedestal, or stand anywhere in this photo "
        "(no computer monitor, no desktop computer, no monitor stand, "
        "no picture frame stand), not even partially or at the very "
        "edge of the frame -- every prop's shadow stays small and "
        "tightly contained, no wide soft glow or halo around any object"
    ),
    # Companion to BACKGROUND_TEMPLATES["stapler"]. FIRST version (kept
    # as a record, not reused) used the same office-desk-mat framing as
    # background_setting, on the reasoning that a stapler's real in-use
    # context genuinely IS an office desk, not an entryway (unlike the
    # letter holder's own genre swap). That reasoning about the CONTEXT
    # was fine, but this file's own 2026-09-10 debugging of this exact
    # product (see BACKGROUND_TEMPLATES["stapler"]) found the flat-lay
    # desk-mat COMPOSITION itself -- not any specific named prop -- keeps
    # pulling in an iMac, laptop, or tablet no matter which object gets
    # named in the exclusion list, across 12 straight candidates. Reused
    # the SAME fix here rather than re-discovering it: the open-desk-
    # drawer composition proven clean for background_setting (a real
    # wood drawer with a light fabric liner, shot at a slight angle --
    # structurally little room for a monitor to appear in, since most of
    # the frame is drawer walls, not open desktop). Real evidence-of-use
    # prop -- a stapled stack of paper with a visible staple through the
    # corner -- differentiates this image from background_setting's
    # mostly-empty drawer, and stays consistent with this file's
    # established "passive framing beats active gesture" rule (see the
    # binder note elsewhere in this file): the product's pose is frozen
    # at whatever angle the hero photo shows it, and a hand mid-staple
    # would need to reconcile with that fixed angle in a way this
    # pipeline can't support without regenerating the real product.
    "stapler": (
        "Looking down and slightly forward into an OPEN DESK DRAWER from "
        "above, at a slight angle (not perfectly overhead) -- the "
        "drawer's own interior side walls and back wall are clearly "
        "visible on the left, right, and far side of the frame, lined "
        "with a very light gray fabric drawer liner, almost white, with "
        "a subtle visible woven texture -- the drawer's own wood outer "
        "edge and a thin sliver of the desktop above it are visible only "
        "along the very top of the frame -- absolutely no computer "
        "monitor, desktop computer, iMac, laptop, tablet, or any screen "
        "of any kind anywhere in this photo, not even partially visible "
        "at the top edge -- no chair, no person, no hands, no part of a "
        "person's body visible anywhere in the frame -- shot in bright, "
        "even, neutral studio-quality lighting like professional product "
        "photography -- real desk-drawer context resting inside the "
        "drawer alongside the product: a small stack of white printer "
        "paper sheets with one real silver staple visibly through the "
        "top-left corner (evidence of a just-finished task, no hands or "
        "people involved), and a few loose silver paper clips, arranged "
        "naturally around the product, all resting flat on the drawer's "
        "own bottom surface, sized realistically relative to the "
        "product, which is 6.18 inches long and 1.45 inches tall: a "
        "sheet of printer paper is roughly 8.5x11 inches, a paper clip "
        "is roughly 1.5 inches long -- every object casts only a soft, "
        "faint, minimal shadow directly beneath itself, not offset to "
        "any side, tightly contained right under the object with no "
        "wide soft glow or halo effect extending out around any prop -- "
        "no long, dark, or angled directional shadows on any object, no "
        "strong side lighting or warm golden-hour tone -- use soft, "
        "filled studio lighting with real fill light so that dark or "
        "black objects still show visible tonal detail and soft "
        "reflections, never a flat, pure, crushed black with zero "
        "detail -- no text, logos, or watermarks on any objects, exactly "
        "one stapler in the frame -- do not duplicate the product or add "
        "extra copies of it -- every prop rendered in sharp, crisp focus "
        "with clean solid edges, no motion blur, no ghosting -- props "
        "must not overlap or cross through each other, each one fully "
        "visible in its own clear space -- FINAL REMINDER: absolutely no "
        "computer monitor, desktop computer, iMac, laptop, tablet, or "
        "screen of any kind anywhere in this photo, not even partially "
        "or at the very top edge of the frame, and no person, hands, or "
        "chair visible anywhere"
    ),
    # First wall-MOUNTED product in this project (every prior category
    # was a desktop item, shot flat-lay from directly above) -- a
    # flat-lay desk scene would be physically nonsensical for a product
    # that's actually used mounted on a wall. Deliberately does NOT use
    # "flat-lay" or "directly overhead" wording at all: this file's own
    # "background scenes both look the same"/"person's legs" debugging
    # history (see CLAUDE.md) traced that specific bias to the literal
    # phrase "flat-lay" carrying a real-photography convention of
    # including a person's feet/shoes in frame -- a straight-on,
    # front-facing wall shot is a different photographic genre with no
    # known equivalent bias, and also structurally can't show a floor
    # or a person's lower body at all if the camera is framed to show
    # only the wall. Reuses the same "very light, almost white, subtle
    # texture" surface strategy proven to avoid the halo problem, and
    # the same explicit no-person/no-furniture safety clauses proven
    # necessary elsewhere in this file.
    # ROUND 1 (kept as a record, not reused): the version below used
    # "office wall" framing and asked for "no desk/chair/table" only
    # once, near the end. Failed 2 of 3 seeds -- both showed a real desk
    # (one with a chair too) below the product despite that explicit
    # exclusion, and a 3rd seed that technically PASSED the automated
    # geometry check still had a desk visible (that check only looks at
    # the pasted rectangle's own edge/shadow, not general scene content
    # -- a real, known gap, not a bug). Consistent with this file's
    # "flat-lay" finding elsewhere: a strong photographic-genre
    # convention (wall-mounted office organizer shots almost always
    # include the desk beneath them) can override a single negative
    # clause. Revised: dropped "office" entirely (a hallway/entryway
    # wall has no desk association to fight), and moved the furniture
    # exclusion to the very FIRST sentence, repeated twice more, worded
    # as an absolute rather than a list of exclusions.
    "wall file": (
        "This photograph shows NOTHING except a plain wall -- no desk, "
        "no chair, no table, no stool, no bench, no furniture of any "
        "kind is visible anywhere in this image, not even partially, "
        "not even blurred in the background -- a plain, very light gray "
        "painted wall in a home hallway or entryway, almost white but "
        "with a subtle visible texture, filling the entire frame -- the "
        "wall is the only surface visible, no floor, no ceiling, no "
        "corner, no room beyond the wall itself -- the camera is framed "
        "to show only the wall, as if standing directly in front of it "
        "at eye level, filling the whole photo -- no legs, no knees, no "
        "lap, no part of a person's body visible anywhere -- shot in "
        "bright, even, neutral studio-quality lighting like professional "
        "product photography, straight-on, front-facing, NOT an "
        "overhead or flat-lay angle -- a few other items mounted flush "
        "against the same wall, near the edges of the frame: a small "
        "cork bulletin board with a few papers pinned to it, and a small "
        "framed picture -- no calendar, no small hanging tag, chart, or "
        "sign of any kind anywhere in the scene, sized realistically "
        "relative to the product, which is 13 inches wide and 7.16 "
        "inches tall: the cork board is roughly 12x16 inches, the "
        "framed picture is roughly 8x10 inches -- every object mounted "
        "flush against the "
        "wall, casting only a soft, faint, minimal shadow directly "
        "behind itself, not offset to any side -- no long, dark, or "
        "angled directional shadows on any object, no strong side "
        "lighting or warm golden-hour tone -- leave the entire central "
        "70% of the frame (a square area centered in the frame) free of "
        "any props overlapping it -- no text, logos, or watermarks "
        "legible on any objects, no people, hands, legs, or any body "
        "part in the scene, exactly one wall file in the frame -- do "
        "not duplicate the product or add extra copies of it -- every "
        "prop rendered in sharp, crisp focus with clean solid edges, no "
        "motion blur, no ghosting -- props must not overlap or cross "
        "through each other, each one fully visible in its own clear "
        "space -- FINAL REMINDER: absolutely no desk, chair, table, "
        "stool, bench, or any other furniture anywhere in this photo"
    ),
}

# Category -> {commercial setting, home setting}. This was hardcoded to
# "restroom" before, which only made sense for the toilet-paper example --
# every category needs its own pair, or the background prompt ends up
# nonsensical (e.g. a binder "placed in a commercial restroom").
SETTING_TEMPLATES = {
    "toilet paper": {"commercial": "in a commercial restroom", "home": "in a home bathroom"},
    "glue": {"commercial": "on a school or office craft table", "home": "on a home craft table"},
    "paper towels": {"commercial": "in a commercial kitchen", "home": "in a home kitchen"},
    "binder": {"commercial": "on an office desk", "home": "on a home office desk"},
    "scissors": {"commercial": "on an office desk", "home": "on a home desk"},
    "letter holder": {"commercial": "on an office desk", "home": "on a home office desk"},
}
DEFAULT_SETTING = {"commercial": "in a commercial setting", "home": "in a home setting"}

# Category -> FULL background_prompt override (skips the generic
# SETTING_TEMPLATES-based construction below entirely). Only add a
# category here when the generic "product + setting phrase" template
# genuinely isn't the right shape of scene -- e.g. scissors' "surrounded
# by craft scraps" framing doesn't fit the generic template's "resting
# flat on {setting}" sentence structure at all. Most categories should
# NOT need an entry here; the generic template is deliberately reusable.
BACKGROUND_TEMPLATES = {
    # Chosen (2026-08-25) after comparing multiple real candidates side by
    # side (generate_candidates.py) across TWO separate rounds -- a plain
    # "on an office desk" scene kept fabricating a white card under the
    # product no matter what was tried: 3 seeds, and prompt wordings
    # ranging from a soft "not on paper" ask up to an explicit "the
    # scissors touch the bare desk surface directly", 6+ attempts total
    # (full history in CLAUDE.md). The card is accepted as a permanent
    # constraint of this backend for this product, not something worth
    # continuing to fight. What DOES change the result: how much real
    # context surrounds the card -- with genuine desk props (pens, a
    # stapler, a notebook, real wood-grain desk texture) it reads as an
    # intentional flat-lay backdrop instead of an unexplained artifact.
    #
    # SUPERSEDED, same day, by an actual card-free fix: user pushed back
    # again ("is there no way to remove it") -- this string is what the
    # STANDARD inpainting path (ReplicateBackend.generate()) uses and
    # still has SOME card bias, but the real final background_setting.png
    # was produced by a different function entirely, backend.
    # generate_scene_then_composite_product (pure text-to-image scene +
    # manual composite, no product-conditioned inpainting at all -- see
    # CLAUDE.md). That path also needed "bright, even, neutral studio
    # lighting" added explicitly -- without it, the AI-generated scene's
    # own (warmer/moodier) lighting clashed with the real product photo's
    # neutral studio lighting, making the product's genuine light-gray
    # highlights look like a pale halo. Not a masking bug -- confirmed by
    # sampling real product pixels well inside the silhouette (rgb 219,
    # 219, 221, a real bright highlight on the glossy plastic), not just
    # at the edge.
    #
    # SUPERSEDED AGAIN, same day: even after adding a real measured
    # lighting-correction step (backend._match_lighting_to_reference),
    # the user pointed at a simpler, more direct fix -- don't try to
    # color/lighting-match a naturalistic wood texture to the product at
    # all; make the SURFACE itself the same pure white as the hero
    # photo's own measured background (255,255,255). If the two are the
    # same color, there's no boundary left to mismatch. Real desk props
    # (pens, a stapler, a notebook, a plant) stay around the frame's
    # edges for lifestyle context; only the surface directly under/around
    # the product needs to be white.
    #
    # ARCHITECTURE CHANGE, same day: even with a matching white surface,
    # compositing kept surfacing new edge-level defects (a residual tint
    # in the holes, jagged edge noise, local background non-uniformity)
    # because the underlying method -- segment out just the product,
    # paste that organic/holed silhouette pixel-by-pixel -- kept exposing
    # new ways for a complex shape to disagree with its surroundings.
    # Fixed by request: `generate_scene_then_composite_product` now
    # pastes the ENTIRE hero photo (product + its own already-correct
    # white background, exactly as photographed) as one simple rectangle
    # cropped to the product's bbox (not the whole square hero photo --
    # a full-photo paste carried a lot of surrounding white space for a
    # narrow product like closed scissors, wide enough to visibly
    # overlap nearby props) -- see that function's docstring and
    # CLAUDE.md for the full account.
    # Shadow-consistency clause added 2026-08-26, at the user's direct
    # request ("make sure the shadows of other objects match the shadow
    # of the hero object"). The product's own contact shadow is a
    # synthetic, soft, symmetric ellipse drawn directly beneath it
    # (backend.generate_scene_then_composite_product, tuned earlier this
    # session to match a near-overhead light) -- but the AI-generated
    # props around it are free to render whatever lighting the model
    # defaults to per-object, with no guarantee it matches. Confirmed a
    # real, visible mismatch on the actual promoted background_setting
    # image: the stapler cast a hard-edged, clearly directional drop
    # shadow (offset well to one side), while the product's own shadow
    # is soft and centered -- looks like two different light sources in
    # one photo. Fixed the same way earlier lighting-mismatch problems
    # in this session were fixed (see CLAUDE.md's lighting-match notes)
    # -- describe the desired shadow behavior explicitly in the prompt,
    # since the generic "bright, even, neutral studio lighting" phrase
    # already there wasn't specific enough to constrain per-object
    # shadow shape/direction, only overall brightness/color temperature.
    "scissors": (
        "a plain white table surface, pure white like white paper, with a "
        "few pens, a stapler, and a small notebook arranged naturally near "
        "the edges of the frame, flat-lay photography shot from directly "
        "above -- the props sized realistically relative to the scissors, "
        "which are 8 inches long: a standard pen is roughly 5-6 inches, a "
        "standard office stapler is roughly 7-8 inches (about as long as "
        "the scissors, not noticeably smaller), a small notebook is "
        "roughly 5x7 inches -- bright, even, neutral studio lighting like "
        "professional product photography, directly overhead -- every "
        "object, including the pens, stapler, and notebook, casts only a "
        "soft, faint, minimal shadow directly beneath itself, not offset "
        "to any side -- no long, dark, or angled directional shadows on "
        "any object, no strong side lighting -- the entire table surface "
        "itself is solid white, matching a white studio backdrop, no wood "
        "grain, no colored or textured surface -- keep the props well away "
        "from the center of the frame, near the very edges -- no text, "
        "logos, or watermarks on any objects, no people in the scene, "
        "exactly one scissors in the frame -- do not duplicate the product "
        "or add extra copies of it"
    ),
    # Companion to USAGE_TEMPLATES["notebook"] above -- same props/scene
    # concept (office desk, pen, sticky notes, coffee), same proven
    # safety scaffolding. See that entry's comment for why the generic
    # fallback wasn't good enough on a real render.
    "notebook": (
        "a plain white office desk surface, pure white like white paper, "
        "with a pen, a small stack of sticky notes, and a cup of coffee "
        "arranged naturally near the edges of the frame, flat-lay "
        "photography shot from directly above -- the props sized "
        "realistically relative to the product, which is 9.5 inches "
        "tall: a standard pen is roughly 5-6 inches, a stack of sticky "
        "notes is roughly 3x3 inches, a coffee mug is roughly 3-4 "
        "inches tall, noticeably shorter than the product -- bright, "
        "even, neutral studio lighting like professional product "
        "photography, directly overhead -- every prop, including any "
        "pens, must be a color that visibly contrasts against the "
        "white surface (never white, cream, or another near-white "
        "shade itself) so nothing blends invisibly into the background "
        "-- every object casts only a soft, faint, minimal shadow "
        "directly beneath itself, not offset to any side -- no long, "
        "dark, or angled directional shadows on any object, no strong "
        "side lighting -- the entire desk surface itself is solid "
        "white, matching a white studio backdrop, no wood grain, no "
        "colored or textured surface in the center -- leave the entire "
        "central 80% of the frame (a square area centered in the "
        "frame) completely bare white, with no props overlapping it at "
        "all -- every prop must be a small, compact object positioned "
        "entirely within the outer border area of the frame, with "
        "generous clear space between each prop and the product in the "
        "center, spread evenly around all four edges, not clustered in "
        "one spot -- no text, logos, or watermarks on any objects, no "
        "people or hands in the scene, exactly one notebook in the "
        "frame -- CRITICAL: there must be only one notebook-like object "
        "anywhere in the entire image -- do not render any additional "
        "notebook, notepad, journal, planner, sketchbook, diary, or any "
        "other bound-paper object anywhere in the frame, not even "
        "partially visible, cropped at an edge, or in the background -- "
        "every other prop must be a genuinely different KIND of object "
        "(writing tools, a plant, a cup, eyewear), never another book "
        "or notebook-shaped item -- every prop rendered in sharp, crisp "
        "focus with clean solid edges, no motion blur, no ghosting, no "
        "faded or partially-transparent double image of any object -- "
        "props must not overlap or cross through each other, each one "
        "fully visible in its own clear space"
    ),
    # Same proven white-surface scaffolding as scissors/notebook above --
    # First attempt (2026-08-27) reused the scissors/notebook white-surface
    # scaffolding verbatim -- safe, but the user explicitly rejected the
    # result as not looking like "an actual scene" (a bare white backdrop
    # with 2-3 props at the edges reads as a studio product shot, not a
    # real desk). Real photos were used instead for that round. Revised
    # 2026-08-28, at the user's direct request for "actual scenes that
    # make sense": first tried a genuine light wood desk with real office
    # context (laptop edge, notebook, mug, plant) -- this reintroduced the
    # exact risk the white-surface version existed to avoid: a real
    # product photographed on pure white (255,255,255) composited onto a
    # non-white surface shows a visible soft white glow/halo at the
    # boundary (confirmed on every seed tried, not just some -- see the
    # long "residual halo" debugging history above for the scissors SKU,
    # which hit the identical problem). That attempt also fabricated a
    # person's legs/knees visible under the desk edge on every seed
    # (fixed with an explicit "no gap/underside/legs/knees visible"
    # clause -- worked immediately, 0/3 candidates after the fix).
    # SECOND REVISION, same day, at the user's explicit choice (offered
    # "lighter/less-textured surface" as a middle ground between full
    # wood grain and pure white, rather than reverting to real photos):
    # a very light gray fabric desk mat instead of wood grain -- much
    # closer to the product's own true white so the halo has far less
    # color/tone to bridge, while still reading as a real desk surface
    # (visible weave texture) rather than a flat studio backdrop. Still
    # relies on `_match_lighting_to_reference` (applied automatically by
    # `generate_scene_then_composite_product`) for the remaining gap.
    # Check any real render at 4x contrast around the product's own edge
    # before promoting -- same verification technique documented earlier
    # in this file for exactly this failure mode.
    "letter holder": (
        "This photograph contains NO object anywhere in the frame that "
        "has its own raised base, pedestal, stand, or riser of any kind "
        "-- every single prop must be a simple, self-contained object "
        "that lies or sits flat directly on the mat with no separate "
        "support structure underneath or behind it (this rules out any "
        "computer monitor, desktop computer, iMac, monitor stand, "
        "picture frame stand, phone stand, or anything similar) -- a "
        "very light gray fabric desk mat, almost white but with a "
        "subtle visible woven texture, filling the entire frame edge to "
        "edge -- the desk mat surface is the only thing visible, no gap, "
        "edge, or underside of the desk visible anywhere in the frame, "
        "no floor, no legs, no knees, no lap, no part of a person's body "
        "visible anywhere, not even partially, not even at the very "
        "bottom or corners of the frame -- absolutely no chair, office "
        "chair, seat, stool, or any piece of furniture other than the "
        "desk mat itself visible anywhere in the frame, including at "
        "the very bottom edge or any corner -- also absolutely no "
        "computer monitor, desktop computer, iMac, or any computer "
        "screen of any kind anywhere in the frame, not even partially "
        "cropped at an edge -- shot in bright, "
        "even, neutral studio-quality lighting like professional product "
        "photography, directly overhead, flat-lay style -- real office "
        "context visible near the edges of the frame: the corner of a "
        "laptop keyboard, an open notebook with visible handwriting, a "
        "ceramic coffee mug, and a small potted plant, arranged "
        "naturally near the edges of the frame, all fully on top of the "
        "desk mat, sized realistically relative to the product, which is "
        "7.1 inches wide and 5.2 inches tall: a laptop keyboard deck is "
        "roughly 12-13 inches wide, a notebook is roughly 6x9 inches, a "
        "coffee mug is roughly 3-4 inches tall -- every object casts "
        "only a soft, faint, minimal shadow directly beneath itself, not "
        "offset to any side, tightly contained right under the object "
        "with no wide soft glow or halo effect extending out around any "
        "prop -- no long, dark, or angled directional "
        "shadows on any object, no strong side lighting or warm "
        "golden-hour tone -- use soft, filled studio lighting with real "
        "fill light so that dark or black objects still show visible "
        "tonal detail and soft reflections, never a flat, pure, crushed "
        "black with zero detail -- leave the entire central 70% of the frame "
        "(a square area centered in the frame) free of any props "
        "overlapping it -- no text, logos, or watermarks on any objects, "
        "no people, hands, legs, or any body part in the scene, no "
        "chair or other furniture of any kind, no computer monitor or "
        "desktop computer of any kind, no object with its own base, "
        "pedestal, or stand, exactly "
        "one letter holder in the frame -- do not duplicate the product "
        "or add extra copies of it -- every prop rendered in sharp, "
        "crisp focus with clean solid edges, no motion blur, no "
        "ghosting -- props must not overlap or cross through each "
        "other, each one fully visible in its own clear space"
    ),
    # First attempt (kept as a record, not reused): reused "letter
    # holder"'s exact scaffolding wholesale, only swapping props/
    # dimensions. FAILED 4 of 5 candidates across TWO rounds (a bare
    # exclusion, then the same exclusion repeated as a FINAL REMINDER --
    # the exact fix that worked for letter holder's own monitor bias on
    # its usage image) -- every failure showed a real iMac monitor (one
    # also a laptop + office chair), despite an explicit, twice-repeated
    # "no computer monitor" clause. This is this file's own established
    # "24/24 [or here, a smaller but still overwhelming majority] means
    # structural, not seed luck" signature (see the mesh_letter_holder
    # saga elsewhere in this file) -- the "flat-lay office desk" GENRE
    # itself carries too strong a trained association with a computer
    # workstation for wording alone to override, the same lesson already
    # learned once on this exact scaffolding for a different product.
    # FIX: genre change, not more wording -- reframed from an office desk
    # to a mail/paperwork prep surface (packing a document, not typing at
    # a computer), matching the same lever that fixed letter holder's own
    # usage image (office desk -> home entryway). The monitor/computer
    # exclusion is now the FIRST sentence, not buried mid-prompt or only
    # added as a trailing reminder -- also matching the technique already
    # proven to work elsewhere in this file.
    # SECOND revision (2026-09-10), same day: the paperwork-prep-surface
    # genre change above fixed the specific iMac bias (0/6 candidates
    # showed one) but a broader "personal electronics near a desk mat"
    # bias immediately took its place -- a laptop or tablet leaked into
    # 4 of 6 candidates across two more seed batches, and one more
    # showed the iMac again. Consistent with this file's repeated
    # finding: the "flat-lay desk surface" COMPOSITION itself (not any
    # one named object) carries the trained association, so swapping
    # which desk-adjacent object gets named in the exclusion list just
    # relocates the leak rather than closing it.
    # THIRD revision, a structurally different composition rather than
    # another desk-surface variant: the product sits INSIDE an open desk
    # drawer, shot from a slightly elevated angle with the drawer's own
    # interior walls visible on most sides and only a thin sliver of
    # desktop at the very top edge of frame -- directly modeled on a
    # real reference example (a Northwind #16 Rubber Bands secondary image,
    # shared by the user 2026-09-09) that used exactly this composition
    # successfully for a comparably small, simple office-supply product.
    # A drawer interior has structurally little room for a monitor or
    # laptop to appear in at all (most of the frame is drawer walls, not
    # open desktop), which is the actual mechanism this is expected to
    # fix, not just another wording variant of the same flat-lay shot.
    "stapler": (
        "Looking down and slightly forward into an OPEN DESK DRAWER from "
        "above, at a slight angle (not perfectly overhead) -- the "
        "drawer's own interior side walls and back wall are clearly "
        "visible on the left, right, and far side of the frame, lined "
        "with a very light gray fabric drawer liner, almost white, with "
        "a subtle visible woven texture -- the drawer's own wood outer "
        "edge and a thin sliver of the desktop above it are visible only "
        "along the very top of the frame -- absolutely no "
        "computer monitor, desktop computer, iMac, laptop, tablet, or "
        "any screen of any kind anywhere in this photo, not even "
        "partially visible at the top edge -- no chair, no person, no "
        "hands, no part of a person's body visible anywhere in the "
        "frame -- shot in bright, even, neutral studio-quality lighting "
        "like professional product photography -- real desk-drawer "
        "context resting inside the drawer alongside the product: a "
        "small neat stack of pastel sticky notes, a few loose silver "
        "paper clips, and a single pen lying flat, arranged naturally "
        "around the product, all resting flat on the drawer's own "
        "bottom surface, sized realistically relative to the product, "
        "which is 6.18 inches long and 1.45 inches tall: a sticky-note "
        "pad is roughly 3x3 inches, a paper clip is roughly 1.5 inches "
        "long, a pen is roughly 5.5 inches long -- every object casts "
        "only a soft, faint, minimal shadow directly beneath itself, not "
        "offset to any side, tightly contained right under the object "
        "with no wide soft glow or halo effect extending out around any "
        "prop -- no long, dark, or angled directional shadows on any "
        "object, no strong side lighting or warm golden-hour tone -- use "
        "soft, filled studio lighting with real fill light so that dark "
        "or black objects still show visible tonal detail and soft "
        "reflections, never a flat, pure, crushed black with zero "
        "detail -- no text, logos, or watermarks on any objects, exactly "
        "one stapler in the frame -- do not duplicate the product or add "
        "extra copies of it -- every prop rendered in sharp, crisp focus "
        "with clean solid edges, no motion blur, no ghosting -- props "
        "must not overlap or cross through each other, each one fully "
        "visible in its own clear space -- FINAL REMINDER: absolutely no "
        "computer monitor, desktop computer, iMac, laptop, tablet, or "
        "screen of any kind anywhere in this photo, not even partially "
        "or at the very top edge of the frame, and no person, hands, or "
        "chair visible anywhere"
    ),
    # Companion to USAGE_TEMPLATES_CLOSED["wall file"] -- same wall-
    # mounted, straight-on (NOT flat-lay) safety scaffolding, but a
    # deliberately different prop set (a coat hook + bag, a small
    # mirror, a wall planter, vs. the in_use version's cork board +
    # calendar + framed picture) so the two images don't share the
    # "both look the same" structural problem found and fixed on the
    # mesh_letter_holder SKU earlier this session.
    # ROUND 1 (kept as a record): "office wall" framing, furniture
    # exclusion stated only once near the end -- 2 of 3 seeds showed a
    # real desk below the product anyway (a 3rd, technically-PASSing
    # seed did too -- the automated check doesn't look at general scene
    # content, only the pasted rectangle's own edge/shadow). Revised
    # the same way as USAGE_TEMPLATES_CLOSED["wall file"]: dropped
    # "office", furniture exclusion moved to the first sentence and
    # repeated at the end.
    "wall file": (
        "This photograph shows NOTHING except a plain wall -- no desk, "
        "no chair, no table, no stool, no bench, no furniture of any "
        "kind is visible anywhere in this image, not even partially, "
        "not even blurred in the background -- a plain, very light gray "
        "painted wall in a home hallway or entryway, almost white but "
        "with a subtle visible texture, filling the entire frame -- the "
        "wall is the only surface visible, no floor, no ceiling, no "
        "corner, no room beyond the wall itself -- the camera is framed "
        "to show only the wall, as if standing directly in front of it "
        "at eye level, filling the whole photo -- no legs, no knees, no "
        "lap, no part of a person's body visible anywhere -- shot in "
        "bright, even, neutral studio-quality lighting like professional "
        "product photography, straight-on, front-facing, NOT an "
        "overhead or flat-lay angle -- a few other items mounted flush "
        "against the same wall, near the edges of the frame: a single "
        "wall-mounted coat hook with a canvas tote bag hanging from it, "
        "a small round wall mirror, and a small wall-mounted planter "
        "with a trailing plant, sized realistically relative to the "
        "product, which is 13 inches wide and 7.16 inches tall: the "
        "tote bag is roughly 12-14 inches tall, the round mirror is "
        "roughly 10-12 inches across, the wall planter is roughly 5-6 "
        "inches wide -- every object mounted flush against the wall, "
        "casting only a soft, faint, minimal shadow directly behind "
        "itself, not offset to any side -- no long, dark, or angled "
        "directional shadows on any object, no strong side lighting or "
        "warm golden-hour tone -- leave the entire central 70% of the "
        "frame (a square area centered in the frame) free of any props "
        "overlapping it -- no text, logos, or watermarks legible on any "
        "objects, no people, hands, legs, or any body part in the "
        "scene, exactly one wall file in the frame -- do not duplicate "
        "the product or add extra copies of it -- every prop rendered "
        "in sharp, crisp focus with clean solid edges, no motion blur, "
        "no ghosting -- props must not overlap or cross through each "
        "other, each one fully visible in its own clear space -- FINAL "
        "REMINDER: absolutely no desk, chair, table, stool, bench, or "
        "any other furniture anywhere in this photo"
    ),
}

# (category, brand) -> full-string override, checked BEFORE the plain
# category-level BACKGROUND_TEMPLATES/USAGE_TEMPLATES above. Added
# 2026-08-26, at the user's request, specifically to stop different
# PRODUCTS in the same category (not color variants of the same
# product) from sharing an identical staged scene -- confirmed by this
# point in the project that three real scissors SKUs (two color variants
# of one Northwind product, plus a separate, lower-tier Northwind-branded
# product) had all been using the exact same office-desk/classroom-desk
# scene concept, keyed only by category. Deliberately scoped to (category,
# brand), not (category, sku): color variants of the SAME physical
# product (the two Northwind scissors) are meant to keep sharing a scene --
# that's realistic (real Amazon color-variant listings commonly reuse
# identical staged photography) and avoids re-spending the per-scene
# debugging effort this session already paid down for that product.
# Genuinely different products/brands are the ones that warrant a
# distinct scene. Keys are lowercased to match how `details.get("brand")`
# is looked up below.
BACKGROUND_TEMPLATES_BY_BRAND: dict[tuple[str, str], str] = {
    # Northwind' plain black "All Purpose Scissors" -- a lower-tier,
    # general-household product (per its own real listing copy: "Keep
    # your home or office ready for a range of projects"), a genuinely
    # different product from the Northwind titanium-coated line above, not
    # just a different color of the same one. Swapped the Northwind
    # scene's premium "office desk with fountain pens/stapler/notebook"
    # concept for an everyday household-utility one (packing tape,
    # twine, mail) to match that different positioning -- reuses every
    # safety clause already proven on the Northwind scene (anti-
    # duplication, sharp-focus, shadow-consistency, clear-zone spacing),
    # just with a different setting and prop set.
    ("scissors", "northwind"): (
        "a plain white kitchen or utility counter surface, pure white "
        "like white paper, with a roll of packing tape, a small ball of "
        "garden twine, and a small stack of envelopes arranged naturally "
        "near the edges of the frame, flat-lay photography shot from "
        "directly above -- the props sized realistically relative to "
        "the product, which is 8 inches long: a roll of packing tape is "
        "roughly 3-4 inches across, a ball of twine is roughly 2-3 "
        "inches across, a stack of envelopes is roughly 4x9 inches, "
        "noticeably longer than the tape roll but shorter than the "
        "product -- bright, even, neutral studio lighting like "
        "professional product photography, directly overhead -- every "
        "object, including the tape roll, twine, and envelopes, casts "
        "only a soft, faint, minimal shadow directly beneath itself, "
        "not offset to any side -- no long, dark, or angled directional "
        "shadows on any object, no strong side lighting -- the entire "
        "counter surface itself is solid white, matching a white studio "
        "backdrop, no wood grain, no colored or textured surface in the "
        "center -- leave the entire central 70% of the frame (a square "
        "area centered in the frame) completely bare white, with no "
        "props overlapping it at all -- every prop must be a small, "
        "compact object positioned entirely within the outer border "
        "area of the frame, with clear empty space between each prop "
        "and the product in the center, spread evenly around all four "
        "edges, not clustered in one spot -- no text, logos, or "
        "watermarks on any objects, no people in the scene, exactly one "
        "scissors in the frame -- do not duplicate the product or add "
        "extra copies of it -- every prop rendered in sharp, crisp "
        "focus with clean solid edges, no motion blur, no ghosting, no "
        "faded or partially-transparent double image of any object -- "
        "props must not overlap or cross through each other, each one "
        "fully visible in its own clear space"
    ),
}

USAGE_TEMPLATES_BY_BRAND: dict[tuple[str, str], str] = {
    # Same passive, evidence-of-use framing this session already
    # established for the Northwind line (no hands -- a hero photo's fixed
    # pose can't support a real gesture), but showing evidence of
    # general HOUSEHOLD tasks (an opened envelope, a cut piece of
    # twine, a torn strip of tape) instead of a craft/classroom project
    # -- matching this product's own "home or office, a range of
    # projects" positioning rather than reusing Northwind's classroom
    # framing verbatim.
    ("scissors", "northwind"): (
        "a plain white utility counter surface, pure white like white "
        "paper, with a few small household items -- an opened envelope "
        "with a clean cut edge, a short cut piece of twine, and a torn "
        "strip of packing tape, evidence of everyday household cutting "
        "tasks -- arranged naturally near the edges of the frame, "
        "flat-lay photography shot from directly above -- the props "
        "sized realistically relative to the product, which is 8 "
        "inches long: an envelope is roughly 4x9 inches, noticeably "
        "longer than the product, a cut piece of twine is roughly 6-7 "
        "inches, a torn strip of tape is roughly 3-4 inches -- bright, "
        "even, neutral studio lighting like professional product "
        "photography, directly overhead -- every object casts only a "
        "soft, faint, minimal shadow directly beneath itself, not "
        "offset to any side -- no long, dark, or angled directional "
        "shadows on any object, no strong side lighting -- the entire "
        "counter surface itself is solid white, matching a white studio "
        "backdrop, no wood grain, no colored or textured surface in the "
        "center -- leave the entire central 70% of the frame (a square "
        "area centered in the frame) completely bare white, with no "
        "props overlapping it at all -- every prop must be a small, "
        "compact object (no large flat sheets of paper) positioned "
        "entirely within the outer border area of the frame, with "
        "clear empty space between each prop and the product in the "
        "center, spread evenly around all four edges, not clustered in "
        "one spot -- no text, logos, or watermarks on any objects, no "
        "people or hands in the scene, exactly one of the product in "
        "the frame -- do not add any other similar tools or duplicate "
        "copies of the product anywhere in the scene -- every prop "
        "rendered in sharp, crisp focus with clean solid edges, no "
        "motion blur, no ghosting, no faded or partially-transparent "
        "double image of any object -- props must not overlap or cross "
        "through each other, each one fully visible in its own clear "
        "space"
    ),
}


def _real_size_clause(details: dict) -> str:
    """
    A real, per-product size anchor built from `details["real_dimensions"]`
    (populated automatically from ProductHub's own itemLength/itemWidth/
    itemHeight -- see product_api.NorthwindPIMBackend).

    Why this exists, 2026-09-17: every hand-curated category template in
    this file already states concrete inch numbers for the product AND
    its props, because this project confirmed the hard way that "sized
    realistically" as a standalone instruction is NOT reliable -- it has
    only ever worked when paired with real numbers (see CLAUDE.md,
    "in_use's proportional sizing still needed real numbers, not a
    generic phrase", where a pencil rendered at ~5in against a real 8in
    product until actual figures were added). But the GENERIC fallback
    template -- the one every newly-onboarded product uses until someone
    writes it a category entry -- had no size information at all, so
    those products got exactly the unreliable phrasing, with no anchor
    for the model to scale props against.

    Deliberately states only the product's OWN real measurements and
    asks for props to be scaled against them, rather than naming
    specific prop sizes: the generic template doesn't name specific
    props, so there's nothing concrete to attach numbers to. Returns ""
    when no real dimensions are on file (common -- ProductHub genuinely
    leaves these empty for some products), so the prompt is never
    padded with invented measurements.
    """
    dims = details.get("real_dimensions") or {}
    parts = []
    for key, word in (("length", "long"), ("width", "wide"), ("height", "tall")):
        val = dims.get(key)
        if isinstance(val, (int, float)) and val > 0:
            parts.append(f"{val:g} inches {word}")
    if not parts:
        return ""
    return (
        f" The product itself is really about {', '.join(parts)} -- every other object in "
        f"the scene must be sized realistically against those real measurements, neither "
        f"noticeably too large nor too small relative to the product."
    )


# ProductHub's `merchantCategory` is a MERCHANDISING label, not a noun fit
# for an image prompt, and the generic scene template interpolates it
# directly. Measured consequence (24581662, 2026-10-01): its category is
# literally "Gel RT Pens", so the prompt read "Gel RT Pens shown
# naturally placed ... exactly one Gel RT Pens in the frame" -- and the
# generated scene came back with props carrying garbled "Gel RT Pens"
# and "GeL RT" text painted on them. The prompt already said "no added
# logos, text, watermarks", which did not help: the model was not
# inventing that text, it was echoing the product name we handed it.
#
# This generalises a fix already applied once, narrowly, for the
# scissors SKU ("stopped naming 'scissors' literally in the
# size-guidance sentence, uses 'the product' instead") and never carried
# across to the template itself.
#
# Two classes of problem, both handled here:
#   * brand / product-line tokens the model will render as text
#     (4 of 142 products, e.g. "Gel RT Pens", "Northwind & Staple Removers")
#   * shouty or abbreviated merchandising strings that make a poor
#     prompt noun ("VERTICAL METAL FILE CAB", "FOLDED TOWEL")
_BRAND_TOKENS = (
    "Northwind", "Northwind", "northwind", "perk", "coastwide", "pick me up",
    "true clear", "progel", "gel rt", "nxt technologies", "quill",
    "hammermill", "avery", "post-it", "scotch", "bic", "sharpie",
)
_CATEGORY_FIXUPS = {
    "cab": "cabinet", "fold": "folder", "folders": "folders",
    "accessories": "accessories",
}


def _scene_noun(category: str, title: str = "") -> str:
    """A plain generic noun for the product, safe to put in a prompt.

    Never returns a brand or product-line name, because anything that
    reads as a proper noun is liable to be rendered as literal text on
    the props. Falls back to "product", which is always safe -- a vague
    prompt is a far smaller problem than fabricated branding.
    """
    import re
    c = (category or "").strip().lower()
    if not c:
        return "product"
    for b in _BRAND_TOKENS:
        c = c.replace(b, " ")
    c = c.replace("&", " ")
    c = re.sub(r"[^a-z0-9 ]+", " ", c)
    words = [_CATEGORY_FIXUPS.get(w, w) for w in c.split() if w]
    # Drop anything that still looks like a model/line code (e.g. "rt").
    words = [w for w in words if not (len(w) <= 2 and not w.isdigit())]
    out = " ".join(words).strip()
    return out or "product"


def _real_color_clause(details: dict) -> str:
    """State the product's real color, and that other instances share it.

    `color` is on file for 126 of 142 products and brief.py never read
    it. Measured consequence (24581662, 2026-10-01): the generic scene
    template described the product with no color at all, and the scene
    came back staging the black pen in a pot of green, pink, blue and
    orange pens -- misrepresenting what is actually sold. The checker
    caught it; nothing in the prompt had tried to prevent it.

    Appended to the GENERIC fallback only -- every curated category
    template already describes its own scene in full.

    Returns "" when no color is on file (16 products, including, as it
    happens, the pen that surfaced this). A prompt padded with an
    invented color would be far worse than a vague one.
    """
    c = (details.get("color") or "").strip()
    if not c:
        return ""
    return (f" The product is {c.lower()} -- any other item of the same kind "
            f"in the scene must also be {c.lower()}, never a different color.")


def build_scene_brief(title: str, details: dict, *, has_open_photo: bool = True) -> dict:
    """
    details: free-form dict of product attributes, e.g.
        {"category": "toilet paper", "dimensions": {...}, "features": [...]}
    has_open_photo: whether a genuine "opened" hero photo was provided.
        When False, the usage prompt is restricted to what's achievable
        from the closed/as-photographed product -- no interior/open view,
        since there's no real photo to back that up.

    Returns:
        {
          "background_prompt": str,   # for the background/setting image
          "usage_prompt": str,        # for the in-use image
          "context": "commercial" | "home",
        }
    """
    context = _classify_context(title, details)
    category = details.get("category", "product")
    brand_key = (category.lower(), details.get("brand", "").lower())

    if brand_key in BACKGROUND_TEMPLATES_BY_BRAND:
        background_prompt = BACKGROUND_TEMPLATES_BY_BRAND[brand_key]
    elif category.lower() in BACKGROUND_TEMPLATES:
        background_prompt = BACKGROUND_TEMPLATES[category.lower()]
    else:
        setting = SETTING_TEMPLATES.get(category.lower(), DEFAULT_SETTING)[context]
        noun = _scene_noun(category, title)
        # Real per-product size anchor appended ONLY to this generic
        # fallback -- every curated category template above already
        # states its own concrete inch numbers by hand, so adding it
        # there too would duplicate (and could contradict) them.
        background_prompt = (
            f"{noun} shown naturally placed {setting}, resting flat directly on the "
            f"surface -- not balanced, propped, or stacked on any other object -- "
            f"realistic lighting, no added logos, text, watermarks, or packaging in the "
            f"scene, exactly one {noun} in the frame -- do not duplicate the product "
            f"or add extra copies of it"
            f"{_real_size_clause(details)}"
            f"{_real_color_clause(details)}"
        )
    # This generic template used to say "true to the packaging shown" here
    # (meant as "stay faithful to the real product's look") -- that exact
    # phrase made the model fabricate an entire fake retail box with
    # garbled brand text on a real render (root cause and full history in
    # CLAUDE.md, "brief.py -- two real 'packaging' prompt bugs...").
    # Replaced with the "no ... packaging in the scene" wording above.
    # A separate "not on a sheet of paper/mat/tray" clause was also tried
    # and reverted here -- didn't fix the model's habit of staging small
    # products on a white card, and one attempt made things worse
    # (fabricated a logo onto the card itself). See CLAUDE.md,
    # "background_setting -- accepted the product-on-a-small-card
    # staging...", for the full account and why BACKGROUND_TEMPLATES
    # above (adding real context instead of trying to remove the card)
    # turned out to be the actual fix for scissors specifically.
    if has_open_photo:
        if brand_key in USAGE_TEMPLATES_BY_BRAND:
            usage_prompt = USAGE_TEMPLATES_BY_BRAND[brand_key]
        else:
            usage_prompt = USAGE_TEMPLATES.get(
                category.lower(),
                f"the {_scene_noun(category, title)} being used in a typical {context} setting"
                f"{_real_size_clause(details)}"
                f"{_real_color_clause(details)}",
            )
    else:
        usage_prompt = USAGE_TEMPLATES_CLOSED.get(
            category.lower(),
            f"the {_scene_noun(category, title)} placed within reach in a "
            f"typical {context} setting"
            f"{_real_size_clause(details)}"
            f"{_real_color_clause(details)}",
        )
    # Suppression suffix for added logos/text/watermarks -- was missing
    # here entirely (a real gap, not new to any one category), confirmed
    # by a live run fabricating a "WATERMARK" logo graphic into an
    # in_use image with no such clause in its prompt at all. Deliberately
    # NOT reusing background_prompt's exact suffix wording, though --
    # that one also says "true to the packaging shown", which reads fine
    # there (there's a real product being stayed faithful to) but a
    # first attempt at copying it here backfired badly: with no actual
    # packaging in an in-use scene, the model read "packaging" as an
    # instruction to RENDER packaging, and fabricated an entire fake box
    # with garbled text -- a worse artifact than the one being fixed.
    # Not yet re-confirmed with a live render after this edit -- see
    # CLAUDE.md before assuming this wording is final.
    usage_prompt = f"{usage_prompt}, no added logos, text, watermarks, or packaging in the scene"

    return {
        "background_prompt": background_prompt,
        "usage_prompt": usage_prompt,
        "context": context,
    }


def _classify_context(title: str, details: dict) -> str:
    text = f"{title} {details}".lower()
    return "commercial" if any(k in text for k in COMMERCIAL_KEYWORDS) else "home"
