"""
Upscaling for hero images that come in under the resolution threshold.

Two tiers, because they solve different problems:

  1. Classic interpolation (Lanczos) -- free, instant, Pillow-only.
     Resamples pixels; does NOT invent new detail. Fine for a modest
     shortfall (e.g. 1200px -> 1600px) on an already-sharp photo.

  2. Model-based super-resolution -- actually reconstructs/synthesizes
     plausible detail, needed when the source is meaningfully too small
     or soft for resampling alone to fix. Stubbed the same way
     backend.py stubs Bedrock/Databricks: wire in once a hosting option
     is picked. Real-ESRGAN on Replicate is the most common path; check
     whether Bedrock or Databricks Model Serving end up offering a
     dedicated upscaler once access is sorted.
"""
from __future__ import annotations

from PIL import Image


def upscale_classic(image: Image.Image, target_dim: int) -> Image.Image:
    """Lanczos resample so the short side reaches target_dim. Quality holds
    up to roughly 1.5x; gets visibly soft beyond that -- see auto_upscale."""
    w, h = image.size
    scale = target_dim / min(w, h)
    if scale <= 1.0:
        return image
    new_size = (round(w * scale), round(h * scale))
    return image.resize(new_size, Image.LANCZOS)


def upscale_model(image: Image.Image, target_dim: int) -> Image.Image:
    """
    Model-based super-resolution for shortfalls too large for classic
    resampling to fix cleanly.
    TODO: wire to Real-ESRGAN (Replicate) or an upscale model on
    Bedrock/Databricks once access + hosting choice is confirmed.
    """
    raise NotImplementedError("Wire up a super-resolution model once a hosting option is confirmed")


def auto_upscale(image: Image.Image, target_dim: int, *, allow_model: bool = False) -> Image.Image:
    """
    Routes to classic or model-based upscaling depending on how far under
    target the image is. Small shortfall -> classic, always available.
    Larger shortfall -> model-based if allow_model=True and it's wired up;
    otherwise falls back to classic and accepts the softness rather than
    failing outright.
    """
    w, h = image.size
    scale_needed = target_dim / min(w, h)
    if scale_needed <= 1.0:
        return image
    if scale_needed <= 1.5 or not allow_model:
        return upscale_classic(image, target_dim)
    try:
        return upscale_model(image, target_dim)
    except NotImplementedError:
        return upscale_classic(image, target_dim)
