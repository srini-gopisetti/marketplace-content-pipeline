"""Single source of truth for the repo root.

Modules used to each compute ``Path(__file__).resolve().parent`` and assume
it was the repo root. Now that they live in sub-packages, that assumption no
longer holds, so they import ``REPO_ROOT`` from here instead. The data dirs
(product_data/, reports/, review_data/, curated_listings/, output/) all live
at the repo root, beside the ``pipeline`` package.
"""
from pathlib import Path

# pipeline/paths.py -> pipeline/ -> repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
