"""Smoke test: every Streamlit page renders without raising.

Not a behavior test -- it proves each page's code path runs end to end
against whatever local data is present, with no network, and produces
output instead of an unhandled exception. This is the check that catches
a page broken by a refactor (a renamed helper, a bad import) before it
reaches a reviewer. The pages are built to degrade gracefully offline
(e.g. "No alerts yet"), so a clean render is the right bar.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT

PAGES = [
    "page_home",
    "page_catalog",
    "page_generate",
    "page_review_queue",
    "page_curated_content",
    "page_curated_review",
    "page_discrepancies",
    "page_listing_alerts",
    "page_multipack_listings",
    "page_price_benchmark",
]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    script = f"import sys; sys.path.insert(0, {str(ROOT)!r})\nfrom pipeline import app\napp.{page}()\n"
    at = AppTest.from_string(script, default_timeout=90).run()
    assert not at.exception, f"{page} raised: {at.exception}"
