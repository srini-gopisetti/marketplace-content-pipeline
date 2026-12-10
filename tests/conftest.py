"""Put the project root on sys.path so tests import the flat modules."""
import sys
from pathlib import Path

import pytest

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _demo_env(monkeypatch):
    """Default the suite to offline demo mode (fixture warehouse + mock
    product/image backends) so `pytest` is green with no services. Tests
    that exercise a real code path (e.g. the Snowflake auth selector) opt
    out by deleting these in their own setup."""
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("PRODUCT_API_BACKEND", "mock")
    monkeypatch.setenv("IMAGE_GEN_BACKEND", "mock")
