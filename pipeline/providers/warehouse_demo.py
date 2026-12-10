"""Offline fixture backend for the data warehouse (DEMO_MODE).

Every warehouse query in this app funnels through one seam --
``sqp_snowflake.connect()`` -- so a single fixture connection behind it
lets the entire system run with no warehouse, no VPN and no credentials.
This is the same idea the image and product backends already use
(``IMAGE_GEN_BACKEND=mock`` / ``PRODUCT_API_BACKEND=mock``): in
production the provider hits the real source, in the demo it returns
realistic fixtures.

A fixture is ``fixtures/warehouse/<TABLE>.json``::

    {"columns": ["ASIN", "SEARCH_QUERY", ...],
     "rows": [["B000...", "wall file", ...], ...]}

``execute(sql)`` finds the table named in the SQL and serves that
fixture; a table with no fixture yet returns zero rows, so a page that
depends on it renders empty rather than crashing. The column order in
the fixture must match the SELECT the app runs for that table.

Nothing here talks to Snowflake; it only emulates the slice of the
DB-API v2 surface this app uses (cursor/execute/fetch*/description).
"""
from __future__ import annotations

import json
import os
import re

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
FIXTURES = ROOT / "fixtures" / "warehouse"

# Fully-qualified table names this app reads, longest first so a match is
# unambiguous when one name is a suffix of another.
_TABLES = sorted({
    "MKTPLACE_DEV.LANDING.AMAZON_AD_SQP",
    "MKTPLACE_DEV.LANDING.AMAZON_LISTING_ITEMS",
    "MKTPLACE_DEV.LANDING.AMAZON_ALL_LISTINGS",
    "MKTPLACE_DEV.LANDING.AMAZON_SUPPRESSED_LISTINGS",
    "MKTPLACE_DEV.LANDING.AMAZON_PRE_LANDING_CATALOG_ITEMS",
    "MKTPLACE_DEV.LANDING.AMAZON_CATALOG_ITEMS_ALL_ATTRIBUTES",
    "MKTPLACE_DEV.LANDING.AMAZON_SP_SEARCH_ITEM_DATA",
    "MKTPLACE_DEV.LANDING.AMAZON_BRAND_SEARCH_TERMS",
    "MKTPLACE_DEV.LANDING.SC_PRODUCTHUB_PRICING_DATA",
    "MKTPLACE_DEV.STAGING.AMAZON_ACTIVE_LISTINGS_TGT",
    "MKTPLACE_DEV.STAGING.WALMART_ITEMS_TGT",
    "MKTPLACE_DEV.STAGING.DS_AMAZON_SP_SEARCH_ITEM_DATA",
    "MKTPLACE_DEV.CURATED.D_COST_STAGING",
    "MKTPLACE_DEV.CURATED.D_COST_PRODUCTION",
    "MKTPLACE_DEV.CURATED.PRODUCT_MASTER",
    "MKTPLACE_DEV.CURATED.PRODUCT_PRICE",
    "MKTPLACE_DEV.CURATED.HITOUCH_CTS_PREDICTIVE_METRICS_T",
}, key=len, reverse=True)


def enabled() -> bool:
    return os.environ.get("DEMO_MODE", "").strip().lower() in ("1", "true", "yes", "on")


def _table_in(sql: str) -> str | None:
    up = sql.upper()
    for t in _TABLES:
        if t in up:
            return t
        # also match on the bare table name (last segment), e.g. after an alias
        if re.search(r"\b" + re.escape(t.split(".")[-1]) + r"\b", up):
            return t
    return None


def _load(table: str) -> tuple[list[str], list[list]]:
    for name in (table, table.split(".")[-1]):
        p = FIXTURES / f"{name}.json"
        if p.exists():
            try:
                d = json.loads(p.read_text())
                return list(d.get("columns") or []), [list(r) for r in (d.get("rows") or [])]
            except Exception:
                break
    return [], []


class _Cursor:
    arraysize = 1

    def __init__(self) -> None:
        self._cols: list[str] = []
        self._rows: list[list] = []
        self._i = 0

    def execute(self, sql, params=None):
        table = _table_in(sql or "")
        self._cols, self._rows = _load(table) if table else ([], [])
        self._i = 0
        return self

    def executemany(self, sql, seq):  # writes are no-ops in the demo
        self._cols, self._rows, self._i = [], [], 0
        return self

    @property
    def description(self):
        # DB-API 2.0: 7-tuple per column; callers only read name (index 0).
        return [(c, None, None, None, None, None, None) for c in self._cols] or None

    @property
    def rowcount(self):
        return len(self._rows)

    def fetchall(self):
        out, self._i = self._rows[self._i:], len(self._rows)
        return out

    def fetchmany(self, size=None):
        size = size or self.arraysize
        out = self._rows[self._i:self._i + size]
        self._i += len(out)
        return out

    def fetchone(self):
        if self._i >= len(self._rows):
            return None
        row = self._rows[self._i]
        self._i += 1
        return row

    def __iter__(self):
        return iter(self.fetchall())

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FixtureConnection:
    """A stand-in for a Snowflake connection, serving local fixtures."""

    def cursor(self, *a, **k):
        return _Cursor()

    def execute_string(self, sql, **k):  # used by some bulk callers
        cur = _Cursor()
        cur.execute(sql)
        return [cur]

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
