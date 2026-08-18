"""
CMS Medicare Part D API client.

Pulls real prescriber-level data from the CMS public data API and caches it on
disk. The upstream dataset ("Medicare Part D Prescribers - by Provider and
Drug") holds ~28M rows, so every query is filtered server-side by brand and
state before anything crosses the wire.

API docs: https://data.cms.gov/provider-summary-by-type-of-service
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Iterator

import requests

log = logging.getLogger(__name__)

# "Medicare Part D Prescribers - by Provider and Drug" (2023 release)
DATASET_ID = "9552739e-3d05-4c1b-8eff-ecabf391e2e5"
BASE_URL = f"https://data.cms.gov/data-api/v1/dataset/{DATASET_ID}/data"
STATS_URL = f"{BASE_URL}/stats"

PAGE_SIZE = 5000
MAX_RETRIES = 4
TIMEOUT = 60

# CMS's edge stalls requests carrying only the bare default headers that
# requests/urllib3 send (no Accept/Accept-Encoding), presumably as a bot
# heuristic - the same request with a normal browser-shaped header set
# returns in well under a second. Without this, every call times out at
# TIMEOUT and burns through all MAX_RETRIES for nothing.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    # No "br": requests/urllib3 can't decode Brotli without an extra
    # dependency, and CMS will happily serve it if we claim to accept it -
    # silently corrupting every response body.
    "Accept-Encoding": "gzip, deflate",
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _cache_path(brand: str, state: str) -> Path:
    return DATA_DIR / f"cms_{brand.lower().replace(' ', '_')}_{state.lower()}.json"


def _get(url: str, params: dict[str, Any]) -> Any:
    """GET with bounded exponential backoff. CMS rate-limits aggressively."""
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except Exception as err:  # noqa: BLE001 - retry on anything transient
            last_err = err
            wait = 2**attempt
            log.warning("CMS request failed (%s), retrying in %ss", err, wait)
            time.sleep(wait)
    raise RuntimeError(f"CMS API unreachable after {MAX_RETRIES} attempts") from last_err


def row_count(brand: str, state: str) -> int:
    """Number of upstream rows matching the filter, without downloading them."""
    params = {
        "filter[Brnd_Name]": brand,
        "filter[Prscrbr_State_Abrvtn]": state,
    }
    stats = _get(STATS_URL, params)
    return int(stats["found_rows"])


def iter_rows(brand: str, state: str) -> Iterator[list[dict[str, Any]]]:
    """Yield pages of raw CMS rows for one brand in one state."""
    offset = 0
    while True:
        params = {
            "filter[Brnd_Name]": brand,
            "filter[Prscrbr_State_Abrvtn]": state,
            "size": PAGE_SIZE,
            "offset": offset,
        }
        page = _get(BASE_URL, params)
        if not page:
            return
        yield page
        if len(page) < PAGE_SIZE:
            return
        offset += PAGE_SIZE


def fetch(brand: str, state: str, *, use_cache: bool = True) -> list[dict[str, Any]]:
    """
    Download every prescriber row for a brand/state, with a disk cache.

    Returns raw CMS records; cleaning happens in features.py so that the
    untouched API response stays inspectable.
    """
    cache = _cache_path(brand, state)
    if use_cache and cache.exists():
        log.info("Loading cached CMS extract from %s", cache)
        return json.loads(cache.read_text())

    log.info("Fetching %s prescribers in %s from CMS API", brand, state)
    rows: list[dict[str, Any]] = []
    for page in iter_rows(brand, state):
        rows.extend(page)
        log.info("  ...%d rows", len(rows))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows))
    log.info("Cached %d rows to %s", len(rows), cache)
    return rows


def load_local(brand: str, state: str) -> list[dict[str, Any]] | None:
    """Cache-only read. Used by the API so a cold server never blocks on CMS."""
    cache = _cache_path(brand, state)
    if cache.exists():
        return json.loads(cache.read_text())
    return None
