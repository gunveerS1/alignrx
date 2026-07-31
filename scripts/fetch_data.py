"""
Download the real CMS Medicare Part D extract used by AlignRx.

This is the script that produces the dataset the app actually runs on. It hits
the CMS public data API, filters server-side by brand and state, pages through
the result and caches it under data/.

    python scripts/fetch_data.py --brand Eliquis --state OH

Roughly 10,600 prescriber-drug rows come back for Eliquis in Ohio, out of the
~28M rows in the upstream dataset. Expect it to take 1-3 minutes.

No API key is required. The dataset is public.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import cms  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--brand", default="Eliquis", help="Brand name, e.g. Eliquis")
    ap.add_argument("--state", default="OH", help="Two-letter state code")
    ap.add_argument("--refresh", action="store_true", help="Ignore the disk cache")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s"
    )

    expected = cms.row_count(args.brand, args.state)
    print(f"CMS reports {expected:,} rows for {args.brand} in {args.state}")

    rows = cms.fetch(args.brand, args.state, use_cache=not args.refresh)
    print(f"Retrieved {len(rows):,} rows")

    suppressed = sum(1 for r in rows if not str(r.get("Tot_Benes", "")).strip())
    print(
        f"Beneficiary counts suppressed by CMS: {suppressed:,} "
        f"({100 * suppressed / max(len(rows), 1):.1f}%)"
    )
    print(f"Cached to {cms._cache_path(args.brand, args.state)}")


if __name__ == "__main__":
    main()
