#!/usr/bin/env python3.13
"""Fetches the metadata of every final TTAB decision on likelihood of confusion (2(d)) from the USPTO Reading Room.

One search request per page (100 records), throttled, with a descriptive User-Agent; writes JSONL to --out.
Metadata only (marks, goods and services, outcome, date, PDF path), no PDFs. The records are U.S. government works.

  python ttab/fetch_meta.py --out meta_2d_all.jsonl
"""

import argparse
import json
import pathlib
import sys
import time
import urllib.request

API = "https://ttab-reading-room.uspto.gov/ttab-efoia-api/decision/search"
UA = "halo-ttab-research/0.1 (non-commercial dataset build; contact via huggingface.co/kevintheo-ai)"
FACETS = {
    "groundsForRefusalCategory": [{"value": "Likelihood of Confusion"}],
    "decisionTypeCategory": [{"value": "Final Decision"}],
}


def page(start: int, rows: int) -> dict:
    """One result page as a dict; exits after 3 failed attempts."""
    body = {
        "dateRangeData": {},
        "facetData": FACETS,
        "parameterData": {},
        "recordTotalQuantity": rows,
        "searchText": "",
        "sortDataBag": [{"issueDate": "desc"}],
        "recordStartNumber": start,
    }
    req = urllib.request.Request(
        API,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": UA},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - reported, retried, then fatal
            sys.stderr.write(f"page {start}: error {e!r}, attempt {attempt + 1}\n")
            time.sleep(10)
    raise SystemExit(f"page {start} could not be fetched")


def main() -> None:
    """Fetches every page into --out and fails when fewer records arrive than the search reported."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=100)
    ap.add_argument("--max", type=int, default=0, help="0 = all")
    ap.add_argument("--pause", type=float, default=2.0)
    a = ap.parse_args()
    first = page(0, a.rows)
    total = first.get("recordTotalQuantity", 0)
    limit = min(total, a.max) if a.max else total
    sys.stderr.write(f"{total} records in total, fetching {limit}\n")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = 0
    with out.open("w") as f:
        res = first
        start = 0
        while True:
            for r in res.get("results", []):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                seen += 1
            start += a.rows
            if start >= limit or not res.get("results"):
                break
            time.sleep(a.pause)
            res = page(start, a.rows)
    sys.stderr.write(f"wrote {seen} records to {out}\n")
    if seen < limit:
        raise SystemExit(f"only {seen} of {limit} fetched")


if __name__ == "__main__":
    main()
