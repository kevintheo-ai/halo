"""Downloads the decision PDFs of items from TTABVUE, throttled, and keeps their text (pdftotext) for the label check.

  python ttab/decision_text.py --items ttab/data/test.jsonl --which no --out decisions/

--which no: every opposition and cancellation NO item, the only ones the label check reads (findings.py);
all-no: every NO item; all: every item. One request per PDF with a descriptive User-Agent and a pause between
requests, newest decisions first; files already present are skipped, so a rerun resumes.
The PDFs are U.S. government works; they stay outside the repository.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

UA = "halo-ttab-research/0.1 (non-commercial dataset build; contact via huggingface.co/kevintheo-ai)"
BASE = "https://ttabvue.uspto.gov/ttabvue/"


def pdf_name(document: str) -> str | None:
    """TTABVUE's file name for a Reading Room document path, or None when the path has another form."""
    m = re.fullmatch(r"/legal-proceeding/(\d+)/[a-z]+/([A-Z]+)_(\d+)\.pdf", document or "", flags=re.IGNORECASE)
    return f"ttabvue-{m[1]}-{m[2].upper()}-{m[3]}.pdf" if m else None


def text_path(out: Path, document: str) -> Path | None:
    """Where the text of a document's decision is kept, or None for an unmapped path."""
    name = pdf_name(document)
    return out / (name[:-4] + ".txt") if name else None


def fetch(document: str, out: Path) -> str:
    """Downloads one decision and writes its text; returns 'ok', 'skipped' (present) or 'unmapped'."""
    name, txt = pdf_name(document), text_path(out, document)
    if name is None:
        return "unmapped"
    if txt.exists():
        return "skipped"
    req = urllib.request.Request(BASE + name, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
        (out / name).write_bytes(resp.read())
    subprocess.run(["pdftotext", "-layout", str(out / name), str(txt)], check=True, timeout=300)
    return "ok"


def main() -> None:
    """Fetches the selected items' decisions into --out and prints the counts per outcome."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path, action="append", required=True)
    ap.add_argument("--which", choices=("no", "all-no", "all"), default="no")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pause", type=float, default=3.0)
    a = ap.parse_args()
    if shutil.which("pdftotext") is None:
        raise SystemExit("pdftotext (poppler) is needed to read the decisions")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for f in a.items for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    keep = {
        "no": lambda r: r["label"] == "NO" and r["proceeding"] != "EXA",
        "all-no": lambda r: r["label"] == "NO",
        "all": lambda r: True,
    }[a.which]
    rows = sorted((r for r in rows if keep(r)), key=lambda r: r["date"], reverse=True)  # newest first
    counts: dict = {}
    for r in rows:
        try:
            state = fetch(r["document"], a.out)
        except Exception as e:  # noqa: BLE001 - counted and reported, the run goes on
            state = "failed"
            sys.stderr.write(f"{r['id']}: {e!r}\n")
        counts[state] = counts.get(state, 0) + 1
        if state == "ok":
            time.sleep(a.pause)
    print(json.dumps({"items": len(rows), **counts}))


if __name__ == "__main__":
    main()
