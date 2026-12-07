"""Scores the two model-free baselines on the test items: the training majority and the spelling similarity of the marks.

  python ttab/baselines.py [--items ttab/data/test.jsonl] [--since YYYY-MM-DD]

majority: every item gets the training split's YES share (stats.json) as P(YES), so every answer is YES. similarity: the
character similarity of the two word marks (difflib ratio, 0 to 1), with the cut that gives the best balanced
accuracy on the dev split mapped to 0.5. Standard library only; the last stdout line is one JSON object.
"""

import argparse
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa: E402
from items import word_mark  # noqa: E402


def read(path: Path, since: str = "") -> list[dict]:
    """The items of a JSONL file decided on or after since."""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in rows if not since or r["date"] >= since]


def similarity(item: dict) -> float:
    """Character similarity of the two word marks, 0 (nothing shared) to 1 (identical)."""
    return difflib.SequenceMatcher(None, word_mark(item["mark_a"]), word_mark(item["mark_b"])).ratio()


def best_cut(dev: list[dict]) -> float:
    """The similarity cut with the best balanced accuracy on dev (ties: the lower cut)."""
    sims = [similarity(r) for r in dev]
    gold = [r["label"] for r in dev]

    def bacc(cut: float) -> float:
        return metrics.balanced_accuracy(metrics.counts(gold, [1.0 if s >= cut else 0.0 for s in sims]))

    return max(sorted(set(sims)), key=bacc)


def as_probability(sim: float, cut: float) -> float:
    """Maps the similarity so that the cut lands on 0.5, keeping the order (for AUROC) and the decision."""
    if sim >= cut:
        return 0.5 + (sim - cut) / (2 * (1 - cut)) if cut < 1 else 1.0
    return 0.5 * sim / cut


def main() -> None:
    """Scores both baselines and prints the JSON result line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path, default=HERE / "data" / "test.jsonl")
    ap.add_argument("--since", default="")
    a = ap.parse_args()
    items = read(a.items, a.since)
    if not items:
        raise SystemExit(f"{a.items}: no items on or after {a.since!r}")
    train = json.loads((HERE / "data" / "stats.json").read_text(encoding="utf-8"))["splits"]["train"]
    prior = train["labels"].get("YES", 0) / train["items"]
    cut = best_cut(read(HERE / "data" / "dev.jsonl"))
    gold = [r["label"] for r in items]
    out = {
        "items": str(a.items),
        "since": a.since,
        "majority": {"p_yes": round(prior, 4), **metrics.score(gold, [prior] * len(items))},
        "similarity": {
            "cut": round(cut, 4),
            **metrics.score(gold, [as_probability(similarity(r), cut) for r in items]),
        },
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
