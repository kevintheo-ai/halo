"""Counts the eval items that share text with the training items: exact and near duplicates, as the judges check.

  python ttab/overlap.py --train ttab/data/train.jsonl --eval ttab/data/test.jsonl

An item's text is both marks with their goods and services (the prompt's only variable part). Exact means the same
normalized words on each side, in order; near means, for an item without an exact twin, a token-set Jaccard of at least
--near with its closest training item; a shared mark means the same word mark on the same side with any goods. Prints
one JSON object with the counts, every exact pair and each near item's closest training item.
"""

import argparse
import json
import re
from pathlib import Path


def words(text: str) -> list[str]:
    """The lowercased word tokens of a text, in any script."""
    return re.findall(r"\w+", text.lower())


def word_mark(side: str) -> str:
    """The word mark of one side: its first line before any bracket or parenthesis, normalized ('' for none)."""
    return " ".join(words(re.split(r"[\[(\n]", side, maxsplit=1)[0]))


def jaccard(a: frozenset, b: frozenset) -> float:
    """|a & b| / |a | b|, 0 for two empty sets."""
    return len(a & b) / len(a | b) if a | b else 0.0


def text_key(item: dict) -> tuple[str, str]:
    """Both sides as normalized word sequences, in order: two items are exact duplicates when their keys are equal."""
    return tuple(" ".join(words(item[side])) for side in ("mark_a", "mark_b"))


def overlap(train: list[dict], evals: list[dict], near: float) -> dict:
    """Exact, near and shared-mark counts of evals against train, with the matching id pairs."""
    seen: dict[tuple, list[str]] = {}
    for r in train:
        seen.setdefault(text_key(r), []).append(r["id"])
    train_sets = [(r["id"], frozenset(words(r["mark_a"] + " " + r["mark_b"]))) for r in train]
    marks = {side: {word_mark(r[side]) for r in train} - {""} for side in ("mark_a", "mark_b")}
    exact, close, shared = [], [], {"mark_a": 0, "mark_b": 0}
    for r in evals:
        twins = seen.get(text_key(r), [])
        exact += [[r["id"], tid] for tid in twins]
        toks = frozenset(words(r["mark_a"] + " " + r["mark_b"]))
        best = max(((jaccard(toks, s), tid) for tid, s in train_sets), default=None)
        if not twins and best and best[0] >= near:
            close.append([r["id"], best[1], round(best[0], 3)])
        for side in shared:
            shared[side] += word_mark(r[side]) in marks[side]
    return {
        "eval_items": len(evals),
        "exact": len({pair[0] for pair in exact}),
        "near": len(close),
        "near_threshold": near,
        "same_word_mark_a": shared["mark_a"],
        "same_word_mark_b": shared["mark_b"],
        "exact_pairs": exact,
        "near_pairs": close,
    }


def main() -> None:
    """Reads --train and --eval and prints the overlap as JSON."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--eval", required=True, type=Path)
    ap.add_argument("--near", type=float, default=0.8)
    a = ap.parse_args()

    def read(path: Path) -> list[dict]:
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    print(json.dumps(overlap(read(a.train), read(a.eval), a.near), indent=1))


if __name__ == "__main__":
    main()
