"""Pins the overlap counts on a tiny hand-made split: python ttab/overlap_test.py (or pytest)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from overlap import overlap  # noqa: E402

TRAIN = [
    {"id": "t1", "mark_a": "AURIC\n[Clothing, in Class 25]", "mark_b": "AURIQUE\n[Shirts, in Class 25]"},
    {"id": "t2", "mark_a": "SPRIGS [Hats, in Class 25]", "mark_b": "TWIGS\n[Wallets, in Class 18]"},
]
EVAL = [
    {"id": "e1", "mark_a": "auric [clothing, in class 25]", "mark_b": "Aurique [shirts, in class 25]"},  # exact
    {"id": "e2", "mark_a": "SPRIGS [Hats, in Class 25]", "mark_b": "TWIGS\n[Wallets and belts, in Class 18]"},  # near
    {"id": "e3", "mark_a": "SPRIGS\n[Restaurant services, in Class 43]", "mark_b": "OTHER\n[Cafe, in Class 43]"},
    {"id": "e4", "mark_a": "AURIQUE\n[Shirts, in Class 25]", "mark_b": "AURIC\n[Clothing, in Class 25]"},  # swapped
]


def test_overlap() -> None:
    """e1 is an exact duplicate, e2 and e4 (t1 with the sides swapped) near ones, e3 only shares SPRIGS on side A."""
    got = overlap(TRAIN, EVAL, near=0.8)
    assert got["exact_pairs"] == [["e1", "t1"]], got
    assert [p[:2] for p in got["near_pairs"]] == [["e2", "t2"], ["e4", "t1"]], got
    assert (got["same_word_mark_a"], got["same_word_mark_b"]) == (3, 2), got


def test_overlap_edges() -> None:
    """Every exact twin is listed, other scripts keep their words, two image marks share nothing, empty train is empty."""
    twins = [{"id": t, "mark_a": "FOX [tea]", "mark_b": "OWL [cups]"} for t in ("t1", "t2")]
    got = overlap(twins, [{"id": "e1", "mark_a": "fox [tea]", "mark_b": "owl [cups]"}], near=0.8)
    assert (got["exact"], got["exact_pairs"]) == (1, [["e1", "t1"], ["e1", "t2"]]), got
    got = overlap(
        [{"id": "t1", "mark_a": "猫 [tea]", "mark_b": "OWL"}],
        [{"id": "e1", "mark_a": "犬 [tea]", "mark_b": "OWL"}],
        0.8,
    )
    assert (got["exact"], got["same_word_mark_a"]) == (0, 0), got
    got = overlap(
        [{"id": "t1", "mark_a": "[star]", "mark_b": "X"}], [{"id": "e1", "mark_a": "[bird]", "mark_b": "Y"}], 0.8
    )
    assert got["same_word_mark_a"] == 0, got
    got = overlap([], [{"id": "e1", "mark_a": "FOX", "mark_b": "OWL"}], near=0.0)
    assert (got["near"], got["near_pairs"]) == (0, []), got


if __name__ == "__main__":
    test_overlap()
    test_overlap_edges()
    print("ok")
