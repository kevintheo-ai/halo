"""Checks the metrics on hand-computed cases: python ttab/metrics_test.py (or pytest)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics  # noqa: E402

GOLD = ["YES", "YES", "YES", "NO", "NO"]


def test_perfect() -> None:
    """A perfect, confident run scores 1 everywhere and 0 error."""
    s = metrics.score(GOLD, [1.0, 1.0, 1.0, 0.0, 0.0])
    assert s["balanced_accuracy"] == s["mcc"] == s["macro_f1"] == s["auroc"] == 1.0
    assert s["brier"] == 0.0 and s["ece"] == 0.0


def test_majority() -> None:
    """Always YES: balanced accuracy 0.5, MCC 0, though plain accuracy is 0.6."""
    s = metrics.score(GOLD, [0.9] * 5)
    assert s["balanced_accuracy"] == 0.5 and s["mcc"] == 0.0 and s["accuracy"] == 0.6
    assert s["auroc"] == 0.5  # all tied


def test_hand_case() -> None:
    """tp=2, fn=1, tn=1, fp=1: recall 2/3 and 1/2, MCC (2-1)/sqrt(3*3*2*2) = 1/6."""
    s = metrics.score(GOLD, [0.8, 0.7, 0.2, 0.4, 0.6])
    assert s["confusion"] == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}
    assert abs(s["balanced_accuracy"] - (2 / 3 + 1 / 2) / 2) < 1e-4
    assert abs(s["mcc"] - 1 / 6) < 1e-4
    # YES scores 0.8, 0.7, 0.2 against NO scores 0.4, 0.6: 4 of 6 pairs ordered right
    assert abs(s["auroc"] - 4 / 6) < 1e-4


def test_one_class() -> None:
    """Items of one class only: balanced accuracy is that class's recall, not half of it."""
    assert metrics.score(["YES", "YES"], [0.9, 0.8])["balanced_accuracy"] == 1.0
    assert metrics.score(["YES", "YES"], [0.9, 0.2])["balanced_accuracy"] == 0.5


def test_ci_repeats() -> None:
    """The bootstrap interval is the same on every call and holds the point value."""
    p = [0.8, 0.7, 0.2, 0.4, 0.6]
    a, b = metrics.bootstrap_ci(GOLD, p), metrics.bootstrap_ci(GOLD, p)
    assert a == b and a[0] <= metrics.score(GOLD, p)["balanced_accuracy"] <= a[1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok: metrics")
