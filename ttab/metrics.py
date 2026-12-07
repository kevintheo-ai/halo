"""Scores YES/NO predictions with a probability: balanced accuracy, MCC, macro-F1, AUROC and calibration (stdlib only).

YES (likelihood of confusion) is the positive class. A prediction is YES when p_yes >= 0.5; the threshold is fixed,
never tuned on the items it scores.
"""

import math
import random


def counts(gold: list[str], p_yes: list[float]) -> dict:
    """True and false positives and negatives at p_yes >= 0.5."""
    c = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for g, p in zip(gold, p_yes, strict=True):
        pred = p >= 0.5
        c[("tp" if g == "YES" else "fp") if pred else ("fn" if g == "YES" else "tn")] += 1
    return c


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def balanced_accuracy(c: dict) -> float:
    """Mean of the recall on YES and the recall on NO, over the classes the items hold (one class: its recall)."""
    recalls = [c["tp"] / (c["tp"] + c["fn"])] if c["tp"] + c["fn"] else []
    recalls += [c["tn"] / (c["tn"] + c["fp"])] if c["tn"] + c["fp"] else []
    return sum(recalls) / len(recalls) if recalls else 0.0


def mcc(c: dict) -> float:
    """Matthews correlation coefficient; 0 when a row or column of the confusion matrix is empty."""
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return _ratio(tp * tn - fp * fn, den)


def macro_f1(c: dict) -> float:
    """Mean F1 of the YES class and the NO class."""
    f_yes = _ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"])
    f_no = _ratio(2 * c["tn"], 2 * c["tn"] + c["fn"] + c["fp"])
    return (f_yes + f_no) / 2


def auroc(gold: list[str], p_yes: list[float]) -> float | None:
    """Probability that a YES item scores above a NO item (ties count half); None without both classes."""
    pos = [p for g, p in zip(gold, p_yes, strict=True) if g == "YES"]
    neg = [p for g, p in zip(gold, p_yes, strict=True) if g == "NO"]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def calibration(gold: list[str], p_yes: list[float], bins: int = 5) -> tuple[float, list[dict]]:
    """Expected calibration error of the predicted class, and accuracy per confidence bin from 0.5 to 1.0."""
    rows = []
    ece = 0.0
    for i in range(bins):
        lo, hi = 0.5 + i * 0.5 / bins, 0.5 + (i + 1) * 0.5 / bins
        sel = [
            (g, p)
            for g, p in zip(gold, p_yes, strict=True)
            if lo <= max(p, 1 - p) < hi or (i == bins - 1 and max(p, 1 - p) == 1)
        ]
        if not sel:
            rows.append({"confidence": [round(lo, 2), round(hi, 2)], "items": 0, "accuracy": None})
            continue
        acc = sum((p >= 0.5) == (g == "YES") for g, p in sel) / len(sel)
        conf = sum(max(p, 1 - p) for _, p in sel) / len(sel)
        ece += len(sel) / len(gold) * abs(acc - conf)
        rows.append({"confidence": [round(lo, 2), round(hi, 2)], "items": len(sel), "accuracy": round(acc, 4)})
    return ece, rows


def bootstrap_ci(gold: list[str], p_yes: list[float], seed: int = 0, rounds: int = 1000) -> list[float]:
    """95% percentile interval of the balanced accuracy over item resamples (fixed seed, so it repeats exactly)."""
    rng = random.Random(seed)
    n = len(gold)
    vals = []
    for _ in range(rounds):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(balanced_accuracy(counts([gold[i] for i in idx], [p_yes[i] for i in idx])))
    vals.sort()
    return [round(vals[int(0.025 * rounds)], 4), round(vals[int(0.975 * rounds) - 1], 4)]


def score(gold: list[str], p_yes: list[float]) -> dict:
    """Every metric of one run as a JSON-ready dict."""
    c = counts(gold, p_yes)
    ece, bins = calibration(gold, p_yes)
    auc = auroc(gold, p_yes)
    return {
        "items": len(gold),
        "yes_items": sum(g == "YES" for g in gold),
        "balanced_accuracy": round(balanced_accuracy(c), 4),
        "balanced_accuracy_ci95": bootstrap_ci(gold, p_yes),
        "mcc": round(mcc(c), 4),
        "macro_f1": round(macro_f1(c), 4),
        "accuracy": round((c["tp"] + c["tn"]) / len(gold), 4),
        "auroc": None if auc is None else round(auc, 4),
        "brier": round(sum((p - (g == "YES")) ** 2 for g, p in zip(gold, p_yes, strict=True)) / len(gold), 4),
        "ece": round(ece, 4),
        "confusion": c,
        "by_confidence": bins,
    }
