"""Writes the train, dev and test items and the SFT/SMPO training corpora from Reading Room metadata (fetch_meta.py).

  python ttab/build_data.py --meta meta_2d_all.jsonl --decisions decisions/ --out ttab/data

--decisions holds the texts decision_text.py fetched: an opposition or cancellation NO is kept only when its decision
finds no likelihood of confusion (findings.py), and DuPont factor 1 & 2 verdicts are read by fixed rules (factors.py).

Outputs: {train,dev,test,tune_valid}.jsonl (items, untouched splits), legacy SFT rows (sft_train*.jsonl, sft_tune*.jsonl),
and v2 Q-balanced multi-task SFT/SMPO corpora (direct + DuPont factor + 3-turn chain rows under consistent NO-decision
reweighting, plain and proceeding-conditioned), plus stats.json. Fails if a split comes out empty.
"""

import argparse
import datetime
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision_text import text_path  # noqa: E402
from factors import verdicts  # noqa: E402
from findings import no_confusion_found  # noqa: E402
from items import build  # noqa: E402
from prompt import (  # noqa: E402
    chain_turn1_prompt,
    chain_turn2_prompt,
    chain_turn3_prompt,
    factor_messages,
    factor_user_text,
    messages,
    preference_row,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """One JSON object per line, UTF-8, keys in insertion order."""
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def shuffled(rows: list[dict], seed: int = 42) -> list[dict]:
    """Deterministic copy shuffled with a fixed seed so packed batches and train/val splits mix classes evenly."""
    out = list(rows)
    random.Random(seed).shuffle(out)
    return out


def no_repeat_factor(items: list[dict]) -> int:
    """Integer repeat count k = round(YES / NO) that brings NO decisions to ~50% prior."""
    yes = sum(r["label"] == "YES" for r in items)
    no = len(items) - yes
    return max(1, round(yes / no)) if no else 1


def balanced_rows(train: list[dict], *, with_proceeding: bool = False) -> tuple[list[dict], int]:
    """Direct SFT rows with every NO row repeated k = round(YES / NO) times."""
    k = no_repeat_factor(train)
    rows = []
    for r in train:
        row = {"messages": messages(r, with_answer=True, with_proceeding=with_proceeding)}
        rows.extend([row] * (k if r["label"] == "NO" else 1))
    return rows, k


def subsampled_rows(train: list[dict], seed: int = 0) -> list[dict]:
    """The SFT rows of every NO train item and as many YES items, drawn with a fixed seed: balanced, no repeats."""
    yes = [r for r in train if r["label"] == "YES"]
    no = [r for r in train if r["label"] == "NO"]
    keep = random.Random(seed).sample(yes, min(len(yes), len(no)))
    return [{"messages": messages(r, with_answer=True)} for r in keep + no]


def extract_item_verdicts(items: list[dict], decisions: Path) -> dict[str, dict[int, int]]:
    """Maps item id -> {1: +1/-1, 2: +1/-1} (non-zero DuPont factor verdicts only) once per build."""
    out: dict[str, dict[int, int]] = {}
    for item in items:
        path = text_path(decisions, item["document"])
        if not path or not path.exists():
            continue
        v = {f: d for f, d in verdicts(path.read_text(encoding="utf-8", errors="replace")).items() if d}
        if v:
            out[item["id"]] = v
    return out


def factor_rows(items: list[dict], item_verdicts: dict[str, dict[int, int]]) -> tuple[list[dict], Counter]:
    """Unweighted legacy side-task rows from the Board's factor 1 and 2 verdicts, and their counts."""
    rows: list[dict] = []
    counts: Counter = Counter()
    for item in items:
        for factor, verdict in sorted(item_verdicts.get(item["id"], {}).items()):
            rows.append({"messages": factor_messages(item, factor, verdict)})
            counts[f"factor{factor}_{'YES' if verdict > 0 else 'NO'}"] += 1
    return rows, counts


def q_balanced_corpus(
    items: list[dict],
    item_verdicts: dict[str, dict[int, int]],
    *,
    with_proceeding: bool = False,
    include_factors: bool = True,
    preference: bool = False,
) -> tuple[list[dict], Counter]:
    """Builds SFT or SMPO rows under one coherent 50/50-balanced decision distribution Q (NO decisions weighted k×).

    Every turn of the 3-turn DuPont chain (Factor 1 -> Factor 2 -> Final Verdict) and the direct Section 2(d) question
    share the exact same k× weight on NO decisions, so Q(YES|x) = sum_{f1,f2} Q(f1|x) Q(f2|x,f1) Q(YES|x,f1,f2) holds
    as a mathematical identity and calibrates at 0.5 without over-repeating rare factor NOs.
    """
    k = no_repeat_factor(items)
    rows: list[dict] = []
    counts: Counter = Counter()

    def emit(prompt_msgs: list[dict], answer: str, w: int, tag: str) -> None:
        row = preference_row(prompt_msgs, answer) if preference else {"messages": [*prompt_msgs, {"role": "assistant", "content": answer}]}
        rows.extend([row] * w)
        counts[tag] += w

    for item in items:
        w = k if item["label"] == "NO" else 1
        emit(messages(item, with_answer=False, with_proceeding=with_proceeding), item["label"], w, f"direct_{item['label']}")
        if not include_factors:
            continue
        v = item_verdicts.get(item["id"], {})
        f1 = ("YES" if v[1] > 0 else "NO") if 1 in v else None
        f2 = ("YES" if v[2] > 0 else "NO") if 2 in v else None
        if f1 is not None:
            emit(chain_turn1_prompt(item, with_proceeding=with_proceeding), f1, w, f"f1_{f1}")
        if f2 is not None:
            if f1 is not None:
                emit(chain_turn2_prompt(item, f1, with_proceeding=with_proceeding), f2, w, f"chain_f2_{f2}")
            else:
                emit(
                    [{"role": "user", "content": factor_user_text(item, 2, with_proceeding=with_proceeding)}],
                    f2,
                    w,
                    f"f2_{f2}",
                )
        if f1 is not None and f2 is not None:
            emit(chain_turn3_prompt(item, f1, f2, with_proceeding=with_proceeding), item["label"], w, f"chain_final_{item['label']}")
    return shuffled(rows), counts


def calibrated_multi_corpus(
    items: list[dict],
    item_verdicts: dict[str, dict[int, int]],
    *,
    with_proceeding: bool = False,
    factor_yes_ratio: float = 1.85,
    direct_yes_ratio: float | None = None,
    direct_no_weight: int | None = None,
    aux_no_cap: int | None = None,
    preference: bool = True,
    seed: int = 42,
) -> tuple[list[dict], Counter]:
    """Per-task calibrated multi-task corpus balancing direct, factor, and chain turns against NO-repeat drift.

    NO items receive weight direct_no_weight (default k = round(YES/NO)) on direct rows and min(w, aux_no_cap) on
    auxiliary factor/chain turns to prevent multi-task repeat memorization; YES rows are optionally capped per task.
    """
    k = direct_no_weight if direct_no_weight is not None else no_repeat_factor(items)
    rng = random.Random(seed)
    buckets: dict[str, list[tuple[list[dict], str, int]]] = {}

    def add(tag: str, prompt_msgs: list[dict], answer: str, w: int) -> None:
        buckets.setdefault(tag, []).append((prompt_msgs, answer, w))

    for item in items:
        w = k if item["label"] == "NO" else 1
        aw = min(w, aux_no_cap) if aux_no_cap is not None else w
        add(f"direct_{item['label']}", messages(item, with_answer=False, with_proceeding=with_proceeding), item["label"], w)
        v = item_verdicts.get(item["id"], {})
        f1 = ("YES" if v[1] > 0 else "NO") if 1 in v else None
        f2 = ("YES" if v[2] > 0 else "NO") if 2 in v else None
        if f1 is not None:
            add(f"f1_{f1}", chain_turn1_prompt(item, with_proceeding=with_proceeding), f1, aw)
        if f2 is not None:
            if f1 is not None:
                add(f"chain_f2_{f2}", chain_turn2_prompt(item, f1, with_proceeding=with_proceeding), f2, aw)
            else:
                add(
                    f"f2_{f2}",
                    [{"role": "user", "content": factor_user_text(item, 2, with_proceeding=with_proceeding)}],
                    f2,
                    aw,
                )
        if f1 is not None and f2 is not None:
            add(
                f"chain_final_{item['label']}",
                chain_turn3_prompt(item, f1, f2, with_proceeding=with_proceeding),
                item["label"],
                aw,
            )

    def cap_yes(yes_tag: str, no_tag: str, ratio: float) -> None:
        no_total = sum(w for _, _, w in buckets.get(no_tag, []))
        yes_entries = buckets.get(yes_tag, [])
        if not no_total or not yes_entries:
            return
        target = round(no_total * ratio)
        expanded = [(p, a, 1) for p, a, w in yes_entries for _ in range(w)]
        if len(expanded) > target:
            buckets[yes_tag] = rng.sample(expanded, target)

    if direct_yes_ratio is not None:
        cap_yes("direct_YES", "direct_NO", direct_yes_ratio)
    cap_yes("f1_YES", "f1_NO", factor_yes_ratio)
    cap_yes("chain_f2_YES", "chain_f2_NO", factor_yes_ratio)
    cap_yes("f2_YES", "f2_NO", factor_yes_ratio)
    cap_yes("chain_final_YES", "chain_final_NO", direct_yes_ratio if direct_yes_ratio is not None else 1.0)

    rows: list[dict] = []
    counts: Counter = Counter()
    for tag, entries in sorted(buckets.items()):
        for prompt_msgs, answer, w in entries:
            row = preference_row(prompt_msgs, answer) if preference else {"messages": [*prompt_msgs, {"role": "assistant", "content": answer}]}
            rows.extend([row] * w)
            counts[tag] += w
    return shuffled(rows, seed=seed), counts


def stats(splits: dict, dropped: Counter, args: argparse.Namespace) -> dict:
    """Counts per split, label and proceeding type, plus the left-out reasons and the split dates."""
    per = {
        name: {
            "items": len(rows),
            "labels": dict(Counter(r["label"] for r in rows)),
            "proceedings": dict(Counter(r["proceeding"] for r in rows)),
            "dates": [min(r["date"] for r in rows), max(r["date"] for r in rows)],
        }
        for name, rows in splits.items()
    }
    return {"test_from": args.test_from, "dev_from": args.dev_from, "splits": per, "left_out": dict(dropped)}


def tuning_split(records: list[dict], train: list[dict], tune_from: datetime.date, confirm_no) -> tuple[list, list]:
    """(tune_train, tune_valid): the train items split again by date, with the same duplicate and overlap rules."""
    ids = {r["id"] for r in train}
    own = [r for r in records if f"{r['proceedingNumber']}-{r['appealDecisionId']}" in ids]
    splits, _ = build(own, tune_from, tune_from, confirm_no)
    return splits["train"], splits["test"]


def main() -> None:
    """Reads --meta, builds the splits and writes all SFT and SMPO files under --out."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--decisions", required=True, type=Path, help="decision texts from decision_text.py")
    ap.add_argument("--test-from", default="2025-02-01", help="first decision date of the test split")
    ap.add_argument("--dev-from", default="2024-01-01", help="first decision date of the dev split")
    ap.add_argument("--tune-from", default="2016-01-01", help="first date of tune_valid inside the train years")
    args = ap.parse_args()
    records = [json.loads(x) for x in args.meta.read_text(encoding="utf-8").splitlines() if x.strip()]

    def confirm_no(item: dict) -> bool:
        path = text_path(args.decisions, item["document"])
        return bool(path and path.exists() and no_confusion_found(path.read_text(encoding="utf-8", errors="replace")))

    splits, dropped = build(
        records, datetime.date.fromisoformat(args.test_from), datetime.date.fromisoformat(args.dev_from), confirm_no
    )
    empty = [name for name, rows in splits.items() if not rows]
    if empty:
        raise SystemExit(f"empty split(s): {empty}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(args.out / f"{name}.jsonl", sorted(rows, key=lambda r: (r["date"], r["id"])))

    train_items = splits["train"]
    tune_train, tune_valid = tuning_split(
        records, train_items, datetime.date.fromisoformat(args.tune_from), confirm_no
    )
    write_jsonl(args.out / "tune_valid.jsonl", sorted(tune_valid, key=lambda r: (r["date"], r["id"])))

    train_verdicts = extract_item_verdicts(train_items, args.decisions)
    tune_verdicts = {r["id"]: train_verdicts[r["id"]] for r in tune_train if r["id"] in train_verdicts}

    # Legacy SFT datasets
    rows, repeat = balanced_rows(train_items)
    write_jsonl(args.out / "sft_train.jsonl", rows)
    write_jsonl(args.out / "sft_train_subsampled.jsonl", subsampled_rows(train_items))
    tune_rows, _ = balanced_rows(tune_train)
    write_jsonl(args.out / "sft_tune.jsonl", tune_rows)
    aux, aux_counts = factor_rows(train_items, train_verdicts)
    write_jsonl(args.out / "sft_train_factors.jsonl", rows + aux)
    tune_aux, _ = factor_rows(tune_train, tune_verdicts)
    write_jsonl(args.out / "sft_tune_factors.jsonl", tune_rows + tune_aux)

    # V2 Q-balanced SFT and SMPO datasets (plain, proceeding, and direct-only ablation)
    sft_tune_v2, _ = q_balanced_corpus(tune_train, tune_verdicts, with_proceeding=False, include_factors=True, preference=False)
    write_jsonl(args.out / "sft_tune_v2.jsonl", sft_tune_v2)
    sft_train_v2, sft_v2_counts = q_balanced_corpus(train_items, train_verdicts, with_proceeding=False, include_factors=True, preference=False)
    write_jsonl(args.out / "sft_train_v2.jsonl", sft_train_v2)

    smpo_tune_direct, _ = q_balanced_corpus(tune_train, tune_verdicts, with_proceeding=False, include_factors=False, preference=True)
    write_jsonl(args.out / "smpo_tune_direct.jsonl", smpo_tune_direct)
    smpo_tune_plain, _ = q_balanced_corpus(tune_train, tune_verdicts, with_proceeding=False, include_factors=True, preference=True)
    write_jsonl(args.out / "smpo_tune_plain.jsonl", smpo_tune_plain)
    smpo_train_plain, _ = q_balanced_corpus(train_items, train_verdicts, with_proceeding=False, include_factors=True, preference=True)
    write_jsonl(args.out / "smpo_train_plain.jsonl", smpo_train_plain)
    smpo_tune_proc, _ = q_balanced_corpus(tune_train, tune_verdicts, with_proceeding=True, include_factors=True, preference=True)
    write_jsonl(args.out / "smpo_tune_proc.jsonl", smpo_tune_proc)
    smpo_train_proc, _ = q_balanced_corpus(train_items, train_verdicts, with_proceeding=True, include_factors=True, preference=True)
    write_jsonl(args.out / "smpo_train_proc.jsonl", smpo_train_proc)

    # V3 per-task prior-calibrated SMPO corpora (direct 50/50, factors ~65/35, chain_final 50/50)
    smpo_v3_direct_proc, _ = q_balanced_corpus(tune_train, tune_verdicts, with_proceeding=True, include_factors=False, preference=True)
    write_jsonl(args.out / "smpo_v3_tune_direct_proc.jsonl", smpo_v3_direct_proc)
    smpo_v3_tune_plain, _ = calibrated_multi_corpus(tune_train, tune_verdicts, with_proceeding=False)
    write_jsonl(args.out / "smpo_v3_tune_plain.jsonl", smpo_v3_tune_plain)
    smpo_v3_tune_proc, _ = calibrated_multi_corpus(tune_train, tune_verdicts, with_proceeding=True)
    write_jsonl(args.out / "smpo_v3_tune_proc.jsonl", smpo_v3_tune_proc)
    smpo_v3_train_plain, _ = calibrated_multi_corpus(train_items, train_verdicts, with_proceeding=False)
    write_jsonl(args.out / "smpo_v3_train_plain.jsonl", smpo_v3_train_plain)
    smpo_v3_train_proc, v3_counts = calibrated_multi_corpus(train_items, train_verdicts, with_proceeding=True)
    write_jsonl(args.out / "smpo_v3_train_proc.jsonl", smpo_v3_train_proc)

    # V4/V5 calibrated SMPO corpora (proceeding-conditioned, keeping full unique YES diversity)
    v4_specs = {
        "cal1": {"factor_yes_ratio": 0.85, "aux_no_cap": 3},
        "cal2": {"factor_yes_ratio": 0.70, "direct_yes_ratio": 0.72, "aux_no_cap": 3},
        "sub": {"factor_yes_ratio": 1.0, "direct_yes_ratio": 1.0, "direct_no_weight": 2, "aux_no_cap": 2},
        "v5_r10": {"factor_yes_ratio": 1.0},
        "v5_r07": {"factor_yes_ratio": 0.75, "direct_no_weight": 6},
        "v5_r06": {"factor_yes_ratio": 0.65, "direct_no_weight": 7},
    }
    v4_summary: dict[str, dict] = {}
    for tag, kw in v4_specs.items():
        tune_v4, _ = calibrated_multi_corpus(tune_train, tune_verdicts, with_proceeding=True, **kw)
        write_jsonl(args.out / f"smpo_v4_{tag}_tune_proc.jsonl", tune_v4)
        train_v4, cnt = calibrated_multi_corpus(train_items, train_verdicts, with_proceeding=True, **kw)
        write_jsonl(args.out / f"smpo_v4_{tag}_train_proc.jsonl", train_v4)
        v4_summary[tag] = {"train_rows": len(train_v4), "tune_rows": len(tune_v4), "breakdown": dict(cnt)}

    # Final locked training corpus (same parameters as v5_r07, selected on tune_valid before test)
    smpo_train_dupont, dupont_counts = calibrated_multi_corpus(
        train_items, train_verdicts, with_proceeding=True, factor_yes_ratio=0.75, direct_no_weight=6
    )
    write_jsonl(args.out / "smpo_train_dupont.jsonl", smpo_train_dupont)

    tune = {"tune_from": args.tune_from, "tune_train": len(tune_train), "tune_valid": len(tune_valid)}
    tune["tune_valid_no"] = sum(r["label"] == "NO" for r in tune_valid)
    summary = stats(splits, dropped, args) | {"sft_rows": len(rows), "sft_no_repeat": repeat} | tune
    summary |= {
        "factor_rows": dict(aux_counts),
        "tune_factor_rows": len(tune_aux),
        "q_balanced_train_rows": len(sft_train_v2),
        "q_balanced_breakdown": dict(sft_v2_counts),
        "smpo_v3_train_rows": len(smpo_v3_train_proc),
        "smpo_v3_breakdown": dict(v3_counts),
        "smpo_v4": v4_summary,
        "smpo_train_dupont_rows": len(smpo_train_dupont),
        "smpo_train_dupont_breakdown": dict(dupont_counts),
    }
    (args.out / "stats.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
