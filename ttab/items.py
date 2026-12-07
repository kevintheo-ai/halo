"""Builds the trademark-confusion items from the TTAB Reading Room records: filter, label, deduplicate, split by date.

One item is one final Board decision with a clear Section 2(d) outcome for the whole case, with both marks as word
marks. Party, attorney and judge fields never leave this module: the party only groups near-duplicates.
The split is by decision date, so the test items postdate the training items and the base model's knowledge cutoff.
"""

import datetime
import re
import unicodedata
from collections import Counter
from collections.abc import Callable

from labels import label

FIELDS_B = {"EXA": "examiningAttorneyMarkGoodCited", "OPP": "opposerMarkGoodService", "CAN": "opposerMarkGoodService"}


def text(value: str | None) -> str:
    """The record's mark-and-goods text with runs of spaces and blank lines collapsed."""
    lines = [re.sub(r"[ \t]+", " ", x).strip() for x in (value or "").splitlines()]
    return "\n".join(x for x in lines if x)


def plain(value: str) -> str:
    """Casefolded words without accents or punctuation, so spelling variants of one name compare equal."""
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    bare = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[\W_]+", " ", bare).strip()


def word_mark(block: str) -> str:
    """The literal words of the mark part (before the first goods bracket), without parentheticals and quotes."""
    head = block.split("[", 1)[0]
    return plain(re.sub(r"\([^)]*\)", " ", head))


def word_marks(block: str) -> list[str]:
    """Every mark named in a field (one per line or quotation before each goods bracket), as plain words."""
    marks = []
    for head in re.split(r"\[[^\]]*\]", block):
        head = re.sub(r"\([^)]*\)", " ", head)
        parts = re.findall(r"[\"“]([^\"”]+)[\"”]", head) or head.splitlines()
        marks += [m for m in (plain(x) for x in parts) if m and m != "and"]
    return marks


def decision_date(record: dict) -> datetime.date:
    """The issue date of the decision (the record's DD-MON-YYYY string)."""
    return datetime.datetime.strptime(record["issueDateStr"], "%d-%b-%Y").date()


def to_item(record: dict) -> tuple[dict | None, str]:
    """(item, '') for a usable record, else (None, reason it was left out)."""
    kind = record.get("proceedingTypeCd")
    if kind not in FIELDS_B:
        return None, "proceeding type"
    grounds = record.get("groundsForRefusalCategory") or []
    if "Likelihood of Confusion" not in grounds:
        return None, "no 2(d) ground"
    answer = label(record.get("decision") or "", kind, only_2d=grounds == ["Likelihood of Confusion"])
    if answer is None:
        return None, "outcome not one label" if len(grounds) == 1 else "other grounds, 2(d) outcome not explicit"
    mark_a, mark_b = text(record.get("applicantMarkGoodService")), text(record.get(FIELDS_B[kind]))
    if not word_mark(mark_a) or not word_mark(mark_b):
        return None, "no word mark on a side"
    item = {
        "id": f"{record['proceedingNumber']}-{record['appealDecisionId']}",
        "date": decision_date(record).isoformat(),
        "proceeding": kind,
        "mark_a": mark_a,
        "mark_b": mark_b,
        "label": answer,
        "document": record.get("documentId") or "",
    }
    return item, ""


def pair_key(item: dict) -> tuple[str, str]:
    """The two first word marks in either order (a cancellation swaps the sides): one item per party and key."""
    return tuple(sorted((word_mark(item["mark_a"]), word_mark(item["mark_b"]))))


def pairs(item: dict) -> set[tuple[str, str]]:
    """Every pairing of a mark of side A with a mark of side B, in either order: the overlap check across splits."""
    return {tuple(sorted((a, b))) for a in word_marks(item["mark_a"]) for b in word_marks(item["mark_b"])}


def build(
    records: list[dict],
    test_from: datetime.date,
    dev_from: datetime.date,
    confirm_no: Callable[[dict], bool] | None = None,
) -> tuple[dict, Counter]:
    """{'train','dev','test': items} and the count of every reason a record was left out.

    confirm_no: whether an opposition or cancellation item labeled NO has a decision that finds no likelihood of
    confusion (findings.py); one without is left out, since it may have failed on priority or entitlement instead.

    Within a split, one item per party and mark pair (the newest). Train and dev drop every item that shares a mark
    pair or a party with a later split, so no test pair or applicant was seen in training.
    """
    dropped: Counter = Counter()
    newest: dict = {}
    for record in sorted(records, key=decision_date, reverse=True):
        item, why = to_item(record)
        if item is None:
            dropped[why] += 1
            continue
        if confirm_no and item["label"] == "NO" and item["proceeding"] != "EXA" and not confirm_no(item):
            dropped["inter partes NO without a no-confusion finding"] += 1
            continue
        key = (plain(record.get("partyName") or ""), *pair_key(item))
        if key in newest:
            dropped["duplicate party and mark pair"] += 1
            continue
        newest[key] = item
    splits: dict = {"train": [], "dev": [], "test": []}
    seen: dict = {name: (set(), set()) for name in splits}  # (pairs, parties) per split
    later = {"test": (), "dev": ("test",), "train": ("test", "dev")}
    for (party, *_), item in newest.items():  # newest first, so later splits are filled first
        day = datetime.date.fromisoformat(item["date"])
        name = "test" if day >= test_from else "dev" if day >= dev_from else "train"
        if any(pairs(item) & seen[s][0] or (party and party in seen[s][1]) for s in later[name]):
            dropped[f"{name}: shares pair or party with a later split"] += 1
            continue
        seen[name][0].update(pairs(item))
        seen[name][1].add(party)
        splits[name].append(item)
    return splits, dropped
