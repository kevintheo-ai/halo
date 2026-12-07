"""Checks the item builder on small hand-made records: python ttab/items_test.py (or pytest)."""

import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from items import build, to_item, word_mark, word_marks  # noqa: E402

TEST_FROM, DEV_FROM = datetime.date(2025, 2, 1), datetime.date(2024, 1, 1)


def record(n: int, day: str, party: str, a: str = "ACME\n[soap]", b: str = "ACMY\n[soap]", **kw) -> dict:
    """One Reading Room record of an ex parte 2(d) decision; kw overrides fields."""
    rec = {
        "proceedingNumber": n,
        "appealDecisionId": n,
        "issueDateStr": day,
        "proceedingTypeCd": "EXA",
        "groundsForRefusalCategory": ["Likelihood of Confusion"],
        "decision": "Refusal Affirmed",
        "applicantMarkGoodService": a,
        "examiningAttorneyMarkGoodCited": b,
        "partyName": party,
        "examiningAttorneyName": "SOMEONE, A",
        "panelMember": "X;Y;Z",
        "documentId": f"/legal-proceeding/{n}/decision/EXA_1.pdf",
    }
    return rec | kw


def test_word_mark() -> None:
    """The mark part loses parentheticals, quotes and the goods; a design-only side is empty."""
    assert word_mark('"COOLBAG" (in design format) [thermal bags]') == "coolbag"
    assert word_mark(" \n(TERREBONNE disclaimed)\n\n[wine, in Class 33]") == ""


def test_item_has_no_personal_fields() -> None:
    """An item keeps marks, goods, outcome, date and document path, and nothing about parties or judges."""
    item, why = to_item(record(1, "05-FEB-2025", "Jane Doe"))
    assert why == "" and item["label"] == "YES" and item["date"] == "2025-02-05"
    assert set(item) == {"id", "date", "proceeding", "mark_a", "mark_b", "label", "document"}
    assert "Jane Doe" not in str(item) and "SOMEONE" not in str(item)


def test_left_out() -> None:
    """Design-only marks, other grounds without an explicit 2(d) win and unclear outcomes are counted, not kept."""
    assert to_item(record(1, "05-FEB-2025", "p", a=" [soap]"))[1] == "no word mark on a side"
    other = record(2, "05-FEB-2025", "p", groundsForRefusalCategory=["Likelihood of Confusion", "Section 2(a)"])
    assert to_item(other)[1] == "other grounds, 2(d) outcome not explicit"
    assert to_item(record(3, "05-FEB-2025", "p", decision="Refusal Affirmed in Part"))[1] == "outcome not one label"


def test_split_and_dedupe() -> None:
    """Split by date; one item per party and pair; train loses what shares a pair or party with dev or test."""
    recs = [
        record(1, "05-FEB-2025", "Acme Co"),  # test
        record(2, "06-MAR-2025", "Acme Co"),  # test, same party and pair: newer kept
        record(3, "05-FEB-2024", "Other Co", a="ZETA\n[tea]", b="ZETTA\n[tea]"),  # dev
        record(4, "05-FEB-2020", "Third Co"),  # train, same pair as test: dropped
        record(5, "05-FEB-2020", "Other Co", a="OMEGA\n[ink]", b="OMEGO\n[ink]"),  # train, party in dev: dropped
        record(6, "05-FEB-2020", "Fourth Co", a="LUNA\n[cars]", b="LUNAR\n[cars]", decision="Refusal Reversed"),
    ]
    splits, dropped = build(recs, TEST_FROM, DEV_FROM)
    assert [r["id"] for r in splits["test"]] == ["2-2"]
    assert [r["id"] for r in splits["dev"]] == ["3-3"]
    assert [(r["id"], r["label"]) for r in splits["train"]] == [("6-6", "NO")]
    assert dropped["duplicate party and mark pair"] == 1
    assert dropped["train: shares pair or party with a later split"] == 2


def test_confirm_no() -> None:
    """An opposition NO stays only when its decision finds no confusion; ex parte NO and YES are not checked."""
    recs = [
        record(
            1,
            "05-FEB-2025",
            "a",
            proceedingTypeCd="OPP",
            decision="Opposition Dismissed",
            opposerMarkGoodService="ZED\n[tea]",
        ),
        record(2, "06-FEB-2025", "b", a="KILO\n[ink]", b="KILA\n[ink]", decision="Refusal Reversed"),
        record(3, "07-FEB-2025", "c", a="MIKE\n[cars]", b="MYKE\n[cars]"),
    ]
    asked = []

    def confirm(item: dict) -> bool:
        asked.append(item["id"])
        return False

    splits, dropped = build(recs, TEST_FROM, DEV_FROM, confirm)
    assert asked == ["1-1"] and dropped["inter partes NO without a no-confusion finding"] == 1
    assert sorted(r["id"] for r in splits["test"]) == ["2-2", "3-3"]


def test_pair_key_either_order() -> None:
    """A cancellation that swaps the two marks still counts as the same pair."""
    recs = [
        record(1, "05-FEB-2025", "a", a="ALPHA\n[x]", b="ALFA\n[x]"),
        record(2, "05-FEB-2020", "b", a="ALFA\n[x]", b="ALPHA\n[x]"),
    ]
    splits, dropped = build(recs, TEST_FROM, DEV_FROM)
    assert not splits["train"] and dropped["train: shares pair or party with a later split"] == 1


def test_review_leads() -> None:
    """Party spelling variants match, accented and non-Latin marks keep their words, dev items of one party stay."""
    assert word_mark("CAFÉ [coffee]") == word_mark("CAFE\u0301 [coffee]") == "cafe"
    assert word_mark("東京 [tea]") == "東京"
    recs = [
        record(1, "05-FEB-2025", "Acme Co.", a="ONE\n[x]", b="UNO\n[x]"),  # test
        record(2, "05-FEB-2020", "acme  co", a="TWO\n[x]", b="DOS\n[x]"),  # train, same party spelled otherwise
        record(3, "05-MAR-2024", "Beta", a="RED\n[x]", b="ROT\n[x]"),  # dev
        record(4, "05-FEB-2024", "Beta", a="BLUE\n[x]", b="BLAU\n[x]"),  # dev, same party: stays
    ]
    splits, dropped = build(recs, TEST_FROM, DEV_FROM)
    assert not splits["train"] and len(splits["dev"]) == 2


def test_any_cited_mark_overlaps() -> None:
    """A training case citing only one of the marks a test case cites still counts as the same pair."""
    assert word_marks("CRIMSON CUP\nand\nCRIMSON CUP COFFEE HOUSE\n[cafes]") == [
        "crimson cup",
        "crimson cup coffee house",
    ]
    assert word_marks('"SMART," "SMARTSUITE" [homes]') == ["smart", "smartsuite"]
    recs = [
        record(1, "05-FEB-2025", "a", a="ZORBA\n[shirts]", b="ZORRO\n[clothing]\nZORRO BLACK\n[clothing]"),
        record(2, "05-FEB-2020", "b", a="ZORBA\n[hats]", b="ZORRO BLACK\n[clothing]"),
    ]
    splits, dropped = build(recs, TEST_FROM, DEV_FROM)
    assert not splits["train"] and dropped["train: shares pair or party with a later split"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok: items")
