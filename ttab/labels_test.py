"""Pins the label rules to decision lines as the Reading Room writes them: python ttab/labels_test.py (or pytest)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import label  # noqa: E402

# (decision line, proceeding, 2(d) the only ground, expected label)
CASES = [
    ("Refusal Affirmed", "EXA", True, "YES"),
    ("RefusalAffirmed", "EXA", True, "YES"),
    ("Refusal afffirmed", "EXA", True, "YES"),
    ("Refusal Reversed", "EXA", True, "NO"),
    ("Refusal Affirmed in both cases", "EXA", True, "YES"),
    ("Opposition Sustained", "OPP", True, "YES"),
    ("Opposition Dismissed", "OPP", True, "NO"),
    ("Petition to Cancel Granted", "CAN", True, "YES"),
    ("Petition to Cancel Denied", "CAN", True, "NO"),
    ("Petition to Cancel Dismissed", "CAN", True, "NO"),
    # a whole-case dismissal on several grounds still means the 2(d) claim failed
    ("Opposition Dismissed", "OPP", False, "NO"),
    # a win on several grounds counts only when one clause ties it to 2(d)
    ("Opposition Sustained", "OPP", False, None),
    ("Refusal Affirmed (2(e)(1) not reached)", "EXA", False, None),
    ("Refusal Affirmed under 2(d) (2(e)(1) not reached)", "EXA", False, "YES"),
    (
        "Petition to Cancel Granted as to both registrations based on nonuse abandonment; abandonment based on "
        "assignments in gross not reached",
        "CAN",
        False,
        None,
    ),
    ("Refusal Affirmed under 2(e)(1); 2(d) refusal withdrawn", "EXA", False, None),
    ("Petition to Cancel Granted on 2(d) claim; failure to function not reached", "CAN", False, "YES"),
    ("Refusal Affirmed [but only on 2(d) grounds]", "EXA", False, "YES"),
    (
        "Petition to Cancel Granted \n(based on priority; likelihood of confusion conceded; non-ownership not reached)",
        "CAN",
        True,
        "YES",
    ),
    # 2(d) itself not reached, partial, mixed, counterclaims, procedural
    ("petition to cancel granted (based on 2(e)(4); 2(d) claim not reached)", "CAN", False, None),
    (
        "Refusal Affirmed in Part (as to Classes 16 and 18)/ Reversed in Part (as to Classes 24 and 28)",
        "EXA",
        True,
        None,
    ),
    ("Partial Refusal Affirmed (as to each class)", "EXA", True, None),
    (
        "Refusal Affirmed (application will proceed to registration in connection with goods in Classes 14 and 18)",
        "EXA",
        True,
        None,
    ),
    (
        "Refusal Affirmed under 2(d) as to Classes 3 and 5 only; Refusal Affirmed under 2(e)(1) as to all four classes",
        "EXA",
        False,
        None,
    ),
    ("refusal to register reversed on 2(d); affirmed on 2(e)(1)", "EXA", False, None),
    ("Opposition Dismissed; Counterclaim Denied", "OPP", True, None),
    ("Opposition Sustained; Petition to Cancel Granted", "OPP", True, None),
    ("first opposition sustained, but second opposition dismissed", "OPP", True, None),
    ("application remanded", "EXA", True, None),
    ("decision of 11/15/07 vacated", "EXA", True, None),
    ("Refusal Decision", "EXA", True, None),
    ("", "EXA", True, None),
    ("Opposition Sustained", "CNU", True, None),
    # review leads: a not-reached clause must not hide a 2(d) outcome; negation, motions, class limits
    ("Refusal affirmed under 2(e)(1); reversed under 2(d), 2(a) not reached", "EXA", False, None),
    ("Refusal reversed only under 2(e)(1)", "EXA", False, None),
    ("Refusal Reversed", "EXA", False, "NO"),
    ("Opposition Dismissed on both grounds", "OPP", False, "NO"),
    ("Opposition not sustained", "OPP", True, None),
    ("Motion for reconsideration denied", "OPP", True, None),
    ("Opposition Dismissed for failure to prove standing and priority", "OPP", True, None),
    ("Opposition Dismissed; Counterclaim Dismissed for failure to prosecute", "OPP", True, None),
    ("Refusal affirmed for Class 3 only", "EXA", True, None),
    (
        "Opposition Sustained on 2(d) claim only based on 787 registration for clothing; dilution not reached",
        "OPP",
        False,
        "YES",
    ),
]


def test_labels() -> None:
    """Every pinned line gets its expected label."""
    wrong = [(d, p, o, want, label(d, p, o)) for d, p, o, want in CASES if label(d, p, o) != want]
    assert not wrong, wrong


if __name__ == "__main__":
    test_labels()
    print(f"ok: {len(CASES)} decision lines")
