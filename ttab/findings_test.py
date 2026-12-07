"""Pins the no-confusion rules to conclusions as TTAB decisions write them: python ttab/findings_test.py (or pytest)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from findings import no_confusion_found  # noqa: E402

PAD = "The record and the parties' arguments are summarized above. " * 40  # the first half, which is not read

FOUND = [
    "Thus, we conclude that confusion is not likely between Opposer's TRU EARTH mark and Applicant's marks. "
    "Decision: The oppositions are dismissed.",
    "We find that the differences between the marks ROOTS and CRWN ROOTZ are sufficient to make confusion unlikely. "
    "Decision: the opposition is dismissed.",
    "Accordingly, we find that Opposer has not proven, by a preponderance of the evidence, that confusion between its "
    "mark TROOP in Reg. No. 7334349 and Applicant's TROOMY marks is likely. Decision The opposition is dismissed.",
    "Accordingly, Opposer has failed to satisfy its burden to show, by a preponderance of the evidence, that confusion "
    "as to source is likely. Decision: The opposition is dismissed.",
    "the differences between the marks COMPLETE BNB and AIRBNB too great for confusion to be likely. Decision: denied.",
    "meaning that Applicant's mark is unlikely to cause confusion with the cited mark. Decision: The refusal is reversed.",
    "We find no likelihood of confusion. Decision: The refusal to register is reversed.",
    "the dissimilarity of the marks is the pivotal point, rendering confusion between the two unlikely. Decision: x.",
    "the record establishes that applicant's MELABEAUTY mark is not likely to cause consumer confusion with opposer's "
    "MELAHUE mark. Decision: The opposition is dismissed.",
]
NOT_FOUND = [
    # priority, entitlement, time bar: confusion never decided
    "Having failed to establish priority by a preponderance of the evidence, Opposer cannot prevail on its likelihood "
    "of confusion claim. Decision Opposer's opposition is dismissed.",
    "Because Gage Prestige failed to establish priority, an essential element of its Section 2(d) claim, we need not "
    "address likelihood of confusion. Decision: the opposition is dismissed.",
    "Opposer has failed to prove prior use of its pleaded marks. We need not reach the issue of whether there is a "
    "likelihood of confusion. Decision: The opposition is dismissed.",
    "Petitioner's claim based on likelihood of confusion under Section 2(d) is time-barred. We deny the petition.",
    # a holding quoted from a cited case is not the Board's own finding here
    "See Odom's, 600 F.3d at 1346 (\"the dissimilarity of the marks was a sufficient basis to conclude that no "
    'confusion was likely."). Opposer has not shown entitlement to a cause of action. Decision: dismissed.',
    # a finding of likely confusion
    "We find that confusion is likely. Decision: The refusal to register is affirmed.",
]


def test_found() -> None:
    """Every conclusion that finds confusion not likely is read as such."""
    missed = [c for c in FOUND if not no_confusion_found(PAD + c)]
    assert not missed, missed


def test_not_found() -> None:
    """Dismissals on other grounds, quoted holdings and confusion findings are not read as no confusion."""
    wrong = [c for c in NOT_FOUND if no_confusion_found(PAD + c)]
    assert not wrong, wrong


if __name__ == "__main__":
    test_found()
    test_not_found()
    print(f"ok: {len(FOUND)} found, {len(NOT_FOUND)} not found")
