"""Pins the DuPont factor rules to clauses as Board decisions write them: python ttab/factors_test.py (or pytest)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factors import verdicts  # noqa: E402

CASES = [
    ("The first DuPont factor weighs in favor of a finding of likelihood of confusion.", {1: 1}),
    ("The second du Pont factor weighs against a finding of likelihood of confusion.", {2: -1}),
    ("The second DuPont factor thus weighs heavily against a finding that confusion is likely.", {2: -1}),
    ("The second and third DuPont factors weigh heavily in favor of finding a likelihood of confusion.", {2: 1}),
    (
        "We have found above that the first du Pont factor favors a finding of likelihood of confusion, the fourth "
        "du Pont factor is neutral and the second and third du Pont factors favor applicant.",
        {1: 1, 2: -1},
    ),
    ("Similarity of the Marks. We compare the marks in their entireties. Thus, this factor favors opposer.", {1: 1}),
    ("Relatedness of the Goods. The goods overlap. This DuPont factor weighs against confusion.", {2: -1}),
    ("Similarity of the Marks. The marks differ. This factor is neutral.", {1: 0}),
    # a factor weighed against a party, or toward a finding of no confusion
    ("The first DuPont factor weighs strongly against applicant.", {1: 1}),
    ("The second DuPont factor weighs in applicant’s favor.", {2: -1}),
    (
        "Similarity of the Marks. They differ. Accordingly, these factors weigh in favor of a finding that confusion is "
        "unlikely to occur.",
        {1: -1},
    ),
    ("The second DuPont factor favors a finding of no likelihood of confusion.", {2: -1}),
    ("We conclude that the second DuPont factor weighs against Majestic.", {}),
    ("The second DuPont factor weighs in favor of a finding of no confusion.", {2: -1}),
    ("The first DuPont factor disfavors applicant.", {}),
    (
        "Similarity of Marks. The marks are similar. This factor favors opposer. Similarity of Goods. The goods are "
        "unrelated. This factor favors applicant.",
        {1: 1, 2: -1},
    ),  # fmt: skip
    # a verdict the Board negates, doubts or states as the legal test
    ("The first DuPont factor does not support a finding of likelihood of confusion.", {}),
    ("Neither the first nor the second DuPont factor favors opposer.", {}),
    ("We are not convinced that the second DuPont factor favors applicant.", {}),
    ("The first DuPont factor is not in applicant’s favor.", {}),
    (
        "Similarity of the Marks. Under this factor, less similarity is required to support a finding of likelihood of "
        "confusion.",
        {},
    ),  # fmt: skip
    ("This argument does not persuade us to resolve the first DuPont factor in applicant’s favor.", {}),
    # a 'this factor' verdict about a later factor (purchasers' care, impulse) or one outweighed is not factor 1 or 2
    (
        "Relatedness of the Goods. The goods overlap. Conditions of purchase. Buyers take care. This factor favors "
        "applicant.",
        {},
    ),
    ("Relatedness of the Goods. Buyers do not purchase on impulse, so this factor weighs against confusion.", {}),
    (
        "Similarity of the Marks. Even though this factor favors applicant, it does not outweigh the identity of the "
        "services.",
        {},
    ),
    # the legal test, an argument, a hedge or an unnumbered factor give nothing
    ("The test, under this du Pont factor, is whether the marks are sufficiently similar.", {}),
    ("Applicant argues that the first DuPont factor weighs against a finding of likelihood of confusion.", {}),
    ("The first DuPont factor may weigh in favor of a finding of likelihood of confusion.", {}),
    ("The sixth DuPont factor favors a finding that confusion is not likely.", {}),
    ("This factor weighs in favor of a finding of likelihood of confusion.", {}),
    # a holding quoted from another case does not count
    ('See X ("the first DuPont factor weighs against a finding of likelihood of confusion").', {}),
    ("In Smith the Board held ‘the first DuPont factor favors Opposer.’ We distinguish Smith.", {}),
    # review round 07.12. (Codex): findings about something else, conditions, past-tense arguments, contrasts
    ("The second DuPont factor supports a finding that the goods are unrelated.", {}),
    (
        "The first DuPont factor weighs in favor of a likelihood of confusion, contrary to Applicant’s proposed "
        "finding of no likelihood of confusion.",
        {1: 1},
    ),
    ("The first DuPont factor is neutral, but we rule in Applicant’s favor on priority.", {1: 0}),
    ("If the goods overlap, the second DuPont factor favors Opposer.", {}),
    ("Applicant argues that the first factor favors Applicant and the second factor favors Applicant.", {}),
    ("Applicant argued that the second DuPont factor favors Applicant. We reject that argument.", {}),
    ("The first DuPont factor (as Applicant argues) favors Applicant. We disagree.", {}),
    ("The first DuPont factor, unlike the second DuPont factor, favors Opposer.", {1: 1}),
    ("Either the first or the second DuPont factor favors Opposer.", {}),
    (
        "We turn to the channels of trade, which overlap despite the dissimilarity of the goods. This factor favors "
        "Opposer.",
        {},
    ),  # fmt: skip
    ("Relatedness of the Goods. The Marks. This factor favors Applicant.", {1: -1}),
    ("Relatedness of the Goods. Channels of distribution. This factor favors Applicant.", {}),
    (
        "The first DuPont factor is neutral. On reconsideration we are persuaded that the first DuPont factor favors "
        "Opposer.",
        {1: 1},
    ),  # fmt: skip
    ("The first and the second DuPont factors favor Opposer.", {1: 1, 2: 1}),
    ("Relatedness of the Goods. Both identifications cover skin care products. This factor favors Opposer.", {2: 1}),
    # expanded judicial holdings & topic-named factors (round 2)
    ("We resolve the du Pont factor regarding the marks against a finding of likelihood of confusion.", {1: -1}),
    ("The second DuPont factor supports a conclusion of a likelihood of confusion.", {2: 1}),
    ("Here, the first four du Pont factors collectively weigh heavily in favor of confusion.", {1: 1, 2: 1}),
    ("Therefore, we find that overall the marks are more dissimilar than similar.", {1: -1}),
    ("Accordingly, we conclude that the marks are dissimilar in their overall commercial impression.", {1: -1}),
    ("In summary, the dissimilarity of the marks is so great as to outweigh the other factors.", {1: -1}),
    ("Accordingly, we find that applicant’s goods are not related to registrant’s goods.", {2: -1}),
    ("Thus, we find that the Office has not shown that applicant’s goods are related to registrant’s goods.", {2: -1}),
    ("Conclusion: the marks are more similar than dissimilar and the parties’ goods are closely related.", {1: 1, 2: 1}),
    # contradiction guards: party submissions, negated legal rules, lack-of-evidence clauses
    ("Therefore, applicant submits that the marks create different commercial impressions.", {}),
    ("Applicant concludes therefore that the goods are not related.", {}),
    ("Thus, it is applicant’s position that the marks are not similar.", {}),
    (
        "The fact, therefore, that applicant’s goods and registrant’s goods are in different classes is not an "
        "indication that the respective goods are unrelated.",
        {},
    ),
    (
        "Therefore, even when we take into consideration that the marks are virtually identical, because of the "
        "lack of evidence that the goods are related, confusion is unlikely.",
        {},
    ),
    (
        "Thus, there is insufficient evidence to support the examining attorney’s conclusory statement that "
        "registrant’s goods and applicant’s services are related.",
        {},
    ),
    # v3 fixes: dissent stripping, concessive main clauses, and additional negative holdings
    (
        "In summary, although the goods of the parties are closely related, the marks used to identify them are "
        "quite different in sound, appearance and connotation.",
        {1: -1},
    ),
    (
        "Despite the fact that the marks are used on identical goods, we find that the marks are dissimilar in "
        "their entireties.",
        {1: -1},
    ),
    (
        "In sum, we find that the differences between the marks outweigh the similarities, and that the marks, "
        "when considered in their entireties, engender sufficiently different commercial impressions.",
        {1: -1},
    ),
    (
        "On balance, we find that ALPHA and BETA are more dissimilar than similar in terms of appearance, sound, "
        "connotation and commercial impression.",
        {1: -1},
    ),
    (
        "Accordingly, we find that applicant’s mark is sufficiently different from the cited mark.",
        {1: -1},
    ),
    (
        "Conclusion: Opposer’s limited evidence is insufficient to establish a relationship between the parties’ "
        "goods and services.",
        {2: -1},
    ),
    (
        "The second DuPont factor favors Opposer. Opinion by Judge Smith, dissenting: The first DuPont factor "
        "weighs heavily in favor of confusion.",
        {2: 1},
    ),
]


def test_verdicts() -> None:
    """Every pinned passage gives exactly the expected factor verdicts."""
    wrong = [(text, want, verdicts(text)) for text, want in CASES if verdicts(text) != want]
    assert not wrong, wrong


if __name__ == "__main__":
    test_verdicts()
    print(f"ok: {len(CASES)} passages")
