"""Turns a TTAB decision line into a likelihood-of-confusion label by fixed rules, never by a model.

YES: the Board found the marks confusingly similar (ex parte refusal affirmed, opposition sustained, petition to
cancel granted). NO: it did not (refusal reversed, opposition dismissed, petition denied or dismissed). None: the line
cannot be read as one outcome on Section 2(d) for the whole case (partial, mixed, counterclaim, motion, remand,
vacated, negated, procedural, empty, 2(d) not reached or withdrawn); such cases are left out and counted, not guessed.
"""

import re

LABELS = ("YES", "NO")
TYPOS = {"refusalaffirmed": "refusal affirmed", "affimred": "affirmed", "afffirmed": "affirmed"}
POSITIVE = {"EXA": r"affirm", "OPP": r"sustain", "CAN": r"grant"}
NEGATIVE = {"EXA": r"revers", "OPP": r"dismiss|\bden(?:y|ies|ied)\b", "CAN": r"dismiss|\bden(?:y|ies|ied)\b"}
UNCLEAR = (
    r"counter-?claim|in part\b|partial|remand|vacat|moot|concurrent|approved for registration|motion|reconsider"
    r"|cancelled under section 8|restricted|will proceed|\bclass(?:es)?\b[^;]*\bonly\b"
    r"|\bnot\s+(?:be\s+)?(?:sustain|affirm|grant|revers|dismiss|den)"
    r"|without prejudice|standing|prosecut|by default|prior use|lack of"  # procedural ends, not a 2(d) finding
)
SECTION_2D = r"2\s?\(d\)|likelihood of confusion"
OTHER_GROUND = (
    r"\d\s?\([a-z]\)|section|ground|claim|dilution|fraud|abandon|descript|disclaim|non-?use|surname|geographic"
    r"|specimen|ownership|priority"
)
WHOLE_CASE = r"\b(?:both|all)\s+(?:grounds|claims)\b"
ANY_OUTCOME = r"affirm|revers|sustain|dismiss|grant|\bden(?:y|ies|ied)\b"
INNER = r"(?:[^()]|\([^()]*\))*"  # text with one level of nested parentheses at most, as in 2(e)(1)


def clean(text: str) -> str:
    """Lowercase, single spaces, known typos fixed."""
    t = re.sub(r"\s+", " ", text or "").strip().lower()
    for bad, good in TYPOS.items():
        t = t.replace(bad, good)
    return t


def outcome(t: str, proceeding: str) -> str | None:
    """YES or NO when the cleaned line holds outcome words of its own proceeding type for one side only."""
    pos = bool(re.search(POSITIVE[proceeding], t))
    neg = bool(re.search(NEGATIVE[proceeding], t))
    foreign = re.sub(rf"{POSITIVE[proceeding]}|{NEGATIVE[proceeding]}", "", t)
    if pos == neg or re.search(ANY_OUTCOME, foreign):
        return None
    return "YES" if pos else "NO"


def tied_to_2d(t: str, proceeding: str, answer: str) -> bool:
    """True when one clause of the cleaned line names Section 2(d) and holds the answer's outcome word."""
    word = POSITIVE[proceeding] if answer == "YES" else NEGATIVE[proceeding]
    return any(re.search(SECTION_2D, c) and re.search(word, c) for c in re.split(r"[;\n]", t))


def label(decision: str, proceeding: str, only_2d: bool = True) -> str | None:
    """YES, NO or None for one decision line of an EXA (ex parte), OPP or CAN proceeding.

    only_2d: Section 2(d) was the only ground. With other grounds the outcome must be tied to 2(d) in one clause,
    since another ground may have carried it; a bare whole-case NO (all claims failed) counts as well.
    """
    if proceeding not in POSITIVE:
        return None
    t = clean(decision)
    if not t or re.search(UNCLEAR, t) or re.search(rf"(?:{SECTION_2D})[^;()]*(?:not reached|withdrawn|waived)", t):
        return None
    reached = re.sub(rf"\({INNER}not reached{INNER}\)|[^;,()]*\bnot reached\b[^;,()]*", " ", t)
    answer = outcome(reached, proceeding)
    if answer is None or only_2d or tied_to_2d(reached, proceeding, answer):
        return answer
    whole_no = answer == "NO" and (not re.search(OTHER_GROUND, reached) or re.search(WHOLE_CASE, reached))
    return answer if whole_no else None
