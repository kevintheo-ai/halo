"""Reads whether a decision finds no likelihood of confusion, by fixed phrase rules, never by a model.

A NO label must mean the Board found the marks not confusingly similar. An opposition or petition can also fail on
priority, entitlement, a time bar or a missing pleading, with confusion never decided; this check tells those apart
from the decision text (decision_text.py). It reads the second half of the text, where the Board weighs and
concludes, with quotations and parentheticals removed, so a holding quoted from a cited case does not count.
"""

import re

TAIL = 0.5  # the share of the text, from the end, that holds the analysis and the conclusion
NOT_OBJECT = r"(?:(?!priority|standing|entitlement|prior use|ownership|prevail|fraud|dilution)[^.;])"
NO_CONFUSION = [
    r"no likelihood of confusion",
    r"(?:not |un)likely to cause (?:\w+ )?confusion",
    r"confusion (?:is |was |would be )?(?:not likely|unlikely)",
    r"rendering confusion[^.;]{0,60}\bunlikely",
    r"no confusion (?:is|was|would be) likely",
    r"too (?:great|different|dissimilar)\w*[^.;]{0,60}for confusion to be likely",
    rf"(?:fail(?:ed|s)? to|has not|have not|did not|does not)\s+(?:prove|establish|show|demonstrate)\w*{NOT_OBJECT}{{0,80}}"
    r"likelihood of confusion",
    r"(?:fail(?:ed|s)? to|has not|have not|did not)\s+(?:carr|meet|satisf)\w*[^.;]{0,30}burden[^;]{0,150}?confusion"
    r"[^;]{0,250}?\b(?:is|was|would be) likely",
    r"(?:has not|have not|did not|failed to|fails to)\s+(?:prove|establish|show|demonstrate)\w*[^;]{0,60}?that confusion"
    r"[^;]{0,250}?\b(?:is|was|would be) likely",
]


def analysis(text: str) -> str:
    """The second half of a decision, lowercased, without quotations or parentheticals, whitespace collapsed."""
    t = re.sub(r"\s+", " ", text)
    t = t[-max(1, int(len(t) * TAIL)) :]
    t = re.sub(r"“[^”]{0,2000}”|\"[^\"]{0,2000}\"", " ", t)  # quotations, mostly holdings of cited cases
    t = re.sub(r"\([^()]{0,600}\)", " ", t)  # parentheticals of citations
    return t.lower()


def no_confusion_found(text: str) -> bool:
    """True when the decision itself concludes that confusion between the marks is not likely."""
    tail = analysis(text)
    return any(re.search(p, tail) for p in NO_CONFUSION)
