"""Reads the Board's verdict on the first two DuPont factors from a decision's text, by fixed rules, never by a model.

Factor 1 is the similarity of the marks, factor 2 the relatedness of the goods or services: the two a reader can judge
from the marks and the identifications alone. A verdict is the direction the Board gives a factor: +1 when it weighs
toward a likelihood of confusion, -1 when against, 0 when neutral. Explicit factor-weighing clauses ('the second DuPont
factor weighs against ...', 'the factor regarding the marks ...', or 'this factor' inside that factor's section) take
priority; where a decision does not state a factor weight explicitly, plain judicial holdings ('we find that the marks
are dissimilar', 'we conclude that the goods are related') fill the gap. Statements of the legal test, parties'
arguments and quoted holdings do not count. Precision over coverage: unclear decisions give nothing.
"""

import re

ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
}  # fmt: skip
ORDINAL = r"(?:" + "|".join(ORDINALS) + r")"  # no capture group: re.split would return its text as extra pieces
NAMED = (
    rf"\b{ORDINAL}(?:\s*(?:,|and|or)\s*(?:the\s+)?{ORDINAL})*\s+(?:du ?pont |dupont )?factors?\b"
    r"|\bfirst\s+(?:two|three|four)\s+(?:du ?pont |dupont )?factors?\b"
)
TOPIC_FACTOR = {
    1: re.compile(
        r"\b(?:du ?pont |dupont )?factors?\s+(?:regarding|concerning|of|relating to)\s+"
        r"(?:the\s+)?(?:(?:similarity|dissimilarity|comparison)\s+(?:of\s+|or dissimilarity of\s+)?(?:the\s+)?)?marks?\b"
    ),
    2: re.compile(
        r"\b(?:du ?pont |dupont )?factors?\s+(?:regarding|concerning|of|relating to)\s+"
        r"(?:the\s+)?(?:(?:similarity|dissimilarity|relatedness|comparison)\s+(?:of\s+|or dissimilarity of\s+)?"
        r"(?:the\s+)?)?(?:goods|services)\b"
    ),
}
THIS_FACTOR = re.compile(r"\b(?:this|that|these|both|each of these) (?:du ?pont |dupont )?factors?\b")
PRO, CON = r"(?:opposer|petitioner)", r"(?:applicant|respondent)"
PARTY = r"(?:applicant|opposer|petitioner|respondent|registrant|examining attorney)"
WEIGH = r"(?:weighs?|weighed|weighing|tips?|cuts?)\s+(?:\w+\s+){0,3}"
RESOLVE = r"(?:resolves?|resolved)\s+(?:\w+\s+){0,10}"
FOR = r"(?:in favou?r of|toward|towards)\s+(?:the\s+)?"
IN_FAVOR = r"(?:weighs?|weighed|weighing|tips?|cuts?|is|are|be|resolved?|found)\s+(?:\w+\s+){0,2}in\s+"
# A factor weighed for or against a party: 'weighs against applicant' weighs toward confusion.
SIDE = {
    1: re.compile(
        rf"\bfavou?rs?\s+(?:the\s+)?{PRO}\b|{WEIGH}{FOR}{PRO}\b|{WEIGH}against\s+(?:the\s+)?{CON}\b"
        rf"|{IN_FAVOR}{PRO}['’]s\s+favou?r"
    ),
    -1: re.compile(
        rf"\bfavou?rs?\s+(?:the\s+)?{CON}\b|{WEIGH}{FOR}{CON}\b|{WEIGH}against\s+(?:the\s+)?{PRO}\b"
        rf"|{IN_FAVOR}{CON}['’]s\s+favou?r"
    ),
}
# A factor weighed for or against a finding/conclusion of confusion (YES_OBJ) or of none (NO_OBJ).
TOWARD_V = rf"(?:(?:{WEIGH}|{RESOLVE})(?:in favou?r of|toward|towards)|\b(?:favou?rs?|supports?))\s+(?:a\s+)?"
AGAINST_V = rf"(?:{WEIGH}|{RESOLVE})against\s+(?:a\s+)?"
YES_OBJ = r"(?:(?:finding|conclusion)\s+(?:of\s+|that\s+)?(?:there is\s+)?(?:a\s+)?(?:likel|confusion\s+is\s+likely)|likel|confusion)"
NO_OBJ = (
    r"(?:finding|conclusion)\s+(?:of\s+|that\s+)?(?:there is\s+)?(?:no\s+(?:likelihood|confusion)|confusion\s+(?:is|would be)\s+"
    r"(?:not\s+|un)likely)"
)
FINDING = {
    1: re.compile(rf"{TOWARD_V}{YES_OBJ}|{AGAINST_V}{NO_OBJ}"),
    -1: re.compile(rf"{AGAINST_V}{YES_OBJ}|{TOWARD_V}{NO_OBJ}"),
}
NEUTRAL = re.compile(r"\b(?:is|are|remains?|to be) neutral\b")
ARGUED = (
    r"\b(?:argue[sd]?|contend(?:s|ed)?|assert(?:s|ed)?|maintain(?:s|ed)?|claim(?:s|ed)?|submits?|submitted|urges?|urged)\b"
    rf"|\b{PARTY}['’]s\s+(?:position|contention|argument|conclusory)\b"
    rf"|\b{PARTY}\s+(?:concludes?|concluded)\b"
)
# Statements of the legal test, parties' arguments, conditions, concessions and verdicts the Board negates or doubts.
HEDGE_PAT = (
    rf"\bwhether\b|\bthe test\b|\bmust\b|\bshould\b|\bmay\b|\bmight\b|\bcould\b|\bwould\b|\bif\b|\bunless\b|\beither\b"
    rf"|{ARGUED}|\bcannot\b|\brequired\b|\bnecessary\b|\bneither\b[^.]*\bnor\b|\bnot\s+convinced|\bunpersuad"
    r"|\bnot\s+(?:\w+\s+){0,2}(?:weigh|favou?r|support|tip|cut|persuad|in\s+\w+['’]s\s+favou?r)"
    r"|\b(?:do|does|did)\s+not\s+(?:find|agree)|\bdisagree|\boutweigh|\bthough\b|\balthough\b"
)
HEDGE = re.compile(HEDGE_PAT)
SECTION = {
    1: re.compile(r"(?:similarity|dissimilarity|comparison) (?:of |or dissimilarity of )?(?:the )?marks|\bthe marks\b\W*$"),
    2: re.compile(
        r"(?:similarity|dissimilarity|relatedness|comparison) (?:of |or dissimilarity of )?(?:the )?(?:goods|services)"
        r"|\bthe (?:goods|services)\b\W*$"
    ),
}
# Topics of the later factors (trade channels, purchasers' care, fame, third-party use, actual confusion).
OTHER_FACTOR = re.compile(
    r"sophisticat|impulse|\bcareful(?:ly)?\b|\b(?:degree of|exercises?|exercising|with|due|ordinary) care\b"
    r"|channels? of (?:trade|distribution)|(?:trade|distribution) channels|classes of (?:purchasers|consumers|customers|"
    r"buyers)|conditions (?:of|under which)|\bfame\b|\bfamous\b|\bstrength\b|third[- ]part|actual confusion"
    r"|market interface"
)

# Fallback: direct judicial holdings when a decision does not state an explicit factor-weighing clause.
JUDICIAL_CUE = re.compile(
    r"\b(?:we\s+(?:therefore\s+|thus\s+|accordingly\s+|also\s+|further\s+)?(?:find|conclude|hold|determine)"
    r"|thus|therefore|accordingly|in\s+sum|in\s+summary|in\s+conclusion|conclusion|for\s+these\s+reasons"
    r"|record\s+shows|evidence\s+(?:shows|establishes|demonstrates|does\s+not\s+establish))\b"
)
HOLDING_EXTRA_BLOCK = (
    r"|\b(?:even\s+(?:if|when|though)|despite|assuming|assume|presume|alleged|purported|contended|suggested"
    r"|only\s+if|in\s+some\s+respects|somewhat\s+similar|some\s+similarity|less\s+similar|not\s+identical"
    r"|to\s+the\s+extent|similar\s+only|unrelated\s+to\s+this|different\s+channels|not\s+necessarily"
    r"|need\s+not\s+be\s+(?:identical|similar)|not\s+an\s+indication|does\s+not\s+mean|conclusory)\b"
)
HOLDING_BLOCK = re.compile(HEDGE_PAT + HOLDING_EXTRA_BLOCK)
NO_OUTWEIGH_BLOCK = re.compile(re.sub(r"\|\\boutweigh", "", HEDGE_PAT) + HOLDING_EXTRA_BLOCK)
NEG_EVIDENCE_BLOCK = re.compile(
    r"\b(?:lack\s+of\s+evidence|insufficient\s+evidence|no\s+evidence|has\s+not\s+(?:established|shown|proven|demonstrated)"
    r"|have\s+not\s+(?:established|shown|proven|demonstrated)|failed\s+to\s+(?:establish|show|prove|demonstrate))\b"
)
MARKS_SUBJ = (
    r"\b(?:the\s+|these\s+|both\s+|parties['’]\s+|applicant['’]s\s+and\s+(?:registrant['’]s|opposer['’]s|cited)\s+)"
    r"marks?(?:\s+at\s+issue|\s+used\s+to\s+identify\s+them|\s+in\s+their\s+entireties)?"
)
GOODS_SUBJ = r"\b(?:the\s+|these\s+|parties['’]\s+|respective\s+|identified\s+|applicant['’]s\s+|registrant['’]s\s+|opposer['’]s\s+|cited\s+)(?:goods|services|goods\s+and\s+services|products)"

HOLDING_F1_POS = (
    re.compile(
        rf"{MARKS_SUBJ}\s+(?:are|to\s+be)\s+(?:virtually\s+|essentially\s+|legally\s+|nearly\s+|very\s+|highly\s+|"
        r"quite\s+|closely\s+|confusingly\s+|overall\s+|sufficiently\s+)?(?:identical|similar)\b(?!\s+(?:only|in\s+part))"
    ),
    re.compile(rf"{MARKS_SUBJ}\s+are\s+more\s+similar\s+than\s+(?:dissimilar|different)\b"),
    re.compile(r"\bthe\s+(?:identical|similar)\s+nature\s+of\s+the\s+marks\s+weighs?\s+(?:\w+\s+){0,2}in\s+favou?r\b"),
)
HOLDING_F1_NEG = (
    re.compile(
        rf"{MARKS_SUBJ}\s+(?:are|to\s+be)\s+(?:more\s+(?:dissimilar|different)\s+than\s+similar|"
        r"(?:so\s+|sufficiently\s+|substantially\s+|very\s+|quite\s+|overall\s+|markedly\s+)?"
        r"(?:dissimilar|different|distinguished)|not\s+(?:confusingly\s+)?similar)\b"
    ),
    re.compile(rf"{MARKS_SUBJ}\s+differ\s+more\s+than\s+they\s+are\s+similar\b"),
    re.compile(r"\bdissimilarit(?:y|ies)\s+(?:of|between)\s+the\s+marks\s+(?:is|are)\s+(?:so\s+great|dispositive|sufficient)\b"),
    re.compile(r"\b(?:in\s+view\s+of|because\s+of)\s+the\s+(?:substantial\s+|significant\s+)?dissimilarit(?:y|ies)\s+(?:of|between)\s+the\s+marks\b"),
    re.compile(
        rf"{MARKS_SUBJ}(?:,\s+when\s+considered\s+in\s+their\s+entireties,)?\s+"
        r"(?:convey|create|engender)\s+(?:\w+\s+){0,3}different\s+(?:meanings?|connotations?|commercial\s+impressions?)\b"
    ),
    re.compile(
        r"\b(?:applicant['’]s|respondent['’]s)\s+mark\s+is\s+"
        r"(?:so\s+|sufficiently\s+|substantially\s+|markedly\s+|quite\s+)?(?:different|dissimilar|distinct)\s+from\b"
    ),
    re.compile(r"\bare\s+more\s+(?:dissimilar|different)\s+than\s+similar\b"),
    re.compile(r"\bdifferences?\s+(?:in|between)\s+(?:the\s+|these\s+|parties['’]\s+)?marks?\s+(?:far\s+)?outweigh\b"),
)
HOLDING_F2_POS = (
    re.compile(
        rf"{GOODS_SUBJ}\s+(?:are|to\s+be)\s+(?:legally\s+|in[- ]part\s+|closely\s+|sufficiently\s+|commercially\s+|"
        r"highly\s+)?(?:identical|related|overlapping)\b"
    ),
    re.compile(
        r"\b(?:applicant['’]s|registrant['’]s|opposer['’]s)\s+(?:goods|services)\s+are\s+"
        r"(?:legally\s+|in[- ]part\s+|closely\s+|sufficiently\s+|commercially\s+)?(?:identical|related)\s+to\b"
    ),
    re.compile(
        r"\bthe\s+(?:related|identical|overlapping)\s+nature\s+of\s+the\s+(?:goods|services)"
        r"(?:,\s+[\w\s]{0,40})?\s+weighs?\s+(?:\w+\s+){0,2}in\s+favou?r\b"
    ),
)
HOLDING_F2_NEG = (
    re.compile(rf"{GOODS_SUBJ}\s+(?:are|is|to\s+be)\s+(?:unrelated|not\s+(?:sufficiently\s+|closely\s+|commercially\s+)?related|dissimilar)\b"),
    re.compile(
        r"\b(?:has|have|did|does)\s+not\s+(?:establish|show|prove|demonstrate)(?:ed|n)?\s+"
        r"(?:that\s+(?:[\w'’]+\s+){0,10}(?:goods|services)\s+are\s+(?:closely\s+)?related"
        r"|a\s+relationship\s+between\s+(?:[\w'’]+\s+){0,8}(?:goods|services))\b"
    ),
    re.compile(
        r"\b(?:failed|fails)\s+to\s+(?:establish|show|prove|demonstrate)\s+"
        r"(?:that\s+(?:[\w'’]+\s+){0,10}(?:goods|services)\s+are\s+(?:closely\s+)?related"
        r"|a\s+relationship\s+between\s+(?:[\w'’]+\s+){0,8}(?:goods|services))\b"
    ),
    re.compile(
        r"\b(?:insufficient|lack\s+of)\s+evidence\s+(?:to\s+(?:show|establish|prove|demonstrate|support)\s+)?"
        r"(?:that\s+(?:[\w'’]+\s+){0,10}(?:goods|services)\s+are\s+related"
        r"|(?:of\s+)?a\s+relationship\s+between\s+(?:[\w'’]+\s+){0,8}(?:goods|services))\b"
    ),
    re.compile(
        r"\bevidence(?:\s+of\s+record)?\s+is\s+insufficient\s+to\s+(?:establish|show|prove|demonstrate)\s+"
        r"(?:that\s+(?:[\w'’]+\s+){0,10}(?:goods|services)\s+are\s+(?:closely\s+)?related"
        r"|a\s+relationship\s+between\s+(?:[\w'’]+\s+){0,8}(?:goods|services))\b"
    ),
)

_DISSENT_RE = re.compile(
    r"\bopinion\s+by\b[^.\n]{0,120}\bdissenting\b|\bdissenting\s+opinion\b|\bjudge\s*,?\s+dissenting\s*:",
    re.IGNORECASE,
)
_CONCESSIVE_LEAD_RE = re.compile(
    r"\b(?:although|even\s+though|despite(?:\s+the\s+fact\s+that)?)\b[^,.;]{3,160},\s*"
)
_CONCESSIVE_TAIL_RE = re.compile(r",\s*\b(?:even\s+(?:though|if|when)|although|despite)\b[^.;]{3,160}$")

_NAMED_RE = re.compile(NAMED)
_ORDINAL_RE = re.compile(ORDINAL)
_OR_RE = re.compile(r"\bor\b")
_CONTRAST_RE = re.compile(r"\b(?:unlike|than|except|besides)\s+(?:the\s+)?$")
_ARGUED_RE = re.compile(ARGUED, re.IGNORECASE)
_CLAUSE_PART_RE = re.compile(r";|\bwhile\b|\bwhereas\b")
_CLAUSE_PIECE_RE = re.compile(rf",\s+(?:and\s+)?(?=the\s+{ORDINAL})|\s+and\s+(?=the\s+{ORDINAL})")
_END_ORDINAL_RE = re.compile(rf"\b{ORDINAL}\W*$")


def _parenthetical(match: re.Match) -> str:
    """A citation parenthetical drops out; one that attributes the text to a party ('as applicant argues') stays a hedge."""
    return " argues " if _ARGUED_RE.search(match.group(0)) else " "


def sentences(text: str) -> list[str]:
    """The majority opinion's sentences, lowercased, without dissenting opinions, quotations or citation parentheticals."""
    m = _DISSENT_RE.search(text)
    if m:
        text = text[: m.start()]
    t = re.sub(r"\s+", " ", text)
    t = re.sub(r"“[^”]{0,2000}”|\"[^\"]{0,2000}\"|‘[^’]{0,600}’", " ", t)
    t = re.sub(r"\([^()]{0,600}\)", _parenthetical, t)
    return [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", t) if s.strip()]


def clauses(sentence: str) -> list[tuple[str, bool]]:
    """The sentence cut before each clause that may weigh a different factor, each with whether a hedge before it in the
    same part carries over: in 'if A, the second factor favors opposer' the cut before 'the second' keeps the 'if'.
    """
    out: list[tuple[str, bool]] = []
    for part in _CLAUSE_PART_RE.split(sentence):
        pieces: list[str] = []
        for piece in _CLAUSE_PIECE_RE.split(part):
            if pieces and _END_ORDINAL_RE.search(pieces[-1]):  # 'the first and the second factors'
                pieces[-1] += " and " + piece
            else:
                pieces.append(piece)
        hedged = False
        for piece in pieces:
            if piece.strip():
                out.append((piece, hedged))
                hedged = hedged or bool(HEDGE.search(piece))
    return out


def direction(clause: str) -> int | None:
    """+1, -1 or 0 when the clause plainly weighs a factor, else None (hedged, argued or unclear)."""
    if HEDGE.search(clause):
        return None
    signs = {sign for table in (SIDE, FINDING) for sign, rx in table.items() if rx.search(clause)}
    if len(signs) == 1:
        return signs.pop()
    return 0 if not signs and NEUTRAL.search(clause) else None


def named_factors(clause: str) -> set[int]:
    """Factors a clause names by number ('the first and second DuPont factors', 'first two factors') or by topic."""
    found: set[int] = set()
    for m in _NAMED_RE.finditer(clause):
        g = m.group(0)
        if _OR_RE.search(g) or _CONTRAST_RE.search(clause[: m.start()]):
            continue
        if "first two" in g or "first three" in g or "first four" in g:
            found |= {1, 2}
        else:
            found |= {ORDINALS[w] for w in _ORDINAL_RE.findall(g)}
    for f, rx in TOPIC_FACTOR.items():
        if rx.search(clause):
            found.add(f)
    return found


def _section(head: str, current: set[int]) -> set[int]:
    """The factor section after a sentence that opens with head: a factor 1 or 2 heading, a later factor's topic (no
    section), or the section it was in. A topic mentioned after another counts only when nothing comes before it."""
    starts = {f: m.start() for f, rx in SECTION.items() if (m := rx.search(head))}
    other = OTHER_FACTOR.search(head)
    if other and (not starts or other.start() < min(starts.values())):
        return set()
    return set(starts) or current


def _holding_verdicts(clause: str) -> dict[int, int]:
    """Direct Board holding on factor 1 or 2 when a judicial cue is present and no hedge blocks it."""
    if not JUDICIAL_CUE.search(clause):
        return {}
    cleaned = _CONCESSIVE_TAIL_RE.sub("", _CONCESSIVE_LEAD_RE.sub("", clause))
    out: dict[int, int] = {}
    if not HOLDING_BLOCK.search(cleaned):
        neg_ev = bool(NEG_EVIDENCE_BLOCK.search(cleaned))
        f1_pos = not neg_ev and any(rx.search(cleaned) for rx in HOLDING_F1_POS)
        f1_neg = any(rx.search(cleaned) for rx in HOLDING_F1_NEG)
        if f1_pos and not f1_neg:
            out[1] = 1
        elif f1_neg and not f1_pos:
            out[1] = -1
        f2_pos = not neg_ev and any(rx.search(cleaned) for rx in HOLDING_F2_POS)
        f2_neg = any(rx.search(cleaned) for rx in HOLDING_F2_NEG)
        if f2_pos and not f2_neg:
            out[2] = 1
        elif f2_neg and not f2_pos:
            out[2] = -1
    elif not NO_OUTWEIGH_BLOCK.search(cleaned):
        if any(HOLDING_F1_NEG[i].search(cleaned) for i in (2, 3, 7)):
            out[1] = -1
    return out


def verdicts(text: str) -> dict[int, int]:
    """{factor: direction} for factors 1 and 2, the Board's last plain verdict on each."""
    current: set[int] = set()
    explicit: dict[int, int] = {}
    fallback: dict[int, int] = {}
    for s in sentences(text):
        current = _section(s[:120], current)
        for c, inherited in clauses(s):
            named = named_factors(c)
            current = named or current
            d = None if inherited else direction(c)
            if d is not None:
                this = THIS_FACTOR.search(c) and not OTHER_FACTOR.search(c)
                targets = named or (current if this else set())
                for f in targets & {1, 2}:
                    explicit[f] = d
            if not inherited:
                fallback.update(_holding_verdicts(c))
    return {**fallback, **explicit}
