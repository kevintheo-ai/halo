"""The questions the model answers, shared by the training rows and the eval so both read the same text.

QUESTION asks the Section 2(d) confusion verdict directly. FACTOR_QUESTIONS ask the Board's verdicts on DuPont
factor 1 (similarity of the marks) and factor 2 (relatedness of the goods). The chain builders form a 3-turn
Factor 1 -> Factor 2 -> Confusion dialogue for structured training and exact deterministic marginalization.
"""

PROCEEDINGS = {
    "EXA": "Ex parte appeal (reviewing a USPTO examining attorney's Section 2(d) refusal)",
    "OPP": "Opposition (inter partes challenge by an opposer to a published trademark application)",
    "CAN": "Cancellation (inter partes petition to cancel an existing trademark registration)",
}
MARKS = (
    "Mark A (the application or registration under review):\n{mark_a}\n\n"
    "Mark B (the earlier registration or rights it is compared with):\n{mark_b}\n\n"
)
QUESTION = (
    "Under U.S. trademark law (Lanham Act Section 2(d)), is there a likelihood of confusion between these two marks "
    "for the goods and services listed?\n\n{context}" + MARKS + "Answer with one word: YES or NO."
)
FACTOR_QUESTIONS = {
    1: "Under U.S. trademark law, are these two marks similar in appearance, sound, connotation and commercial "
    "impression, as the first DuPont factor asks?\n\n{context}" + MARKS + "Answer with one word: YES or NO.",
    2: "Under U.S. trademark law, are the goods and services of these two marks related, as the second DuPont factor "
    "asks?\n\n{context}" + MARKS + "Answer with one word: YES or NO.",
}
CHAIN_TURN2 = (
    "Next, under the second DuPont factor, are the goods and services of these two marks related? "
    "Answer with one word: YES or NO."
)
CHAIN_TURN3 = (
    "Weighing these factors together under Lanham Act Section 2(d), is there a likelihood of confusion between "
    "these two marks for the goods and services listed? Answer with one word: YES or NO."
)


def _context(item: dict, with_proceeding: bool) -> str:
    """Optional pre-decision proceeding context line; empty when with_proceeding is False."""
    if not with_proceeding:
        return ""
    desc = PROCEEDINGS.get(item.get("proceeding", ""), item.get("proceeding", ""))
    return f"Proceeding: {desc}\n\n" if desc else ""


def user_text(item: dict, *, with_proceeding: bool = False) -> str:
    """The user turn for one item: both marks with their goods and services, never the outcome."""
    return QUESTION.format(
        context=_context(item, with_proceeding), mark_a=item["mark_a"], mark_b=item["mark_b"]
    )


def messages(item: dict, with_answer: bool, *, with_proceeding: bool = False) -> list[dict]:
    """The chat of one item; with_answer adds the Board's outcome as the assistant turn (a training row)."""
    chat = [{"role": "user", "content": user_text(item, with_proceeding=with_proceeding)}]
    return chat + [{"role": "assistant", "content": item["label"]}] if with_answer else chat


def factor_user_text(item: dict, factor: int, *, with_proceeding: bool = False) -> str:
    """The user turn asking the Board's verdict on DuPont factor 1 or 2."""
    return FACTOR_QUESTIONS[factor].format(
        context=_context(item, with_proceeding), mark_a=item["mark_a"], mark_b=item["mark_b"]
    )


def factor_messages(item: dict, factor: int, verdict: int, *, with_proceeding: bool = False) -> list[dict]:
    """A training row for one factor question: YES when the Board weighed the factor toward confusion, else NO."""
    text = factor_user_text(item, factor, with_proceeding=with_proceeding)
    return [{"role": "user", "content": text}, {"role": "assistant", "content": "YES" if verdict > 0 else "NO"}]


def chain_turn1_prompt(item: dict, *, with_proceeding: bool = False) -> list[dict]:
    """Turn 1 prompt of the 3-turn DuPont chain (Factor 1: similarity of the marks)."""
    return [{"role": "user", "content": factor_user_text(item, 1, with_proceeding=with_proceeding)}]


def chain_turn2_prompt(item: dict, f1_answer: str, *, with_proceeding: bool = False) -> list[dict]:
    """Turn 2 prompt conditioned on the Factor 1 answer (Factor 2: relatedness of the goods)."""
    return [
        *chain_turn1_prompt(item, with_proceeding=with_proceeding),
        {"role": "assistant", "content": f1_answer},
        {"role": "user", "content": CHAIN_TURN2},
    ]


def chain_turn3_prompt(
    item: dict, f1_answer: str, f2_answer: str, *, with_proceeding: bool = False
) -> list[dict]:
    """Turn 3 prompt conditioned on Factor 1 and Factor 2 answers (final Section 2(d) verdict)."""
    return [
        *chain_turn2_prompt(item, f1_answer, with_proceeding=with_proceeding),
        {"role": "assistant", "content": f2_answer},
        {"role": "user", "content": CHAIN_TURN3},
    ]


def preference_row(prompt: list[dict], answer: str) -> dict:
    """One SMPO/DPO preference pair contrasting the gold YES/NO answer against its opposite."""
    other = "NO" if answer == "YES" else "YES"
    return {
        "prompt": prompt,
        "chosen": [{"role": "assistant", "content": answer}],
        "rejected": [{"role": "assistant", "content": other}],
    }
