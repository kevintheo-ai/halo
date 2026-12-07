"""Unit tests for prompt builders, preference pairs, chain marginalization math and Q-balanced corpus."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_data  # noqa: E402
import prompt  # noqa: E402

SAMPLE = {
    "id": "1-1",
    "date": "2020-01-01",
    "proceeding": "OPP",
    "mark_a": "ACME [widgets]",
    "mark_b": "AKME [widgets]",
    "label": "NO",
    "document": "",
}


def test_prompts_and_pairs() -> None:
    plain_q = prompt.user_text(SAMPLE, with_proceeding=False)
    proc_q = prompt.user_text(SAMPLE, with_proceeding=True)
    assert "Proceeding:" not in plain_q
    assert "Proceeding: Opposition" in proc_q
    assert plain_q.endswith("Answer with one word: YES or NO.")

    t1 = prompt.chain_turn1_prompt(SAMPLE, with_proceeding=True)
    t2 = prompt.chain_turn2_prompt(SAMPLE, "YES", with_proceeding=True)
    t3 = prompt.chain_turn3_prompt(SAMPLE, "YES", "NO", with_proceeding=True)
    assert len(t1) == 1 and len(t2) == 3 and len(t3) == 5
    assert t2[1] == {"role": "assistant", "content": "YES"}
    assert t3[3] == {"role": "assistant", "content": "NO"}

    pair = prompt.preference_row(t3, "NO")
    assert pair["chosen"] == [{"role": "assistant", "content": "NO"}]
    assert pair["rejected"] == [{"role": "assistant", "content": "YES"}]


def test_q_balanced_corpus() -> None:
    items = [
        {**SAMPLE, "id": "y1", "label": "YES"},
        {**SAMPLE, "id": "y2", "label": "YES"},
        {**SAMPLE, "id": "n1", "label": "NO"},
    ]
    verdicts = {"y1": {1: 1, 2: 1}, "n1": {1: -1, 2: 1}}
    rows, counts = build_data.q_balanced_corpus(items, verdicts, with_proceeding=True, include_factors=True, preference=True)
    # k = round(2 / 1) = 2 -> NO decision weighted 2x across direct, f1, chain_f2, chain_final
    assert counts["direct_YES"] == 2 and counts["direct_NO"] == 2
    assert counts["f1_YES"] == 1 and counts["f1_NO"] == 2
    assert counts["chain_f2_YES"] == 3
    assert counts["chain_final_YES"] == 1 and counts["chain_final_NO"] == 2
    assert len(rows) == sum(counts.values())
    assert all(set(r.keys()) == {"prompt", "chosen", "rejected"} for r in rows)


if __name__ == "__main__":
    test_prompts_and_pairs()
    test_q_balanced_corpus()
    print("ok: prompt and Q-balanced corpus")
