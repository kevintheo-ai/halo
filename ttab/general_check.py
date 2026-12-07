"""Checks that training kept the model's general skills: a fixed MMLU sample and a fixed GSM8K sample.

  python ttab/general_check.py --model google/gemma-4-26B-A4B-it [--adapter <dir or hub id>]

MMLU (knowledge): the letter A to D with the highest log-probability after the question, as in run_eval.py.
GSM8K (math): a greedy answer of at most --max-new-tokens tokens; the last number in it must equal the reference.
Both read the model's own chat template with thinking off. The items are drawn once with a fixed seed from the public
test splits, so the base model and the adapter answer the same ones. The last stdout line is one JSON object.
"""

import argparse
import json
import random
import re
import time

import torch
from datasets import load_dataset

from run_eval import answer_logprobs, load_model, render

LETTERS = ("A", "B", "C", "D")


def sample(rows, n: int, seed: int = 0) -> list[dict]:
    """n rows drawn without replacement with a fixed seed (all rows when n is larger)."""
    rows = list(rows)
    return random.Random(seed).sample(rows, min(n, len(rows)))


def mmlu_chat(row: dict) -> list[dict]:
    """One MMLU question with its four choices, asking for the letter only."""
    choices = "\n".join(f"{x}. {c}" for x, c in zip(LETTERS, row["choices"], strict=True))
    text = f"{row['question']}\n\n{choices}\n\nAnswer with the letter of the correct choice only."
    return [{"role": "user", "content": text}]


def last_number(text: str) -> str | None:
    """The last number in a text, without thousands separators or a trailing period."""
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return found[-1].replace(",", "").rstrip(".") if found else None


@torch.no_grad()
def gsm8k_answers(tok, model, rows: list[dict], max_new_tokens: int) -> list[str]:
    """Greedy answers to GSM8K questions, one at a time (no padding effects)."""
    out = []
    for row in rows:
        chat = [{"role": "user", "content": row["question"] + "\n\nGive the final answer as a number at the end."}]
        ids = tok(render(tok, chat), add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        gen = model.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False)
        out.append(tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True))
    return out


def main() -> None:
    """Loads the samples and the model, scores both checks, prints the JSON result line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--mmlu", type=int, default=300, help="MMLU questions (cais/mmlu, all, test)")
    ap.add_argument("--gsm8k", type=int, default=100, help="GSM8K questions (openai/gsm8k, main, test)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--trust-remote-code", action="store_true")
    a = ap.parse_args()
    mmlu = sample(load_dataset("cais/mmlu", "all", split="test"), a.mmlu)
    gsm = sample(load_dataset("openai/gsm8k", "main", split="test"), a.gsm8k)
    tok, model = load_model(a.model, a.adapter, a.trust_remote_code)
    t0 = time.time()
    scores = answer_logprobs(tok, model, [render(tok, mmlu_chat(r)) for r in mmlu], LETTERS, a.batch)
    mmlu_right = sum(max(range(4), key=lambda i, s=s: s[i]) == r["answer"] for r, s in zip(mmlu, scores, strict=True))
    answers = gsm8k_answers(tok, model, gsm, a.max_new_tokens)
    gold = [r["answer"].split("####")[-1].strip().replace(",", "") for r in gsm]
    gsm_right = sum(last_number(x) == g for x, g in zip(answers, gold, strict=True))
    line = {
        "model": a.model,
        "adapter": a.adapter,
        "mmlu": {"items": len(mmlu), "accuracy": round(mmlu_right / len(mmlu), 4)},
        "gsm8k": {"items": len(gsm), "accuracy": round(gsm_right / len(gsm), 4)},
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(line))


if __name__ == "__main__":
    main()
