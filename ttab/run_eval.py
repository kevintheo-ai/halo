"""Scores a model on the trademark-confusion test: the one eval command of this submission.

  python ttab/run_eval.py --model google/gemma-4-26B-A4B-it --seed 1 --seed 2 --seed 3
  python ttab/run_eval.py --model google/gemma-4-26B-A4B-it --adapter <dir or hub id> --seed 1 --seed 2 --seed 3

No generation and no sampling: for each item the model reads the question in its own chat template (thinking off)
and the score is its probability of answering YES against NO, P(YES) / (P(YES) + P(NO)), from forward passes.
Modes:
  direct (default): one forward pass per answer on the direct Section 2(d) question.
  chain: exact deterministic marginalization over DuPont Factor 1 (marks) and Factor 2 (goods):
         P(YES|x) = sum_{f1,f2 in {YES,NO}} P(f1|x) * P(f2|x,f1) * P(YES|x,f1,f2).
  blend: equal log-odds blend of direct and chain scores from the same model.
The last stdout line is one JSON object; --out also keeps every item's score.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, set_seed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa: E402
from prompt import chain_turn1_prompt, chain_turn2_prompt, chain_turn3_prompt, messages  # noqa: E402

MARKER = "⁣ANSWER⁣"  # a string no template or item contains, to find where the answer starts


def load_items(path: Path, since: str) -> list[dict]:
    """The items of a JSONL file decided on or after since (ISO date; empty keeps all); raises on an empty set."""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["date"] >= since] if since else rows
    if not rows:
        raise SystemExit(f"{path}: no items on or after {since!r}")
    return rows


def load_model(model_id: str, adapter: str, trust_remote_code: bool) -> tuple:
    """(tokenizer, model) in bf16 on the available GPUs, with the LoRA adapter applied when one is given."""
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    kw = {"dtype": torch.bfloat16, "device_map": "auto", "trust_remote_code": trust_remote_code}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    except ValueError:  # a multimodal release (Gemma 4) has no causal-LM class of its own; its text path is the same
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    if adapter:
        from peft import PeftModel  # noqa: PLC0415 - only needed with an adapter

        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()


def render(tok, chat: list[dict]) -> str:
    """The chat's prompt up to where the model's answer text begins, as its chat template writes it (thinking off)."""
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(
        chat + [{"role": "assistant", "content": MARKER}], tokenize=False, enable_thinking=False
    )
    if full.startswith(prompt) and MARKER in full:
        return full[: full.index(MARKER)]
    return prompt


def answer_ids(tok, prompt: str, answer: str) -> tuple[list[int], int]:
    """(token ids of prompt + answer, index of the first answer token), tokenized as one text like a training row."""
    enc = tok(prompt + answer, add_special_tokens=False, return_offsets_mapping=True)
    starts = [s for s, _ in enc["offset_mapping"]]
    first = next((i for i, s in enumerate(starts) if s >= len(prompt)), None)
    if first is None or enc["input_ids"][:first] != tok(prompt, add_special_tokens=False)["input_ids"]:
        raise ValueError(f"the answer {answer!r} changes how the prompt's last characters tokenize")
    return enc["input_ids"], first


@torch.no_grad()
def answer_logprobs(tok, model, prompts: list[str], answers: tuple[str, ...], batch: int) -> list[list[float]]:
    """Per prompt, the summed log-probability of each answer's tokens right after it (one forward pass per answer)."""
    seqs = [answer_ids(tok, prompt, a) for prompt in prompts for a in answers]
    logp = [0.0] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for k in range(0, len(order), batch):
        idx = order[k : k + batch]
        width = max(len(seqs[i][0]) for i in idx)
        ids = torch.tensor([seqs[i][0] + [pad] * (width - len(seqs[i][0])) for i in idx], device=model.device)
        mask = torch.tensor(
            [[1] * len(seqs[i][0]) + [0] * (width - len(seqs[i][0])) for i in idx], device=model.device
        )
        logits = model(input_ids=ids, attention_mask=mask).logits
        for row, i in enumerate(idx):
            tokens, first = seqs[i]
            step = logits[row, first - 1 : len(tokens) - 1].float().log_softmax(-1)  # the answer positions only
            target = torch.tensor(tokens[first:], device=step.device)
            logp[i] = step.gather(-1, target[:, None]).sum().item()
    n = len(answers)
    return [logp[j * n : (j + 1) * n] for j in range(len(prompts))]


def _sigmoid_from_pair(yes: float, no: float) -> float:
    return 0.5 * (1 + math.tanh((yes - no) / 2))


def _score_chats(tok, model, chats: list[list[dict]], batch: int) -> list[float]:
    prompts = [render(tok, c) for c in chats]
    return [_sigmoid_from_pair(y, n) for y, n in answer_logprobs(tok, model, prompts, ("YES", "NO"), batch)]


def p_yes(tok, model, items: list[dict], batch: int, *, with_proceeding: bool = False) -> list[float]:
    """Direct P(YES) / (P(YES) + P(NO)) per item."""
    return _score_chats(tok, model, [messages(item, with_answer=False, with_proceeding=with_proceeding) for item in items], batch)


def p_yes_chain(
    tok, model, items: list[dict], batch: int, *, with_proceeding: bool = False
) -> tuple[list[float], list[float], list[float]]:
    """Exact 4-path DuPont marginalization: returns (p_confusion, p_f1, p_f2_marginal) per item."""
    p1 = _score_chats(tok, model, [chain_turn1_prompt(r, with_proceeding=with_proceeding) for r in items], batch)
    p2_y = _score_chats(tok, model, [chain_turn2_prompt(r, "YES", with_proceeding=with_proceeding) for r in items], batch)
    p2_n = _score_chats(tok, model, [chain_turn2_prompt(r, "NO", with_proceeding=with_proceeding) for r in items], batch)
    p3 = {
        (a, b): _score_chats(
            tok, model, [chain_turn3_prompt(r, a, b, with_proceeding=with_proceeding) for r in items], batch
        )
        for a in ("YES", "NO")
        for b in ("YES", "NO")
    }
    p_conf, p_f2 = [], []
    for i in range(len(items)):
        w1 = {"YES": p1[i], "NO": 1.0 - p1[i]}
        w2 = {
            ("YES", "YES"): p2_y[i],
            ("YES", "NO"): 1.0 - p2_y[i],
            ("NO", "YES"): p2_n[i],
            ("NO", "NO"): 1.0 - p2_n[i],
        }
        p_f2.append(w1["YES"] * p2_y[i] + w1["NO"] * p2_n[i])
        p_conf.append(
            sum(w1[a] * w2[(a, b)] * p3[(a, b)][i] for a in ("YES", "NO") for b in ("YES", "NO"))
        )
    return p_conf, p1, p_f2


def _blend_probs(a: list[float], b: list[float]) -> list[float]:
    """Equal log-odds average of two probability vectors."""
    out = []
    for pa, pb in zip(a, b, strict=True):
        la = math.log(min(max(pa, 1e-7), 1 - 1e-7) / (1 - min(max(pa, 1e-7), 1 - 1e-7)))
        lb = math.log(min(max(pb, 1e-7), 1 - 1e-7) / (1 - min(max(pb, 1e-7), 1 - 1e-7)))
        out.append(0.5 * (1 + math.tanh((la + lb) / 4)))
    return out


def result(items: list[dict], scores: list[float]) -> dict:
    """Metrics over all items and per proceeding type (EXA ex parte, OPP opposition, CAN cancellation)."""
    out = {"all": metrics.score([r["label"] for r in items], scores)}
    for kind in sorted({r["proceeding"] for r in items}):
        sel = [(r["label"], s) for r, s in zip(items, scores, strict=True) if r["proceeding"] == kind]
        out[kind] = metrics.score([g for g, _ in sel], [s for _, s in sel])
    return out


def options(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Hub id or local path of the base model")
    ap.add_argument("--adapter", default="", help="LoRA adapter (Hub id or directory) on top of --model")
    ap.add_argument("--items", type=Path, default=HERE / "data" / "test.jsonl")
    ap.add_argument("--since", default="", help="score only items decided on or after this ISO date")
    ap.add_argument("--seed", type=int, action="append", help="repeat with this seed (default 1)")
    ap.add_argument("--batch", type=int, default=16, help="sequences per forward pass")
    ap.add_argument("--mode", choices=("direct", "chain", "blend"), default="direct")
    ap.add_argument("--proceeding", action="store_true", help="include the pre-decision proceeding type in prompts")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--out", type=Path, help="directory for the per-item scores of each seed")
    return ap.parse_args(argv)


def main() -> None:
    """Loads the items and the model once, scores every seed, prints the JSON result line."""
    a = options()
    if a.batch < 1:
        raise SystemExit("--batch must be at least 1")
    items = load_items(a.items, a.since)
    tok, model = load_model(a.model, a.adapter, a.trust_remote_code)
    runs = []
    for seed in a.seed or [1]:
        set_seed(seed)
        t0 = time.time()
        extras: dict[str, list[float]] = {}
        if a.mode == "direct":
            scores = p_yes(tok, model, items, a.batch, with_proceeding=a.proceeding)
        elif a.mode == "chain":
            scores, p1, p2 = p_yes_chain(tok, model, items, a.batch, with_proceeding=a.proceeding)
            extras = {"p_f1": p1, "p_f2": p2}
        else:
            p_dir = p_yes(tok, model, items, a.batch, with_proceeding=a.proceeding)
            p_ch, p1, p2 = p_yes_chain(tok, model, items, a.batch, with_proceeding=a.proceeding)
            scores = _blend_probs(p_dir, p_ch)
            extras = {"p_direct": p_dir, "p_chain": p_ch, "p_f1": p1, "p_f2": p2}
        runs.append({"seed": seed, "seconds": round(time.time() - t0, 1), **result(items, scores)})
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            rows = [
                {"id": r["id"], "label": r["label"], "p_yes": s, **{k: v[i] for k, v in extras.items()}}
                for i, (r, s) in enumerate(zip(items, scores, strict=True))
            ]
            (a.out / f"scores-seed{seed}.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8"
            )
    line = {
        "model": a.model,
        "adapter": a.adapter,
        "items": str(a.items),
        "since": a.since,
        "mode": a.mode,
        "proceeding": a.proceeding,
        "runs": runs,
    }
    print(json.dumps(line))


if __name__ == "__main__":
    main()
