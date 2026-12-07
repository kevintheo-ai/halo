"""Writes gemma4-thinking-off-sft.jinja: Gemma 4's hub chat template with one change for SFT rows.

The hub template's thinking-off generation prompt opens the model turn with an empty, closed thought channel
("<|channel>thought\\n<channel|>"), but renders a stored final model turn without it. Trained on the hub template, the
model would learn replies in a context it never sees at inference. The patched template renders the final model turn
exactly like the generation prompt; earlier turns and the generation prompt stay as they are. Checks both and exits
non-zero on a mismatch.  python ttab/configs/make_gemma4_template.py
"""

import sys
from pathlib import Path

from transformers import AutoTokenizer

MODEL = "google/gemma-4-26B-A4B-it"
OUT = Path(__file__).resolve().parent / "gemma4-thinking-off-sft.jinja"
ANCHOR = r"""    {%- if thinking_text and thinking_gate -%}
        {{- '<|channel>thought\n' + thinking_text + '\n<channel|>' -}}
    {%- endif -%}"""
ADDED = r"""
    {#- a final model turn without reasoning opens like the thinking-off generation prompt -#}
    {%- if role == 'model' and not thinking_text and not enable_thinking and loop.index0 > ns_turn.last_user_idx -%}
        {{- '<|channel>thought\n<channel|>' -}}
    {%- endif -%}"""


def main() -> None:
    """Builds the template from the hub's, proves the final turn matches the generation prompt, writes it."""
    tok = AutoTokenizer.from_pretrained(MODEL)
    src = tok.chat_template
    if src.count(ANCHOR) != 1:
        sys.exit("the hub template changed: anchor not found exactly once")
    patched = src.replace(ANCHOR, ANCHOR + ADDED)
    conv = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    gen = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    row = tok.apply_chat_template(
        [*conv, {"role": "assistant", "content": "REPLY"}], tokenize=False, chat_template=patched
    )
    if row != gen + "REPLY<turn|>\n":
        sys.exit(f"final turn differs from the generation prompt: {row!r}")
    hist = [
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"},
    ]
    if tok.apply_chat_template(hist, tokenize=False, chat_template=patched) != tok.apply_chat_template(
        hist, tokenize=False
    ):
        sys.exit("earlier turns changed")
    OUT.write_text(patched, encoding="utf-8")
    print(f"wrote {OUT.name}: final turn == generation prompt + reply")  # noqa: T201


if __name__ == "__main__":
    main()
