"""The shell lines the GPU jobs run (eval, general check, training) and their argument checks, for any job runner.

hf_jobs.py (Hugging Face Jobs) and modal_jobs.py (Modal) run the same lines in the public Halo image, from
/workspace with ttab/ next to Halo; only the storage root differs. A run name is used once: each line refuses an
existing output folder, so a rerun never mixes its files with an older run's.
"""

import re
import shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TRAIN_SCRIPTS = {
    "sft": "scripts/training/sft.py",
    "smpo": "scripts/training/preference/smpo.py",
    "dpo": "scripts/training/preference/dpo.py",
}


def run_name(value: str) -> str:
    """A run name that is safe in storage paths and shell lines (letters, digits, dot, dash, underscore)."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", value):
        raise SystemExit(f"run name {value!r}: use letters, digits, '.', '-' and '_' only")
    return value


def repo_path(value: str) -> str:
    """A path inside ttab/, given relative or absolute, as the job's /workspace sees it."""
    path = Path(value).resolve()
    if not path.is_relative_to(HERE):
        raise SystemExit(f"{value}: the job only holds files under {HERE}")
    return str(path.relative_to(REPO))


def config_model(config: Path) -> str:
    """The model_name_or_path value of a Halo config, without quotes or a trailing comment."""
    for line in config.read_text(encoding="utf-8").splitlines():
        if line.startswith("model_name_or_path:"):
            return line.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
    raise SystemExit(f"{config}: no model_name_or_path")


def train_script(name_or_path: str) -> str:
    """Resolves a short method name ('sft', 'smpo', 'dpo') or whitelisted script path."""
    if name_or_path in TRAIN_SCRIPTS:
        return TRAIN_SCRIPTS[name_or_path]
    if name_or_path in TRAIN_SCRIPTS.values():
        return name_or_path
    raise SystemExit(f"unsupported training script {name_or_path!r}: choose from {sorted(TRAIN_SCRIPTS)}")


def _guarded(cmd: list[str], adapter: str, out: str) -> str:
    """cmd (+ adapter, a quoted path or shell expression) into a fresh out folder, stdout to result.jsonl."""
    line = shlex.join(cmd) + (f" --adapter {adapter}" if adapter else "")
    return f"test ! -e {out} && mkdir -p {out} && {line} > {out}/result.jsonl 2> {out}/stderr.log"


def eval_flags(value: str) -> list[str]:
    """Safe extra flags for run_eval.py (e.g. '--proceeding --mode=chain')."""
    items = value.split()
    bad = [x for x in items if not re.fullmatch(r"--[a-z_-]+(?:=[A-Za-z0-9._-]+)?", x)]
    if bad:
        raise SystemExit(f"invalid eval flags: {bad}")
    return items


def eval_line(
    model: str, adapter: str, items: str, since: str, out: str, extra: list[str] = (), seeds: tuple[int, ...] = (1, 2, 3)
) -> str:
    """The line that scores model (+ adapter) on items with the given seeds into out."""
    cmd = ["python", "ttab/run_eval.py", "--model", model, "--items", items, "--out", out, *extra]
    cmd += ["--since", since] if since else []
    cmd += [x for s in seeds for x in ("--seed", str(s))]
    return _guarded(cmd, adapter, out)


def check_line(model: str, adapter: str, out: str) -> str:
    """The line that runs the general-skills check (general_check.py) for model (+ adapter) into out."""
    return _guarded(["python", "ttab/general_check.py", "--model", model], adapter, out)


def overrides(value: str) -> list[str]:
    """Halo command-line overrides of scalar config fields, each --key=value (letters, digits, . - _ e +)."""
    items = value.split()
    bad = [x for x in items if not re.fullmatch(r"--[a-z_]+=[A-Za-z0-9._+-]+", x)]
    if bad:
        raise SystemExit(f"overrides must be --key=value: {bad}")
    return items


def train_line(
    config: str,
    name: str,
    model: str,
    root: str,
    extra: list[str] = (),
    valid: str = "ttab/data/dev.jsonl",
    script: str = "sft",
    eval_extra: list[str] = (),
    eval_seeds: tuple[int, ...] = (1, 2, 3),
) -> str:
    """The line that trains config (+ overrides) into root/ckpt/name and scores its last checkpoint on valid."""
    ckpt, log = f"{root}/ckpt/{name}", f"{root}/runs/{name}"
    cmd = ["python", train_script(script), config, *extra, f"--output_dir={ckpt}", "--report_to=none"]
    train = shlex.join(cmd)
    last = f'CKPT="$(ls -d {ckpt}/checkpoint-* | sort -V | tail -1)"'
    dev = eval_line(model, '"$CKPT"', valid, "", f"{root}/runs/{name}-dev", eval_extra, seeds=eval_seeds)
    return f"test ! -e {ckpt} && mkdir -p {log} && {train} > {log}/train.log 2>&1 && {last} && {dev}"
