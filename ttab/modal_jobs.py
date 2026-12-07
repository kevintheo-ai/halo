"""Runs the eval, the general check and the LoRA training on one Modal H200 in the public Halo image (Hopper, 1.3.0).

  M="modal run ttab/modal_jobs.py"
  $M::evaluate --model google/gemma-4-26B-A4B-it --name gemma4-base [--eval-extra "--proceeding --mode=blend"]
  $M::train --config ttab/configs/...yaml --name g1 [--script smpo] [--extra "--beta=9.0"] [--eval-extra "--mode=blend"]
  $M::check --model google/gemma-4-26B-A4B-it --adapter /mnt/halo/ckpt/g1/checkpoint-N --name g1-general

Each run mounts the current ttab/ at the image's /workspace/ttab, next to the image's own Halo, and runs the same
lines as hf_jobs.py (job_lines.py). Models are cached on a Modal volume, which also keeps checkpoints
and results; the run's result files come back to HALO_TTAB_RUNS (default /tmp/halo-ttab-runs). Exits non-zero when the job fails or leaves no result.
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), "/workspace/ttab"]  # job_lines.py: next to this file locally, mounted in the container
from job_lines import (  # noqa: E402
    check_line,
    config_model,
    eval_flags,
    eval_line,
    overrides,
    repo_path,
    run_name,
    train_line,
)

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ROOT = "/mnt/halo"
LOCAL = Path(os.environ.get("HALO_TTAB_RUNS", "/tmp/halo-ttab-runs"))

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    # These pins matter only on Modal's legacy image builder (human-docs/modal.md).
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{ROOT}/hf",  # on the volume: a model is downloaded once
            "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
            "TMPDIR": f"{ROOT}/tmp",
            "HALO_DATA_ROOT": ROOT,
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    .add_local_dir(HERE, "/workspace/ttab", ignore=["**/__pycache__/**", "**/.ruff_cache/**"])
)
volume = modal.Volume.from_name("halo-ttab", create_if_missing=True, version=2)
app = modal.App("halo-ttab", image=image)


@app.function(gpu="H200", volumes={ROOT: volume}, timeout=6 * 3600)
def run_line(line: str, name: str) -> tuple[int, dict]:
    """Runs one job line from /workspace; returns its exit code and the run's result files (logs cut to 20 kB)."""
    for sub in ("hf/datasets", "tmp", "ckpt", "runs"):
        Path(ROOT, sub).mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(["bash", "-lc", f"set -o pipefail; cd /workspace && {line}"], check=False).returncode
    volume.commit()
    runs, files = Path(ROOT, "runs"), {}
    for folder in (runs / name, runs / f"{name}-dev"):
        for path in sorted(folder.glob("*")) if folder.is_dir() else []:
            text = path.read_text(encoding="utf-8", errors="replace")
            files[str(path.relative_to(runs))] = text if path.suffix == ".jsonl" else text[-20000:]
    return rc, files


def finish(name: str, rc: int, files: dict) -> None:
    """Writes the run's files under LOCAL, prints the scores and fails when the job failed or left no result."""
    for rel, text in files.items():
        (LOCAL / rel).parent.mkdir(parents=True, exist_ok=True)
        (LOCAL / rel).write_text(text, encoding="utf-8")
    results = [rel for rel in files if rel.endswith("/result.jsonl")]
    for rel in results:
        lines = files[rel].splitlines()
        last = json.loads(lines[-1]) if lines else {}
        for r in last.get("runs", []):
            scores = {k: r["all"][k] for k in ("balanced_accuracy", "mcc", "auroc", "brier", "ece")}
            print(rel, "seed", r["seed"], json.dumps(scores))
        if "runs" not in last:
            print(rel, json.dumps(last))
    if rc or not results:
        raise SystemExit(f"run {name}: exit {rc}, {len(results)} result file(s); logs under {LOCAL / name}")


@app.local_entrypoint()
def evaluate(
    model: str,
    adapter: str = "",
    items: str = "ttab/data/test.jsonl",
    since: str = "",
    name: str = "",
    eval_extra: str = "",
    eval_seeds: str = "1,2,3",
):
    """Scores model (+ adapter) on items."""
    name = run_name(name or model.split("/")[-1] + ("-" + Path(adapter).name if adapter else "-base"))
    seeds = tuple(int(x) for x in eval_seeds.split(",") if x.strip())
    line = eval_line(
        model,
        shlex.quote(adapter) if adapter else "",
        repo_path(items),
        since,
        f"{ROOT}/runs/{name}",
        eval_flags(eval_extra),
        seeds=seeds,
    )
    finish(name, *run_line.remote(line, name))


@app.local_entrypoint()
def check(model: str, name: str, adapter: str = ""):
    """Runs the general-skills check for model (+ adapter)."""
    name = run_name(name)
    finish(
        name, *run_line.remote(check_line(model, shlex.quote(adapter) if adapter else "", f"{ROOT}/runs/{name}"), name)
    )


@app.local_entrypoint()
def train(
    config: str,
    name: str,
    extra: str = "",
    valid: str = "ttab/data/dev.jsonl",
    script: str = "sft",
    eval_extra: str = "",
    eval_seeds: str = "1,2,3",
):
    """Trains config (+ extra overrides) with script ('sft'|'smpo'|'dpo') and scores its last checkpoint on valid."""
    name = run_name(name)
    if not (HERE / "data" / "sft_train.jsonl").exists():
        raise SystemExit("ttab/data/sft_train.jsonl is missing: run ttab/build_data.py first")
    seeds = tuple(int(x) for x in eval_seeds.split(",") if x.strip())
    line = train_line(
        repo_path(config),
        name,
        config_model(Path(config)),
        ROOT,
        overrides(extra),
        repo_path(valid),
        script=script,
        eval_extra=eval_flags(eval_extra),
        eval_seeds=seeds,
    )
    finish(name, *run_line.remote(line, name))
