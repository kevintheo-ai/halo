"""Runs the eval and the LoRA training on one Hugging Face Jobs GPU in the public Halo image (Hopper, 1.3.0).

  export HF_TOKEN=...        # a write token with the Jobs permission, for the bucket and the private adapter
  uv run --no-project --with huggingface_hub==1.33.0 python ttab/hf_jobs.py eval --model google/gemma-4-26B-A4B-it
  uv run ... python ttab/hf_jobs.py train --config ttab/configs/gemma4-26b-a4b-ttab-lora-1gpu.yaml --name g1
  uv run ... python ttab/hf_jobs.py eval --model google/gemma-4-26B-A4B-it --adapter /outputs/ckpt/g1/checkpoint-N \
      --name g1-test
  uv run ... python ttab/hf_jobs.py check --model google/gemma-4-26B-A4B-it --adapter <same> --name g1-general

Each run copies ttab/ (code, configs, data) to its own folder of the private bucket (code/<name>/ttab), so a queued
job never reads another run's files, and the job copies it into the image's /workspace, next to the image's own Halo.
A run name is used once: a job refuses an existing checkpoint or result folder. Checkpoints and results stay in the
bucket; the run's results are also downloaded to --local. A train job scores its last checkpoint on the dev split,
never on the test split. The command exits non-zero when the job does not complete or leaves no result.
"""

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, Volume

sys.path.insert(0, str(Path(__file__).resolve().parent))
from job_lines import check_line, config_model, eval_line, repo_path, run_name, train_line  # noqa: E402

HERE = Path(__file__).resolve().parent
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
OUT = "/outputs"
ENV = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/tmp/hf",  # the job's own disk: models are not kept in the bucket
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HALO_DATA_ROOT": "/tmp",
}


def sync_code(api: HfApi, bucket: str, name: str) -> None:
    """Uploads ttab/ to the run's own code folder in the bucket."""
    api.create_bucket(bucket, private=True, exist_ok=True)
    dest = f"hf://buckets/{bucket}/code/{name}/ttab"
    api.sync_bucket(str(HERE), dest, delete=True, exclude=["**/__pycache__/**"], quiet=True)


def run(api: HfApi, bucket: str, line: str, name: str, a: argparse.Namespace) -> None:
    """Starts the job, waits for it, downloads its run folders to --local and prints the scores; fails loud."""
    script = f"set -o pipefail; cp -r {OUT}/code/{name}/ttab /workspace/ttab && cd /workspace && {line}"
    job = api.run_job(
        image=IMAGE,
        command=["bash", "-lc", script],
        flavor=a.flavor,
        timeout=a.timeout,
        name=f"ttab-{name}",
        env=ENV,
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
        volumes=[Volume(type="bucket", source=bucket, mount_path=OUT)],
    )
    print(f"job {job.id}: {job.url}", flush=True)
    t0 = time.time()
    stage = api.wait_for_job(job.id, poll_interval=30).status.stage
    print(f"job {job.id}: {stage} after {round((time.time() - t0) / 60, 1)} min", flush=True)
    local = Path(a.local) / name
    api.sync_bucket(f"hf://buckets/{bucket}/runs", str(local), include=[f"{name}/**", f"{name}-dev/**"], quiet=True)
    results = sorted(local.glob("**/result.jsonl"))
    for result in results:
        lines = result.read_text().splitlines()
        last = json.loads(lines[-1]) if lines else {}
        for r in last.get("runs", []):
            scores = {k: r["all"][k] for k in ("balanced_accuracy", "mcc", "auroc")}
            print(result.parent.name, "seed", r["seed"], json.dumps(scores))
        if "runs" not in last:
            print(result.parent.name, json.dumps(last))
    if getattr(stage, "value", stage) != "COMPLETED" or not results:  # JobStage is a str enum; str() adds its name
        raise SystemExit(f"job {job.id} ended {stage} with {len(results)} result file(s); logs under {local}")


def main() -> None:
    """Parses eval|check|train, syncs the code into the run's folder and runs the job."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--model", required=True)
    ev.add_argument("--adapter", default="")
    ev.add_argument("--items", default="ttab/data/test.jsonl")
    ev.add_argument("--since", default="")
    ev.add_argument("--name", default="")
    ck = sub.add_parser("check")
    ck.add_argument("--model", required=True)
    ck.add_argument("--adapter", default="")
    ck.add_argument("--name", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--config", required=True)
    tr.add_argument("--name", required=True)
    for p in (ev, ck, tr):
        p.add_argument("--bucket", default=os.environ.get("HALO_TTAB_BUCKET", ""))
        p.add_argument("--flavor", default="h200")
        p.add_argument("--timeout", default="3h")
        p.add_argument("--local", default=os.environ.get("HALO_TTAB_RUNS", "/tmp/halo-ttab-runs"))
    a = ap.parse_args()
    if not a.bucket:
        raise SystemExit("pass --bucket <owner/bucket> or set HALO_TTAB_BUCKET")
    api = HfApi(token=os.environ["HF_TOKEN"])
    if a.cmd == "eval":
        name = run_name(a.name or a.model.split("/")[-1] + ("-" + Path(a.adapter).name if a.adapter else "-base"))
        adapter = shlex.quote(a.adapter) if a.adapter else ""
        line = eval_line(a.model, adapter, repo_path(a.items), a.since, f"{OUT}/runs/{name}")
    elif a.cmd == "check":
        name = run_name(a.name)
        line = check_line(a.model, shlex.quote(a.adapter) if a.adapter else "", f"{OUT}/runs/{name}")
    else:
        name = run_name(a.name)
        if not (HERE / "data" / "sft_train.jsonl").exists():
            raise SystemExit("ttab/data/sft_train.jsonl is missing: run ttab/build_data.py first")
        line = train_line(repo_path(a.config), name, config_model(Path(a.config)), OUT)
    sync_code(api, a.bucket, name)
    run(api, a.bucket, line, name, a)


if __name__ == "__main__":
    main()
