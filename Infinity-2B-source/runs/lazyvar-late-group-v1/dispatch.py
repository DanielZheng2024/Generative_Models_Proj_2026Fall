"""Use an idle GPU while reserving the existing GenEval scheduler's slots."""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
FULL = HERE.parent / "geneval-full-v1"
SPEC = importlib.util.spec_from_file_location("geneval_schedule", FULL / "schedule.py")
scheduler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scheduler)


def write_status(state, **fields):
    staged = HERE / "status.part"
    staged.write_text(json.dumps(dict(state=state, **fields), indent=2) + "\n")
    staged.replace(HERE / "status.json")


def spare_gpu():
    full = json.loads((FULL / "status.json").read_text())
    reserved = max(0, 4 - len(full["active"])) if full["state"] not in {"complete", "failed"} else 0
    free = [gpu for gpu in scheduler.idle_devices() if gpu not in full["active"]]
    # The full run takes lowest-index idle GPUs first.
    return free[-1] if len(free) > reserved else None


def run(stage, script, output):
    if (HERE / output).is_file():
        return
    write_status("waiting_for_spare_gpu", phase=stage)
    while True:
        try:
            gpu = spare_gpu()
        except (OSError, ValueError, subprocess.SubprocessError):
            gpu = None
        if gpu is None:
            time.sleep(15)
            continue
        write_status("running", phase=stage, gpu=gpu)
        with (HERE / f"{stage}.log").open("w") as log:
            code = subprocess.call(["bash", script], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
        if code == 0 and (HERE / output).is_file():
            return
        if code != 67:
            write_status("failed", phase=stage, gpu=gpu, exit_code=code)
            raise SystemExit(code or 1)
        write_status("waiting_for_spare_gpu", phase=stage)


if __name__ == "__main__":
    run("generation", "launch.sh", "generation.json")
    run("scoring", "launch_scoring.sh", "detections.jsonl")
    gen = json.loads((HERE / "generation.json").read_text())
    det = [json.loads(s) for s in (HERE / "detections.jsonl").read_text().splitlines()]
    assert len(gen["rows"]) == len(det) == 72
    assert {r["filename"] for r in gen["rows"]} == {r["filename"] for r in det}
    images = sorted(r["filename"] for r in gen["rows"])
    with (HERE / "images.sha256").open("w") as out:
        subprocess.run(["sha256sum", *images], cwd=HERE, stdout=out, check=True)
    write_status("complete", images=len(images))
