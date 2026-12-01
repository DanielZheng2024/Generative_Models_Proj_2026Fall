"""Stream completed artifacts from jialeg and check the server image manifest."""

import argparse
import hashlib
import shlex
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE = "/mnt2/users/jialeg/genmodel-lazyvar/runs/fastest-validation-v1"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o",
       "ServerAliveInterval=15", "lyg0241"]


def verify(root):
    lines = (root / "images.sha256").read_text().splitlines()
    assert lines
    for line in lines:
        expected, name = line.split(maxsplit=1)
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
    assert len(lines) == len(list((root / "images").rglob("*.png")))
    return len(lines)


def transfer(folder):
    target = HERE / folder
    if (target / "images.sha256").is_file():
        return verify(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = "true"
    if folder.startswith("shards/"):
        manifest = (
            "test -s detections.jsonl && test -s generation.json && "
            "find images -type f -name '*.png' -print0 | sort -z | "
            "xargs -0 sha256sum > images.sha256"
        )
    command = (f"set -euo pipefail; cd '{REMOTE}/{folder}'; {manifest}; "
               "tar --exclude=inductor-cache --exclude=triton-cache --exclude=worker.lock -cf - .")
    with tempfile.TemporaryDirectory(prefix=".transfer-", dir=HERE) as tmp:
        extracted = Path(tmp) / "data"
        extracted.mkdir()
        with subprocess.Popen(SSH + ["bash -lc " + shlex.quote(command)],
                              stdout=subprocess.PIPE) as proc:
            result = subprocess.run(["tar.exe", "-xf", "-", "-C", str(extracted)], stdin=proc.stdout)
            proc.stdout.close()
            if proc.wait() or result.returncode:
                raise RuntimeError(f"Transfer failed for {folder}")
        count = verify(extracted)
        extracted.replace(target)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="+", choices=[*(f"shards/{i}" for i in range(4)),
                                                       "budget-shift", "early-profile"])
    for folder in parser.parse_args().folder:
        print(folder, transfer(folder), "verified PNGs", flush=True)
