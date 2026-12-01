"""Sample NVIDIA GPU occupancy on the experiment host. Emits one JSON object per line."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import time


def query(kind, fields):
    result = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={','.join(fields)}", "--format=csv,noheader,nounits"],
        text=True,
    )
    return list(csv.DictReader(result.splitlines(), fieldnames=fields, skipinitialspace=True))


def snapshot(index):
    timestamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    devices = query("gpu", ["index", "uuid", "name", "utilization.gpu", "memory.used",
                            "temperature.gpu", "clocks.sm", "power.draw", "compute_mode"])
    if index is not None:
        devices = [row for row in devices if row["index"] == str(index)]
        if not devices:
            raise ValueError(f"No GPU with index {index}")
    by_uuid = {row["uuid"]: row for row in devices}
    for row in devices:
        row["compute_processes"] = []
    for proc in query("compute-apps", ["gpu_uuid", "pid", "used_gpu_memory"]):
        device = by_uuid.get(proc["gpu_uuid"])
        if device is None:
            continue
        try:
            uid = Path("/proc", proc["pid"]).stat().st_uid
            ownership = "own_uid" if uid == os.getuid() else "other_uid"
        except OSError:
            ownership = "unknown"
        device["compute_processes"].append(
            {"pid": proc["pid"], "mib": proc["used_gpu_memory"], "owner": ownership}
        )
    return {"time": timestamp, "host": socket.gethostname(), "devices": devices}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, help="Physical NVIDIA index; default is all devices")
    parser.add_argument("--samples", type=int, default=1, help="0 samples continuously until stopped")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between sample starts")
    args = parser.parse_args()
    if args.samples < 0 or args.interval <= 0:
        parser.error("Use nonnegative samples and a positive interval")
    count = 0
    while True:
        start = time.monotonic()
        print(json.dumps(snapshot(args.gpu)), flush=True)
        count += 1
        if count == args.samples:
            break
        time.sleep(max(0.0, args.interval - (time.monotonic() - start)))
