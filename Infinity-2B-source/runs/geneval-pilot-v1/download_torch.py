"""Fetch the official multi-GB torch wheel in checked parallel HTTP ranges."""
import hashlib
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.parse
import urllib.request

BASE = "https://download.pytorch.org/whl/cu118"
WHEEL = "torch-2.0.1+cu118-cp310-cp310-linux_x86_64.whl"
SIZE = 2267321259
URL = f"{BASE}/{urllib.parse.quote(WHEEL)}"


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    target = root / WHEEL
    index = urllib.request.urlopen(f"{BASE}/torch/", timeout=30).read().decode()
    expected = index.split(urllib.parse.quote(WHEEL) + "#sha256=", 1)[1][:64]
    assert len(expected) == 64 and all(c in "0123456789abcdef" for c in expected)
    if target.is_file() and target.stat().st_size == SIZE:
        return
    chunk_size = 64 * 2**20

    def fetch(start):
        stop = min(start + chunk_size, SIZE) - 1
        part = root / f"geneval-torch-{start:010d}.part"
        if not part.is_file() or part.stat().st_size != stop - start + 1:
            tmp = part.with_suffix(".download")
            response = subprocess.check_output([
                "curl", "-fsSL", "--retry", "4", "--max-time", "200",
                "-r", f"{start}-{stop}", "-o", str(tmp), "-w", "%{http_code}",
                f"{URL}?geneval_range={start}",
            ], text=True)
            assert response == "206" and tmp.stat().st_size == stop - start + 1, (start, response)
            os.replace(tmp, part)
        print("RANGE COMPLETE", start, flush=True)
        return part

    with ThreadPoolExecutor(max_workers=14) as pool:
        parts = list(pool.map(fetch, range(0, SIZE, chunk_size)))
    temporary = target.with_suffix(".partial")
    with temporary.open("wb") as out:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, out)
    h = hashlib.sha256()
    with temporary.open("rb") as source:
        for block in iter(lambda: source.read(16 * 2**20), b""):
            h.update(block)
    assert h.hexdigest() == expected, h.hexdigest()
    os.replace(temporary, target)
    print("WHEEL VERIFIED", expected, flush=True)
    for part in parts:
        part.unlink()


if __name__ == "__main__":
    main()
