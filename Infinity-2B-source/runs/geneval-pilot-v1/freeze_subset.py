"""Freeze a balanced subset of official GenEval prompts before any generation."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
METADATA = HERE.parent.parent / "benchmarks" / "geneval" / "evaluation_metadata.jsonl"
SHA256 = "5c48e0813e812e3c373fa5c8ed07a8f0a483be30272b4427b0559c8048e67c13"
TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


def main():
    contents = METADATA.read_bytes()
    assert hashlib.sha256(contents).hexdigest() == SHA256
    source = [json.loads(line) for line in contents.splitlines()]
    by_tag = defaultdict(list)
    for index, metadata in enumerate(source):
        by_tag[metadata["tag"]].append(index)
    assert len(source) == 553 and set(by_tag) == set(TAGS)
    rng = random.Random(20261123)
    chosen = [(tag, i, source[i]) for tag in TAGS for i in sorted(rng.sample(by_tag[tag], 8))]
    data = dict(source_revision="af4902f24d3ca90ebbb446dd9891a59e0f82725f",
                source_sha256=SHA256, subset_seed=20261123, seeds=[42, 137], cfg=4, temperature=1,
                late_budget=[103, 80, 58, 21], exploration=[0, 16, 12, 4],
                items=[dict(source_index=i, metadata=m) for _, i, m in chosen])
    (HERE / "protocol.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
