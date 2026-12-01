"""Run the pinned official GenEval evaluator and summarize all measured methods."""

from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main(out):
    root = Path(__file__).resolve().parents[2]
    plan = json.loads((out / "protocol.json").read_text())
    source_plan = json.loads((root / "runs/geneval-full-v1/protocol.json").read_text())
    items = {item["source_index"]: item["metadata"] for item in source_plan["items"]}
    pairs = [(i, seed) for i in sorted(items) for seed in plan["seeds"]]
    signatures = {m: {} for m in plan["methods"]}
    for i in items:
        for row in json.loads((out / "prompts" / f"{i:05d}.json").read_text()):
            signatures[row["method"]][i, row["seed"]] = row["image_sha256"]

    import mmdet
    assets = root.parent / "geneval-assets"
    os.environ["GENEVAL_CLIP_CACHE"] = str(assets / "clip")
    model = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"
    config = Path(mmdet.__file__).parent / ".mim" / "configs" / "mask2former" / (model + ".py")
    scorer = root / "src/geneval-af4902f/evaluation/evaluate_images.py"
    wrapper = root / "runs/geneval-pilot-v1/score_official.py"
    folder = out / "scores"
    folder.mkdir(exist_ok=True)
    previous, reports = {}, {}
    for method, hashes in signatures.items():
        signature = tuple(hashes[p] for p in pairs)
        if signature in previous:
            original = previous[signature]
            reports[method] = dict(reports[original], scored_images_from=original)
            continue
        target = folder / f"{method}.jsonl"
        if not target.exists():
            temporary = target.with_suffix(".partial.jsonl")
            subprocess.run([sys.executable, str(wrapper), str(scorer), str(out / "images" / method),
                            "--outfile", str(temporary), "--model-config", str(config),
                            "--model-path", str(assets)], check=True)
            source = temporary
        else:
            source = target
        categories = defaultdict(list)
        seen = set()
        for line in source.read_text().splitlines():
            row = json.loads(line)
            image = Path(row["filename"])
            idx, slot = int(image.parent.parent.name), int(image.stem)
            if not 0 <= slot < len(plan["seeds"]) or (idx, slot) in seen or row["tag"] != items[idx]["tag"]:
                raise RuntimeError(f"Unexpected detection record: {image}")
            seen.add((idx, slot))
            categories[row["tag"]].append(row["correct"])
        if len(seen) != len(pairs) or len(categories) != 6:
            raise RuntimeError(f"Incomplete GenEval score for {method}")
        if source != target:
            source.replace(target)
        by_tag = {tag: statistics.mean(values) for tag, values in categories.items()}
        reports[method] = dict(scored_images_from=method, images=len(seen), by_tag=by_tag,
                               overall=statistics.mean(by_tag.values()))
        previous[signature] = method
        print(f"Official GenEval {method}: {reports[method]['overall']:.5f}", flush=True)
    write_json(out / "quality.json", reports)
    write_json(out / "progress.json", dict(phase="complete", prompts_done=len(items),
                                           measured_images=len(pairs)*len(signatures)))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
