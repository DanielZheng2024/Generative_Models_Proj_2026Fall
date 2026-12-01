"""Join official per-image judgments with paired generation timings and reference fidelity."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "fidelity", HERE.parent / "equal-budget-neighbors-v1" / "analyze.py"
)
fidelity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fidelity)
METHODS = ("dense", "original50", "neighbor50")
TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save_csv(filename, rows):
    with (HERE / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows):
    times = [r["wall_ms"] for r in rows]
    passed = sum(r["correct"] for r in rows)
    fidelity_values = [r["ssim_to_dense"] for r in rows if r["ssim_to_dense"] is not None]
    return dict(passed=passed, n=len(rows), score=passed/len(rows),
                p50_ms=float(np.median(times)), p90_ms=float(np.quantile(times, .9)),
                sum_seconds=sum(times)/1000, mean_ssim=float(np.mean(fidelity_values)) if fidelity_values else None)


def paired(pairs, candidate, comparator):
    clusters = {tag: {} for tag in TAGS}
    wins = losses = 0
    for (i, seed), row in pairs.items():
        a, b = row[candidate], row[comparator]
        diff = int(a["correct"]) - int(b["correct"])
        wins += diff == 1
        losses += diff == -1
        clusters[a["tag"]].setdefault(i, []).append(diff)
    rng = np.random.default_rng(20261123)
    draws = []
    for task in clusters.values():
        means = [np.mean(values) for values in task.values()]
        draws.append(rng.choice(means, (10000, len(means))).mean(axis=1))
    interval = np.quantile(np.mean(draws, axis=0), (.025, .975)).tolist()
    speedups = [row[comparator]["wall_ms"] / row[candidate]["wall_ms"] for row in pairs.values()]
    return dict(gains=wins, losses=losses, ties=len(pairs)-wins-losses,
                mean_delta=(wins-losses)/len(pairs), ci95_by_prompt=interval,
                median_paired_speedup=float(np.median(speedups)))


def montage(pairs, plan):
    items = plan["items"]
    ids = [next(i for i, r in enumerate(items) if r["metadata"]["tag"] == tag) for tag in TAGS]
    pages = [(f"examples-{page+1}.png", [(i, plan["seeds"][0]) for i in ids[page*3:page*3+3]])
             for page in range(2)]
    flips = [key for key, row in sorted(pairs.items()) if len({r["correct"] for r in row.values()}) > 1]
    pages.extend((f"judgment-changes-{page//3+1}.png", flips[page:page+3]) for page in range(0,len(flips),3))
    for filename, cases in pages:
        img = Image.new("RGB", (900, 960), "white")
        draw = ImageDraw.Draw(img)
        for offset, (i, seed) in enumerate(cases):
            row = pairs[(i, seed)]
            y = offset * 320
            metadata = items[i]["metadata"]
            draw.text((8, y + 5), f"{metadata['tag']} | {metadata['prompt']} | seed {seed}",
                      fill="#212936")
            for j, method in enumerate(METHODS):
                x = j * 300 + 8
                item = row[method]
                passed = "pass" if item["correct"] else "fail"
                draw.text((x, y + 25), f"{method} / {passed}", fill="#10704d" if item["correct"] else "#a34122")
                with Image.open(HERE / item["filename"]) as image:
                    img.paste(image.resize((274, 274), Image.Resampling.LANCZOS), (x, y + 42))
        img.save(HERE / filename)


def main():
    raw_plan = (HERE / "protocol.json").read_bytes()
    plan = json.loads(raw_plan)
    generated = json.loads((HERE / "generation.json").read_text())
    assert generated["protocol_sha256"] == hashlib.sha256(raw_plan).hexdigest()
    detections = jsonl(HERE / "detections.jsonl")
    by_path = {r["filename"]: r for r in detections}
    n = len(plan["items"]) * len(plan["seeds"]) * len(METHODS)
    assert len(by_path) == len(detections) == len(generated["rows"]) == n
    occupants = jsonl(HERE / "gen-occupancy.jsonl")
    pids = {int(p["pid"]) for row in occupants for p in row["devices"][0]["compute_processes"]}
    assert pids == {generated["pid"]}
    source_to_index = {r["source_index"]: i for i, r in enumerate(plan["items"])}
    pairs, rows = {}, []
    for generated_row in generated["rows"]:
        i = source_to_index[generated_row["source_index"]]
        pair = (i, generated_row["seed"])
        detection = by_path.pop(generated_row["filename"])
        assert detection["prompt"] == generated_row["prompt"] and detection["tag"] == generated_row["tag"]
        assert json.loads(detection["metadata"]) == plan["items"][i]["metadata"]
        row = dict(**generated_row, correct=bool(detection["correct"]), reason=detection["reason"], ssim_to_dense=None)
        rows.append(row)
        pairs.setdefault(pair, {})[row["method"]] = row
    assert not by_path
    for group in pairs.values():
        assert set(group) == set(METHODS)
        dense = fidelity.luminance(fidelity.read(HERE / group["dense"]["filename"]))
        for method in METHODS[1:]:
            item = group[method]
            item["ssim_to_dense"] = fidelity.ssim(fidelity.luminance(fidelity.read(HERE / item["filename"])), dense)
    save_csv("per-image.csv", rows)
    by_method, by_category = {}, []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        categories = {t: metrics([r for r in group if r["tag"] == t]) for t in TAGS}
        by_category.extend(dict(method=method, tag=t, **metrics) for t, metrics in categories.items())
        by_method[method] = dict(overall=metrics(group), categories=categories,
                                 macro_score=sum(c["score"] for c in categories.values())/len(TAGS))
    save_csv("by-category.csv", by_category)
    comparisons = {
        f"{a}_vs_{b}": paired(pairs, a, b)
        for a,b in (("original50", "dense"), ("neighbor50", "dense"), ("neighbor50", "original50"))
    }
    result = dict(methods=by_method, comparisons=comparisons, generation_gpu=generated["gpu"],
                  generation_pid=generated["pid"], generation_occupancy_samples=len(occupants))
    (HERE / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    montage(pairs, plan)


if __name__ == "__main__":
    main()
