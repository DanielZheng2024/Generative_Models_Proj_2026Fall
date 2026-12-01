"""Measure speed and quality changes from freezing inputs and merging calls."""

import csv
import hashlib
import importlib.util
import json
import statistics as stats
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "geneval-pilot-v1"
SPEC = importlib.util.spec_from_file_location("fidelity", HERE.parent / "equal-budget-neighbors-v1" / "analyze.py")
fidelity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fidelity)


def main():
    raw = (HERE / "protocol.json").read_bytes()
    plan = json.loads(raw)
    generation = json.loads((HERE / "generation.json").read_text())
    assert generation["protocol_sha256"] == hashlib.sha256(raw).hexdigest()
    detection = {row["filename"]: row for row in map(json.loads, (HERE / "detections.jsonl").read_text().splitlines())}
    rows = generation["rows"]
    assert len(rows) == len(detection) == 72 and {r["filename"] for r in rows} == detection.keys()
    items = {r["source_index"]: r for r in plan["items"]}
    by_mode = {mode: {} for mode in plan["methods"]}
    references = {}
    for row in rows:
        key = row["source_index"], row["seed"]
        outcome = detection[row["filename"]]
        assert (outcome["prompt"], outcome["tag"]) == (row["prompt"], row["tag"])
        if key not in references:
            sample = plan["seeds"].index(row["seed"])
            path = PILOT / "images" / f'{3*items[key[0]]["pilot_index"]:05d}' / "samples" / f"{sample:04d}.png"
            dense = fidelity.luminance(fidelity.read(path))
            highpass = fidelity.highpass(dense)
            references[key] = dense, highpass, fidelity.patch_positions(highpass)
        dense, highpass, positions = references[key]
        image = fidelity.luminance(fidelity.read(HERE / row["filename"]))
        row.update(passed=outcome["correct"], reason=outcome["reason"], ssim=fidelity.ssim(image, dense),
                   highpass_mae=fidelity.mean_patch_mae(fidelity.highpass(image), highpass, positions))
        by_mode[row["method"]][key] = row
    assert all(values.keys() == references.keys() for values in by_mode.values())
    with (HERE / "per-image.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics, paired = {}, {}
    for mode, values in by_mode.items():
        metrics[mode] = dict(n=len(values), passed=sum(r["passed"] for r in values.values()),
                             exact_vs_frozen=sum(r["exact_vs_frozen"] for r in values.values()),
                             mae_vs_frozen=stats.mean(r["mae_vs_frozen"] for r in values.values()),
                             transformer_calls=next(iter(values.values()))["transformer_calls"])
        for field in ("ssim", "highpass_mae", "trunk_ms", "wall_ms"):
            reduce = stats.median if field.endswith("_ms") else stats.mean
            metrics[mode][field] = reduce(r[field] for r in values.values())
    for control, treatment in (("sequential", "frozen"), ("frozen", "merged"), ("sequential", "merged")):
        pairs = [(by_mode[control][key], by_mode[treatment][key]) for key in references]
        changes = [int(new["passed"]) - int(old["passed"]) for old, new in pairs]
        paired[f"{treatment}_vs_{control}"] = dict(
            gains=changes.count(1), losses=changes.count(-1), ties=changes.count(0),
            wall_delta_p50_ms=stats.median(new["wall_ms"] - old["wall_ms"] for old, new in pairs))
    observed = {int(p["pid"]) for line in (HERE / "gen-occupancy.jsonl").read_text().splitlines()
                for p in json.loads(line)["devices"][0]["compute_processes"]}
    isolated = observed == {generation["pid"]}
    result = dict(metrics=metrics, paired=paired, isolated=isolated, gpu=generation["gpu"])
    (HERE / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    report = ["# LazyVAR 末两尺度分组", "",
              "固定 12 条 GenEval 提示词、两个 seed 和 50% 预算。第 12、13 尺度分别保留 58 和 21 个位置。"
              "后两组共享组前累积 latent 和选点，合并组使用跨尺度的块状因果 mask。", "",
              "| 方法 | 末两尺度 Transformer 调用 | Transformer P50 | 端到端 P50 | GenEval | SSIM | 局部高频 MAE |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, title in zip(plan["methods"], ("顺序剪枝", "共享输入，分两次", "共享输入，合一次")):
        m = metrics[mode]
        report.append(f'| {title} | {m["transformer_calls"]} | {m["trunk_ms"]:.2f} ms | {m["wall_ms"]:.2f} ms | '
                      f'{m["passed"]}/{m["n"]} | {m["ssim"]:.5f} | {m["highpass_mae"]:.3f} |')
    merged = metrics["merged"]
    report += ["", f'合并调用与同输入分两次成图逐像素相同 {merged["exact_vs_frozen"]}/{merged["n"]}，'
               f'平均像素 MAE {merged["mae_vs_frozen"]:.4f}（0–255）。',
               "GPU 采样仅发现本次推理进程。" if isolated else "GPU 采样发现其他进程或覆盖不足，耗时需复测。",
               "", "[逐图和评分](per-image.csv) · [配对结果](summary.json)", ""]
    (HERE / "RESULTS.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
