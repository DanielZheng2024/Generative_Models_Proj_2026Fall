"""Join new GenEval outputs to the exact archived prompt/seed pairs."""

import csv
import hashlib
import importlib.util
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "geneval-full-v1"
FACTORIAL = HERE.parent / "group-vae-factorial-v1"
METHODS = ("dense", "original50", "merged_compiled50")
LABELS = dict(zip(METHODS, ("官方全算", "50% 顺序剪枝", "顺序剪枝＋末两尺度合并＋VAE 编译")))
spec = importlib.util.spec_from_file_location("geneval_analysis", FULL / "analyze.py")
standard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(standard)
standard.HERE = HERE
standard.METHODS = METHODS
standard.COMPARISONS = tuple((METHODS[-1], m) for m in METHODS[:2])


def read_csv(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def audit(path, pid):
    samples = standard.jsonl(path)
    visible = set()
    others = 0
    for line in samples:
        pids = {int(entry["pid"]) for entry in line["devices"][0]["compute_processes"]}
        visible.update(pids)
        others += bool(pids - {pid})
    return dict(samples=len(samples), expected_seen=pid in visible, foreign=others,
                begin=datetime.fromisoformat(samples[0]["time"]).timestamp(),
                end=datetime.fromisoformat(samples[-1]["time"]).timestamp())


def stats_timing(rows):
    return {m: {
        "n": len(values),
        "p50_ms": float(np.median([r["wall_ms"] for r in values])),
        "p90_ms": float(np.quantile([r["wall_ms"] for r in values], 0.9)),
        "p50_peak_allocated_gib": float(np.median([r["peak_allocated_bytes"] for r in values]) / 2**30),
        "max_reserved_gib": max(r["peak_reserved_bytes"] for r in values) / 2**30,
    } for m in METHODS if (values := [r for r in rows if r["method"] == m])}


def load():
    raw = (FULL / "protocol.json").read_bytes()
    protocol = json.loads(raw)
    checksum = hashlib.sha256(raw).hexdigest()
    pairs = defaultdict(dict)
    keys = {(i["source_index"], seed) for i in protocol["items"] for seed in protocol["seeds"]}
    for r in read_csv(FULL / "per-image.csv"):
        if r["method"] in METHODS[:2]:
            key = int(r["source_index"]), int(r["seed"])
            assert r["method"] not in pairs[key]
            pairs[key][r["method"]] = dict(method=r["method"], source_index=key[0], seed=key[1],
                                         tag=r["tag"], filename=f"../geneval-full-v1/{r['filename']}",
                                         correct=r["correct"] == "True", reason=r["reason"],
                                         timing_valid=False, wall_ms=float(r["wall_ms"]))
    audits = {}
    for i in range(4):
        shard = HERE / "shards" / str(i)
        gen = json.loads((shard / "generation.json").read_text())
        assert gen["protocol_sha256"] == checksum
        det = {r["filename"]: r for r in standard.jsonl(shard / "detections.jsonl")}
        pids = {r["pid"] for r in gen["rows"]}
        if len(pids) == 1:
            audits[i] = audit(shard / "gen-occupancy.jsonl", next(iter(pids)))
        else:
            audits[i] = dict(pids=sorted(pids))
        for r in gen["rows"]:
            d = det.pop(r["filename"])
            index, seed = r["source_index"], r["seed"]
            assert (shard / r["filename"]).is_file()
            assert d["tag"] == r["tag"] and d["prompt"] == r["prompt"]
            assert json.loads(d["metadata"]) == protocol["items"][index]["metadata"]
            assert METHODS[-1] not in pairs[index, seed]
            pairs[index, seed][METHODS[-1]] = dict(
                method=METHODS[-1], source_index=index, seed=seed, tag=r["tag"],
                filename=f"shards/{i}/{r['filename']}", correct=bool(d["correct"]),
                reason=d["reason"], timing_valid=False, wall_ms=r["wall_ms"],
            )
        assert not det
    assert set(pairs) == keys and all(set(trio) == set(METHODS) for trio in pairs.values())
    return protocol, pairs, audits


def main():
    protocol, pairs, audits = load()
    rows = [row for trio in pairs.values() for row in trio.values()]
    scores, categories = standard.scores(rows)
    pairs_summary, pairs_category, pairs_rows = standard.comparisons(pairs)
    for row in pairs_rows:
        row["delta_ms"] = row["speedup"] = None
    timing = json.loads((HERE / "shards/0/paired-timing.json").read_text())
    assert audits[0]["expected_seen"] and not audits[0]["foreign"], audits[0]
    timing_stats = stats_timing(timing["rows"])
    time_pairs = defaultdict(dict)
    for r in timing["rows"]:
        time_pairs[r["source_index"], r["seed"]][r["method"]] = r["wall_ms"]
    assert len(time_pairs) == 48 and all(set(t) == set(METHODS) for t in time_pairs.values())
    speed = {m: dict(speedup_p50=float(np.median([t[m]/t[METHODS[-1]] for t in time_pairs.values()])),
                     saving_ms_p50=float(np.median([t[m]-t[METHODS[-1]] for t in time_pairs.values()])))
             for m in METHODS[:2]}
    old = [r for r in read_csv(FACTORIAL / "per-image.csv") if r["method"] == METHODS[-1]]
    old_source = (FACTORIAL / "instrumented_forward.py").read_bytes()
    assert all((HERE / "shards" / str(i) / "instrumented_forward.py").read_bytes() == old_source
               for i in range(4))
    equal = 0
    replication = []
    for r in old:
        current = pairs[int(r["source_index"]), int(r["seed"])][METHODS[-1]]
        img = current["filename"]
        with Image.open(HERE / img) as actual, Image.open(FACTORIAL / r["filename"]) as expected:
            difference = np.abs(np.asarray(actual, dtype=np.int16) - np.asarray(expected, dtype=np.int16))
            equal += not difference.any()
            replication.append(dict(source_index=r["source_index"], seed=r["seed"],
                                    old_image=f"../group-vae-factorial-v1/{r['filename']}",
                                    new_image=img, rgb_mae=float(difference.mean()),
                                    geneval_judgment_equal=current["correct"] == (r["passed"] == "True"),
                                    max_channel_delta=int(difference.max()),
                                    share_channel_delta_gt2=float(np.mean(difference > 2))))
    repeat_mae = float(np.median([r["rgb_mae"] for r in replication]))
    repeat_share = float(np.median([r["share_channel_delta_gt2"] for r in replication]))
    repeat_judgment = sum(r["geneval_judgment_equal"] for r in replication)
    standard.save_csv("per-image.csv", rows)
    standard.save_csv("by-category.csv", categories)
    standard.save_csv("paired-by-category.csv", pairs_category)
    standard.save_csv("paired-differences.csv", pairs_rows)
    standard.save_csv("paired-timing.csv", timing["rows"])
    standard.save_csv("pipeline-repeatability.csv", replication)
    summary = dict(scores=scores, paired_quality=pairs_summary, paired_timing=timing_stats,
                   paired_speed=speed, cold_and_warmup=timing["warmup"], gpu=timing["gpu"],
                   audits=audits, pipeline_pixel_matches=int(equal), pipeline_pixel_checks=len(old),
                   pipeline_repeat_rgb_mae_p50=repeat_mae, pipeline_repeat_delta_gt2_share_p50=repeat_share,
                   pipeline_repeat_geneval_matches=repeat_judgment,
                   images=len(pairs), prompts=len(protocol["items"]), seeds=protocol["seeds"])
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    table = ["# 最快组合的完整 GenEval 与同卡测速", "",
             f"553 条官方提示词和四个共同 seed。补生成 {len(pairs):,} 张，官方全算与顺序剪枝复用完整评测归档。",
             f"组合与原 2×2 消融归档逐像素一致 {equal}/{len(old)} 张。"
             f"逐图 RGB MAE 中位数 {repeat_mae:.3f}（0–255），"
             f"通道差超过 2 的比例中位数 {repeat_share:.3%}。"
             f"GenEval 判定一致 {repeat_judgment}/{len(old)} 张。"
             "四分片生成的组合源文件与原消融的源文件哈希相同。"
             "正式计时中的全算和顺序剪枝均通过归档逐像素检查。", "",
             "| 类别 | 官方全算 | 50% 顺序剪枝 | 最快组合 |", "|---|---:|---:|---:|"]
    for tag, label in standard.TAGS.items():
        cells = [scores[m]["categories"][tag] for m in METHODS]
        table.append("| " + label + " | " + " | ".join(f'{c["passed"]}/{c["n"]} ({c["score"]:.2%})' for c in cells) + " |")
    table.append("| **宏平均** | " + " | ".join(f'{scores[m]["macro"]:.2%}' for m in METHODS) + " |")
    table.extend(["", "按提示词分层配对重采样。以下差值单位为百分点。", ""])
    for m in METHODS[:2]:
        result = pairs_summary[f"{METHODS[-1]}_vs_{m}"]
        lo, hi = result["macro_ci95"]
        table.append(f'- 组合对{LABELS[m]}为 {100*result["macro_delta"]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]，'
                     f'转好 {result["gains"]} 张，转差 {result["losses"]} 张。')
    table.extend(["", "另用 24 条提示词各两个 seed 在同一张 A100 上轮换三组顺序，统一测端到端延迟。"
                  "同进程的 reserved 会受其他路径留下的分配池影响，峰值 allocated 可用于比较运行中的张量。", "",
                  "| 方法 | P50 | P90 | 峰值 allocated 中位数 |", "|---|---:|---:|---:|"])
    for m in METHODS:
        t = timing_stats[m]
        table.append(f'| {LABELS[m]} | {t["p50_ms"]:.2f} ms | {t["p90_ms"]:.2f} ms | {t["p50_peak_allocated_gib"]:.2f} GiB |')
    cold = timing["warmup"][METHODS[-1]][0]["wall_ms"]/1000
    table.extend(["", f"空编译缓存的组合首图 {cold:.2f} 秒，模型加载单列。",
                  f'组合相对官方全算的配对提速中位数 {speed["dense"]["speedup_p50"]:.2f}×。', "",
                  "[逐图评分](per-image.csv) · [配对差异](paired-differences.csv) · "
                  "[同卡逐图计时](paired-timing.csv) · [与小批归档的画面差异](pipeline-repeatability.csv) · [成图](shards/)"])
    (HERE / "RESULTS.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
