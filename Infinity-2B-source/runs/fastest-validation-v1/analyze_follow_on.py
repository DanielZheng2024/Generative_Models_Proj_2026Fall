"""Summarize budget reallocation and early-scale optimization."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
BUDGET = ("base", "earlier", "later")
LABELS = dict(base="原预算", earlier="提前 16 点", later="推后 16 点")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def occupied(path, expected_pid=None):
    seen = set()
    snapshots = path.read_text().splitlines()
    for line in snapshots:
        seen.update(int(proc["pid"]) for proc in json.loads(line)["devices"][0]["compute_processes"])
    if expected_pid is None:
        assert len(seen) == 1, seen
    else:
        assert seen == {expected_pid}, (seen, expected_pid)
    return len(snapshots)


def chinese_font(size):
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)


def review_material(root, plan, rows, blind):
    folder = root / ("blind" if blind else "comparison")
    folder.mkdir(exist_ok=True)
    lookup = {(r["case"], r["seed"], r["method"]): r["filename"] for r in rows}
    head, body = chinese_font(23), chinese_font(17)
    key_rows = []
    for case, item in enumerate(plan["items"], 1):
        panel = Image.new("RGB", (1442, 822), "white")
        draw = ImageDraw.Draw(panel)
        draw.text((18, 14), f'{case:02d}  {item["part"]}', fill="#172d3d", font=head)
        for slot, seed in enumerate(plan["seeds"]):
            order = list(BUDGET)
            if blind:
                random.Random(61023 + case*10 + slot).shuffle(order)
            for col, method in enumerate(("dense", *order)):
                file = (root / "images" / f"{case:02d}-{seed}-dense.png" if method == "dense"
                        else root / lookup[case, seed, method])
                x, top = 18 + col*354, 55 + slot*376
                label = "全算参考" if col == 0 else "ABC"[col-1] if blind else LABELS[method]
                draw.text((x, top), f"{label}  ·  seed {seed}", fill="#334e62", font=body)
                with Image.open(file) as img:
                    panel.paste(img.convert("RGB").resize((345, 345), Image.Resampling.LANCZOS), (x, top+25))
                if col and blind:
                    key_rows.append(dict(case=case, seed=seed, label=label, method=method))
        panel.save(folder / f"case-{case:02d}.png")
    if blind:
        write_csv(folder / "key.csv", key_rows)


def shift(make_review):
    root = HERE / "budget-shift"
    raw = (HERE / "shift-protocol.json").read_bytes()
    protocol = json.loads(raw)
    data = json.loads((root / "measurements.json").read_text())
    assert data["protocol_sha256"] == hashlib.sha256(raw).hexdigest()
    rows = data["rows"]
    expected = {(i+1, seed, m) for i in range(len(protocol["items"])) for seed in protocol["seeds"] for m in BUDGET}
    assert {(r["case"], r["seed"], r["method"]) for r in rows} == expected and len(rows) == len(expected)
    if make_review:
        review_material(root, protocol, rows, blind=True)
        review_material(root, protocol, rows, blind=False)
    snapshots = occupied(root / "shift-occupancy.jsonl")
    methods = {}
    draws = np.random.default_rng(20261124)
    for method in BUDGET:
        selected = [r for r in rows if r["method"] == method]
        base = {(r["case"], r["seed"]): r for r in rows if r["method"] == "base"}
        ms = [r["wall_ms"] for r in selected]
        mae = [r["mae_vs_dense"] for r in selected]
        errors = defaultdict(list)
        for r in selected:
            errors[r["case"]].append(r["mae_vs_dense"] - base[r["case"], r["seed"]]["mae_vs_dense"])
        clusters = [np.mean(values) for values in errors.values()]
        ci = np.quantile(draws.choice(clusters, size=(10000, len(clusters))).mean(axis=1), [0.025, .975])
        methods[method] = dict(p50_ms=float(np.median(ms)), p90_ms=float(np.quantile(ms, .9)),
                               paired_p50_delta_ms=float(np.median([
                                   r["wall_ms"]-base[r["case"], r["seed"]]["wall_ms"] for r in selected])),
                               mae_vs_dense=float(np.mean(mae)), mae_delta=float(np.mean(clusters)),
                               mae_delta_ci95=ci.tolist())
    output = ["# 固定总预算的尺度分配", "",
              "12 条新提示词各两个共同 seed。三个组合均保留 262 个晚期 token，最后两步共用 58／21 个位置的组内预算。"
              "每组采用末两尺度合并与编译后 VAE，组间交错测速。真实掩码数量逐次核对。",
              "", "| 改动 | 预算 | P50 | 对原预算的配对耗时差中位数 | 相对全算的整图 RGB MAE |",
              "|---|---|---:|---:|---:|"]
    for m, s in methods.items():
        budget = " / ".join(map(str, protocol["budgets"][m]))
        output.append(f'| {LABELS[m]} | {budget} | {s["p50_ms"]:.2f} ms | '
                      f'{s["paired_p50_delta_ms"]:+.2f} ms | {s["mae_vs_dense"]:.3f} |')
    summary = dict(methods=methods, gpu_snapshots=snapshots, pairs=len(expected)//len(BUDGET))
    annotation = root / "blind" / "ratings.csv"
    if annotation.is_file():
        with (annotation.parent / "key.csv").open(encoding="utf-8-sig") as stream:
            key = {(int(r["case"]), int(r["seed"]), r["label"]): r["method"] for r in csv.DictReader(stream)}
        with annotation.open(encoding="utf-8-sig") as stream:
            results = [{**r, "method": key[int(r["case"]), int(r["seed"]), r["label"]]} for r in csv.DictReader(stream)]
        assert len({(r["case"], r["seed"], r["method"]) for r in results}) == len(results) == len(expected)
        write_csv(root / "blind" / "unblinded.csv", results)
        grades = ("clear_defect", "comparable", "uncertain")
        summary["blind"] = {m: {g: sum(r["method"] == m and r["grade"] == g for r in results)
                                for g in grades} for m in BUDGET}
        output.extend(["", "由助手在随机隐藏方法标签后，以全算图为参考逐例试评，记录清楚的新增断裂、缺失或粘连。"
                       "参考部件不可辨认或差异较难判断的样本标为不确定。", "",
                       "| 方法 | 明确变形 | 近似 | 无法判断 |", "|---|---:|---:|---:|"])
        for m, s in summary["blind"].items():
            output.append(f'| {LABELS[m]} | ' + " | ".join(str(s[g]) for g in grades) + " |")
    output.extend(["", "整图 MAE 衡量对全算轨迹的像素接近程度。局部形态看逐例对照与盲评。",
                   f'前移组相对原预算的整图 MAE 平均差为 {methods["earlier"]["mae_delta"]:+.3f}，'
                   f'按提示词配对重采样的 95% 区间为 [{methods["earlier"]["mae_delta_ci95"][0]:+.3f}, '
                   f'{methods["earlier"]["mae_delta_ci95"][1]:+.3f}]。',
                   "", "[逐图计时与误差](per-image.csv) · [具名对照](comparison/) · [盲评素材](blind/) · [原图](images/)"])
    write_csv(root / "per-image.csv", rows)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (root / "RESULTS.md").write_text("\n".join(output) + "\n", encoding="utf-8")


def early():
    root = HERE / "early-profile"
    data = json.loads((root / "measurements.json").read_text())
    snapshots = occupied(root / "early-occupancy.jsonl", data["pid"])
    rows = data["rows"]
    profile = [r["early_transformer_ms"] for r in rows if r["mode"] == "profile"]
    pairs = defaultdict(dict)
    for row in rows:
        if row["mode"] in ("eager", "graph"):
            pairs[row["source_index"], row["seed"]][row["mode"]] = row
    assert len(profile) == 24 and pairs and all(set(p) == {"eager", "graph"} for p in pairs.values())
    index = data["stage"] - 1
    output = ["# 最快组合的前九尺度 profiling", "",
              "基于 50% 顺序剪枝、末两尺度合并和已编译 VAE。"
              "用 12 条提示词各两个 seed 测前九步主干及 logits head 的 CUDA 事件。", "",
              "| 尺度 | Transformer P50 |", "|---|---:|"]
    per_scale = np.median(profile, axis=0).tolist()
    for i, s in enumerate(per_scale):
        output.append(f"| {i+1} | {s:.2f} ms |")
    total = float(np.median(np.sum(profile, axis=1)))
    before_graph_allocated = max(r["peak_allocated_bytes"] for r in rows if r["mode"] == "profile") / 2**30
    graph_delta = data["graph_allocated_delta_bytes"] / 2**30
    timing = {}
    for mode in ("eager", "graph"):
        x = [p[mode] for p in pairs.values()]
        timing[mode] = dict(stage_ms=float(np.median([r["early_transformer_ms"][index] for r in x])),
                            e2e_ms=float(np.median([r["wall_ms"] for r in x])),
                            peak_allocated_gib=max(r["peak_allocated_bytes"] for r in x)/2**30,
                            peak_reserved_gib=max(r["peak_reserved_bytes"] for r in x)/2**30,
                            equal=sum(r["pixel_equal"] for r in x))
    saved = float(np.median([p["eager"]["wall_ms"] - p["graph"]["wall_ms"] for p in pairs.values()]))
    output.extend(["", f'前九尺度的主干耗时逐图求和，中位数为 {total:.2f} ms。',
                   f'只捕获第 {index+1} 尺度的主干和分类头，在相同有效文本长度的 {len(pairs)//2} 条提示词上交错回放。'
                   "CUDA Graph 段包含静态输入和前缀 KV 拷贝。", "",
                   "| 模式 | 该尺度 P50 | 端到端 P50 | 峰值 allocated | 与 eager 参考逐像素一致 |",
                   "|---|---:|---:|---:|---:|"])
    for m, t in timing.items():
        output.append(f'| {m} | {t["stage_ms"]:.2f} ms | {t["e2e_ms"]:.2f} ms | '
                      f'{t["peak_allocated_gib"]:.2f} GiB | {t["equal"]}/{len(pairs)} |')
    output.extend(["", f'单次捕获 {data["capture_wall_ms"]:.2f} ms，端到端配对节省中位数 {saved:.2f} ms。'
                   f"捕获前的 eager 峰值 allocated 为 {before_graph_allocated:.2f} GiB。"
                   f"捕获动作将 allocated 提高约 {graph_delta:.2f} GiB，"
                   "捕获后常驻 Graph 存储计入两条路径的进程占用。", "",
                   "[原始测量](measurements.json) · [逐图逐尺度计时](per-image.csv) · [成图](images/)"])
    write_csv(root / "per-image.csv", [dict(source_index=r["source_index"], seed=r["seed"], mode=r["mode"],
                                          wall_ms=r["wall_ms"], peak_allocated_bytes=r["peak_allocated_bytes"],
                                          peak_reserved_bytes=r["peak_reserved_bytes"],
                                          **{f"scale_{i+1}_transformer_ms": v for i, v in enumerate(r["early_transformer_ms"])})
                                      for r in rows])
    summary = dict(profile_n=len(profile), profiled_transformer_p50_ms=per_scale, early_total_p50_ms=total,
                   graph_stage=index+1, graph_pairs=len(pairs), capture_wall_ms=data["capture_wall_ms"],
                   pre_capture_eager_peak_allocated_gib=before_graph_allocated, graph_delta_allocated_gib=graph_delta,
                   gpu_snapshots=snapshots, timings=timing, paired_e2e_saving_p50_ms=saved)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (root / "RESULTS.md").write_text("\n".join(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["shift", "early"])
    parser.add_argument("--make-review", action="store_true")
    args = parser.parse_args()
    if args.phase == "shift":
        shift(args.make_review)
    else:
        early()
