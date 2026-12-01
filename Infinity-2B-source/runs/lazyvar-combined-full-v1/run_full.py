"""Paired full GenEval generation and latency ablations on one GPU."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout
import copy
import gc
import hashlib
from itertools import accumulate
import json
import os
from pathlib import Path
import statistics
import sys
import time

import cv2
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lazyvar-paper-baseline-v1"))
from benchmark import RUNS  # Sets up the pinned Infinity and experiment import paths.
from baseline import args as model_defaults
from combined import AdaptiveReplay, GraphTextKV
from experiment import Probe, SCHEDULE
from paper_group import FIRST_SCALE, PaperGroup, build_paper_forward
from tools import run_infinity as api
from visual_kv import TextLengthGraph, VisualKV


METHODS = ("lazyvar", "adaptive", "text_kv", "image_kv", "image_kv_graph", "combined")
CONTROL = {"adaptive": "lazyvar", "text_kv": "lazyvar", "image_kv": "lazyvar",
           "image_kv_graph": "image_kv", "combined": "lazyvar"}
THRESHOLD = 0.0656
PROTOCOL = RUNS / "geneval-full-v1/protocol.json"


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class Generator:
    def __init__(self, output, plan, quiet):
        self.plan = plan
        self.quiet = quiet
        settings = copy.copy(model_defaults)
        settings.cache_dir = str(output / "cache")
        self.tokenizer, self.encoder = api.load_tokenizer(settings.text_encoder_ckpt)
        self.vae = api.load_visual_tokenizer(settings).eval()
        self.model = api.load_transformer(self.vae, settings).eval()
        self.paper, self.trunk = build_paper_forward(self.model, output / "instrumented_forward.py")
        self.group = self.model.paper_group = PaperGroup(
            self.model, self.trunk, SCHEDULE, adaptive_threshold=THRESHOLD
        )
        self.probe = self.model.paired_probe = Probe()
        capacity = max(prefix + sum(counts) for counts, _, prefix, _ in self.group.plans.values())
        self.visual = VisualKV(self.model, capacity)
        self.text = GraphTextKV(self.model)
        self.prefixes = tuple(accumulate((h*w for _, h, w in SCHEDULE[:FIRST_SCALE]), initial=0))
        self.fixed_graph = self.combined_graph = None

    def render(self, method, prompt, seed, forced=None):
        cached = method in ("text_kv", "combined")
        buffered = method in ("image_kv", "image_kv_graph", "combined")
        policy = "adaptive" if method in ("adaptive", "combined") else "paper"
        self.group.reset(forced or policy)
        self.probe.score = None
        self.group.trunk = {"image_kv_graph": self.fixed_graph, "combined": self.combined_graph}.get(
            method, self.trunk
        )
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

        def infer(*args, **kwargs):
            start.record()
            with ExitStack() as contexts:
                if cached:
                    contexts.enter_context(self.text)
                if buffered:
                    contexts.enter_context(self.visual)
                value = self.paper(*args, **kwargs)
            end.record()
            return value

        self.model.autoregressive_infer_cfg = infer
        try:
            with redirect_stdout(self.quiet):
                torch.cuda.synchronize()
                tick = time.perf_counter()
                image = api.gen_one_img(
                    self.model, self.vae, self.tokenizer, self.encoder, prompt,
                    cfg_list=self.plan["cfg"], tau_list=self.plan["temperature"],
                    g_seed=seed, gt_leak=0, scale_schedule=SCHEDULE,
                    cfg_insertion_layer=[0], vae_type=32, sampling_per_bits=1, enable_positive_prompt=0,
                ).cpu().numpy()
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - tick) * 1000
        finally:
            self.model.autoregressive_infer_cfg = self.paper
            self.group.trunk = self.trunk

        if self.group.calls != 1 or [x.numel() for x in self.group.selected] != self.group.counts:
            raise RuntimeError("Unexpected grouped token budget")
        if cached and self.text.projections_per_layer != (1,) * len(self.text.forwards):
            raise RuntimeError(f"Unexpected per-layer projections: {self.text.projections_per_layer}")
        if policy == "adaptive" and forced is None and self.group.route_score is None:
            raise RuntimeError("Missing adaptive routing decision")
        if image.shape != (1024, 1024, 3) or image.dtype.name != "uint8":
            raise ValueError("Unexpected output image")
        row = dict(wall_ms=wall_ms, generation_ms=start.elapsed_time(end),
                   group_start_scale=self.group.first_scale + 1, route_score=self.group.route_score,
                   image_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        if cached:
            row["text_kv_projections"] = sum(self.text.projections_per_layer)
        return image, row

    def warm(self, length, prompts):
        self.group.reset()
        self.fixed_graph = self.combined_graph = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.fixed_graph = TextLengthGraph(self.trunk, self.visual, self.prefixes, length)
        self.combined_graph = AdaptiveReplay(self.trunk, self.visual, self.prefixes, length, self.text)
        # Two different prompts of the same length exercise address reuse across requests.
        for prompt in dict.fromkeys([prompts[0], prompts[-1]]):
            ref = self.render("lazyvar", prompt, 0)[1]["image_sha256"]
            for method in ("text_kv", "image_kv", "image_kv_graph"):
                if self.render(method, prompt, 0)[1]["image_sha256"] != ref:
                    raise RuntimeError(f"Warmup mismatch for {method}, length {length}")
            for route in ("paper", "early"):
                expected = self.render("adaptive", prompt, 0, route)[1]["image_sha256"]
                if self.render("combined", prompt, 0, route)[1]["image_sha256"] != expected:
                    raise RuntimeError(f"Combined graph mismatch for {route}, length {length}")
        if len(self.fixed_graph.stages) != len(self.prefixes) or len(self.combined_graph.stages) != len(self.prefixes)+1:
            raise RuntimeError("Not all fixed and adaptive graph stages were captured")
        self.combined_graph.prepared = True
        prompt = prompts[0]
        eager = self.render("adaptive", prompt, 11)[1]
        graphed = self.render("combined", prompt, 11)[1]
        if (eager["image_sha256"], eager["group_start_scale"]) != (graphed["image_sha256"], graphed["group_start_scale"]):
            raise RuntimeError("Adaptive decision or output changed with graph replay")


def save_pair(output, item, slot, seed, generator, shift):
    metadata = item["metadata"]
    index = item["source_index"]
    by_hash = {}
    rows = []
    # Six balanced orders also balance which method immediately precedes another.
    for position, step in enumerate((0, 1, 5, 2, 4, 3)):
        method = METHODS[(shift + step) % len(METHODS)]
        image, row = generator.render(method, metadata["prompt"], seed)
        folder = output / "images" / method / f"{index:05d}"
        (folder / "samples").mkdir(parents=True, exist_ok=True)
        if slot == 0:
            (folder / "metadata.jsonl").write_text(json.dumps(metadata) + "\n", encoding="utf-8")
        path = folder / "samples" / f"{slot:04d}.png"
        tmp = path.with_suffix(".partial.png")
        tmp.unlink(missing_ok=True)
        digest = row["image_sha256"]
        if digest in by_hash:
            os.link(by_hash[digest], tmp)
        elif not cv2.imwrite(str(tmp), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Could not save {tmp}")
        os.replace(tmp, path)
        by_hash[digest] = path
        rows.append(dict(method=method, source_index=index, seed=seed, position=position,
                         filename=path.relative_to(output).as_posix(), **row))
    return rows


def summarize(rows, output):
    groups = {m: {(r["source_index"], r["seed"]): r for r in rows if r["method"] == m} for m in METHODS}
    methods, comparisons = {}, {}
    for method, pairs in groups.items():
        wall = [r["wall_ms"] for r in pairs.values()]
        gen = [r["generation_ms"] for r in pairs.values()]
        methods[method] = dict(samples=len(wall), mean_wall_ms=statistics.mean(wall),
                               median_wall_ms=statistics.median(wall), mean_generation_ms=statistics.mean(gen),
                               median_generation_ms=statistics.median(gen),
                               early_group_images=sum(r["group_start_scale"] == 9 for r in pairs.values()))
        if method in CONTROL:
            ref = groups[CONTROL[method]]
            assert ref.keys() == pairs.keys()
            savings = [ref[k]["wall_ms"]-v["wall_ms"] for k, v in pairs.items()]
            ratios = [1-v["wall_ms"]/ref[k]["wall_ms"] for k, v in pairs.items()]
            mean_ref = statistics.mean(v["wall_ms"] for v in ref.values())
            comparisons[method] = dict(reference=CONTROL[method], mean_paired_saved_ms=statistics.mean(savings),
                                       median_paired_saved_ms=statistics.median(savings),
                                       reduction_of_mean_pct=100*statistics.mean(savings)/mean_ref,
                                       median_paired_reduction_pct=100*statistics.median(ratios))
    write_json(output / "latency.json", dict(methods=methods, comparisons=comparisons))
    labels = {"lazyvar": "原配置 LazyVAR", "adaptive": "自适应合组", "text_kv": "文本 KV 投影复用",
              "image_kv": "图像 KV 预分配", "image_kv_graph": "图像 KV 预分配 + CUDA Graph",
              "combined": "四项合并"}
    lines = ["# 全量 GenEval 推理耗时", "",
             f"每组 {len(groups['lazyvar'])} 张。端到端计时从文本编码开始，到 CPU 拿到图像结束。",
             "平均降幅按两组平均耗时计算，中位降幅按同一提示词和种子逐对计算。正值表示更快。", "",
             "| 配置 | 对照 | 平均耗时（ms） | 中位耗时（ms） | 平均降幅 | 配对中位降幅 |",
             "|---|---|---:|---:|---:|---:|"]
    for m, values in methods.items():
        comp = comparisons.get(m)
        ref = labels[comp["reference"]] if comp else "—"
        pct = f"{comp['reduction_of_mean_pct']:+.2f}% | {comp['median_paired_reduction_pct']:+.2f}%" if comp else "— | —"
        lines.append(f"| {labels[m]} | {ref} | {values['mean_wall_ms']:.2f} | {values['median_wall_ms']:.2f} | {pct} |")
    (output / "latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def run(output):
    plan = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert len(plan["items"]) == 553 and plan["seeds"] == [42, 137, 233, 509]
    manifest = dict(protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                    methods=list(METHODS), adaptive_threshold=THRESHOLD, seeds=plan["seeds"],
                    prompts=len(plan["items"]), images_per_method=len(plan["items"])*len(plan["seeds"]),
                    cfg=plan["cfg"], temperature=plan["temperature"], vae_compiled=False,
                    gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda,
                    wall_timer="Text encoding through image on CPU; excludes loading, graph preparation and PNG I/O.",
                    generation_timer="CUDA events around Infinity inference including VAE, after text encoding.")
    output.mkdir(parents=True, exist_ok=True)
    config = output / "protocol.json"
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise RuntimeError("Cannot resume a run with a different protocol")
    write_json(config, manifest)
    progress = output / "prompts"
    progress.mkdir(exist_ok=True)
    torch.manual_seed(42)
    with open(os.devnull, "w") as quiet:
        runner = Generator(output, plan, quiet)
        tokens = runner.tokenizer([x["metadata"]["prompt"] for x in plan["items"]],
                                  max_length=512, truncation=True)["input_ids"]
        by_length = defaultdict(list)
        for item, ids in zip(plan["items"], tokens):
            by_length[len(ids)].append(item)
        all_rows = []
        for length, batch in sorted(by_length.items()):
            warm = False
            for item in batch:
                idx = item["source_index"]
                checkpoint = progress / f"{idx:05d}.json"
                if checkpoint.exists():
                    rows = json.loads(checkpoint.read_text())
                    expected = {(m, s) for m in METHODS for s in plan["seeds"]}
                    if {(r["method"], r["seed"]) for r in rows} != expected or len(rows) != len(expected):
                        raise RuntimeError(f"Incomplete prompt checkpoint {idx}")
                    if any(not (output / r["filename"]).is_file() for r in rows):
                        raise RuntimeError(f"Missing images for finished prompt {idx}")
                else:
                    if not warm:
                        runner.warm(length, [v["metadata"]["prompt"] for v in batch])
                        print(f"Validated both routes and warmed exact text length {length}", flush=True)
                        warm = True
                    rows = []
                    for slot, seed in enumerate(plan["seeds"]):
                        shift = len(all_rows)//len(METHODS) + slot
                        rows.extend(save_pair(output, item, slot, seed, runner, shift))
                    write_json(checkpoint, rows)
                all_rows.extend(rows)
                done = len(all_rows) // (len(METHODS)*len(plan["seeds"]))
                write_json(output / "progress.json", dict(phase="generation", prompts_done=done,
                           prompts_total=len(plan["items"]), measured_images=len(all_rows)))
                if done == 1 or done % 10 == 0:
                    print(f"Formal prompts {done}/{len(plan['items'])}; timed images {len(all_rows)}", flush=True)
        summarize(all_rows, output)
        write_json(output / "progress.json", dict(phase="generation_complete", prompts_done=553,
                                                  measured_images=len(all_rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output.resolve())
