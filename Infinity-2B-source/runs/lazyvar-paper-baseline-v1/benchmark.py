"""Benchmark fixed and adaptive LazyVAR grouping on Infinity-2B."""

import argparse
from collections import Counter
import hashlib
import itertools
import os
from pathlib import Path
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
PROBE = RUNS / "scale10-pairs-v1"
sys.path[:0] = list(map(str, (
    PROBE / "official-with-probe", PROBE, ROOT,
    RUNS / "heldout-cuda-graph-v1", RUNS / "lazyvar-late-group-v1",
    RUNS / "fastest-validation-v1", RUNS / "scale10-fullpath-timing",
    RUNS / "equal-budget-neighbors-v1",
)))

from benchmark_inference import check_weights, read_json, summarize


MODES = ("dense", "lazyvar_paper")
COMPARISON_MODES = ("lazyvar_paper", "lazyvar_paper_compiled", "project_eager", "project_compiled")
CACHE_MODES = ("lazyvar_paper", "lazyvar_paper_text_kv_cache")
VISUAL_MODES = ("lazyvar_paper", "lazyvar_paper_visual_kv", "lazyvar_paper_visual_kv_graph")
HISTORY_MODES = ("lazyvar_paper", "lazyvar_paper_packed_full", "lazyvar_paper_masked_history")
GROUPING_STRATEGIES = {"lazyvar_paper": "paper", "lazyvar_early": "early", "lazyvar_adaptive": "adaptive"}
WARMUP_PROMPT = "a photo of an apple on a wooden table"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = ROOT / "weights"
    parser.add_argument("--model", type=Path, default=weights / "infinity_2b_reg.pth")
    parser.add_argument("--vae", type=Path, default=weights / "infinity_vae_d32reg.pth")
    parser.add_argument("--text-encoder", type=Path, default=weights / "flan-t5-xl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=24)
    parser.add_argument("--warmups", type=int, default=3)
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--compare-project", action="store_true",
                             help="Compare the paper and project groups with eager and compiled VAE decoding")
    experiments.add_argument("--adaptive-grouping", action="store_true",
                             help="Compare fixed four-scale, fixed five-scale and adaptive grouping with eager VAE")
    experiments.add_argument("--compare-text-kv-cache", action="store_true",
                             help="Compare paper LazyVAR with and without cross-attention text KV reuse")
    experiments.add_argument("--compare-visual-kv", action="store_true",
                             help="Compare paper LazyVAR, preallocated image KV and CUDA Graph replay")
    experiments.add_argument("--compare-history-kv", action="store_true",
                             help="Compare paper LazyVAR, packed full history and mask-pruned packed history")
    parser.add_argument("--adaptive-update-threshold", type=float, default=0.02,
                        help="Group from scale 9 if the scale-8 update-index P90 is at most this value")
    config = parser.parse_args()
    plan = read_json(RUNS / "group-vae-factorial-v1" / "protocol.json")
    if not 1 <= config.prompts <= len(plan["items"]) or config.warmups < 1:
        parser.error(f"Use 1–{len(plan['items'])} prompts and at least one warmup")
    if config.adaptive_grouping and not 0 <= config.adaptive_update_threshold <= 2:
        parser.error("--adaptive-update-threshold must be between 0 and 2")
    check_weights(config, parser)
    output = config.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error(f"Output directory must be empty: {output}")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    modes = MODES
    if config.compare_project:
        modes = COMPARISON_MODES
    elif config.adaptive_grouping:
        modes = tuple(GROUPING_STRATEGIES)
    elif config.compare_text_kv_cache:
        modes = CACHE_MODES
    elif config.compare_visual_kv:
        modes = VISUAL_MODES
    elif config.compare_history_kv:
        modes = HISTORY_MODES
    reference = modes[0]
    if config.compare_project:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(output / "cache" / "inductor")
        os.environ["TRITON_CACHE_DIR"] = str(output / "cache" / "triton")

    import numpy as np
    import torch
    from tools import run_infinity as api

    from baseline import args
    from experiment import Probe, SCHEDULE
    from generate import save_image, write_json
    from paper_group import EARLY_FIRST_SCALE, FIRST_SCALE, RETENTION, PaperGroup, build_paper_forward

    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    torch.cuda.set_device(0)
    model_args = argparse.Namespace(**vars(args))
    model_args.model_path = str(config.model.resolve())
    model_args.vae_path = str(config.vae.resolve())
    model_args.text_encoder_ckpt = str(config.text_encoder.resolve())
    model_args.cache_dir = str(output / "cache")
    torch.manual_seed(42)

    with torch.inference_mode():
        started = time.perf_counter()
        tokenizer, encoder = api.load_tokenizer(model_args.text_encoder_ckpt)
        vae = api.load_visual_tokenizer(model_args).eval()
        model = api.load_transformer(vae, model_args).eval()
        torch.cuda.synchronize()
        load_ms = (time.perf_counter() - started) * 1000

        dense = model.autoregressive_infer_cfg
        paper, trunk = build_paper_forward(model, output / "instrumented_forward.py")
        threshold = config.adaptive_update_threshold if config.adaptive_grouping else None
        group = model.paper_group = PaperGroup(model, trunk, SCHEDULE, adaptive_threshold=threshold)
        paper_counts, paper_offsets = group.counts, group.offsets
        probe = Probe()
        print(f"LazyVAR retained tokens: {paper_counts}, ranking offsets: {paper_offsets}", flush=True)
        eager_decode = vae.decode
        if config.compare_history_kv:
            from history_kv import HistoryKV

            history_cache = HistoryKV(model, group)
        if config.compare_text_kv_cache:
            from text_kv_cache import TextKVCache

            text_cache = TextKVCache(model)
        if config.compare_visual_kv:
            from visual_kv import GraphedTrunk, VisualKV

            visual_cache = VisualKV(model, group.prefix + sum(paper_counts))
            prompts = [WARMUP_PROMPT, *(item["metadata"]["prompt"] for item in plan["items"][:config.prompts])]
            encoded = tokenizer(prompts, max_length=512, truncation=True)
            prompts_by_length = {}
            for prompt, tokens in zip(prompts, encoded["input_ids"]):
                prompts_by_length.setdefault(len(tokens), prompt)
            print(f"CUDA Graph text lengths: {sorted(prompts_by_length)}", flush=True)
            prefixes = tuple(itertools.accumulate((h * w for _, h, w in SCHEDULE[:FIRST_SCALE]), initial=0))
            graphed_trunk = GraphedTrunk(trunk, visual_cache, prefixes)
        if config.compare_project:
            import compare
            from group import LateGroup, build_forward

            project_forward, project_trunk = build_forward(model, output / "project_forward.py")
            compare.BUDGETS, compare.EXPLORATION = plan["late_budget"], plan["exploration"]
            selector = compare.Selector("original")
            model.late_runner = LateGroup(model, project_trunk, selector, compare.BUDGETS)
            torch._inductor.config.compile_threads = 4
            compiled_decode = torch.compile(eager_decode, fullgraph=True, dynamic=False)

        def render(method, seed, prompt):
            lazy = method.startswith("lazyvar_")
            project = method.startswith("project_")
            cached_text = method == CACHE_MODES[1]
            buffered_visual = method in VISUAL_MODES[1:]
            graph_visual = method == VISUAL_MODES[2]
            packed_history = method in HISTORY_MODES[1:]
            decode = compiled_decode if method.endswith("_compiled") else eager_decode
            infer = paper if lazy else dense
            group.reset(GROUPING_STRATEGIES.get(method, "paper"))
            group.trunk = graphed_trunk if graph_visual else trunk
            probe.score = None
            model.paired_probe = probe if lazy else None
            if config.compare_project:
                selector.reset(seed)
                model.late_runner.reset("merged")
            if project:
                infer = project_forward
                model.paired_probe = selector
            start, end, decode_start, decode_end = (torch.cuda.Event(enable_timing=True) for _ in range(4))

            def timed_infer(*args, **kwargs):
                start.record()
                if cached_text:
                    with text_cache:
                        result = infer(*args, **kwargs)
                elif buffered_visual:
                    with visual_cache:
                        result = infer(*args, **kwargs)
                elif packed_history:
                    history_cache.mode = "packed_full" if method == HISTORY_MODES[1] else "masked_history"
                    with history_cache:
                        result = infer(*args, **kwargs)
                else:
                    result = infer(*args, **kwargs)
                end.record()
                return result

            def timed_decode(*args, **kwargs):
                decode_start.record()
                result = decode(*args, **kwargs)
                decode_end.record()
                return result

            model.autoregressive_infer_cfg = timed_infer
            vae.decode = timed_decode
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
            image = api.gen_one_img(
                model, vae, tokenizer, encoder, prompt, cfg_list=plan["cfg"],
                tau_list=plan["temperature"], g_seed=seed, gt_leak=0,
                scale_schedule=SCHEDULE, cfg_insertion_layer=[0], vae_type=32,
                sampling_per_bits=1, enable_positive_prompt=0,
            ).cpu().numpy()
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - tick) * 1000
            if lazy and (group.calls != 1 or [idx.numel() for idx in group.selected] != group.counts):
                raise RuntimeError("Unexpected LazyVAR group call count or token count")
            if project and model.late_runner.calls != 1:
                raise RuntimeError("Unexpected project group call count")
            if image.shape != (1024, 1024, 3) or image.dtype.name != "uint8":
                raise RuntimeError(f"Unexpected image format: {image.shape}, {image.dtype}")
            stats = {
                "wall_ms": wall_ms, "generation_ms": start.elapsed_time(end),
                "vae_ms": decode_start.elapsed_time(decode_end),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            if packed_history:
                stats["history_kv"] = history_cache.stats
            if config.adaptive_grouping:
                if group.strategy == "adaptive" and group.route_score is None:
                    raise RuntimeError("Adaptive grouping did not make a routing decision")
                stats.update(group_start_scale=group.first_scale + 1,
                             transformer_calls=group.first_scale + group.calls,
                             route_update_p90=group.route_score)
            if cached_text:
                counts = text_cache.projections_per_layer
                if any(count != 1 for count in counts):
                    raise RuntimeError(f"Expected one text KV projection per layer, got {counts}")
                stats["text_kv_projections"] = sum(counts)
            return image, stats

        warmups = {}
        for method in modes:
            torch.cuda.empty_cache()
            if method == VISUAL_MODES[2]:
                graph_allocated_before = torch.cuda.memory_allocated()
                graph_reserved_before = torch.cuda.memory_reserved()
            warmups[method] = [render(method, 0, WARMUP_PROMPT)[1] for _ in range(config.warmups)]
            if method == VISUAL_MODES[2]:
                graph_prepare_requests = {next(iter(graphed_trunk.by_length)): warmups[method][0]}
                for length, prompt in prompts_by_length.items():
                    if length not in graphed_trunk.by_length:
                        graph_prepare_requests[length] = render(method, 0, prompt)[1]
                        print(f"Captured CUDA Graphs for text length {length}", flush=True)
                if (set(graphed_trunk.by_length) != set(prompts_by_length)
                        or any(len(replay.stages) != len(prefixes) for replay in graphed_trunk.by_length.values())):
                    raise RuntimeError("Expected every Transformer stage and text length to be captured in warmup")
                graphed_trunk.prepared = True
                torch.cuda.empty_cache()
                graph_allocated_delta = torch.cuda.memory_allocated() - graph_allocated_before
                graph_reserved_delta = torch.cuda.memory_reserved() - graph_reserved_before
            print(f"Warmed {method}", flush=True)

        rows = []
        orders = tuple(itertools.permutations(modes))
        for prompt_idx, item in enumerate(plan["items"][:config.prompts]):
            prompt = item["metadata"]["prompt"]
            for seed_idx, seed in enumerate(plan["seeds"]):
                pair = prompt_idx * len(plan["seeds"]) + seed_idx
                images = {}
                for position, method in enumerate(orders[pair % len(orders)]):
                    image, stats = render(method, seed, prompt)
                    if config.compare_text_kv_cache or config.compare_visual_kv or config.compare_history_kv:
                        stats["image_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
                    if config.compare_visual_kv or config.compare_history_kv:
                        images[method] = image
                    if pair == 0:
                        if image.std() <= 2:
                            raise RuntimeError(f"Unexpected near-constant image from {method}")
                        save_image(output / f"{method}.png", image)
                    rows.append(dict(pair=pair, source_index=item["source_index"], prompt=prompt,
                                     seed=seed, method=method, position=position, **stats))
                if config.compare_visual_kv or config.compare_history_kv:
                    ref_image = images[reference].astype(np.int16)
                    for row in rows[-len(modes):]:
                        difference = np.abs(images[row["method"]].astype(np.int16) - ref_image)
                        row["pixel_mae_vs_reference"] = float(difference.mean())
                        row["max_channel_delta_vs_reference"] = int(difference.max())
            print(f"Paired prompts {prompt_idx + 1}/{config.prompts}", flush=True)

    summary = {}
    reference_by_pair = {row["pair"]: row for row in rows if row["method"] == reference}
    for method in modes:
        selected = [row for row in rows if row["method"] == method]
        stats = summarize(selected, warmups[method][0])
        stats["generation_p50_ms"] = statistics.median(row["generation_ms"] for row in selected)
        stats["vae_p50_ms"] = statistics.median(row["vae_ms"] for row in selected)
        if config.adaptive_grouping:
            stats["group_start_counts"] = dict(Counter(row["group_start_scale"] for row in selected))
        if config.compare_text_kv_cache or config.compare_visual_kv or config.compare_history_kv:
            stats["pixel_exact_vs_reference"] = sum(
                reference_by_pair[row["pair"]]["image_sha256"] == row["image_sha256"] for row in selected
            )
        if config.compare_visual_kv or config.compare_history_kv:
            stats["pixel_mae_p50_vs_reference"] = statistics.median(row["pixel_mae_vs_reference"] for row in selected)
        for timer in ("wall_ms", "generation_ms"):
            stats[f"paired_speedup_{timer}"] = statistics.median(
                reference_by_pair[row["pair"]][timer] / row[timer] for row in selected
            )
        summary[method] = stats
        print(f"{method}: P50 {stats['p50_ms']:.2f} ms, P90 {stats['p90_ms']:.2f} ms, "
              f"generation P50 {stats['generation_p50_ms']:.2f} ms", flush=True)

    write_json(output / "report.json", {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "model_load_ms": load_ms, "batch_size": 1, "resolution": [1024, 1024],
        "cfg": plan["cfg"], "temperature": plan["temperature"], "scale_schedule": SCHEDULE,
        "measured_prompts": config.prompts, "seeds": plan["seeds"],
        "wall_timer": "Text encoding through RGB image on CPU; excludes loading and PNG writes.",
        "generation_timer": "CUDA events around Infinity inference and VAE, after text encoding and before CPU transfer.",
        "reference_method": reference,
        "lazyvar": {
            "group_one_based": list(range(FIRST_SCALE + 1, len(SCHEDULE) + 1)),
            "retention_ratios": list(RETENTION), "kept_tokens": paper_counts,
            "cumulative_rank_offsets": paper_offsets, "rounding": "nearest integer",
            "attention": "PyTorch SDPA with a scale-causal mask; cross-attention uses FlashAttention.",
            "samples_only_retained_tokens": True,
        },
        "method_settings": {
            method: {"vae_compiled": method.endswith("_compiled"), "text_kv_cached": method == CACHE_MODES[1],
                     "visual_kv_preallocated": method in VISUAL_MODES[1:], "cuda_graph": method == VISUAL_MODES[2],
                     "history_kv": ("packed_full" if method == HISTORY_MODES[1] else "masked_history")
                     if method in HISTORY_MODES[1:] else None}
            for method in modes
        },
        "project": {"group_one_based": [12, 13], "kept_tokens": plan["late_budget"]}
        if config.compare_project else None,
        "adaptive_grouping": {
            "decision_after_scale": EARLY_FIRST_SCALE,
            "score": "Spatial P90 of 1 - cosine_similarity(latent_after_scale_7, latent_after_scale_8)",
            "early_if_score_at_most": threshold,
            "early_group_one_based": list(range(EARLY_FIRST_SCALE + 1, len(SCHEDULE) + 1)),
            "early_kept_tokens": group.plans[EARLY_FIRST_SCALE][0],
        } if config.adaptive_grouping else None,
        "text_kv_cache": {
            "scope": "one image, Transformer cross-attention only",
            "cross_attention_layers": len(text_cache.forwards),
            "transformer_calls_per_image": FIRST_SCALE + 1,
        } if config.compare_text_kv_cache else None,
        "visual_kv": {
            "buffer_bytes": visual_cache.bytes(),
            "graph_conditioning": "Exact text length, no padding",
            "graph_capture_setup_ms_by_text_length": {
                length: replay.capture_ms for length, replay in graphed_trunk.by_length.items()
            },
            "graph_prepare_requests": graph_prepare_requests,
            "graph_allocated_delta_bytes": graph_allocated_delta,
            "graph_reserved_delta_bytes": graph_reserved_delta,
            "memory_protocol": "Graph deltas measured around graph warmup after eager buffer allocation. "
                               "Per-method peak counters include resources resident in the shared process.",
        } if config.compare_visual_kv else None,
        "summary": summary, "warmups": warmups, "rows": rows,
    })


if __name__ == "__main__":
    main()
