"""Run the three archived Infinity-2B inference paths on one GPU."""

import argparse
import itertools
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
MODES = {
    "dense": "Official dense",
    "original50": "Pruning only",
    "merged_compiled50": "Pruning + grouping + compiled VAE",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_weights(config, parser):
    missing = [str(path) for path in (config.model, config.vae) if not path.is_file()]
    text = config.text_encoder
    if not (text / "config.json").is_file():
        missing.append(str(text / "config.json"))
    if not any((text / name).is_file() for name in ("tokenizer.json", "spiece.model")):
        missing.append(f"{text}/tokenizer.json or spiece.model")
    names = ("model.safetensors", "pytorch_model.bin")
    if not any((text / name).is_file() for name in names):
        index = next((text / f"{name}.index.json" for name in names
                      if (text / f"{name}.index.json").is_file()), None)
        if index is None:
            missing.append(f"{text}/model.safetensors or a supported checkpoint index")
        else:
            for shard in sorted(set(read_json(index)["weight_map"].values())):
                if not (text / shard).is_file():
                    missing.append(str(text / shard))
    if missing:
        parser.error("missing weight files:\n  " + "\n  ".join(missing))


def summarize(rows, first):
    latency = [row["wall_ms"] for row in rows]
    return {
        "first_image": first,
        "steady_images": len(rows),
        "p50_ms": statistics.median(latency),
        "p90_ms": statistics.quantiles(latency, n=10, method="inclusive")[8]
        if len(latency) > 1 else latency[0],
        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
        "shared_allocator_peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = ROOT / "weights"
    parser.add_argument("--model", type=Path, default=weights / "infinity_2b_reg.pth")
    parser.add_argument("--vae", type=Path, default=weights / "infinity_vae_d32reg.pth")
    parser.add_argument("--text-encoder", type=Path, default=weights / "flan-t5-xl")
    parser.add_argument("--cache-dir", type=Path, help="Inductor and Triton cache root. Defaults to a new run's cache.")
    parser.add_argument("--output-dir", type=Path, help="Empty directory for JSON and three example images.")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index after CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--prompts", type=int, default=24, help="Number of frozen prompts. All use the same two seeds.")
    parser.add_argument("--warmups", type=int, default=2, help="Untimed steady-state warmups per method, including first image.")
    config = parser.parse_args()

    plan = read_json(RUNS / "group-vae-factorial-v1" / "protocol.json")
    if not 1 <= config.prompts <= len(plan["items"]):
        parser.error(f"--prompts must be between 1 and {len(plan['items'])}")
    if config.warmups < 1:
        parser.error("--warmups must be at least 1")
    check_weights(config, parser)

    if config.output_dir is None:
        parent = ROOT / "outputs"
        parent.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="inference-benchmark-", dir=parent))
    else:
        output = config.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            parser.error(f"--output-dir must be empty: {output}")
    cache = config.cache_dir.resolve() if config.cache_dir else output / "cache"
    cache_paths = (cache / "inductor", cache / "triton")
    empty_compile_cache = not any(path.is_dir() and any(path.iterdir()) for path in cache_paths)
    os.environ["TORCHINDUCTOR_CACHE_DIR"], os.environ["TRITON_CACHE_DIR"] = map(str, cache_paths)
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

    probe = RUNS / "scale10-pairs-v1"
    imports = (
        probe / "official-with-probe",
        probe,
        RUNS / "scale10-fullpath-timing",
        RUNS / "equal-budget-neighbors-v1",
        RUNS / "heldout-cuda-graph-v1",
        RUNS / "lazyvar-late-group-v1",
        RUNS / "fastest-validation-v1",
    )
    sys.path[:0] = map(str, imports)

    import torch
    import generate

    if not 0 <= config.device < torch.cuda.device_count():
        parser.error(f"CUDA device {config.device} is not available")
    torch.cuda.set_device(config.device)
    generate.args = argparse.Namespace(**vars(generate.args))
    generate.args.model_path = str(config.model.resolve())
    generate.args.vae_path = str(config.vae.resolve())
    generate.args.text_encoder_ckpt = str(config.text_encoder.resolve())
    generate.args.cache_dir = str(cache)
    print(f"Output: {output}", flush=True)
    with torch.inference_mode():
        torch.cuda.synchronize()
        started = time.perf_counter()
        pipeline = generate.Pipeline(plan, output / "instrumented_forward.py")
        torch.cuda.synchronize()
        load_ms = (time.perf_counter() - started) * 1000

        warmup_prompt = "a photo of an apple on a wooden table"
        warmups = {}
        for mode in MODES:
            torch.cuda.empty_cache()
            warmups[mode] = [
                pipeline.render(mode, 0, warmup_prompt)[1] for _ in range(config.warmups)
            ]
            print(f"First image {mode}: {warmups[mode][0]['wall_ms']:.2f} ms", flush=True)

        rows = []
        orders = tuple(itertools.permutations(MODES))
        for index, item in enumerate(plan["items"][:config.prompts]):
            prompt = item["metadata"]["prompt"]
            for seed_index, seed in enumerate(plan["seeds"]):
                pair = index * len(plan["seeds"]) + seed_index
                for position, mode in enumerate(orders[pair % len(orders)]):
                    image, measured = pipeline.render(mode, seed, prompt)
                    if image.shape != (1024, 1024, 3) or image.dtype.name != "uint8":
                        raise RuntimeError(f"Unexpected image format from {mode}: {image.shape}, {image.dtype}")
                    if pair == 0:
                        generate.save_image(output / f"{mode}.png", image)
                    rows.append({
                        "pair": pair, "source_index": item["source_index"], "seed": seed,
                        "prompt": prompt, "method": mode, "position": position, **measured,
                    })
            print(f"Paired prompts {index + 1}/{config.prompts}", flush=True)

    summary = {}
    dense_by_pair = {row["pair"]: row["wall_ms"] for row in rows if row["method"] == "dense"}
    for mode, label in MODES.items():
        selected = [row for row in rows if row["method"] == mode]
        stats = summarize(selected, warmups[mode][0])
        stats["paired_speedup_vs_dense"] = statistics.median(
            dense_by_pair[row["pair"]] / row["wall_ms"] for row in selected
        )
        summary[mode] = {"label": label, **stats}
        print(f"{label}: P50 {stats['p50_ms']:.2f} ms, P90 {stats['p90_ms']:.2f} ms, "
              f"peak allocated {stats['peak_allocated_bytes'] / 2**30:.2f} GiB", flush=True)

    generate.write_json(output / "report.json", {
        "gpu": torch.cuda.get_device_name(config.device),
        "gpu_memory_bytes": torch.cuda.get_device_properties(config.device).total_memory,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "model_load_ms": load_ms, "batch_size": 1, "resolution": [1024, 1024],
        "cfg": plan["cfg"], "temperature": plan["temperature"], "late_budget": plan["late_budget"],
        "measured_prompts": config.prompts, "seeds": plan["seeds"],
        "timer": "Text encoding through decoded image on CPU. Excludes loading and PNG writes.",
        "first_image_protocol": "First image for each method after shared model load, in method order.",
        "warmup_prompt": warmup_prompt, "warmup_seed": 0,
        "empty_compile_cache_at_start": empty_compile_cache, "cache_dir": str(cache),
        "summary": summary, "warmups": warmups, "rows": rows,
    })


if __name__ == "__main__":
    main()

