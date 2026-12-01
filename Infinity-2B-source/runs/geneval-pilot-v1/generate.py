"""Generate three paired Infinity-2B arms in the official GenEval PNG layout."""
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import cv2
import torch
from tools import run_infinity as api

import compare
from baseline import args
from experiment import SCHEDULE

HERE = Path(__file__).resolve().parent
METHODS = ("dense", "original50", "neighbor50")


@torch.inference_mode()
def main():
    protocol = (HERE / "protocol.json").read_bytes()
    plan = json.loads(protocol)
    torch.cuda.set_device(0)
    print("PID", os.getpid(), "GPU", os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
    tokenizer, encoder = api.load_tokenizer(args.text_encoder_ckpt)
    vae = api.load_visual_tokenizer(args).eval()
    model = api.load_transformer(vae, args).eval()
    selectors = {"original50": compare.Selector("original"), "neighbor50": compare.Selector("neighbor")}
    compare.BUDGETS = plan["late_budget"]
    compare.EXPLORATION = plan["exploration"]

    def run(method, seed, prompt):
        selector = selectors.get(method)
        model.paired_probe = selector
        if selector is not None:
            selector.reset(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        image = api.gen_one_img(model, vae, tokenizer, encoder, prompt, cfg_list=plan["cfg"],
                                tau_list=plan["temperature"], g_seed=seed, gt_leak=0,
                                scale_schedule=SCHEDULE, cfg_insertion_layer=[0], vae_type=32,
                                sampling_per_bits=1, enable_positive_prompt=0).cpu().numpy()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - start) * 1000
        trace = compare.check_trace(selector.trace, selector.method) if selector is not None else None
        return image, wall_ms, trace

    for _ in range(2):
        for method in METHODS:
            run(method, 0, "a photo of an apple on a wooden table")
    cases = []
    orders = tuple(itertools.permutations(METHODS))
    for i, item in enumerate(plan["items"]):
        metadata = item["metadata"]
        for j, seed in enumerate(plan["seeds"]):
            s10 = {}
            order = orders[(2 * i + j) % len(orders)]
            for position, method in enumerate(order):
                folder = HERE / "images" / f"{i * len(METHODS) + METHODS.index(method):05d}"
                (folder / "samples").mkdir(parents=True, exist_ok=True)
                (folder / "metadata.jsonl").write_text(json.dumps(metadata) + "\n", encoding="utf-8")
                path = folder / "samples" / f"{j:04d}.png"
                image, wall_ms, trace = run(method, seed, metadata["prompt"])
                assert image.shape == (1024, 1024, 3)
                assert cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if trace is not None:
                    s10[method] = trace[0]["selected"]
                cases.append(dict(method=method, seed=seed, position=position, prompt=metadata["prompt"],
                                  tag=metadata["tag"], source_index=item["source_index"],
                                  filename=path.relative_to(HERE).as_posix(), wall_ms=wall_ms))
            assert s10["original50"] == s10["neighbor50"]
        print("COMPLETED", i + 1, metadata["tag"], len(cases), flush=True)
    out = dict(pid=os.getpid(), gpu=os.environ["CUDA_VISIBLE_DEVICES"], source=compare.SOURCE,
               protocol_sha256=hashlib.sha256(protocol).hexdigest(), rows=cases)
    (HERE / "generation.json").write_text(json.dumps(out, indent=2) + "\n")
    print("GENERATION COMPLETE", len(cases), flush=True)


if __name__ == "__main__":
    main()
