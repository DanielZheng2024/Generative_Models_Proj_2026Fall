"""Matched official Infinity samples with eager and graph execution of late Transformer stages."""
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from tools import run_infinity as api

import compare
from baseline import args
from experiment import SCHEDULE
from graph_forward import LateRunner, build_forward

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "heldout-budget-sweep-v1"
CONFIGS = list(itertools.product(("original", "neighbor"), ("100", "50")))
REPEATS = 2


@torch.inference_mode()
def main():
    protocol = (PRIOR / "protocol.json").read_bytes()
    plan = json.loads(protocol)
    torch.cuda.set_device(0)
    print("PID", os.getpid(), "GPU", os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
    tokenizer, encoder = api.load_tokenizer(args.text_encoder_ckpt)
    vae = api.load_visual_tokenizer(args).eval()
    model = api.load_transformer(vae, args).eval()
    forward, trunk = build_forward(model, HERE / "graph_autoregressive.py")
    model.autoregressive_infer_cfg = forward
    runner = LateRunner(model, trunk)
    model.late_runner = runner
    selectors = {method: compare.Selector(method) for method in ("original", "neighbor")}

    def run(mode, method, budget, text, seed):
        runner.mode, runner.budget = mode, budget
        selector = selectors[method]
        model.paired_probe = selector
        compare.BUDGETS = plan["budgets"][budget]
        compare.EXPLORATION = [0] + [int(k * plan["exploration_fraction"] + .5) for k in compare.BUDGETS[1:]]
        selector.reset(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        image = api.gen_one_img(model, vae, tokenizer, encoder, text, cfg_list=3, tau_list=.5,
                                g_seed=seed, gt_leak=0, scale_schedule=SCHEDULE,
                                cfg_insertion_layer=[0], vae_type=32, sampling_per_bits=1).cpu().numpy()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - start) * 1000
        return image, dict(wall_ms=wall_ms, late_transformer_ms=runner.read())

    text0, seed0 = plan["prompts"][0][1], plan["seeds"][0]
    for method, budget in CONFIGS:
        run("eager", method, budget, text0, seed0)
    rows, captures = [], []
    for prompt_id, (name, text) in enumerate(plan["prompts"]):
        runner.graphs.clear()
        torch.cuda.empty_cache()
        initial_alloc = torch.cuda.memory_allocated()
        for budget in ("100", "50"):
            print("CAPTURE", name, budget, flush=True)
            runner.capture_ms = []
            prepared, initial = run("prepare", "original", budget, text, seed0)
            old = cv2.imread(str(PRIOR / "images" / f"{name}-{seed0}" / f"original-{budget}.png"))
            assert np.array_equal(old, prepared), ("capture", name, budget, int(np.max(np.abs(old.astype(int)-prepared))))
            # Prime replay and allocator outside steady-state timing.
            warm, _ = run("graph", "original", budget, text, seed0)
            assert np.array_equal(old, warm), ("warm", name, budget)
            captures.append(dict(prompt=name, budget=int(budget), capture_per_scale_ms=runner.capture_ms,
                                 cold_graph_wall_ms=initial["wall_ms"],
                                 allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                                 graph_extra_live_bytes=torch.cuda.memory_allocated() - initial_alloc))
        for seed_id, seed in enumerate(plan["seeds"]):
            case = len(plan["seeds"]) * prompt_id + seed_id
            offset = case % len(CONFIGS)
            order = CONFIGS[offset:] + CONFIGS[:offset]
            for repeat in range(REPEATS):
                for j, (method, budget) in enumerate(order if repeat == 0 else order[::-1]):
                    old = cv2.imread(str(PRIOR / "images" / f"{name}-{seed}" / f"{method}-{budget}.png"))
                    modes = ("eager", "graph")
                    if (case + repeat) % 2:
                        modes = modes[::-1]
                    pair = {}
                    for mode in modes:
                        image, info = run(mode, method, budget, text, seed)
                        assert np.array_equal(old, image), (mode, method, budget, name, seed, repeat,
                                                            int(np.max(np.abs(old.astype(int)-image))))
                        pair[mode] = image
                        rows.append(dict(prompt=name, seed=seed, mode=mode, method=method, budget=int(budget),
                                         repeat=repeat, position=j, matches_prior=True, **info))
                    assert np.array_equal(pair["eager"], pair["graph"])
            print("COMPLETED", name, seed, len(rows), flush=True)
    result = dict(pid=os.getpid(), gpu=os.environ["CUDA_VISIBLE_DEVICES"], source=compare.SOURCE,
                  protocol_sha256=hashlib.sha256(protocol).hexdigest(), budgets=plan["budgets"],
                  repeats=REPEATS, captures=captures, peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(), rows=rows)
    (HERE / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    print("COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
