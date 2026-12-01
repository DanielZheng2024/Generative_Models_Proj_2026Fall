"""Compare three equal-budget selectors using the official Infinity-2B inference path."""
import itertools
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tools import run_infinity as api

from baseline import args
from experiment import BUDGETS, OUT as REFERENCE, PROMPTS, SCHEDULE, SEEDS
from speed_probe import Sequential

HERE = Path(__file__).resolve().parent
METHODS = ("original", "random", "neighbor")
REPEATS = 3
EXPLORATION = [0, 32, 23, 8]
SOURCE = "9f9fcd1de7ead377ddf1106db1249a35f3a59143"


class Selector(Sequential):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.rng = torch.Generator(device="cuda")

    def reset(self, seed):
        self.score = None
        self.previous = None
        self.trace = []
        self.rng.manual_seed(890311 + seed)

    def select(self, si, pn):
        scores = F.interpolate(self.score, size=pn[1:], mode="bilinear", align_corners=False)
        order = torch.argsort(scores.flatten(), descending=True, stable=True)
        budget = BUDGETS[si - 9]
        quota = EXPLORATION[si - 9]
        top = order[:budget]
        chosen = top
        added = top[:0]
        if quota and self.method != "original":
            observed = F.interpolate(self.previous, size=pn[1:], mode="nearest-exact").flatten().bool()
            eligible = ~observed
            eligible[top] = False
            if self.method == "random":
                priority = torch.rand(order.shape, device=order.device, generator=self.rng)
            else:
                total = F.avg_pool2d(scores, 3, stride=1, padding=1, divisor_override=1)
                count = F.avg_pool2d(torch.ones_like(scores), 3, stride=1, padding=1, divisor_override=1)
                priority = ((total - scores) / (count - 1)).flatten()
            added = torch.argsort(priority.masked_fill(~eligible, -torch.inf),
                                  descending=True, stable=True)[:quota]
            chosen = torch.cat((top[:-quota], torch.where(eligible[added], added, top[-quota:])))
        chosen = chosen.sort().values
        self.trace.append((top, chosen, added))
        if self.method != "original":
            observed_now = torch.zeros_like(scores)
            observed_now.flatten()[chosen] = 1
            self.previous = observed_now
        return chosen


def check_trace(trace, method):
    records = []
    previous = None
    for i, (top, chosen, added) in enumerate(trace):
        preferred, selected, explored = (x.tolist() for x in (top, chosen, added))
        assert len(set(selected)) == len(selected) == BUDGETS[i]
        expected = EXPLORATION[i] if method != "original" else 0
        assert len(explored) == expected
        assert set(selected) - set(preferred) == set(explored)
        assert set(preferred) - set(selected) == set(preferred[BUDGETS[i] - expected:])
        if expected:
            h, w = SCHEDULE[9 + i][1:]
            prev_h, prev_w = SCHEDULE[8 + i][1:]
            parents = {
                ((2 * (p // w) + 1) * prev_h // (2 * h)) * prev_w
                + ((2 * (p % w) + 1) * prev_w // (2 * w))
                for p in explored
            }
            assert parents.isdisjoint(previous)
        records.append(dict(scale=10 + i, selected=selected, explored=explored))
        previous = set(selected)
    assert len(records) == len(BUDGETS)
    return records


@torch.inference_mode()
def main():
    torch.cuda.set_device(0)
    print("PID", os.getpid(), "GPU", os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
    tokenizer, encoder = api.load_tokenizer(args.text_encoder_ckpt)
    vae = api.load_visual_tokenizer(args).eval()
    model = api.load_transformer(vae, args).eval()
    selectors = {method: Selector(method) for method in METHODS}
    start_decode = torch.cuda.Event(enable_timing=True)
    end_decode = torch.cuda.Event(enable_timing=True)
    decode = vae.decode

    def timed_decode(*a, **kw):
        start_decode.record()
        image = decode(*a, **kw)
        end_decode.record()
        return image

    vae.decode = timed_decode

    def run(method, prompt, seed):
        selector = selectors[method]
        selector.reset(seed)
        model.paired_probe = selector
        torch.cuda.synchronize()
        start = time.perf_counter()
        image = api.gen_one_img(model, vae, tokenizer, encoder, prompt, cfg_list=3, tau_list=0.5,
                                g_seed=seed, gt_leak=0, scale_schedule=SCHEDULE,
                                cfg_insertion_layer=[0], vae_type=32, sampling_per_bits=1).cpu().numpy()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return image, dict(seconds=elapsed, vae_ms=start_decode.elapsed_time(end_decode)), selector.trace

    for _ in range(2):
        for method in METHODS:
            run(method, PROMPTS[0][1], SEEDS[0])
    timings, cases = [], []
    orders = list(itertools.permutations(METHODS))
    for name, prompt in PROMPTS:
        for seed in SEEDS:
            case_id = len(cases)
            folder = HERE / "images" / f"{name}-{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            traces, outputs = {}, {}
            for repetition in range(REPEATS):
                order = orders[(case_id % 2) * 3 + repetition]
                for position, method in enumerate(order):
                    image, timing, trace = run(method, prompt, seed)
                    if repetition == 0:
                        traces[method] = check_trace(trace, method)
                        outputs[method] = image
                        assert image.shape == (1024, 1024, 3)
                        assert cv2.imwrite(str(folder / f"{method}.png"), image)
                    else:
                        assert np.array_equal(outputs[method], image), (name, seed, method, repetition)
                    timings.append(dict(prompt=name, seed=seed, method=method, repeat=repetition,
                                        order=position, **timing))
            assert all(traces[m][0] == traces["original"][0] for m in METHODS)
            previous = cv2.imread(str(REFERENCE / "images" / f"{name}-{seed}" / "skip.png"))
            assert np.array_equal(previous, outputs["original"]), (name, seed)
            cases.append(dict(prompt=name, seed=seed, original_equals_previous=True, traces=traces))
            print("COMPLETED", name, seed, len(timings), flush=True)

    result = dict(pid=os.getpid(), gpu=os.environ["CUDA_VISIBLE_DEVICES"], source=SOURCE,
                  prompts=PROMPTS, seeds=SEEDS, sizes=[list(p[1:]) for p in SCHEDULE],
                  budgets=BUDGETS, exploration=EXPLORATION, repeats=REPEATS, warmups_per_method=2,
                  timings=timings, cases=cases)
    (HERE / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    print("COMPLETE", len(timings), flush=True)


if __name__ == "__main__":
    main()
