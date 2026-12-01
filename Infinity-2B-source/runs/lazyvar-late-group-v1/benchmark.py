"""Pair the native sequential path with frozen sequential and merged last scales."""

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
from group import LateGroup, build_forward, group_mask

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "geneval-pilot-v1"
MODES = ("sequential", "frozen", "merged")


@torch.inference_mode()
def main():
    protocol = (HERE / "protocol.json").read_bytes()
    plan = json.loads(protocol)
    assert tuple(plan["methods"]) == MODES
    torch.cuda.set_device(0)
    print("PID", os.getpid(), "GPU", os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
    assert group_mask(3, 2, 1, "cpu").int().tolist() == [[1, 1, 1, 1, 1, 0]] * 2 + [[1] * 6]
    tokenizer, encoder = api.load_tokenizer(args.text_encoder_ckpt)
    vae = api.load_visual_tokenizer(args).eval()
    model = api.load_transformer(vae, args).eval()
    forward, trunk = build_forward(model, HERE / "instrumented_forward.py")
    model.autoregressive_infer_cfg = forward
    compare.BUDGETS = plan["late_budget"]
    compare.EXPLORATION = plan["exploration"]
    selector = compare.Selector("original")
    model.paired_probe = selector
    runner = LateGroup(model, trunk, selector, compare.BUDGETS)
    model.late_runner = runner
    rows = []

    def run(mode, seed, text):
        selector.reset(seed)
        runner.reset(mode)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        image = api.gen_one_img(model, vae, tokenizer, encoder, text, cfg_list=plan["cfg"],
                                tau_list=plan["temperature"], g_seed=seed, gt_leak=0,
                                scale_schedule=SCHEDULE, cfg_insertion_layer=[0], vae_type=32,
                                sampling_per_bits=1).cpu().numpy()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - begin) * 1000
        idx = [chosen.tolist() for _, chosen, _ in selector.trace]
        idx += [value.tolist() for value in runner.selection]
        assert [len(set(values)) for values in idx] == compare.BUDGETS
        assert runner.calls == (1 if mode == "merged" else 2)
        return image, ms, runner.elapsed(), idx

    for mode in MODES:
        run(mode, plan["seeds"][0], plan["items"][0]["metadata"]["prompt"])
    orders = tuple(itertools.permutations(MODES))
    for i, item in enumerate(plan["items"]):
        meta = item["metadata"]
        for j, seed in enumerate(plan["seeds"]):
            selections, images = {}, {}
            start = len(rows)
            for position, mode in enumerate(orders[(2*i+j) % len(orders)]):
                image, wall_ms, trunk_ms, indices = run(mode, seed, meta["prompt"])
                images[mode], selections[mode] = image, indices
                if mode == "sequential":
                    reference = PILOT / "images" / f'{3*item["pilot_index"]+1:05d}' / "samples" / f"{j:04d}.png"
                    assert np.array_equal(image, cv2.imread(str(reference))), (i, seed)
                folder = HERE / "images" / f"{3*i + MODES.index(mode):05d}"
                (folder / "samples").mkdir(parents=True, exist_ok=True)
                (folder / "metadata.jsonl").write_text(json.dumps(meta) + "\n")
                target = folder / "samples" / f"{j:04d}.png"
                assert cv2.imwrite(str(target), image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                rows.append(dict(method=mode, seed=seed, position=position, prompt=meta["prompt"], tag=meta["tag"],
                                 source_index=item["source_index"], filename=target.relative_to(HERE).as_posix(),
                                 wall_ms=wall_ms, trunk_ms=trunk_ms,
                                 transformer_calls=2 if mode != "merged" else 1))
            assert selections["frozen"] == selections["merged"]
            assert selections["frozen"][:2] == selections["sequential"][:2]
            for row in rows[start:]:
                pixel_delta = images[row["method"]].astype(np.int16) - images["frozen"].astype(np.int16)
                row.update(mae_vs_frozen=float(np.abs(pixel_delta).mean()),
                           exact_vs_frozen=not np.any(pixel_delta))
        print("COMPLETED", i+1, meta["tag"], len(rows), flush=True)
    result = dict(protocol_sha256=hashlib.sha256(protocol).hexdigest(), pid=os.getpid(),
                  gpu=os.environ["CUDA_VISIBLE_DEVICES"], rows=rows)
    (HERE / "generation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
