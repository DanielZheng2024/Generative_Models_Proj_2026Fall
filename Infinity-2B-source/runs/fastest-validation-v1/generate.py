"""Validate the exact merged + compiled pipeline and remeasure its reference paths."""

import csv
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from tools import run_infinity as api

import compare
from baseline import args
from experiment import SCHEDULE
from group import LateGroup, build_forward

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "geneval-full-v1"
FACTORIAL = HERE.parent / "group-vae-factorial-v1"
METHODS = ("dense", "original50", "merged_compiled50")
ORDERS = tuple(itertools.permutations(METHODS))


def write_json(path, item):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(item, indent=2) + "\n")
    tmp.replace(path)


class Pipeline:
    def __init__(self, plan, source):
        self.plan = plan
        self.tokenizer, self.encoder = api.load_tokenizer(args.text_encoder_ckpt)
        self.vae = api.load_visual_tokenizer(args).eval()
        self.model = api.load_transformer(self.vae, args).eval()
        self.official = self.model.autoregressive_infer_cfg
        self.forward, self.trunk = build_forward(self.model, source)
        compare.BUDGETS, compare.EXPLORATION = plan["late_budget"], plan["exploration"]
        self.selector = compare.Selector("original")
        self.runner = LateGroup(self.model, self.trunk, self.selector, compare.BUDGETS)
        self.model.late_runner = self.runner
        torch._inductor.config.compile_threads = 4
        self.eager_decode = self.vae.decode
        self.compiled_decode = torch.compile(self.eager_decode, fullgraph=True, dynamic=False)

    def render(self, method, seed, prompt, budget=None):
        grouped = method == "merged_compiled50"
        dense = method == "dense"
        self.vae.decode = self.compiled_decode if grouped else self.eager_decode
        self.model.autoregressive_infer_cfg = self.forward if grouped else self.official
        self.model.paired_probe = None if dense else self.selector
        if not dense:
            compare.BUDGETS = self.plan["late_budget"] if budget is None else budget
            self.runner.budget = compare.BUDGETS
            self.selector.reset(seed)
        self.runner.reset("merged" if grouped else "sequential")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        image = api.gen_one_img(
            self.model, self.vae, self.tokenizer, self.encoder, prompt, cfg_list=self.plan["cfg"],
            tau_list=self.plan["temperature"], g_seed=seed, gt_leak=0, scale_schedule=SCHEDULE,
            cfg_insertion_layer=[0], vae_type=32, sampling_per_bits=1,
            enable_positive_prompt=0,
        ).cpu().numpy()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        if grouped:
            assert self.runner.calls == 1
        return image, dict(wall_ms=ms, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved())


def save_image(path, image):
    assert image.shape == (1024, 1024, 3)
    tmp = path.with_suffix(".tmp.png")
    assert cv2.imwrite(str(tmp), image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    tmp.replace(path)


def references():
    with (FULL / "per-image.csv").open(encoding="utf-8-sig") as stream:
        return {(int(r["source_index"]), int(r["seed"]), r["method"]): FULL / r["filename"]
                for r in csv.DictReader(stream) if r["method"] in METHODS[:2]}


def verify(image, file):
    assert np.array_equal(image, cv2.imread(str(file))), file


def benchmark(pipe, plan, warmup):
    sample = json.loads((FACTORIAL / "protocol.json").read_text())["items"]
    refs = references()
    rows = []
    for i, item in enumerate(sample):
        index = item["source_index"]
        for j, seed in enumerate((42, 137)):
            for position, method in enumerate(ORDERS[(2*i+j) % len(ORDERS)]):
                image, measured = pipe.render(method, seed, item["metadata"]["prompt"])
                if method in METHODS[:2]:
                    verify(image, refs[index, seed, method])
                rows.append(dict(source_index=index, seed=seed, method=method, position=position,
                                 **measured))
        print("TIMING PROMPT", i+1, len(sample), flush=True)
    write_json(Path("paired-timing.json"), dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                                               pid=os.getpid(), warmup=warmup, rows=rows))


@torch.inference_mode()
def main():
    shard = int(sys.argv[1])
    raw = (FULL / "protocol.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == json.loads((FACTORIAL / "protocol.json").read_text())["gen_eval_protocol_sha256"]
    plan = json.loads(raw)
    torch.cuda.set_device(0)
    print("PID", os.getpid(), "GPU", os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
    fitter = Pipeline(plan, Path("instrumented_forward.py"))
    warm_prompt = "a photo of an apple on a wooden table"
    warmup = {}
    for method in (METHODS if shard == 0 else METHODS[-1:]):
        torch.cuda.empty_cache()
        warmup[method] = [fitter.render(method, 0, warm_prompt)[1] for _ in range(2)]
    write_json(Path("warmup.json"), warmup)
    print("WARM", warmup, flush=True)
    if shard == 0 and not Path("paired-timing.json").exists():
        benchmark(fitter, plan, warmup)

    Path("prompts").mkdir(exist_ok=True)
    rows = []
    work = [item for item in plan["items"] if item["source_index"] % 4 == shard]
    for i, item in enumerate(work):
        index, metadata = item["source_index"], item["metadata"]
        record = Path("prompts") / f"{index:04d}.json"
        if not record.is_file():
            folder = Path("images") / f"{index:05d}"
            folder.joinpath("samples").mkdir(parents=True, exist_ok=True)
            folder.joinpath("metadata.jsonl").write_text(json.dumps(metadata) + "\n")
            local = []
            for slot, seed in enumerate(plan["seeds"]):
                start_epoch = time.time()
                image, measured = fitter.render(METHODS[-1], seed, metadata["prompt"])
                target = folder / "samples" / f"{slot:04d}.png"
                save_image(target, image)
                local.append(dict(source_index=index, seed=seed, tag=metadata["tag"],
                                  prompt=metadata["prompt"], filename=target.as_posix(),
                                  epoch=start_epoch, pid=os.getpid(), gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                                  **measured))
            write_json(record, local)
        local = json.loads(record.read_text())
        assert len(local) == len(plan["seeds"]) and all(Path(r["filename"]).is_file() for r in local)
        rows.extend(local)
        print("PROMPT COMPLETE", index, i+1, len(work), flush=True)
    write_json(Path("generation.json"), dict(protocol_sha256=digest, rows=rows))


if __name__ == "__main__":
    main()
