"""Profile the first nine scales and isolate one representative CUDA Graph."""

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from generate import FACTORIAL, FULL, Pipeline, save_image, write_json
from graph_forward import StageGraph

STAGE = 8
METHOD = "merged_compiled50"


class EarlyRunner:
    def __init__(self, pipeline):
        self.model = pipeline.model
        self.trunk = pipeline.trunk
        self.layers = [block.sa for block in self.model.unregistered_blocks]
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(9)]
        for start, end in self.events:
            start.record()
            end.record()
        self.graph = None
        self.capture_wall_ms = None
        self.graph_allocated_delta_bytes = None
        self.mode = "plain"

    def __call__(self, scale, inputs, fixed):
        if self.mode == "plain":
            return self.trunk(*inputs, *fixed)
        start, end = self.events[scale]
        start.record()
        if scale != STAGE or self.mode == "eager":
            output = self.trunk(*inputs, *fixed)
        else:
            rope = inputs[3]
            key = str(tuple(fixed[1]))
            inputs = (*inputs[:3], {key: rope[key]}, inputs[4])
            if self.graph is None:
                assert self.mode == "capture"
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                t0 = time.perf_counter()
                original = [(sa.cached_k, sa.cached_v) for sa in self.layers]
                self.graph = StageGraph(self.trunk, inputs, fixed, self.layers, copy_prefix=True)
                self.graph.attach(original)
                torch.cuda.synchronize()
                self.capture_wall_ms = (time.perf_counter() - t0) * 1000
                self.graph_allocated_delta_bytes = torch.cuda.memory_allocated() - before
            output = self.graph.replay(inputs)
        end.record()
        return output

    def read(self):
        return [start.elapsed_time(end) for start, end in self.events]


@torch.inference_mode()
def main():
    torch.cuda.set_device(0)
    full = json.loads((FULL / "protocol.json").read_text())
    sample = json.loads((FACTORIAL / "protocol.json").read_text())["items"]
    plan = Path("instrumented_forward.py")
    pipe = Pipeline(full, plan)
    early = EarlyRunner(pipe)
    pipe.model.early_runner = early
    text = plan.read_text()
    target = "logits_BlV = late_transformer(self, *inputs, *fixed)"
    assert text.count(target) == 1
    text = text.replace(target, "logits_BlV = self.early_runner(si, inputs, fixed)")
    plan.write_text(text)
    namespace = pipe.forward.__func__.__globals__.copy()
    exec(compile(text, str(plan), "exec"), namespace)
    saved_forward = pipe.forward
    pipe.forward = namespace["autoregressive_infer_cfg"].__get__(pipe.model)
    groups = defaultdict(list)
    for item in sample:
        prompt = item["metadata"]["prompt"]
        encoded = pipe.tokenizer(prompt, truncation=True, max_length=512)
        groups[len(encoded["input_ids"])].append(item)
    matching = max(groups.values(), key=len)[:6]
    assert len(matching) >= 3
    print("MATCHING TEXT LENGTH", [item["source_index"] for item in matching], flush=True)
    checks = {item["source_index"] for item in matching}
    chosen = matching + [item for item in sample if item["source_index"] not in checks][:12-len(matching)]
    warm = matching[0]["metadata"]["prompt"]
    pipe.render(METHOD, 0, warm)
    pipe.render(METHOD, 0, warm)
    original = {}
    rows = []
    Path("images").mkdir(exist_ok=True)
    for item in chosen:
        for seed in (42, 137):
            index, prompt = item["source_index"], item["metadata"]["prompt"]
            early.mode = "eager"
            image, timing = pipe.render(METHOD, seed, prompt)
            rows.append(dict(source_index=index, seed=seed, mode="profile", early_transformer_ms=early.read(), **timing))
            original[index, seed] = image
            save_image(Path("images") / f"{index:04d}-{seed}.png", image)
            if len(rows) == 1:
                current_forward = pipe.forward
                pipe.forward = saved_forward
                uninstrumented, _ = pipe.render(METHOD, seed, prompt)
                assert np.array_equal(uninstrumented, image)
                pipe.forward = current_forward
    early.mode = "capture"
    check, cold = pipe.render(METHOD, 42, warm)
    cold_equal = np.array_equal(check, original[matching[0]["source_index"], 42])
    if not cold_equal:
        save_image(Path("images") / f'{matching[0]["source_index"]:04d}-42-capture.png', check)
    print("CAPTURE MS", early.capture_wall_ms, "PIXEL EQUAL", cold_equal, flush=True)
    for i, item in enumerate(matching):
        for j, seed in enumerate((42, 137)):
            index, prompt = item["source_index"], item["metadata"]["prompt"]
            order = ("eager", "graph") if (i + j) % 2 == 0 else ("graph", "eager")
            for mode in order:
                early.mode = mode
                image, timing = pipe.render(METHOD, seed, prompt)
                is_match = np.array_equal(image, original[index, seed])
                rows.append(dict(source_index=index, seed=seed, mode=mode, pixel_equal=is_match,
                                 early_transformer_ms=early.read(), **timing))
                if not is_match:
                    save_image(Path("images") / f"{index:04d}-{seed}-{mode}.png", image)
    write_json(Path("measurements.json"), dict(stage=STAGE+1, capture_wall_ms=early.capture_wall_ms,
                                               graph_allocated_delta_bytes=early.graph_allocated_delta_bytes,
                                               cold_first_graph=dict(cold, pixel_equal=cold_equal),
                                               pid=os.getpid(), rows=rows))


if __name__ == "__main__":
    main()
