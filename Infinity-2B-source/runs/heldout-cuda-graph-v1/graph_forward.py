"""Capture the existing Infinity Transformer and logits head one late scale at a time."""
import ast
import hashlib
import inspect
import textwrap
import time
from pathlib import Path

import torch

SOURCE_SHA = "553e4d315ef988fcc97aa4ccc69406c5ea6fcdc84689a78e94fcb413ba904c4e"


def build_forward(model, destination):
    plain = model.autoregressive_infer_cfg
    original = inspect.getmodule(plain)
    data = Path(original.__file__).read_bytes()
    assert hashlib.sha256(data).hexdigest() == SOURCE_SHA
    source = data.decode()
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Infinity")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == plain.__name__)
    index = source.splitlines(keepends=True)
    source = textwrap.dedent("".join(index[fn.lineno - 1:fn.end_lineno])) + "\n"
    start = source.index("        layer_idx = 0\n")
    stop = source.index("        if self.use_bit_label:\n", start)
    body = source[start:stop]
    layers_start = body.index("            for m in b.module:\n")
    layers_stop = body.index("        if (cfg != 1) and add_cfg_on_logits:")
    layers = body[layers_start:layers_stop].rstrip("\n")
    head = body[layers_stop:].rstrip()
    trunk = (
        "def late_transformer(self, last_stage, cond_BD_or_gss, ca_kv, stage_rope, cond_BD,\n"
        "                     attn_fn, scale_schedule, si, cfg, abs_cfg_insertion_layers,\n"
        "                     B, add_cfg_on_logits, tau_list):\n"
        "    layer_idx = 0\n"
        "    for b in self.block_chunks:\n"
        + textwrap.indent(textwrap.dedent(layers), "        ") + "\n"
        + textwrap.indent(textwrap.dedent(head), "    ") + "\n"
        "    return logits_BlV\n\n"
    )
    replacement = """        assert self.add_lvl_embeding_only_first_block and not self.use_flex_attn
        last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=need_to_pad)
        if probe is not None and si >= 9:
            selected = probe.select(si, pn)
            if selected is not None:
                last_stage = last_stage.index_select(1, selected)
                stage_rope = probe.select_rope(self.rope2d_freqs_grid, scale_schedule, si, selected)
        inputs = last_stage, cond_BD_or_gss, ca_kv, stage_rope, cond_BD
        fixed = attn_fn, scale_schedule, si, cfg, abs_cfg_insertion_layers, B, add_cfg_on_logits, tau_list
        if si >= 9:
            logits_BlV = self.late_runner(si, inputs, fixed)
        else:
            logits_BlV = late_transformer(self, *inputs, *fixed)

"""
    source = trunk + source[:start] + replacement + source[stop:]
    destination.write_text(source)
    namespace = vars(original).copy()
    exec(compile(source, str(destination), "exec"), namespace)
    return namespace[plain.__name__].__get__(model), namespace["late_transformer"].__get__(model)


class StageGraph:
    def __init__(self, fn, inputs, fixed, layers, copy_prefix):
        x, condition, (text, lengths, max_len), rope, cond = inputs
        self.graph = torch.cuda.CUDAGraph()
        self.original_prefix = [(sa.cached_k, sa.cached_v) for sa in layers]
        self.copy_prefix = copy_prefix
        self.layers = layers
        self.rope_key, rope_table = next(iter(rope.items()))
        self.static = (x.clone(), condition.clone(), text.clone(), lengths.clone(),
                       rope_table.clone(), cond.clone())
        self.max_len = max_len
        self.prefix = (
            [(k.clone(), v.clone()) for k, v in self.original_prefix]
            if copy_prefix else self.original_prefix
        )
        if copy_prefix:
            self.original_prefix = None
        sx, sc, st, sl, sr, sd = self.static

        def invoke():
            self.attach(self.prefix)
            # Keep all autocast conversions inside the captured graph, if needed.
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                return fn(sx, sc, (st, sl, max_len), {self.rope_key: sr}, sd, *fixed)

        current = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(current)
        with torch.cuda.stream(side):
            invoke()
            invoke()
        current.wait_stream(side)
        with torch.cuda.graph(self.graph, stream=side):
            self.output = invoke()
        self.present = [(sa.cached_k, sa.cached_v) for sa in layers]

    def attach(self, caches):
        for layer, (key, value) in zip(self.layers, caches):
            layer.cached_k, layer.cached_v = key, value

    def replay(self, inputs):
        x, condition, (text, lengths, max_len), rope, cond = inputs
        assert max_len == self.max_len
        for dst, src in zip(self.static, (x, condition, text, lengths, rope[self.rope_key], cond)):
            assert dst.shape == src.shape and dst.dtype == src.dtype
            dst.copy_(src)
        if self.copy_prefix:
            for sa, (k, v) in zip(self.layers, self.prefix):
                assert k.shape == sa.cached_k.shape and v.shape == sa.cached_v.shape
                k.copy_(sa.cached_k)
                v.copy_(sa.cached_v)
        else:
            assert all(sa.cached_k is k and sa.cached_v is v for sa, (k, v) in zip(self.layers, self.prefix))
        self.graph.replay()
        self.attach(self.present)
        return self.output


class LateRunner:
    def __init__(self, model, fn):
        self.fn = fn
        self.layers = [block.sa for block in model.unregistered_blocks]
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(4)]
        self.graphs = {}
        for start, end in self.events:
            start.record()
            end.record()
        torch.cuda.synchronize()

    def __call__(self, scale, inputs, fixed):
        start, end = self.events[scale-9]
        start.record()
        if self.mode == "eager":
            output = self.fn(*inputs, *fixed)
        else:
            key = self.budget, scale
            if key not in self.graphs:
                assert self.mode == "prepare", key
                original = [(sa.cached_k, sa.cached_v) for sa in self.layers]
                build_start = time.perf_counter()
                self.graphs[key] = StageGraph(self.fn, inputs, fixed, self.layers, copy_prefix=scale == 9)
                self.capture_ms.append((scale + 1, (time.perf_counter() - build_start) * 1000))
                self.graphs[key].attach(original)
            output = self.graphs[key].replay(inputs)
        end.record()
        return output

    def read(self):
        return [a.elapsed_time(b) for a, b in self.events]
