"""Use fixed addresses for image K/V and optionally replay Infinity's Transformer stages."""

import inspect
from textwrap import dedent
import time

import torch


class LayerBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.key = self.value = None

    def append(self, key, value, prefix):
        end = prefix + key.shape[2]
        if self.key is None:
            self.key = key.new_empty((*key.shape[:2], self.capacity, key.shape[-1]))
            self.value = value.new_empty((*value.shape[:2], self.capacity, value.shape[-1]))
        if end > self.capacity:
            raise RuntimeError(f"Image KV prefix {end} exceeds capacity {self.capacity}")
        self.key[:, :, prefix:end].copy_(key)
        self.value[:, :, prefix:end].copy_(value)
        return self.views(end)

    def views(self, length):
        if not length:
            return None, None
        return self.key[:, :, :length], self.value[:, :, :length]

    def bytes(self):
        return sum(t.nbytes for t in (self.key, self.value) if t is not None)


def buffered_attention(forward):
    source = dedent(inspect.getsource(forward))
    begin = source.index("    if self.caching:")
    end = source.index("    if self.using_flash:\n", begin)
    source = source[:begin] + """    if self.caching:
        prefix = 0 if self.cached_k is None else self.cached_k.shape[2]
        k, v = self._lazyvar_visual_kv.append(k, v, prefix)
        self.cached_k, self.cached_v = k, v

""" + source[end:]
    namespace = forward.__globals__.copy()
    exec(compile(source, inspect.getfile(forward), "exec"), namespace)
    return namespace[forward.__name__]


class VisualKV:
    """Give the original attention layers request-scoped access to shared storage."""

    def __init__(self, model, capacity):
        self.layers = tuple(block.sa for block in model.unregistered_blocks)
        forward = self.layers[0].forward.__func__
        if any(layer.using_flash or layer.use_flex_attn or layer.forward.__func__ is not forward
               or "forward" in layer.__dict__ for layer in self.layers):
            raise ValueError("Preallocated image KV expects Infinity's standard SDPA layers")
        patched = buffered_attention(forward)
        self.buffers = tuple(LayerBuffer(capacity) for _ in self.layers)
        self.forwards = tuple(patched.__get__(layer) for layer in self.layers)

    def __enter__(self):
        for layer, buffer, forward in zip(self.layers, self.buffers, self.forwards):
            layer._lazyvar_visual_kv = buffer
            layer.forward = forward
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for layer in self.layers:
            del layer.forward
            del layer._lazyvar_visual_kv
            layer.cached_k = layer.cached_v = None

    def attach_prefix(self, length):
        for layer, buffer in zip(self.layers, self.buffers):
            layer.cached_k, layer.cached_v = buffer.views(length)

    def bytes(self):
        return sum(buffer.bytes() for buffer in self.buffers)


class StageReplay:
    def __init__(self, runner, inputs, fixed):
        hidden, _, _, rope, _ = inputs
        self.hidden = hidden.clone()
        self.scale = fixed[2]
        self.rope_key, rope_table = next(iter(rope.items()))
        self.dynamic_rope = len(fixed) == 9  # The merged group passes the scale-causal mask.
        self.rope = {self.rope_key: rope_table.clone()} if self.dynamic_rope else rope
        self.prefix = runner.prefixes[self.scale]
        self.present = self.prefix + hidden.shape[1]
        self.graph = torch.cuda.CUDAGraph()

        def run():
            runner.cache.attach_prefix(self.prefix)
            condition, text, cond = runner.shared
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                return runner.trunk(self.hidden, condition, text, self.rope, cond, *fixed)

        started = time.perf_counter()
        current = torch.cuda.current_stream()
        runner.stream.wait_stream(current)
        with torch.cuda.stream(runner.stream):
            run()
            run()
        current.wait_stream(runner.stream)
        with torch.cuda.graph(self.graph, pool=runner.pool, stream=runner.stream):
            self.output = run()
        runner.capture_ms[self.scale + 1] = (time.perf_counter() - started) * 1000

    def replay(self, hidden, rope):
        self.hidden.copy_(hidden)
        if self.dynamic_rope:
            self.rope[self.rope_key].copy_(rope[self.rope_key])
        self.graph.replay()
        return self.output


class TextLengthGraph:
    """Capture one ordered set of stages at the original packed text length."""

    def __init__(self, trunk, cache, prefixes, text_length):
        self.trunk = trunk
        self.cache = cache
        self.prefixes = prefixes
        self.text_length = text_length
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.stages = {}
        self.shared = None
        self.capture_ms = {}
        self.next_scale = 0

    def set_condition(self, condition, text, cond):
        packed, offsets, length = text
        if length != self.text_length or offsets.shape != (3,) or packed.shape[0] != 2 * length:
            raise ValueError("CUDA Graph expects batch 1 with two equal-length CFG text branches")
        if self.shared is None:
            static_text = torch.empty_like(packed), torch.empty_like(offsets), length
            self.shared = torch.empty_like(condition), static_text, torch.empty_like(cond)
        static_condition, (static_packed, static_offsets, _), static_cond = self.shared
        static_condition.copy_(condition)
        static_cond.copy_(cond)
        static_offsets.copy_(offsets)
        static_packed.copy_(packed)

    def __call__(self, *args):
        inputs, fixed = args[:5], args[5:]
        hidden, condition, text, rope, cond = inputs
        scale = fixed[2]
        if scale != self.next_scale:
            raise RuntimeError(f"Shared CUDA Graph pool expected scale {self.next_scale}, got {scale}")
        if scale == 0:
            self.set_condition(condition, text, cond)
        if scale not in self.stages:
            self.stages[scale] = StageReplay(self, inputs, fixed)
        stage = self.stages[scale]
        output = stage.replay(hidden, rope)
        self.cache.attach_prefix(stage.present)
        self.next_scale = (scale + 1) % len(self.prefixes)
        return output


class GraphedTrunk:
    """Reuse image K/V across text lengths, with a separate graph pool for each length."""

    def __init__(self, trunk, cache, prefixes):
        self.trunk = trunk
        self.cache = cache
        self.prefixes = prefixes
        self.by_length = {}
        self.active = None
        self.prepared = False

    def __call__(self, *args):
        scale = args[7]
        if scale == 0:
            length = args[2][2]
            if length not in self.by_length:
                if self.prepared:
                    raise RuntimeError(f"Text length {length} was not captured before measurement")
                self.by_length[length] = TextLengthGraph(self.trunk, self.cache, self.prefixes, length)
            self.active = self.by_length[length]
        return self.active(*args)
