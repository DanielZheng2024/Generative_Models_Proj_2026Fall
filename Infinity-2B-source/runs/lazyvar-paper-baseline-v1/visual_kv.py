"""Use preallocated per-layer buffers for image K/V."""

import inspect
from textwrap import dedent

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

