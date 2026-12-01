"""Reuse Infinity's projected text K/V within one image generation."""

import inspect
from textwrap import dedent


def cached_forward(forward):
    source = dedent(inspect.getsource(forward))
    projection, = (line for line in source.splitlines()
                   if line.startswith("    kv_compact = F.linear(kv_compact, weight=self.mat_kv.weight,"))
    replacement = f"""    entry = self._lazyvar_text_kv
    if entry is None or entry[0] is not ca_kv:
        {projection.strip()}
        self._lazyvar_text_kv = ca_kv, kv_compact
        self._lazyvar_text_kv_projections += 1
    else:
        kv_compact = entry[1]"""
    source = source.replace(projection, replacement)
    namespace = forward.__globals__.copy()
    exec(compile(source, inspect.getfile(forward), "exec"), namespace)
    return namespace[forward.__name__]


class TextKVCache:
    """Patch only Transformer cross-attention for the duration of one request."""

    def __init__(self, model):
        layers = tuple(block.ca for block in model.unregistered_blocks)
        source = layers[0].forward.__func__
        if any(layer.for_attn_pool or layer.cos_attn or layer.forward.__func__ is not source for layer in layers):
            raise ValueError("Text KV cache expects Infinity's regular cross-attention layers")
        reuse = cached_forward(source)
        self.forwards = [(layer, layer.__dict__.get("forward"), reuse.__get__(layer)) for layer in layers]
        self.projections_per_layer = ()

    def __enter__(self):
        for layer, _, forward in self.forwards:
            layer._lazyvar_text_kv = None
            layer._lazyvar_text_kv_projections = 0
            layer.forward = forward
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.projections_per_layer = tuple(layer._lazyvar_text_kv_projections for layer, _, _ in self.forwards)
        for layer, previous, _ in self.forwards:
            del layer._lazyvar_text_kv
            del layer._lazyvar_text_kv_projections
            if previous is None:
                del layer.forward
            else:
                layer.forward = previous
