"""Replay either adaptive route with request-specific cross-attention K/V."""

import torch
from torch.nn import functional as F

from paper_group import EARLY_FIRST_SCALE
from text_kv_cache import TextKVCache
from visual_kv import StageReplay, TextLengthGraph


class GraphTextKV(TextKVCache):
    def refresh(self, text, buffers):
        """Project the current CFG conditioning once before replay, into fixed addresses."""
        packed = text[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for i, (layer, _, _) in enumerate(self.forwards):
                bias = torch.cat((layer.zero_k_bias, layer.v_bias))
                kv = F.linear(packed, layer.mat_kv.weight, bias).view(
                    packed.shape[0], 2, layer.num_heads, layer.head_dim
                )
                if i == len(buffers):
                    buffers.append(kv)
                else:
                    buffers[i].copy_(kv)
                layer._lazyvar_text_kv = text, buffers[i]
                layer._lazyvar_text_kv_projections += 1


class AdaptiveReplay(TextLengthGraph):
    """One ordered pool for the common prefix and one for each possible suffix."""

    def __init__(self, trunk, visual, prefixes, length, text_cache):
        super().__init__(trunk, visual, prefixes, length)
        self.prefix_pool = self.pool
        self.standard_pool = torch.cuda.graph_pool_handle()
        self.early_pool = torch.cuda.graph_pool_handle()
        self.text_cache = text_cache
        self.projected = []
        self.prepared = False

    def __call__(self, *args):
        inputs, fixed = args[:5], args[5:]
        hidden, condition, text, rope, cond = inputs
        scale = fixed[2]
        merged = len(fixed) == 9
        if scale != self.next_scale:
            raise RuntimeError(f"Expected scale {self.next_scale}, received {scale}")
        if scale == 0:
            self.set_condition(condition, text, cond)
            self.text_cache.refresh(self.shared[1], self.projected)

        key = scale, merged
        if key not in self.stages:
            if self.prepared:
                raise RuntimeError(f"Unexpected graph capture in a measured request: {key}")
            if scale < EARLY_FIRST_SCALE:
                self.pool = self.prefix_pool
            elif merged and scale == EARLY_FIRST_SCALE:
                self.pool = self.early_pool
            else:
                self.pool = self.standard_pool
            self.stages[key] = StageReplay(self, inputs, fixed)

        stage = self.stages[key]
        output = stage.replay(hidden, rope)
        self.cache.attach_prefix(stage.present)
        self.next_scale = 0 if merged else scale + 1
        return output
