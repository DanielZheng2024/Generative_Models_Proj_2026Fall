"""Pack scale-causal visual K/V, optionally pruning history with LazyVAR's mask.

The persistent cache is unchanged. Each query scale reads its own history subset
and the retained current-group prefix. Packing is shared across CFG branches,
whose data and sequence boundaries remain separate.
"""

import math
from types import FunctionType

import torch
from torch.nn.functional import scaled_dot_product_attention


def history_center_map(schedule, start):
    """Global current-grid IDs at historical cell centers, in cache order."""
    if not 0 < start < len(schedule) or any(t != 1 or h < 1 or w < 1 for t, h, w in schedule):
        raise ValueError("Expected a nonempty image prefix and grouped image scales")
    starts, cursor = [], 0
    for shape in schedule:
        starts.append(cursor)
        cursor += math.prod(shape)
    rows = []
    for scale in range(start, len(schedule)):
        _, height, width = schedule[scale]
        rows.append([
            starts[scale] + ((2 * y + 1) * height // (2 * hh)) * width
            + (2 * x + 1) * width // (2 * hw)
            for _, hh, hw in schedule[:start] for y in range(hh) for x in range(hw)
        ])
    return torch.tensor(rows, dtype=torch.long)


def make_plan(history_keep, lengths, batch):
    """Build one varlen sequence per (CFG branch, query scale)."""
    if (history_keep.ndim != 2 or history_keep.shape[0] != len(lengths)
            or not lengths or any(n <= 0 for n in lengths) or batch < 1):
        raise ValueError("Invalid history mask, query lengths or batch")
    device = history_keep.device
    ends = torch.tensor(lengths, device=device).cumsum(0)
    current = torch.arange(sum(lengths), device=device)[None, :] < ends[:, None]
    visible = torch.cat((history_keep.bool(), current), dim=1)
    counts = visible.sum(dim=1).tolist()  # One request-level synchronization, not per layer.
    indices = visible.flatten().nonzero(as_tuple=False).flatten().remainder(visible.shape[1])

    def cumulative(values):
        return torch.tensor([0, *values], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)

    past = history_keep.shape[1]
    prefixes, cursor = [], 0
    for n in lengths:
        cursor += n
        prefixes.append(cursor)
    before = [past + n for n in prefixes]
    return {
        "indices": indices, "cu_q": cumulative(list(lengths) * batch),
        "cu_k": cumulative(counts * batch), "max_q": max(lengths), "max_k": max(counts),
        "counts": counts, "visible": visible,
        "stats": {
            "history_tokens_before": past, "query_lengths": list(lengths),
            "history_kept_per_scale": [n - end for n, end in zip(counts, prefixes)],
            "packed_kv_rows_before": sum(before), "packed_kv_rows_after": sum(counts),
            "query_key_pairs_before": sum(q * k for q, k in zip(lengths, before)),
            "query_key_pairs_after": sum(q * k for q, k in zip(lengths, counts)),
            "persistent_cache_pruned": False,
        },
    }


def packed_attention(q, k, v, plan, scale):
    """B,H,L,D -> one FlashAttention varlen call, without inter-scale leakage."""
    from flash_attn import flash_attn_varlen_func

    batch, heads, length, width = q.shape
    qb = q.transpose(1, 2).contiguous().reshape(-1, heads, width)
    kb = k.transpose(1, 2).contiguous().index_select(1, plan["indices"]).reshape(-1, heads, width)
    vb = v.transpose(1, 2).contiguous().index_select(1, plan["indices"]).reshape(-1, heads, width)
    out = flash_attn_varlen_func(
        qb, kb, vb, plan["cu_q"], plan["cu_k"], plan["max_q"], plan["max_k"],
        dropout_p=0, softmax_scale=scale, causal=False,
    )
    return out.reshape(batch, length, heads, width).transpose(1, 2)


class HistoryKV:
    """Request-scoped extension of the fixed PaperGroup, with original forwards restored.

    packed_full keeps all history; masked_history samples each scale's existing
    binary keep mask at the historical cell centers. No coarse-scale exemption,
    additional ranking, adaptive grouping, torch.compile or CUDA Graph is used.
    """

    def __init__(self, model, group):
        from paper_group import FIRST_SCALE

        if group.adaptive_threshold is not None or group.first_scale != FIRST_SCALE:
            raise ValueError("HistoryKV supports the fixed paper group only")
        self.group = group
        self.layers = tuple(block.sa for block in model.unregistered_blocks)
        original = self.layers[0].forward.__func__
        if any(layer.using_flash or layer.use_flex_attn or "forward" in layer.__dict__
               or layer.forward.__func__ is not original for layer in self.layers):
            raise ValueError("HistoryKV requires unmodified Infinity SDPA layers")
        if original.__globals__.get("slow_attn") is not scaled_dot_product_attention:
            raise ValueError("Unexpected Infinity attention implementation")
        # Copy the function's namespace, preserving all projection, RoPE, cache-write
        # and output code. Only this instance's SDPA call is dispatched differently.
        namespace = dict(original.__globals__, slow_attn=self.attention)
        patched = FunctionType(original.__code__, namespace, original.__name__,
                               original.__defaults__, original.__closure__)
        patched.__kwdefaults__ = original.__kwdefaults__
        self.forwards = tuple(patched.__get__(layer) for layer in self.layers)
        self.center_map = history_center_map(group.schedule, FIRST_SCALE).to(model.pos_start.device)
        self.starts, total = [], 0
        for shape in group.schedule:
            self.starts.append(total)
            total += math.prod(shape)
        self.total = total
        self.mode = "packed_full"
        self.active = False
        self.plan = None
        self.calls = 0

    def __enter__(self):
        if self.active or any("forward" in layer.__dict__ for layer in self.layers):
            raise RuntimeError("HistoryKV cannot be nested or combined with another attention patch")
        if self.mode not in ("packed_full", "masked_history"):
            raise ValueError(f"Unknown history KV mode: {self.mode}")
        if self.group.strategy != "paper":
            raise ValueError("HistoryKV requires the fixed paper strategy")
        self.plan, self.calls = None, 0
        self.active = True
        for layer, forward in zip(self.layers, self.forwards):
            layer.forward = forward
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for layer in self.layers:
            del layer.forward
            layer.cached_k = layer.cached_v = None
        self.active = False
        if exc_type is None and self.calls != len(self.layers):
            raise RuntimeError("Expected one grouped attention call per Transformer block")

    @property
    def stats(self):
        return None if self.plan is None else dict(self.plan["stats"], mode=self.mode)

    def attention(self, *, query, key, value, scale, attn_mask, dropout_p):
        if attn_mask is None:
            return scaled_dot_product_attention(query, key, value, scale=scale, dropout_p=dropout_p)
        group = self.group
        if (attn_mask is not group.mask or group.strategy != "paper" or dropout_p != 0
                or query.shape[2] != sum(group.counts)
                or key.shape[2] != group.prefix + sum(group.counts)):
            raise RuntimeError("Unexpected grouped attention layout")
        if self.plan is None:
            if len(group.selected) != len(group.counts):
                raise RuntimeError("LazyVAR must select the current tokens before packing history")
            if self.mode == "masked_history":
                keep = torch.zeros(self.total, dtype=torch.bool, device=query.device)
                for index, selected in enumerate(group.selected, group.first_scale):
                    keep[self.starts[index] + selected] = True
                history = keep[self.center_map]
            else:
                history = torch.ones_like(self.center_map, dtype=torch.bool)
            self.plan = make_plan(history, group.counts, query.shape[0])
        self.calls += 1
        return packed_attention(query.to(value.dtype), key.to(value.dtype), value, self.plan, scale)
