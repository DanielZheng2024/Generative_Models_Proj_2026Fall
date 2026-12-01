"""Test the last two LazyVAR scales with a shared pre-group latent."""

import inspect

import torch
from torch.nn import functional as F

from graph_forward import build_forward as build_trunk


def build_forward(model, destination):
    original = inspect.getmodule(model.autoregressive_infer_cfg)
    build_trunk(model, destination)
    source = destination.read_text()

    def replace(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)

    replace("B, add_cfg_on_logits, tau_list):", "B, add_cfg_on_logits, tau_list, attention_mask=None):")
    replace("attn_bias_or_two_vector=None,", "attn_bias_or_two_vector=attention_mask,")
    replace(
        "        if probe is not None and si >= 9:\n            selected = probe.select(si, pn)\n",
        """        if self.late_runner.grouped and si >= 11:
            last_stage, selected, stage_rope = self.late_runner.select(
                si, last_stage, summed_codes, probe.score, scale_schedule,
                vae_scale_schedule, vae.quantizer.z_interplote_up, bs // B)
        elif probe is not None and si >= 9:
            selected = probe.select(si, pn)
""",
    )
    replace("before_update = summed_codes.clone() if probe is not None and 8 <= si < 12 else None",
            "before_update = summed_codes.clone() if probe is not None and 8 <= si < (11 if self.late_runner.grouped else 12) else None")
    # The frozen 13th-scale input has already been derived at the start of the group.
    replace(
        "                last_stage = F.interpolate(summed_codes, size=vae_scale_schedule[si+1]",
        """                if self.late_runner.grouped and si == 11:
                    continue
                last_stage = F.interpolate(summed_codes, size=vae_scale_schedule[si+1]""",
    )
    replace(
        "        last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=need_to_pad)",
        """        if not (self.late_runner.grouped and si == 12):
            last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=need_to_pad)""",
    )
    destination.write_text(source)
    namespace = vars(original).copy()
    exec(compile(source, str(destination), "exec"), namespace)
    return (namespace["autoregressive_infer_cfg"].__get__(model),
            namespace["late_transformer"].__get__(model))


def select_band(score, grid, budget, offset):
    values = F.interpolate(score, size=grid, mode="bilinear", align_corners=False)
    order = torch.argsort(values.flatten(), descending=True, stable=True)
    return order[offset:offset + budget].sort().values


def group_mask(prefix, first, second, device):
    mask = torch.ones((first + second, prefix + first + second), dtype=torch.bool, device=device)
    mask[:first, prefix + first:] = False
    return mask


class LateGroup:
    def __init__(self, model, trunk, selector, budget):
        assert not model.apply_spatial_patchify and not model.use_flex_attn and len(budget) == 4
        self.model = model
        self.trunk = trunk
        self.selector = selector
        self.budget = budget
        self.layers = [block.sa for block in model.unregistered_blocks]
        assert len(self.layers) == 32 and not any(sa.using_flash for sa in self.layers)
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in range(2)]

    def reset(self, mode):
        self.mode = mode
        self.grouped = mode != "sequential"
        self.next_input = self.next_rope = self.pending = None
        self.selection = []
        self.calls = 0

    def select(self, scale, current, latent, score, schedule, vae_schedule, resize_mode, branches):
        tables = self.model.rope2d_freqs_grid
        if scale == 12:
            return self.next_input, self.selection[1], self.next_rope
        assert scale == 11 and len(schedule) == 13 and all(pn[0] == 1 for pn in schedule)
        first_count, second_count = self.budget[-2:]
        first = select_band(score, schedule[11][1:], first_count, second_count)
        second = select_band(score, schedule[12][1:], second_count, 0)
        self.selection = [first, second]
        next_latent = F.interpolate(latent, size=vae_schedule[12], mode=resize_mode)
        next_tokens = next_latent.squeeze(-3).flatten(2).transpose(1, 2)
        x = self.model.word_embed(self.model.norm0_ve(next_tokens)).repeat(branches, 1, 1)
        x = self.model.add_lvl_embeding(x, 12, schedule, need_to_pad=0)
        self.next_input = x.index_select(1, second)
        self.next_rope = self.selector.select_rope(tables, schedule, 12, second)
        current_rope = self.selector.select_rope(tables, schedule, 11, first)
        return current.index_select(1, first), first, current_rope

    def __call__(self, scale, inputs, fixed):
        if scale < 11:
            return self.trunk(*inputs, *fixed)
        if scale == 12 and self.mode == "merged":
            assert self.pending is not None
            result, self.pending = self.pending, None
            return result
        start, end = self.events[scale - 11]
        if self.mode == "merged":
            x, modulation, text, rope, cond = inputs
            schedule = fixed[1]
            assert fixed[-1][11] == fixed[-1][12]
            first, second = self.budget[-2:]
            prefix = self.layers[0].cached_k.shape[2]
            assert all(sa.cached_k.shape[2] == prefix for sa in self.layers)
            mask = group_mask(prefix, first, second, x.device)
            key = str(tuple(schedule))
            merged_rope = {key: torch.cat((rope[key], self.next_rope[key][..., -second:, :]), dim=4)}
            inputs = torch.cat((x, self.next_input), dim=1), modulation, text, merged_rope, cond
            start.record()
            outputs = self.trunk(*inputs, *fixed, mask)
            end.record()
            output, self.pending = outputs.split((first, second), dim=1)
        else:
            start.record()
            output = self.trunk(*inputs, *fixed)
            end.record()
        self.calls += 1
        return output

    def elapsed(self):
        return sum(start.elapsed_time(end) for start, end in self.events[:self.calls])
