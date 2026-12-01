"""Fixed and adaptive LazyVAR scale grouping on the pinned Infinity-2B model."""

import inspect
from itertools import accumulate

import torch
from torch.nn import functional as F

from experiment import Probe
from group import build_forward, select_band


FIRST_SCALE = 9  # Zero-based index of scale 10.
EARLY_FIRST_SCALE = FIRST_SCALE - 1
RETENTION = (0.20, 0.10, 0.05, 0.01)


def build_paper_forward(model, destination):
    original = inspect.getmodule(model.autoregressive_infer_cfg)
    build_forward(model, destination)
    source = destination.read_text()

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise RuntimeError(f"Archived Infinity forward no longer matches: {old!r}")
        source = source.replace(old, new)

    replace(
        "    resume = probe is not None and probe.prefix is not None\n"
        "    for si, pn in enumerate(scale_schedule):   # si: i-th segment\n"
        "        if resume and si < 9:\n"
        "            continue\n"
        "        if probe is not None and si == 9:\n"
        "            last_stage, summed_codes = probe.fork(self, rng, last_stage, summed_codes)\n",
        "    group = self.paper_group\n"
        "    for si, pn in enumerate(scale_schedule):\n"
        "        group_start = group.first_scale\n",
    )
    replace(
        "before_update = summed_codes.clone() if probe is not None and 8 <= si < (11 if self.late_runner.grouped else 12) else None",
        "before_update = summed_codes.clone() if group.needs_score(si) else None",
    )
    start = source.index("        if not (self.late_runner.grouped and si == 12):\n")
    stop = source.index("        inputs = last_stage,", start)
    source = source[:start] + """        if si <= group_start:
            last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=need_to_pad)
        if si >= group_start:
            last_stage, selected, stage_rope = group.select(
                si, last_stage, summed_codes, probe.score, vae.quantizer.z_interplote_up, bs // B)
""" + source[stop:]
    replace("if si >= 9:\n            logits_BlV = self.late_runner(si, inputs, fixed)",
            "if si >= group_start:\n            logits_BlV = group(si, inputs, fixed)")
    replace("logits_BlV = late_transformer(self, *inputs, *fixed)",
            "logits_BlV = group.trunk(*inputs, *fixed)")
    replace("                if self.late_runner.grouped and si == 11:\n                    continue",
            "                if si >= group_start:\n                    continue")
    replace("                    probe.observe_update(before_update, summed_codes)",
            "                    probe.observe_update(before_update, summed_codes)\n"
            "                    group.observe_score(si, probe.score)")

    # Sample only the retained tokens and scatter their quantized residuals back to the image grid.
    start = source.index("            if selected is not None:\n                # The native bit sampler")
    stop = source.index("            tmp_bs, tmp_seq_len = logits_BlV.shape[:2]\n", start)
    source = source[:start] + source[stop:]
    replace("                idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1)",
            "                grid = pn[1:] if selected is None else (1, selected.numel())\n"
            "                idx_Bld = idx_Bld.reshape(B, *grid, -1)")
    replace(
        "                mask = codes.new_zeros(pn[1] * pn[2])\n"
        "                mask[selected] = 1\n"
        "                codes = codes * mask.reshape(1, 1, 1, pn[1], pn[2])",
        "                residual = codes.new_zeros((*codes.shape[:3], pn[1] * pn[2]))\n"
        "                residual.index_copy_(-1, selected, codes.flatten(start_dim=-2))\n"
        "                codes = residual.reshape(*codes.shape[:3], *pn[1:])",
    )

    destination.write_text(source)
    namespace = vars(original).copy()
    exec(compile(source, str(destination), "exec"), namespace)
    return (namespace["autoregressive_infer_cfg"].__get__(model),
            namespace["late_transformer"].__get__(model))


def paper_budget(schedule):
    areas = [h * w for _, h, w in schedule[FIRST_SCALE:]]
    if len(areas) != len(RETENTION):
        raise ValueError("LazyVAR's Infinity baseline expects four grouped scales")
    counts = [round(area * fraction) for area, fraction in zip(areas, RETENTION)]
    # Eq. (10) expresses the counts of later scales in finest-grid units. Eq. (11)
    # uses that cumulative count as an offset in the current scale's ranking.
    finest = areas[-1]
    offsets = [round(sum(count * finest / area for count, area in zip(counts[i+1:], areas[i+1:])))
               for i in range(len(areas))]
    if any(count < 1 or count + offset > area for count, offset, area in zip(counts, offsets, areas)):
        raise ValueError("Paper retention and rank offsets do not fit this scale schedule")
    return counts, offsets


def causal_mask(prefix, counts, device):
    last_visible = torch.tensor(list(accumulate(counts, initial=prefix))[1:], device=device)
    visible = last_visible.repeat_interleave(torch.tensor(counts, device=device), output_size=sum(counts))
    return torch.arange(prefix + sum(counts), device=device)[None, :] < visible[:, None]


class PaperGroup:
    def __init__(self, model, trunk, schedule, *, adaptive_threshold=None):
        if (model.apply_spatial_patchify or model.use_flex_attn or not model.use_bit_label
                or any(block.sa.using_flash for block in model.unregistered_blocks)
                or any(p != 1 for p, _, _ in schedule)):
            raise ValueError("PaperGroup requires Infinity-2B's 2D bit-label SDPA path")
        self.model = model
        self.trunk = trunk
        self.schedule = schedule
        self.adaptive_threshold = adaptive_threshold
        self.key = str(tuple(schedule))
        counts, offsets = paper_budget(schedule)
        self.plans = {FIRST_SCALE: self.make_plan(FIRST_SCALE, counts, offsets)}
        if adaptive_threshold is not None:
            if not 0 <= adaptive_threshold <= 2:
                raise ValueError("The cosine update threshold must be between 0 and 2")
            _, h, w = schedule[EARLY_FIRST_SCALE]
            # Keep scale 9 dense so this candidate isolates moving it into the group.
            self.plans[EARLY_FIRST_SCALE] = self.make_plan(
                EARLY_FIRST_SCALE, [h * w, *counts], [0, *offsets])
        self.reset()

    def make_plan(self, first_scale, counts, offsets):
        prefix = sum(h * w for _, h, w in self.schedule[:first_scale])
        mask = causal_mask(prefix, counts, self.model.pos_start.device)
        return counts, offsets, prefix, mask

    def activate(self, first_scale):
        self.counts, self.offsets, self.prefix, self.mask = self.plans[first_scale]
        self.first_scale = first_scale

    def reset(self, strategy="paper"):
        if strategy not in ("paper", "early", "adaptive"):
            raise ValueError(f"Unknown LazyVAR grouping strategy: {strategy}")
        if strategy != "paper" and self.adaptive_threshold is None:
            raise ValueError("Early grouping must be enabled at initialization")
        self.strategy = strategy
        self.activate(EARLY_FIRST_SCALE if strategy == "early" else FIRST_SCALE)
        self.route_score = None
        self.calls = 0
        self.selected = []
        self.pending = ()

    def needs_score(self, scale):
        return scale == self.first_scale - 1 or (
            self.strategy == "adaptive" and scale == EARLY_FIRST_SCALE - 1)

    def observe_score(self, scale, score):
        if self.strategy == "adaptive" and scale == EARLY_FIRST_SCALE - 1:
            # The host needs one scalar before dispatching the next Transformer pass.
            self.route_score = torch.quantile(score.flatten(), 0.9).item()
            if self.route_score <= self.adaptive_threshold:
                self.activate(EARLY_FIRST_SCALE)

    def select(self, scale, current, latent, score, resize_mode, branches):
        index = scale - self.first_scale
        if index:
            return None, self.selected[index], None

        self.selected = [torch.arange(count, device=score.device) if count == h * w
                         else select_band(score, (h, w), count, offset)
                         for (_, h, w), count, offset in zip(
                             self.schedule[self.first_scale:], self.counts, self.offsets)]
        tables = self.model.rope2d_freqs_grid
        first_selected = self.selected[0]
        unpruned = first_selected.numel() == current.shape[1]
        inputs = [current if unpruned else current.index_select(1, first_selected)]
        rope = [Probe.select_rope(tables, self.schedule, self.first_scale, first_selected)[self.key]]
        for future, selected, count in zip(range(self.first_scale + 1, len(self.schedule)),
                                           self.selected[1:], self.counts[1:]):
            resized = F.interpolate(latent, size=self.schedule[future], mode=resize_mode)
            tokens = resized.squeeze(-3).flatten(2).transpose(1, 2).index_select(1, selected)
            embedded = self.model.word_embed(self.model.norm0_ve(tokens)).repeat(branches, 1, 1)
            # Infinity adds the same learned level embedding at every position of a scale.
            inputs.append(embedded.add_(self.model.lvl_embed.weight[future]))
            rope.append(Probe.select_rope(tables, self.schedule, future, selected)[self.key][..., -count:, :])
        return torch.cat(inputs, dim=1), None if unpruned else first_selected, {self.key: torch.cat(rope, dim=4)}

    def __call__(self, scale, inputs, fixed):
        index = scale - self.first_scale
        if index:
            return self.pending[index]
        tau = fixed[-1]
        if any(value != tau[self.first_scale] for value in tau[self.first_scale:]):
            raise ValueError("Grouped scales must share one temperature")
        # The benchmark supplies one CFG value for all scales.
        if self.calls or not self.selected or self.model.unregistered_blocks[0].sa.cached_k.shape[2] != self.prefix:
            raise RuntimeError("Grouped decoding requires one full prefix at the selected scale")
        logits = self.trunk(*inputs, *fixed, self.mask)
        self.pending = logits.split(self.counts, dim=1)
        self.calls += 1
        return self.pending[0]
