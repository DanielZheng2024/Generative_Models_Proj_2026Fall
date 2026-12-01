# Historical visual K/V packing and pruning

This optional extension is based on repository `main` at
`a4156784c01c0374ebf49b8c17563c54e1ad99d5`. It ports only the historical K/V
packing and mask-based pruning experiments. The default benchmark and
`PaperGroup` algorithm are unchanged.

## Modes

| Benchmark method | Grouped self-attention |
| --- | --- |
| `lazyvar_paper` | Existing SDPA with its scale-causal mask |
| `lazyvar_paper_packed_full` | Pack each query scale's full visible K/V into one FlashAttention varlen call |
| `lazyvar_paper_masked_history` | Same packing, with history selected using that query scale's existing LazyVAR keep mask |

For query scale `(H, W)` and a historical cell `(y, x)` on grid `(h, w)`, sample
the current binary keep mask at
`(floor((y + 0.5) * H / h), floor((x + 0.5) * W / w))`.
The historical K/V is retained if that location is kept. This applies to every
historical scale, with no coarse-grid exemption or extra importance criterion.
Each query scale can therefore retain a different historical subset.

The persistent cache remains complete: projection, normalization, original
spatial RoPE and cache append are unchanged. Only the K/V read by grouped
self-attention is selected and packed. The current group's K/V retains the
original scale-causal prefix: a scale sees its own retained tokens and earlier
scales, never future scales. CFG branches use separate varlen sequences.
The selection plan is built once per image and reused by all Transformer blocks;
each block packs its own K/V values. Plan construction and packing are included
in benchmark timing.

The port preserves this repository's existing rounding and retained counts
`[205, 160, 115, 41]`, its prompts, seeds, CFG, VAE and timing boundaries. Earlier
experiments outside this repository used a different adapter and token rounding;
their numerical results should not be treated as measurements of this port.

## Run

From `Infinity-2B-source`, in the repository's existing CUDA/Infinity environment
(including `flash-attn`, already used by cross-attention):

```bash
CUDA_VISIBLE_DEVICES=0 python runs/lazyvar-paper-baseline-v1/benchmark.py \
  --compare-history-kv --prompts 24 --warmups 3 \
  --output-dir outputs/history-kv-comparison
```

Use `--model`, `--vae`, and `--text-encoder` for weights outside the default
`weights/` directory. The output directory must be new or empty. The existing
protocol uses two seeds, so this runs 48 measured images per mode. For a smoke
test use `--prompts 1 --warmups 1`.

The report includes existing wall/generation/VAE timers and peak memory,
image hashes and pixel differences, plus retained historical-token counts and
logical QK-pair counts for packed modes. Pixel differences are a diagnostic,
not a GenEval quality score. The benchmark does not run the GenEval evaluator.

`packed_full` is mathematically equivalent to the original visibility mask,
but SDPA versus FlashAttention can introduce floating-point differences and
subsequent sampling differences. Measure this control before attributing gains
or output changes to pruning. `masked_history` changes attention and can reduce
quality. Neither mode promises persistent-cache memory savings; packing also
allocates temporary storage.

This extension supports the fixed four-scale eager `PaperGroup` path only.
It is not combined with adaptive/early grouping, preallocated visual K/V,
CUDA Graphs, dynamic threshold pruning, local attention, or block residual reuse.
No `torch.compile` is enabled by `--compare-history-kv`.

## Validation

```bash
python -m unittest discover -s runs/lazyvar-paper-baseline-v1 -p test_history_kv.py -v
```

All five tests passed on an RTX 4090 using the existing project environment:
cell-center mapping, packed sequence boundaries, empty-history handling, FP32
masked-attention agreement and future/CFG isolation, and native Infinity
attention-layer integration. The integration test verifies exact prefix output
and persistent K/V equality, packed-full numerical agreement, and forward/cache
restoration on normal exit and exception. CUDA tests are skipped without CUDA.
Whole-model generation and GenEval quality have not yet been validated for this
repository port; all GPUs were occupied when that validation was considered.
