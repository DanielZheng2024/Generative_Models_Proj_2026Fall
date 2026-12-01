# Infinity-2B experimental source

See the repository [README](../README.md) and [project state](../project%20state.md) for the current experiment and results.

- `src/infinity-9f9fcd1/`: unmodified upstream source.
- `runs/scale10-pairs-v1/official-with-probe/`: instrumented copy used by our experiments; see `infinity.patch`.
- `runs/lazyvar-paper-baseline-v1/`: paper-configuration reproduction and incremental ablations.
- Other included `runs/` files preserve the helpers imported by the measured code. Some retain earlier experiment entry points, including optional VAE compilation. The current primary experiment uses eager VAE.

Use the current benchmark and full-run commands documented at repository root. Historical helper entry points may require their original experiment outputs.
