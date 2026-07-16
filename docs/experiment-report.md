# Experiment 001: context window trade-off

## Conclusion

In this fixed-seed, 30-step CPU experiment, changing `block_size` from 64 to 128 produced a slightly lower final validation loss and a clearly slower typical iteration.

This is a successful pipeline verification and a useful observation, not a universal model-quality conclusion.

## Hypothesis

A longer context window may change validation loss because the model sees more preceding characters. It should also increase per-iteration work.

## Protocol

- Upstream training loop unchanged.
- Shakespeare character dataset.
- CPU, Python 3.12.13, PyTorch 2.13.0.
- Upstream single-process fixed seed: 1337.
- 30 training steps, evaluation every 10 steps, 10 evaluation batches.
- Both config files are identical except for `block_size`.

## Results

| Metric | `verified-baseline` (64) | `verified-context-128` (128) | 128 minus 64 |
| --- | ---: | ---: | ---: |
| Final train loss | 3.3868 | 3.3783 | -0.0085 |
| Final validation loss | 3.4315 | 3.3997 | **-0.0318** |
| Typical iteration, median | 2.880 ms | 4.900 ms | **+2.020 ms** |
| Mean iteration | 7.980 ms | 12.245 ms | +4.265 ms |

Source artifacts:

- `experiments/runs/verified-baseline/`
- `experiments/runs/verified-context-128/`
- `experiments/comparison.json`

Both manifests point to source commit `0a19ae0c427781eb389f31fe76853ce17b17385e`, report `source_git_dirty=false`, and contain matching SHA-256 fingerprints for `train.bin`, `val.bin`, and `meta.pkl`.

## Measurement correction

The first implementation reported only mean iteration time. Real logs showed long evaluation/checkpoint events inside a few timing samples, which made the mean noisy and initially produced a misleading comparison. The protocol was updated to preserve the mean while adding the median as the typical-iteration measure, and both runs were regenerated.

A later parser check found that nanoGPT reports `mfu -100.00%` during warm-up. The original parser rejected the minus sign and omitted the first five iteration events. A regression test now covers negative MFU values; the final summaries include all 31 iteration events plus four evaluation events.

This correction is part of the result: instrumentation must be checked against raw traces before it becomes a portfolio claim.

## Limitations

1. One fixed seed; no uncertainty estimate.
2. Thirty steps are enough to verify learning, not enough to compare mature models.
3. Increasing `block_size` also increases learned positional-embedding parameters. The run reported 106,560 decayed parameters at 64 and 110,656 at 128, so this is not a pure context-length causal estimate.
4. CPU timing depends on machine load and includes occasional evaluation/checkpoint overhead.
5. Validation loss does not directly measure human-perceived generation quality.

## Next valid experiment

Repeat each configuration with multiple explicitly supported seeds. That requires a small, tested upstream-compatible seed override; it should not be claimed until implemented and verified.
