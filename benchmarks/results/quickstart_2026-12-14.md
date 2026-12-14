# Eight GRPO updates on a 48 GB M4 Max

The Quickstart uses the cached 4-bit MLX Qwen3 0.6B model, rank 8, seed 7,
one prompt per update, four completions per prompt and up to 16 tokens per
completion. Python 3.11.15, MLX 0.32.3 and MLX-LM 0.32.0. Each run used a
fresh process. Timing starts after imports and includes local model loading,
training, adapter and Adam export, diagnostic output and final synchronization.
It excludes the download and package installation.

| Rollout | Seconds in run order | Median | Peak MLX allocation | Groups with differing rewards |
| --- | --- | --- | --- | --- |
| Batched | 4.693, 3.298, 4.657 | 4.657 s | 1.814 GB | 5/8 each |
| Sequential | 9.992, 8.368, 9.613 | 9.613 s | 1.814 GB | 4/8 each |

The run order was sequential, batched, batched, sequential, sequential, batched.
Quantized batched and sequential generation can sample different outputs and
stop at different lengths. These timings measure the two end-to-end commands.
The four arithmetic prompts repeat. Mixed rewards indicate a training signal,
and do not measure held-out improvement. Resuming the batched run after three
updates produced exactly the same 392 adapter and 786 optimizer tensors at
update eight as the uninterrupted run.

## Reproduce

Run from the repository root after the first model download. Each command
writes a separate output under `runs/` and replaces its previous result.

```bash
uv run --no-sync python -m benchmarks.run_quickstart
uv run --no-sync python -m benchmarks.run_quickstart --sequential
```

## Smaller memory budgets

Only the 48 GB machine was available. Peak MLX allocation excludes macOS and
other applications. Give the estimator a budget after reserving their memory.

The following are dry runs of the **separate 9B checkpointed recipe**. The
estimator uses the existing 97-token prompt and G=2 calibration. No 9B
training or smaller-device timing was performed for this table.

| Available budget | Selected completion limit | Estimated peak |
| --- | ---: | ---: |
| 8 GB | No candidate fits | — |
| 16 GB | 192 tokens | 15.39 GB |
| 24 GB | 448 tokens | 23.80 GB |
| 48 GB | 512 tokens | 25.90 GB |

```bash
mlxrl train --config examples/qwen35_9b_g2_checkpoint.toml \
  --available-memory-gb 16 --auto-fit --dry-run
```

Extending prompts, using another model or changing batch shape can change
actual memory use substantially. Auto-fit keeps at least two completions per
group and rejects the run when none of its candidate shapes fit.
