# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses semantic versioning once releases are cut.

## [Unreleased]

## [0.5.1] - 2026-12-23

### Security

- Update the locked versions of Docutils to 0.23.1 and Transformers to 5.25.0
  to address security advisories. The PyPI runtime requirements are unchanged.
- Make the `mlx-tune` benchmark opt-in to remove an unpatched Pillow dependency
  from the development environment. A separately managed worker can still run
  through `--mlx-tune-command`.

### Changed

- Update the locked Ruff version to 0.17.7.

## [0.5.0] - 2026-12-14

### Added

- Train on JSONL prompts with exact-match scoring or a custom Python reward.
- Export MLX-LM adapters, initialize from saved weights and resume periodic
  checkpoints with Adam and CONF state.
- Bundle example recipes and run an eight-update Quickstart with `mlxrl train`.

### Changed

- Use batched rollouts for standard single-turn KV caches and report how many
  groups contain differing rewards. Use `--sequential` for the original path.
- Require group sizes of at least two in training configs. Auto-fit returns no
  suggested configuration when it cannot satisfy the memory budget.

## [0.4.2] - 2026-12-14

### Security

- Update filelock from 4.2.1 to 4.3.0 in `uv.lock` to address dependency
  advisories. The published package's runtime requirements are unchanged.

### Changed

- Update the locked Ruff version to 0.17.6 and pin setup-uv 10.4.2 in the
  CI and release workflows.

## [0.4.1] - 2026-11-18

### Changed

- Update the locked build and CI tools to Hatchling 1.33.0, pytest 9.2.0,
  Ruff 0.17.4, and setup-uv 10.3.3.
- Update the locked benchmark dependencies to mlx-lm-lora 5.10.2 and
  OpenTelemetry API 1.45.2. The latter limits the length of incoming
  `traceparent` headers.

## [0.4.0] - 2026-11-01

CONF is experimental and disabled by default. Enable it explicitly with
`[confidence] enabled = true`. GRPO remains the default algorithm, and score
centering remains a separate opt-in. The 12 local 4-bit runs have mixed results
and do not establish a reliable quality gain or a 2× time-to-target speedup;
the score-centering combination regresses in this small screening fixture.
See the [complete benchmark report](benchmarks/results/confidence_4bit_2026-11-01.md).

### Added

- Experimental, opt-in CONF warm-start credit for single-turn GRPO and score
  centering, with raw fp32 confidence, explicit step/result spans, excluded value
  and answer tokens, bounded calibration and an eight-update handoff.
- Arithmetic step extraction, a runnable config, controller state serialization,
  credit diagnostics and a matched multi-seed 4-bit screening harness.
- Multiple prompt groups per CLI update and exact sequence-mean micro-batching
  for GRPO and score centering. Score centering can explicitly normalize rewards
  for comparisons with GRPO. Existing algorithm and reduction defaults are preserved.

## [0.3.0] - 2026-10-30

Score centering is experimental and disabled by default. Existing configurations
continue to use GRPO. Enable it explicitly with `[algorithm] name = "score-centering"`.
The local benchmarks do not establish a reliable quality or long-run stability gain.

### Added

- Experimental, opt-in single-turn score centering with actual post-filter,
  post-temperature sampler probabilities, detached top-k/tail correction,
  fp32 trainer probabilities, and micro-batch support.
- Correctness gates for exact gradients, drift cancellation, sampling laws,
  seeded capture parity across rollout engines, and padded optimizer updates.
- A paired multi-seed 4-bit QLoRA benchmark with raw training diagnostics.

### Changed

- Update locked filelock to 4.2.1 and Ruff to 0.17.1, and pin setup-uv 10.3.2.

## [0.2.4] - 2026-10-22

### Security

- Require MLX-LM 0.32.0 or later with its MLX 0.32.2 minimum, and disable custom
  model and tokenizer Python execution in library, example, and benchmark loaders. The older minimum
  allowed the unsafe `model_file` behavior addressed by upstream's
  [CVE-2026-5843 fix](https://github.com/ml-explore/mlx-lm/pull/1385).
- Parse answer and action tags in linear time to prevent malformed model
  output from stalling reward evaluation and multi-turn rollouts.
- Reject CLI output paths whose symlinks resolve outside the working directory.
- Pin release actions to verified commits, freeze build and validation tools,
  audit all locked dependencies in CI, and require release tags to match a
  package version on main with successful push CI.
- Add security reporting guidance, ownership of release controls, and weekly
  dependency and action updates.

## [0.2.3] - 2026-10-21

### Changed

- Project only completion positions through the output head for stock Qwen2,
  Qwen3, and Llama models, reducing training logit memory while preserving
  logprobs and gradients. Custom subclasses and wrappers retain the full
  forward path. Thanks to @TarangKhanna for PR #6.
- Refresh runtime, development, and benchmark dependencies while preserving
  the seven-day package-age cutoff in the lockfile.
- Include the Pillow, aiohttp, AnyIO, and urllib3 updates from Dependabot
  PRs #1 through #4.

### Fixed

- Support MLX-LM 0.32 prompt-cache cloning while retaining older cache support.
  Thanks to @TarangKhanna for PR #5.
- Use valid prefix lengths when building compiled decode caches from MLX-LM
  0.32 cache buffers, and restore random state through MLX 0.32's mutable key.
- Keep scalar metric conversions compatible with the current MLX type stubs.
- Override the benchmark-only mlx-tune dependency's old datasets constraint
  to use patched datasets 5.x (CVE-2026-66007).

## [0.2.2] - 2026-06-25

### Added

- ECHO world-modeling support for tagged multi-turn trajectories, composing an
  independently normalized ECHO SFT loss with the existing GiGPO action loss.
- `echo_alpha` scheduling with constant and linear-taper-to-zero modes, plus
  separate `loss_echo` and `echo_accuracy` diagnostics.
- Real-Qwen smoke coverage for tagged ECHO batches on Qwen3-0.6B and
  Qwen3.5-9B MLX 4-bit models.

## [0.2.1] - 2026-06-25

### Fixed

- Keep model-backed agentic/GiGPO decode tokens rank-2 during KV-cache decode,
  fixing real Qwen3 model rollouts.
- Use valid repo-relative output paths in the committed Qwen smoke configs.
- Preserve eval-mode old-policy/reference logprob prep while restoring caller
  train mode afterward.

## [0.2.0] - 2026-06-24

### Added

- Multi-turn agentic rollout path with Gym-style `Environment` / `EnvFactory`
  protocols and deterministic reference environments.
- Trajectory data model with action-token spans and full-forward trajectory
  logprob gathering for 4-bit policy, old-policy, and reference semantics.
- GiGPO (`Group-in-Group Policy Optimization`) with episode-level and
  anchor-state step-level advantages, plus an exact `omega=0` reduction gate.
- Trajectory batch builder and optimizer step that preserve the existing
  single-turn GRPO-family APIs.
- Config-driven GiGPO training route with `max_turns`, `rollout_mode`,
  `env_name`, `max_observation_len`, `gigpo_omega`, `gigpo_gamma`, and
  normalization knobs.

### Changed

- Extend the memory estimator to label multi-turn configs as estimated
  OOM-risk shapes while preserving the measured v0.1 single-turn anchors.

## [0.1.2] - 2026-06-24

### Fixed

- Move the Python `<3.15` ceiling from package-level `Requires-Python` to the
  MLX runtime dependency markers so universal resolvers can add the package to
  projects with broad Python ranges while skipping unsupported MLX splits.

## [0.1.1] - 2026-06-24

### Fixed

- Mark `mlx` and `mlx-lm` runtime dependencies as macOS arm64-only and bound the
  package to Python 3.11 through 3.14 so universal resolvers do not try to solve
  unsupported MLX platform or Python splits.

## [0.1.0] - 2026-06-24

### Added

- Single-process MLX GRPO+QLoRA training path for Apple Silicon.
- Prefix-cached grouped rollout engine with compiled decode support.
- Adapter-disabled reference logprob path on one model object.
- Full-forward old-policy logprob recompute for 4-bit correctness.
- Algorithm protocol with GRPO, Dr. GRPO, DAPO, GSPO, and RLOO.
- DAPO `filter_batch` hook for dynamic zero-advantage group filtering.
- Per-layer MLX-LM gradient checkpointing for DeltaNet/linear-attention models.
- Micro-batched gradient accumulation for token-mean losses.
- Typed config schema and memory preflight helper calibrated to measured anchors.
- Phase 4 benchmark harness for `mlxrl`, `mlx-lm`, `mlx-tune`, and `mlx-lm-lora`.
- Linux CPU-safe CI for docs/config/import-direction checks.

### Notes

- `mlxrl` is pre-1.0; public APIs may change while the correctness gates settle.
- Full MLX/Metal tests require Apple Silicon or a self-hosted Mac runner.
- Published on PyPI as `inductive-mlxrl`; the import package and CLI command
  remain `mlxrl`.
