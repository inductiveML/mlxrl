from __future__ import annotations

import pytest

from mlxrl.config import (
    ConfidenceConfig,
    ConfigError,
    TrainConfig,
    effective_sequence_length,
    estimate_peak_memory_gb,
    memory_fit,
    validate_output_path,
)


def test_confidence_defaults_and_explicit_recipe():
    assert not TrainConfig().confidence.enabled
    assert TrainConfig().groups_per_step == 1
    config = TrainConfig.from_mapping({
        "groups_per_step": 4, "prompt_format": "arithmetic_steps",
        "confidence": {"enabled": True},
        "algorithm": {"name": "score-centering", "score_centering_normalize_rewards": True,
                      "score_centering_loss_reduction": "sequence_mean"},
    })
    assert config.confidence.warmup_updates == 8
    assert config.confidence.target_share == .875
    assert config.algorithm.score_centering_normalize_rewards


@pytest.mark.parametrize("field,value", [
    ("enabled", "false"), ("warmup_updates", 0), ("warmup_updates", True),
    ("min_mixed_groups", 1.5), ("target_share", float("nan")),
    ("target_share", float("inf")), ("target_share", True), ("p99_cap", 0),
    ("extractor", "unknown"),
])
def test_invalid_confidence_settings(field, value):
    with pytest.raises(ConfigError, match="confidence"):
        ConfidenceConfig(**{field: value}).validate()


@pytest.mark.parametrize("fields", [
    {"algorithm": {"name": "dapo"}}, {"max_turns": 2}, {"echo_alpha": .1},
])
def test_confidence_rejects_unsupported_training_paths(fields):
    with pytest.raises(ConfigError, match="CONF"):
        TrainConfig.from_mapping({**fields, "confidence": {"enabled": True}})


def test_train_config_loads_toml_file(tmp_path) -> None:
    path = tmp_path / "train.toml"
    path.write_text(
        """
model_id = "mlx-community/Qwen3-0.6B-4bit"
quant_bits = 4
group_size = 4
max_completion_len = 256
max_prompt_len = 4096
steps = 1
kl_beta = 0.0
seed = 13

[optimizer]
learning_rate = 0.00001

[algorithm]
name = "grpo"

[sampling]
temperature = 0.0
top_p = 1.0
""".strip()
    )

    config = TrainConfig.from_file(path)

    assert config.model_id == "mlx-community/Qwen3-0.6B-4bit"
    assert config.group_size == 4
    assert config.max_completion_len == 256
    assert config.algorithm.name == "grpo"
    assert config.sampling.temperature == 0.0


def test_train_config_loads_gigpo_multiturn_fields(tmp_path) -> None:
    path = tmp_path / "train.toml"
    path.write_text(
        """
model_id = "mlx-community/Qwen3-0.6B-4bit"
group_size = 4
max_completion_len = 64
max_prompt_len = 128
max_turns = 3
max_observation_len = 32
rollout_mode = "parallel_per_turn"
env_name = "recurring-text"
echo_alpha = 0.025
echo_schedule = "linear_taper_to_zero"
echo_taper_steps = 10

[algorithm]
name = "gigpo"
gigpo_omega = 0.5
gigpo_gamma = 0.9
gigpo_normalization = "center"
""".strip()
    )

    config = TrainConfig.from_file(path)

    assert config.algorithm.name == "gigpo"
    assert config.algorithm.gigpo_omega == 0.5
    assert config.algorithm.gigpo_gamma == 0.9
    assert config.algorithm.gigpo_normalization == "center"
    assert config.max_turns == 3
    assert config.echo_alpha == 0.025
    assert config.echo_schedule == "linear_taper_to_zero"
    assert config.echo_taper_steps == 10
    assert effective_sequence_length(config) == 128 + 3 * 64 + 2 * 32


def test_train_config_rejects_incoherent_values() -> None:
    with pytest.raises(ConfigError, match="group_size must be at least 2"):
        TrainConfig.from_mapping({"group_size": 0})


def test_score_centering_is_opt_in_and_validated() -> None:
    assert TrainConfig().algorithm.name == "grpo"
    config = TrainConfig.from_mapping(
        {"algorithm": {"name": "score-centering", "score_centering_top_k": 32}}
    )
    assert config.algorithm.score_centering_top_k == 32
    for invalid in [0, -1, 1.5, True]:
        with pytest.raises(ConfigError, match="score_centering_top_k"):
            TrainConfig.from_mapping(
                {"algorithm": {"name": "score-centering", "score_centering_top_k": invalid}}
            )
    with pytest.raises(ConfigError, match="single-turn"):
        TrainConfig.from_mapping({"max_turns": 2, "algorithm": {"name": "score-centering"}})


def test_train_config_rejects_invalid_multiturn_fields() -> None:
    with pytest.raises(ConfigError, match="max_turns"):
        TrainConfig.from_mapping({"max_turns": 0})
    with pytest.raises(ConfigError, match="rollout_mode"):
        TrainConfig.from_mapping({"rollout_mode": "batched"})
    with pytest.raises(ConfigError, match="gigpo_normalization"):
        TrainConfig.from_mapping(
            {
                "algorithm": {
                    "name": "gigpo",
                    "gigpo_normalization": "bad",
                }
            }
        )
    with pytest.raises(ConfigError, match="echo_alpha"):
        TrainConfig.from_mapping({"echo_alpha": -0.1})
    with pytest.raises(ConfigError, match="ECHO schedule"):
        TrainConfig.from_mapping({"echo_schedule": "cosine"})
    with pytest.raises(ConfigError, match="taper_steps"):
        TrainConfig.from_mapping({"echo_schedule": "linear_taper_to_zero"})


def test_train_config_rejects_empty_output() -> None:
    with pytest.raises(ConfigError, match="output must be a non-empty string"):
        TrainConfig.from_mapping({"output": ""})


def test_train_config_rejects_output_path_escape() -> None:
    with pytest.raises(ConfigError, match="relative path inside the working directory"):
        TrainConfig.from_mapping({"output": "../outside.npz"})


def test_train_config_rejects_absolute_output() -> None:
    with pytest.raises(ConfigError, match="relative path inside the working directory"):
        TrainConfig.from_mapping({"output": "/tmp/outside.npz"})


def test_validate_output_path_accepts_nested_relative_path() -> None:
    assert validate_output_path("reference_outputs/phase1_reference.npz").parts == (
        "reference_outputs",
        "phase1_reference.npz",
    )


def test_memory_fit_flags_large_9b_config_and_suggests_fallback() -> None:
    config = TrainConfig(
        model_id="mlx-community/Qwen3.5-9B-MLX-4bit",
        group_size=8,
        max_prompt_len=97,
        max_completion_len=512,
        gradient_checkpointing=False,
    )

    estimate = memory_fit(config, available_unified_memory_gb=48.0)

    assert not estimate.fits
    assert estimate.estimated_peak_gb > 48.0
    assert estimate.estimated_peak_gb < 150.0
    assert estimate.suggested_config is not None
    assert estimate.suggested_peak_gb is not None
    assert estimate.suggested_peak_gb <= 48.0
    assert estimate.suggested_config.gradient_checkpointing
    assert estimate.suggested_config.group_size == 4
    assert estimate.suggested_config.max_completion_len == 512
    assert estimate.confidence == "estimated — OOM risk, not measured"
    assert estimate.reduction_hint == "enable gradient_checkpointing"
    assert "OOM risk" in estimate.display_label()
    assert "enable gradient_checkpointing" in estimate.suggestions


def test_memory_fit_known_good_9b_checkpoint_anchor_fits() -> None:
    config = TrainConfig(
        model_id="mlx-community/Qwen3.5-9B-MLX-4bit",
        group_size=2,
        max_prompt_len=97,
        max_completion_len=512,
        gradient_checkpointing=True,
    )

    estimate = memory_fit(config, available_unified_memory_gb=48.0)

    assert estimate.fits
    assert 24.0 <= estimate.estimated_peak_gb <= 28.0


def test_memory_fit_labels_multiturn_estimates_as_risky() -> None:
    config = TrainConfig(
        model_id="mlx-community/Qwen3-0.6B-4bit",
        group_size=4,
        max_prompt_len=128,
        max_completion_len=64,
        max_turns=3,
        max_observation_len=32,
        rollout_mode="parallel_per_turn",
    )

    estimate = memory_fit(config, available_unified_memory_gb=48.0)

    assert estimate.confidence == "estimated — multi-turn OOM risk, not measured"
    assert "multi-turn OOM risk" in estimate.display_label()
    assert estimate.reduction_hint == "set rollout_mode='sequential' or reduce group_size"


def test_memory_estimator_matches_measured_anchors() -> None:
    standard_06b = TrainConfig(
        model_id="mlx-community/Qwen3-0.6B-4bit",
        group_size=4,
        max_prompt_len=19,
        max_completion_len=256,
    )
    qwen35_g4_checkpoint = TrainConfig(
        model_id="mlx-community/Qwen3.5-9B-MLX-4bit",
        group_size=4,
        max_prompt_len=97,
        max_completion_len=512,
        gradient_checkpointing=True,
    )
    qwen35_short_no_checkpoint = TrainConfig(
        model_id="mlx-community/Qwen3.5-9B-MLX-4bit",
        group_size=2,
        max_prompt_len=48,
        max_completion_len=80,
        gradient_checkpointing=False,
    )

    assert abs(estimate_peak_memory_gb(standard_06b) - 6.2) < 0.1
    assert abs(estimate_peak_memory_gb(qwen35_g4_checkpoint) - 45.9) < 0.1
    assert abs(estimate_peak_memory_gb(qwen35_short_no_checkpoint) - 36.0) < 0.1


@pytest.mark.parametrize("budget", [8, 16, 24, 48])
def test_auto_fit_requires_real_group_and_feasible_budget(budget) -> None:
    config = TrainConfig(
        model_id="mlx-community/Qwen3.5-9B-MLX-4bit", group_size=2,
        max_prompt_len=97, max_completion_len=512, gradient_checkpointing=True,
    )
    fit = memory_fit(config, budget)
    if budget == 8:
        assert fit.suggested_config is None
        assert fit.suggested_peak_gb is None
        assert "No fallback" in str(fit.warning)
    else:
        assert fit.suggested_config is not None
        assert fit.suggested_config.group_size >= 2
        assert estimate_peak_memory_gb(fit.suggested_config) <= budget


@pytest.mark.parametrize("budget", [float("nan"), float("inf"), -1, 0])
def test_auto_fit_rejects_invalid_budget(budget) -> None:
    with pytest.raises(ConfigError, match="positive"):
        memory_fit(TrainConfig(), budget)


def test_short_completion_auto_fit_never_increases_length() -> None:
    fit = memory_fit(TrainConfig(group_size=32, max_completion_len=16), 3)
    assert not fit.fits
    assert fit.suggested_config is not None
    assert fit.suggested_config.max_completion_len == 16
    with pytest.raises(ConfigError, match="at least 2"):
        TrainConfig(group_size=1).validate()
