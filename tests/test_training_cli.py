"""Actual Metal updates and MLX-LM adapter reloads without network access."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.llama import Model, ModelArgs
from mlx_lm.tuner.utils import load_adapters

from mlxrl import cli
from mlxrl.policy.model import LoRAConfig, inject_lora_adapters

pytestmark = pytest.mark.metal


class Tokenizer:
    pad_token_id = 0

    def encode(self, prompt):
        return [1, 2, 3] if prompt == "short" else [1, 4, 5, 6]

    def decode(self, ids):
        return str(ids[0])


def base_model():
    mx.random.seed(50)
    model = Model(
        ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=1,
            intermediate_size=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            rms_norm_eps=1e-5,
            vocab_size=128,
            max_position_embeddings=256,
        )
    )
    nn.quantize(model, group_size=32, bits=4)
    return model


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    models = []

    def load(*, model_id: str, config: LoRAConfig):
        model = base_model()
        inject_lora_adapters(model, config)
        model.eval()
        models.append(model)
        return model, Tokenizer(), None

    monkeypatch.setattr(cli, "load_policy_with_lora", load)
    Path("task.toml").write_text("steps=3\ngroup_size=3\ngroups_per_step=2\nmax_completion_len=4")
    Path("rows.jsonl").write_text(
        '{"prompt":"short","offset":0}\n{"prompt":"long","offset":200}\n'
        '{"prompt":"third","offset":400}\n'
    )
    Path("reward.py").write_text('def reward(text, row): return int(text) + row["offset"]')
    return models


ARGS = ["train", "--config", "task.toml", "--data", "rows.jsonl", "--reward-file", "reward.py"]


def test_checkpoint_matches_uninterrupted_training_and_mlx_lm(tiny, capsys):
    assert cli.main([*ARGS, "--output", "a.npz", "--checkpoint-every", "1"]) == 0
    assert "rollout: batched" in capsys.readouterr().out
    # The third update starts at row 4, then wraps to the next row in dataset order.
    with np.load("a.npz") as artifact:
        assert np.all(artifact["rewards"][:3] >= 200)
        assert np.all(artifact["rewards"][:3] < 400)
        assert np.all(artifact["rewards"][3:] >= 400)
    loaded = load_adapters(base_model(), "a.adapter")
    loaded.eval()
    tokens = mx.array([[1, 2, 3]])
    np.testing.assert_array_equal(loaded(tokens), tiny[0](tokens))
    assert not mx.array_equal(loaded(tokens), base_model()(tokens))
    assert cli.main([*ARGS, "--resume", "a.adapter/step-1", "--output", "b.npz"]) == 0
    for name in ("adapters.safetensors", "trainer.safetensors"):
        original = mx.load(f"a.adapter/{name}")
        resumed = mx.load(f"b.adapter/{name}")
        assert isinstance(original, dict) and isinstance(resumed, dict)
        assert original.keys() == resumed.keys()
        for key in original:
            np.testing.assert_array_equal(original[key], resumed[key])


def test_resume_rejects_changed_inputs_and_mixed_files(tiny):
    cli.main([*ARGS, "--adapter-dir", "out", "--checkpoint-every", "1"])
    resume = [*ARGS, "--resume", "out/step-1"]
    with pytest.raises(SystemExit, match="exceed"):
        cli.main([*resume, "--steps", "1"])
    with pytest.raises(SystemExit, match="changed"):
        cli.main([*resume, "--seed", "42"])
    Path("rows.jsonl").write_text('{"prompt":"new","offset":0}')
    with pytest.raises(SystemExit, match="changed"):
        cli.main(resume)
    Path("out/trainer.safetensors").replace("out/step-1/trainer.safetensors")
    with pytest.raises(SystemExit, match="Mismatched"):
        cli.main(resume)


def test_preflight_rejects_unsafe_output_and_does_not_execute_rewards(tiny):
    Path("reward.py").write_text("raise RuntimeError('should not execute')")
    assert cli.main([*ARGS, "--dry-run"]) == 0
    with pytest.raises(SystemExit, match="inside the working directory"):
        cli.main([*ARGS, "--dry-run", "--adapter-dir", "../escape"])
    with pytest.raises(SystemExit, match="No usable"):
        cli.main(["train", "--available-memory-gb", "0.1", "--auto-fit"])
    assert not tiny


def test_gigpo_export_and_resume(tiny):
    Path("env.json").write_text(
        json.dumps(
            {
                "algorithm": {"name": "gigpo"},
                "env_name": "recurring-text",
                "max_turns": 2,
                "max_completion_len": 3,
                "group_size": 2,
            }
        )
    )
    args = ["train", "--config", "env.json", "--adapter-dir", "env"]
    cli.main([*args, "--steps", "1"])
    cli.main([*args, "--steps", "2", "--resume", "env"])
    assert Path("env/adapters.safetensors").is_file()


def test_adapter_only_initialization_starts_new_optimizer(tiny):
    cli.main([*ARGS, "--steps", "2", "--adapter-dir", "first"])
    Path("first/trainer.safetensors").rename("original_state")
    # Constant rewards and no reference penalty leave the initial adapter unchanged.
    Path("reward.py").write_text("def reward(text, row): return 0.0")
    cli.main(
        [
            *ARGS,
            "--steps",
            "1",
            "--adapter-dir",
            "second",
            "--init-adapter",
            "first",
            "--beta",
            "0",
            "--sequential",
        ]
    )
    state = mx.load("second/trainer.safetensors")
    assert isinstance(state, dict) and int(state["step"]) == 1
    tokens = mx.array([[1, 2, 3]])
    np.testing.assert_array_equal(tiny[0](tokens), tiny[1](tokens))
    with pytest.raises(SystemExit, match="Missing checkpoint"):
        cli.main([*ARGS, "--resume", "first"])


def test_hybrid_cache_selects_sequential(tiny, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_prompt_cache", lambda _: [object()])
    cli.main([*ARGS, "--steps", "1"])
    assert "rollout: sequential" in capsys.readouterr().out


def test_default_recipe_is_independent_of_cwd(tiny):
    Path("examples").mkdir()
    Path("examples/qwen3_0_6b_grpo.toml").write_text("steps=99")
    default = cli._train_config(None)
    assert (default.steps, default.group_size, default.max_completion_len) == (8, 4, 16)
    assert cli._train_config("examples/qwen3_0_6b_grpo.toml").steps == 99


def test_adapter_output_rejects_directory_escape(tiny, tmp_path):
    Path("outside").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(SystemExit, match="working directory"):
        cli.main(["train", "--adapter-dir", "outside/save", "--dry-run"])
    with pytest.raises(SystemExit, match="whitespace"):
        cli.main(["train", "--adapter-dir", " saved", "--dry-run"])
    assert not tiny
