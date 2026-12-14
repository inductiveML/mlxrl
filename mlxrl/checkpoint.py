"""MLX-LM adapter export plus optional Adam and controller state for continuation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from uuid import uuid4

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from mlxrl.confidence import ConfidenceWarmStart
from mlxrl.config import ConfigError, TrainConfig, validate_output_path
from mlxrl.policy.model import assert_only_lora_trainable, get_transformer_layers

ADAPTER = "adapters.safetensors"
CONFIG = "adapter_config.json"
TRAINER = "trainer.safetensors"


def _weights(path: Path, expected: dict[str, Any]) -> tuple[dict[str, mx.array], dict[str, str]]:
    tensors, metadata = cast(
        tuple[dict[str, mx.array], dict[str, str]], mx.load(str(path), return_metadata=True)
    )
    template = dict(tree_flatten(expected))
    if tensors.keys() != template.keys():
        raise ConfigError(f"{path}: incompatible tensor keys.")
    for key, tensor in tensors.items():
        if tensor.shape != template[key].shape or tensor.dtype != template[key].dtype:
            raise ConfigError(f"{path}: incompatible shape or dtype for {key}.")
    return tensors, metadata


def _adapter_config(model: nn.Module, config: TrainConfig) -> dict[str, Any]:
    return {
        "model": config.model_id,
        "fine_tune_type": "lora",
        "num_layers": len(get_transformer_layers(model)),
        "lora_parameters": {
            "rank": config.rank,
            "scale": config.scale,
            "dropout": config.dropout,
        },
    }


@dataclass(frozen=True)
class Checkpoints:
    config: TrainConfig
    directory: Path
    resume: Path | None = None
    init_adapter: Path | None = None
    every: int = 0
    data_digest: str | None = None
    reward_id: str | None = None

    def __post_init__(self) -> None:
        if validate_output_path(str(self.directory), "adapter directory") != self.directory:
            raise ConfigError("Remove surrounding whitespace from the adapter directory.")
        if self.resume is not None and self.init_adapter is not None:
            raise ConfigError("Choose either --resume or --init-adapter.")
        source = self.resume or self.init_adapter
        if source is not None:
            required = (CONFIG, ADAPTER, TRAINER) if self.resume else (CONFIG, ADAPTER)
            for name in required:
                if not (source / name).is_file():
                    raise ConfigError(f"Missing checkpoint file {source / name}.")
        if self.every < 0:
            raise ConfigError("checkpoint interval cannot be negative.")
        if self.directory.exists() and not self.directory.is_dir():
            raise ConfigError("Adapter directory must be a directory.")
        output = validate_output_path(self.config.output).resolve()
        if output == self.directory.resolve() or self.directory.resolve() in output.parents:
            raise ConfigError("Keep the diagnostic output outside the adapter directory.")

    def _signature(self) -> dict[str, Any]:
        settings = asdict(self.config)
        for key in ("steps", "output", "iogpu_wired_limit_mb"):
            del settings[key]
        return {"config": settings, "data": self.data_digest, "reward": self.reward_id}

    def restore(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        confidence: ConfidenceWarmStart | None = None,
    ) -> int:
        directory = self.resume or self.init_adapter
        if directory is None:
            return 0
        saved = json.loads((directory / CONFIG).read_text())
        expected = _adapter_config(model, self.config)
        if not isinstance(saved, dict) or any(saved.get(k) != v for k, v in expected.items()):
            raise ConfigError("Incompatible base model or LoRA configuration.")
        assert_only_lora_trainable(model)
        params = model.trainable_parameters()
        weights, adapter_meta = _weights(directory / ADAPTER, params)
        if self.init_adapter is not None:
            model.load_weights(list(weights.items()), strict=False)
            return 0
        optimizer.init(params)
        state, meta = _weights(directory / TRAINER, optimizer.state)
        if not meta.get("id") or adapter_meta.get("id") != meta["id"]:
            raise ConfigError("Mismatched adapter and trainer checkpoints.")
        if json.loads(meta.get("signature", "null")) != self._signature():
            raise ConfigError("Training configuration, data or reward changed since checkpoint.")
        step = int(state["step"])
        if step < 1 or step >= self.config.steps:
            raise ConfigError(f"--steps must exceed the saved step ({step}).")
        if confidence is not None:
            confidence.load_state_dict(json.loads(meta["confidence"]))
            if confidence.last_update != step:
                raise ConfigError("Controller step differs from optimizer step.")
        model.load_weights(list(weights.items()), strict=False)
        optimizer.state = tree_unflatten(list(state.items()))
        # Each rollout explicitly reseeds MLX with config.seed + step.
        return step

    def save(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        step: int,
        confidence: ConfidenceWarmStart | None = None,
    ) -> None:
        folder = self.directory
        if step != self.config.steps:
            if not self.every or step % self.every:
                return
            folder = folder / f"step-{step}"
        validate_output_path(str(folder), "adapter directory")
        folder.mkdir(parents=True, exist_ok=True)
        assert_only_lora_trainable(model)
        metadata = {"id": uuid4().hex}
        # Stage complete files next to their destinations. A split write is detected on resume.
        with TemporaryDirectory(dir=folder) as temporary:
            stage = Path(temporary)
            (stage / CONFIG).write_text(json.dumps(_adapter_config(model, self.config), indent=2))
            mx.save_safetensors(
                str(stage / ADAPTER),
                dict(tree_flatten(model.trainable_parameters())),
                metadata=metadata,
            )
            mx.save_safetensors(
                str(stage / TRAINER),
                dict(tree_flatten(optimizer.state)),
                metadata={
                    **metadata,
                    "signature": json.dumps(self._signature()),
                    "confidence": json.dumps(confidence.state_dict() if confidence else None),
                },
            )
            for name in (CONFIG, ADAPTER, TRAINER):
                (stage / name).replace(folder / name)
        print(f"adapter_path: {folder} step={step}", flush=True)
