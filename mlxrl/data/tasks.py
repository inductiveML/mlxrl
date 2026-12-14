"""Small in-memory JSONL training sets and explicit, trusted reward callbacks."""

from __future__ import annotations

import hashlib
import json
import math
import runpy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from mlxrl.config import ConfigError

Row = dict[str, Any]
Reward = Callable[[str, Row], float]


def read_jsonl(path: Path) -> list[Row]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ConfigError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ConfigError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    if not rows:
        raise ConfigError(f"{path}: no training rows")
    return rows


def load_reward(path: Path) -> Reward:
    """Only call on an explicit user-supplied Python file, never from dataset text."""
    if path.suffix != ".py" or not path.is_file():
        raise ConfigError("--reward-file must point to a trusted Python file.")
    reward = runpy.run_path(str(path)).get("reward")
    if not callable(reward):
        raise ConfigError(f"{path} must define reward(completion, row).")
    return cast(Reward, reward)


@dataclass(frozen=True)
class Tasks:
    rows: Sequence[Row]
    reward: Reward | None = None

    def __post_init__(self) -> None:
        if not self.rows:
            raise ConfigError("Provide at least one training row.")
        for i, row in enumerate(self.rows, 1):
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str):
                raise ConfigError(f"Row {i} needs a string prompt.")
            if not row["prompt"].strip():
                raise ConfigError(f"Row {i} needs a nonempty prompt.")
            answer = row.get("answer")
            if self.reward is None and (
                type(answer) not in (int, float, str) or not str(answer).strip()
            ):
                raise ConfigError(f"Row {i} needs an answer or a custom reward.")

    def digest(self) -> str:
        payload = json.dumps(self.rows, sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def score(self, completion: str, row: Row) -> float:
        if self.reward is None:
            return float(completion.strip() == str(row["answer"]).strip())
        value = self.reward(completion, row)
        if not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ConfigError("Custom reward must return a finite number.")
        return float(value)
