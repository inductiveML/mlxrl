from __future__ import annotations

import pytest

from mlxrl.data.rewards import (
    accuracy_reward,
    extract_answer,
    format_reward,
    get_reward,
    list_rewards,
    reward,
)


def test_reward_registry_decorator_registers_function() -> None:
    name = "unit_test_constant"

    @reward(name)
    def constant_reward(**_: object) -> float:
        return 0.25

    assert name in list_rewards()
    assert get_reward(name)() == 0.25


def test_reward_registry_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="Reward already registered"):

        @reward("accuracy")
        def duplicate(**_: object) -> float:
            return 0.0


def test_extract_answer_uses_tag_then_gsm8k_then_last_number() -> None:
    assert extract_answer("work #### 42") == "42"
    assert extract_answer("work <answer>7</answer> #### 42") == "7"
    assert extract_answer("The result is 1,234.50 after checking.") == "1,234.50"
    assert extract_answer("no numeric answer") is None


def test_accuracy_reward_matches_normalized_extracted_answers() -> None:
    completion = "Reasoning here. <answer>1,234</answer>"
    answer = "The answer is #### 1234"

    assert accuracy_reward(completion, answer=answer) == 1.0
    assert accuracy_reward("<answer>48 + 24 = 72</answer>", answer="#### 72") == 1.0
    assert accuracy_reward("<answer>5</answer>", answer="#### 6") == 0.0
    assert accuracy_reward("no answer", answer="#### 6") == 0.0


def test_format_reward_requires_non_empty_answer_tag() -> None:
    assert format_reward("some work <answer>4</answer>") == 1.0
    assert format_reward("some work <answer> </answer>") == 0.0
    assert format_reward("some work #### 4") == 0.0


def test_answer_tags_preserve_case_whitespace_and_empty_tag_precedence() -> None:
    assert extract_answer("work <ANSWER>\n\t42\u2003</AnSwEr>") == "42"
    assert extract_answer("5 <answer> </answer> #### 9") is None
    assert extract_answer("<answer>first <answer>second</answer>") == "first <answer>second"
    assert extract_answer("<answer>unfinished #### 7") == "7"


def test_jsonl_exact_match_and_custom_reward(tmp_path) -> None:
    from mlxrl.data.tasks import Tasks, load_reward, read_jsonl

    source = tmp_path / "train.jsonl"
    source.write_text('\n{"prompt":"name","answer":"ivy","score":0.75}\n')
    rows = read_jsonl(source)
    assert Tasks(rows).score(" ivy\n", rows[0]) == 1
    assert Tasks(rows).score("ivy!", rows[0]) == 0
    plugin = tmp_path / "score.py"
    plugin.write_text("def reward(text, row): return row['score'] if text else 0")
    assert Tasks(rows, load_reward(plugin)).score("test", rows[0]) == .75
    plugin.write_text("reward = 42")
    with pytest.raises(ValueError, match="must define"):
        load_reward(plugin)


@pytest.mark.parametrize("line", ["", "not json", "[]", "{}", '{"prompt":"  "}', '{"prompt":"p"}'])
def test_invalid_training_rows(line, tmp_path) -> None:
    from mlxrl.data.tasks import Tasks, read_jsonl

    source = tmp_path / "train.jsonl"
    source.write_text(line)
    with pytest.raises(ValueError):
        Tasks(read_jsonl(source))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "bad"])
def test_custom_rewards_must_be_finite(value) -> None:
    from mlxrl.data.tasks import Tasks

    row = {"prompt": "test"}
    with pytest.raises(ValueError, match="finite"):
        Tasks([row], lambda text, data: value).score("completion", row)
