"""Train a compact color-answer policy with a custom reward."""

from mlxrl.cli import train
from mlxrl.config import TrainConfig

rows = [
    {"prompt": f"One word. What color is {item}? Answer:", "answer": color}
    for item, color in [("grass", "green"), ("snow", "white"), ("a lemon", "yellow")]
]


def reward(completion, row):
    words = completion.lower().strip().rstrip(".!").split()
    return float(row["answer"] in words) + 0.2 * (len(words) == 1)


if __name__ == "__main__":
    config = TrainConfig(steps=8, group_size=4, max_completion_len=16, output="runs/colors.npz")
    train(config, data=rows, reward=reward)
