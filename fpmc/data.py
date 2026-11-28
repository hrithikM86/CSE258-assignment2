import csv
from pathlib import Path

import torch

from gsasrec.data import load_training_data


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "processed" / "beauty_5core"


def load_fpmc_data(split_dir=SPLIT_DIR):
    histories, num_items = load_training_data(split_dir)

    with (Path(split_dir) / "user_ids.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        user_ids = sorted(
            int(row["user_id"]) for row in csv.DictReader(file)
        )

    if user_ids != list(range(1, len(user_ids) + 1)):
        raise ValueError("Expected consecutive user IDs starting at 1.")
    if set(user_ids) != set(histories):
        raise ValueError("User mapping and training users differ.")

    transitions = [
        (user, previous, target)
        for user, history in histories.items()
        for previous, target in zip(history[:-1], history[1:], strict=True)
    ]
    if not transitions:
        raise ValueError("No training transitions were found.")

    return (
        histories,
        torch.tensor(transitions, dtype=torch.long),
        len(user_ids),
        num_items,
    )


if __name__ == "__main__":
    histories, transitions, num_users, num_items = load_fpmc_data()

    print(f"Users: {num_users:,}")
    print(f"Products: {num_items:,}")
    print(f"Training reviews: {sum(map(len, histories.values())):,}")
    print(f"Training transitions: {len(transitions):,}")
    print("First five transitions [user, previous item, target item]:")
    print(transitions[:5])