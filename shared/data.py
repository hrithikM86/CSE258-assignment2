import csv
from collections import defaultdict
from pathlib import Path

def load_training_data(split_dir):
    """Return training sequences in split-file order and the catalog size."""
    split_dir = Path(split_dir)
    with (split_dir / "item_ids.csv").open(encoding="utf-8", newline="") as file:
        item_ids = sorted(int(row["item_id"]) for row in csv.DictReader(file))

    if not item_ids or item_ids != list(range(1, len(item_ids) + 1)):
        raise ValueError("Expected consecutive item IDs starting at 1.")

    histories = defaultdict(list)
    with (split_dir / "train.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            user_id = int(row["user_id"])
            item_id = int(row["item_id"])
            if user_id < 1 or not 1 <= item_id <= len(item_ids):
                raise ValueError(f"Invalid training IDs: user={user_id}, item={item_id}")
            histories[user_id].append(item_id)

    if not histories:
        raise ValueError("The training split is empty.")

    return dict(histories), len(item_ids)

def load_training_data_with_ratings(split_dir):
    """Load aligned item and rating histories in the saved split order."""
    split_dir = Path(split_dir)
    histories, num_items = load_training_data(split_dir)
    ratings = {user_id: [] for user_id in histories}

    with (split_dir / "train.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        for row in csv.DictReader(file):
            user_id = int(row["user_id"])
            rating = float(row["rating"])

            if rating not in (1, 2, 3, 4, 5):
                raise ValueError(
                    f"Expected a whole-star rating from 1 to 5, got {rating}."
                )

            ratings[user_id].append(int(rating))

    for user_id, history in histories.items():
        if len(history) != len(ratings[user_id]):
            raise ValueError(f"Items and ratings differ for user {user_id}.")

    return histories, ratings, num_items
