import csv
from pathlib import Path

import numpy as np
import torch

from gsasrec_text_rating.data import load_training_data_with_ratings


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "processed" / "beauty_5core"


def history_features(item_ids, ratings, text_vectors, has_text):
    """Build mean text and star proportions from available history."""
    if len(item_ids) != len(ratings):
        raise ValueError("Items and ratings must have equal lengths.")

    text_size = text_vectors.shape[1]
    mean_text = torch.zeros(text_size, dtype=torch.float32)
    proportions = torch.zeros(5, dtype=torch.float32)

    if not item_ids:
        return mean_text, proportions

    ids = torch.tensor(item_ids, dtype=torch.long)
    available = has_text[ids]

    if available.any().item():
        mean_text = text_vectors[ids[available]].mean(dim=0)

    stars = torch.tensor(ratings, dtype=torch.long)
    if ((stars < 1) | (stars > 5)).any().item():
        raise ValueError("Historical ratings must be between 1 and 5.")

    proportions = torch.bincount(
        stars - 1, minlength=5
    ).float() / len(stars)

    return mean_text, proportions


def load_fm_data(
    split_dir=SPLIT_DIR,
    embeddings_path=None,
):
    split_dir = Path(split_dir)
    if embeddings_path is None:
        embeddings_path = split_dir / "item_text_embeddings.npz"

    histories, ratings, num_items = load_training_data_with_ratings(
        split_dir
    )

    with (split_dir / "user_ids.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        user_ids = sorted(
            int(row["user_id"]) for row in csv.DictReader(file)
        )

    if user_ids != list(range(1, len(user_ids) + 1)):
        raise ValueError("Expected consecutive user IDs starting at 1.")
    if set(user_ids) != set(histories):
        raise ValueError("User mapping and training users differ.")

    with np.load(embeddings_path, allow_pickle=False) as data:
        text_vectors = torch.from_numpy(
            data["embeddings"].copy()
        ).float()
        has_text = torch.from_numpy(
            data["has_text"].copy()
        ).bool()

    if text_vectors.shape != (num_items + 1, 384):
        raise ValueError("Unexpected text embedding shape.")
    if has_text.shape != (num_items + 1,):
        raise ValueError("Unexpected text availability mask.")
    if has_text[0].item():
        raise ValueError("Padding item must have no text.")
    if not torch.isfinite(text_vectors).all().item():
        raise ValueError("Text embeddings contain non-finite values.")

    # Ensure missing-text products and padding contribute zero.
    text_vectors[~has_text] = 0

    return (
        histories,
        ratings,
        text_vectors,
        has_text,
        len(user_ids),
        num_items,
    )


if __name__ == "__main__":
    (
        histories,
        ratings,
        text_vectors,
        has_text,
        num_users,
        num_items,
    ) = load_fm_data()

    user = next(iter(histories))
    mean_text, proportions = history_features(
        histories[user],
        ratings[user],
        text_vectors,
        has_text,
    )

    print(f"Users: {num_users:,}")
    print(f"Products: {num_items:,}")
    print(f"Text embedding shape: {tuple(text_vectors.shape)}")
    print(f"Example user: {user}")
    print(f"Historical ratings: {ratings[user]}")
    print(f"Mean history text shape: {tuple(mean_text.shape)}")
    print(f"Rating proportions: {proportions.tolist()}")