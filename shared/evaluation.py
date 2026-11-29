import csv
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data/processed/beauty_5core"

def load_validation(split_dir, histories, num_items):
    targets = {}
    with (split_dir / "validation.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            user_id = int(row["user_id"])
            item_id = int(row["item_id"])
            if user_id in targets or not 1 <= item_id <= num_items:
                raise ValueError(
                    f"Invalid or repeated validation row for user {user_id}."
                )
            targets[user_id] = item_id

    with (split_dir / "boundary_ties.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        no_ties = {
            int(row["user_id"])
            for row in csv.DictReader(file)
            if row["train_validation_tie"] == row["validation_test_tie"] == "0"
        }

    if not targets or targets.keys() != histories.keys():
        raise ValueError("Expected one validation target for each training user.")

    return targets, no_ties

def rank_targets(scores, histories, targets):
    """Return one-based ranks. Score column j corresponds to item ID j + 1."""
    for row, (history, target) in enumerate(zip(histories, targets, strict=True)):
        if target in history:
            raise ValueError("Validation target also appears in training history.")
        history_columns = torch.as_tensor(history, device=scores.device) - 1
        scores[row, history_columns] = -torch.inf

    item_ids = torch.arange(1, scores.size(1) + 1, device=scores.device)
    target_ids = torch.as_tensor(targets, device=scores.device)
    target_scores = scores.gather(1, (target_ids - 1).unsqueeze(1))

    # When scores tie, the smaller item ID ranks first.
    higher = scores > target_scores
    tied_ahead = (scores == target_scores) & (item_ids < target_ids.unsqueeze(1))
    return 1 + (higher | tied_ahead).sum(dim=1)

def metrics_at_10(ranks):
    ranks = torch.tensor(ranks, dtype=torch.float32)
    hits = (ranks <= 10).float()
    recall = hits.mean().item()
    ndcg = (hits / torch.log2(ranks + 1)).mean().item()
    return recall, ndcg

def report(label, ranks):
    if not ranks:
        print(f"{label}: no users")
        return

    recall, ndcg = metrics_at_10(ranks)
    print(
        f"{label} ({len(ranks):,} users): "
        f"Recall@10={recall:.6f}, NDCG@10={ndcg:.6f}"
    )

def load_held_out(path, users, num_items):
    records = {}

    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            user = int(row["user_id"])
            item = int(row["item_id"])
            rating = float(row["rating"])

            if user in records or not 1 <= item <= num_items:
                raise ValueError(f"Invalid or repeated row for user {user} in {path}.")
            if rating not in (1, 2, 3, 4, 5):
                raise ValueError(f"Invalid rating for user {user} in {path}.")

            records[user] = (item, int(rating))

    if records.keys() != users.keys():
        raise ValueError(f"Expected one interaction per training user in {path}.")

    return records
