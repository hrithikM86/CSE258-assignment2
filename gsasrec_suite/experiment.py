import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .features import FeatureModel
from .neighbors import load_or_build
from .semantic import SemanticMixture
from .padding import left_pad
from .protocol import verify_split
from .shared_data import load_training_data


ROOT = Path(__file__).resolve().parents[1]
MODES = {"sasrec": (1, 0.0), "bce32": (32, 0.0), "baseline": (32, 0.5), "text": (32, 0.5), "text_rating": (32, 0.5), "fixed": (32, 0.5), "curriculum": (32, 0.5), "confidence": (32, 0.5)}


def load_targets(directory, name):
    result = {}
    with (directory / name).open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            user, item = int(row["user_id"]), int(row["item_id"])
            if user in result:
                raise ValueError(f"Duplicate held-out user {user}")
            result[user] = item
    return result


def read_data(directory):
    fingerprint = verify_split(directory)
    histories, num_items = load_training_data(directory)
    validation = load_targets(directory, "validation.csv")
    if histories.keys() != validation.keys():
        raise ValueError("Validation users differ from training users")
    with (directory / "boundary_ties.csv").open(newline="") as source:
        no_ties = {
            int(row["user_id"]) for row in csv.DictReader(source)
            if row["train_validation_tie"] == row["validation_test_tie"] == "0"
        }
    return histories, num_items, validation, no_ties, fingerprint


@torch.inference_mode()
def evaluate(model, histories, targets, no_ties, batch_size=128, ratings=None):
    model.eval()
    ranks = {}
    users = list(targets)
    for offset in range(0, len(users), batch_size):
        batch_users = users[offset:offset + batch_size]
        inputs = left_pad([histories[user] for user in batch_users], model.max_length)
        rating_ids = left_pad(
            [[ratings[user][item] for item in histories[user]] for user in batch_users],
            model.max_length,
        )
        states = model(inputs, rating_ids)[:, -1]
        scores = states @ model.item_embeddings.weight[1:].T
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite candidate scores")
        for index, user in enumerate(batch_users):
            target = targets[user]
            if target in histories[user]:
                raise ValueError("Target repeats in observed history")
            scores[index, torch.tensor(histories[user]) - 1] = -torch.inf
            target_score = scores[index, target - 1]
            # Smaller item ID wins a score tie.
            rank = 1 + (scores[index] > target_score).sum().item()
            rank += (scores[index, :target - 1] == target_score).sum().item()
            ranks[user] = int(rank)

    def metrics(values):
        if not values:
            return {"users": 0, "recall_at_10": None, "ndcg_at_10": None}
        return {
            "users": len(values),
            "recall_at_10": sum(rank <= 10 for rank in values) / len(values),
            "ndcg_at_10": sum(
                1 / math.log2(rank + 1) for rank in values if rank <= 10
            ) / len(values),
        }

    return {
        "all_users": metrics(list(ranks.values())),
        "without_boundary_ties": metrics(
            [rank for user, rank in ranks.items() if user in no_ties]
        ),
    }


class Sampler:
    def __init__(self, histories, num_items, length, seed, ratings):
        self.ratings = ratings
        self.histories = histories
        self.users = np.array([u for u, items in histories.items() if len(items) >= 2])
        self.seen = {u: set(histories[u]) for u in self.users}
        if not len(self.users) or any(len(s) >= num_items for s in self.seen.values()):
            raise ValueError("No eligible users or negatives")
        self.num_items = num_items
        self.length = length
        # Independent streams keep user sampling identical across negative budgets.
        self.user_rng = np.random.default_rng(seed)
        self.negative_rng = np.random.default_rng(seed + 104729)

    def sample(self, batch_size, count):
        users = self.user_rng.choice(self.users, batch_size, replace=True)
        self.last_users = torch.from_numpy(users.copy())
        inputs = np.zeros((batch_size, self.length), dtype=np.int64)
        targets = np.zeros_like(inputs)
        negatives = np.zeros((batch_size, self.length, count), dtype=np.int64)
        for row, user in enumerate(users):
            history = self.histories[user]
            x = history[:-1][-self.length:]
            y = history[1:][-self.length:]
            inputs[row, -len(x):] = x
            targets[row, -len(y):] = y
            draws = self.negative_rng.integers(
                1, self.num_items + 1, size=(len(y), count)
            )
            rejected = np.isin(draws, list(self.seen[user]))
            while rejected.any():
                draws[rejected] = self.negative_rng.integers(
                    1, self.num_items + 1, size=int(rejected.sum())
                )
                rejected = np.isin(draws, list(self.seen[user]))
            negatives[row, -len(y):] = draws
        rating_ids = np.zeros_like(inputs)
        for row, user in enumerate(users):
            for col, item in enumerate(inputs[row]):
                if item:
                    rating_ids[row, col] = self.ratings[user][int(item)]
        return tuple(torch.from_numpy(value) for value in (inputs, targets, negatives, rating_ids))


def loss_for_batch(model, inputs, positives, negatives, num_items, t, rating_ids, mixture=None, users=None):
    valid = positives != 0
    states = model(inputs, rating_ids)[valid]
    positive_logits = (
        states * model.item_embeddings(positives[valid])
    ).sum(-1)
    selected_negatives = negatives[valid]
    if mixture is not None:
        expanded_users = users[:, None].expand_as(positives)[valid]
        selected_negatives = mixture.replace(
            model, states, positives[valid], selected_negatives, expanded_users
        )
    negative_logits = (
        states[:, None, :] * model.item_embeddings(selected_negatives)
    ).sum(-1)
    count = negatives.shape[-1]
    alpha = count / (num_items - 1)
    beta = 1 - t * (1 - alpha)
    # Average over positions and sum candidate terms, matching SASRec's BCE
    # scale at k=1. Use this same convention in all three arms.
    return (
        beta * F.softplus(-positive_logits)
        + F.softplus(negative_logits).sum(-1)
    ).mean()


def add_ratings(result, path):
    with path.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            user, item = int(row['user_id']), int(row['item_id'])
            rating = float(row['rating'])
            if rating not in (1, 2, 3, 4, 5):
                raise ValueError('Invalid historical rating')
            items = result.setdefault(user, {})
            if item in items:
                raise ValueError('Repeated user-item interaction')
            items[item] = int(rating)


def load_ratings(path):
    result = {}
    add_ratings(result, path)
    return result


def backbone_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.startswith(('text_', 'rating_', 'has_text')):
            continue
        digest.update(name.encode())
        digest.update(value.detach().numpy().tobytes())
    return digest.hexdigest()


def train(args):
    run = args.output / f"{args.mode}_seed{args.seed}"
    run.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    histories, num_items, targets, no_ties, fingerprint = read_data(args.split_dir)
    config = dict(
        num_items=num_items, max_length=args.max_length, hidden_size=args.hidden_size,
        num_blocks=2, num_heads=1, dropout=0.5, feature_type=args.mode if args.mode in ("text", "text_rating") else "baseline",
    )
    model = FeatureModel(text_path=args.text_embeddings, **config)
    state_hash = hashlib.sha256()
    for value in model.state_dict().values():
        state_hash.update(value.detach().numpy().tobytes())
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001, betas=(0.9, 0.98), eps=1e-8
    )
    ratings = load_ratings(args.split_dir / "train.csv")
    sampler = Sampler(histories, num_items, args.max_length, args.seed, ratings)
    count, t = MODES[args.mode]
    mixture = None
    neighbor_metadata = None
    if args.mode in ('fixed', 'curriculum', 'confidence'):
        neighbors, _, neighbor_metadata = load_or_build(
            args.text_embeddings, ROOT / 'artifacts/gsasrec_suite', num_items, 100
        )
        mixture = SemanticMixture(args.mode, neighbors, histories, args.seed)
    smoke = args.max_batches is not None
    metadata = {
        "model_config": config, "seed": args.seed, "mode": args.mode,
        "negatives": count, "t": t, "epochs": args.epochs,
        "patience": args.patience, "batch_size": args.batch_size,
        "optimizer": "Adam", "lr": 0.001, "betas": [0.9, 0.98],
        "negative_eligibility": "exclude all user training positives; with replacement",
        "loss_reduction": "sum candidates, mean valid positions",
        "manifest_sha256": fingerprint,
        "initial_state_sha256": state_hash.hexdigest(),
        "backbone_sha256": backbone_hash(model),
        "text_sha256": hashlib.sha256(args.text_embeddings.read_bytes()).hexdigest() if args.mode not in ("baseline", "sasrec", "bce32") else None,
        "smoke_run": smoke,
        "neighbor_cache": neighbor_metadata,
        "semantic_schedule": "top100; fraction0.5; warmup3; ramp10",
        "versions": {"torch": str(torch.__version__), "numpy": str(np.__version__)},
    }
    (run / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    best, best_epoch = -math.inf, 0
    batches = max(1, len(histories) // args.batch_size)
    if args.max_batches:
        batches = min(batches, args.max_batches)
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        if mixture is not None:
            mixture.begin_epoch(epoch)
        total, positions = 0.0, 0
        for _ in range(batches):
            inputs, positives, negatives, rating_ids = sampler.sample(args.batch_size, count)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(model, inputs, positives, negatives, num_items, t, rating_ids, mixture, sampler.last_users)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            optimizer.step()
            valid_count = positives.count_nonzero().item()
            total += loss.item() * valid_count
            positions += valid_count
        result = evaluate(model, histories, targets, no_ties, ratings=ratings)
        record = dict(epoch=epoch, loss=total / positions,
                      seconds=perf_counter() - start, sampling=dict(mixture.stats) if mixture is not None else None, **result)
        with (run / "metrics.jsonl").open("a") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        ndcg = result["all_users"]["ndcg_at_10"]
        if ndcg > best:
            best, best_epoch = ndcg, epoch
            torch.save(dict(model_config=config, model_state_dict=model.state_dict(),
                            epoch=epoch, metadata=metadata), run / "best.pt")
            (run / "validation.json").write_text(json.dumps(record, indent=2) + "\n")
        elif epoch - best_epoch >= args.patience:
            break
    summary = dict(mode=args.mode, seed=args.seed, best_epoch=best_epoch,
                   stopped_epoch=epoch, best_validation_ndcg_at_10=best,
                   smoke_run=smoke)
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/gsasrec_suite")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "data/processed/beauty_5core")
    parser.add_argument("--epochs", type=int, default=201)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=50)
    parser.add_argument("--max-length", type=int, default=50)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--text-embeddings", type=Path, default=ROOT / "data/processed/beauty_5core/item_text_embeddings.npz")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.hidden_size,
           args.max_length, args.threads) < 1:
        parser.error("Counts must be positive")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    torch.set_num_threads(args.threads)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        histories, num_items, targets, no_ties, fingerprint = read_data(args.split_dir)
        if fingerprint != checkpoint["metadata"]["manifest_sha256"]:
            raise ValueError("Checkpoint split fingerprint differs")
        ratings = load_ratings(args.split_dir / "train.csv")
        if args.split == "test":
            add_ratings(ratings, args.split_dir / "validation.csv")
            if checkpoint["metadata"]["smoke_run"]:
                parser.error("Use a full-run checkpoint for test evaluation")
            histories = {u: h + [targets[u]] for u, h in histories.items()}
            targets = load_targets(args.split_dir, "test.csv")
            if targets.keys() != histories.keys():
                raise ValueError("Test users differ")
        expected_text = checkpoint['metadata'].get('text_sha256')
        if expected_text and hashlib.sha256(args.text_embeddings.read_bytes()).hexdigest() != expected_text:
            raise ValueError('Text embeddings differ from training')
        model = FeatureModel(text_path=args.text_embeddings, **checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        result = dict(split=args.split, epoch=checkpoint["epoch"],
                      **evaluate(model, histories, targets, no_ties, ratings=ratings))
        print(json.dumps(result, indent=2))
        (args.checkpoint.parent / f"{args.split}_reload.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
    else:
        if args.mode is None:
            parser.error("--mode is required for training")
        train(args)


if __name__ == "__main__":
    main()
