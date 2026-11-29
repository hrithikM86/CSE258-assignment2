import argparse
import random
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from fpmc.data import ROOT, SPLIT_DIR, load_fpmc_data
from fpmc.evaluate import evaluate
from fpmc.model import FPMC
from shared.evaluation import load_validation, metrics_at_10


def sample_negatives(user_ids, histories, num_items, rng):
    """Sample uniformly from products absent from each user's training history."""
    negatives = []

    for user in user_ids:
        seen = histories[user]
        candidate = int(rng.integers(1, num_items + 1))
        while candidate in seen:
            candidate = int(rng.integers(1, num_items + 1))
        negatives.append(candidate)

    return torch.tensor(negatives, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description="Train FPMC on Beauty 5-core.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--regularization", type=float, default=0.0001)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs" / "fpmc" / "best.pt",
    )
    args = parser.parse_args()

    if min(
        args.epochs, args.patience, args.batch_size, args.embedding_size
    ) < 1:
        parser.error("Epochs, patience, batch size, and embedding size must be positive.")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    if not isfinite(args.regularization) or args.regularization < 0:
        parser.error("--regularization must be nonnegative and finite")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    histories, transitions, num_users, num_items = load_fpmc_data()
    targets, _ = load_validation(SPLIT_DIR, histories, num_items)
    seen_items = {
        user: set(history) for user, history in histories.items()
    }
    if any(len(items) >= num_items for items in seen_items.values()):
        raise ValueError("A training user has no eligible negative products.")

    config = {
        "num_users": num_users,
        "num_items": num_items,
        "embedding_size": args.embedding_size,
    }
    model = FPMC(**config)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate
    )

    best_ndcg = float("-inf")
    best_epoch = 0
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        order = torch.randperm(len(transitions))
        total_loss = 0.0
        total_examples = 0

        for batch_number, offset in enumerate(
            range(0, len(transitions), args.batch_size)
        ):
            if args.max_batches is not None and batch_number >= args.max_batches:
                break

            batch = transitions[order[offset : offset + args.batch_size]]
            users, previous, positives = batch.unbind(dim=1)
            negatives = sample_negatives(
                users.tolist(), seen_items, num_items, rng
            )

            positive_scores = model(users, previous, positives)
            negative_scores = model(users, previous, negatives)
            ranking_loss = F.softplus(
                negative_scores - positive_scores
            ).mean()

            # Penalize embeddings used by these training examples.
            vectors = (
                model.user_preferences(users),
                model.item_preferences(positives),
                model.item_preferences(negatives),
                model.previous_items(previous),
                model.next_items(positives),
                model.next_items(negatives),
            )
            penalty = sum(
                vector.square().sum(dim=-1).mean()
                for vector in vectors
            )
            loss = ranking_loss + args.regularization * penalty

            if not isfinite(loss.item()):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch)
            total_examples += len(batch)

        ranks = evaluate(model, histories, targets)
        recall, ndcg = metrics_at_10(list(ranks.values()))

        print(
            f"Epoch {epoch:02d}: loss={total_loss / total_examples:.4f}, "
            f"validation Recall@10={recall:.6f}, NDCG@10={ndcg:.6f}, "
            f"time={perf_counter() - start:.1f}s",
            flush=True,
        )

        if ndcg > best_ndcg:
            best_ndcg = ndcg
            best_epoch = epoch
            torch.save(
                {
                    "model_type": "fpmc",
                    "model_config": config,
                    "model_state_dict": model.state_dict(),
                    "epochs": epoch,
                    "seed": args.seed,
                    "validation_recall_at_10": recall,
                    "validation_ndcg_at_10": ndcg,
                    "learning_rate": args.learning_rate,
                    "regularization": args.regularization,
                },
                args.checkpoint,
            )
        elif epoch - best_epoch >= args.patience:
            print(f"Early stop at epoch {epoch}.")
            break

    print(f"Best epoch: {best_epoch}, validation NDCG@10={best_ndcg:.6f}")
    print(f"Best checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()