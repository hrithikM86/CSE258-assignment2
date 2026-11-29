import argparse
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from factorization_machine.data import ROOT, SPLIT_DIR, load_fm_data
from factorization_machine.evaluate import evaluate
from factorization_machine.model import FactorizationMachine
from fpmc.train import sample_negatives
from shared.evaluation import load_validation, metrics_at_10


def build_training_examples(histories, ratings, text_vectors, has_text):
    """Prepare each next-item target with features from its earlier history."""
    users = []
    targets = []
    history_text = []
    rating_features = []

    for user, items in histories.items():
        if len(items) < 2:
            continue

        ids = torch.tensor(items, dtype=torch.long)
        stars = torch.tensor(ratings[user], dtype=torch.long)

        # Prefix ending immediately before each target.
        text_sums = text_vectors[ids].cumsum(dim=0)[:-1]
        text_counts = has_text[ids].long().cumsum(dim=0)[:-1]
        mean_text = text_sums / text_counts.clamp_min(1).unsqueeze(1)

        star_counts = F.one_hot(stars - 1, num_classes=5).float()
        star_counts = star_counts.cumsum(dim=0)[:-1]
        prefix_lengths = torch.arange(
            1, len(items), dtype=torch.float32
        ).unsqueeze(1)

        users.append(torch.full((len(items) - 1,), user, dtype=torch.long))
        targets.append(ids[1:])
        history_text.append(mean_text)
        rating_features.append(star_counts / prefix_lengths)

    if not users:
        raise ValueError("No next-item training examples were found.")

    return (
        torch.cat(users),
        torch.cat(targets),
        torch.cat(history_text),
        torch.cat(rating_features),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train a factorization machine with text and rating features."
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--factors", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--regularization", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument(
        "--text-embeddings",
        type=Path,
        default=SPLIT_DIR / "item_text_embeddings.npz",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs" / "factorization_machine" / "best.pt",
    )
    args = parser.parse_args()

    if min(args.epochs, args.patience, args.batch_size, args.factors) < 1:
        parser.error("Epochs, patience, batch size, and factors must be positive.")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    if not isfinite(args.regularization) or args.regularization < 0:
        parser.error("--regularization must be nonnegative and finite")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    (
        histories,
        ratings,
        text_vectors,
        has_text,
        num_users,
        num_items,
    ) = load_fm_data(embeddings_path=args.text_embeddings)

    validation_targets, _ = load_validation(
        SPLIT_DIR, histories, num_items
    )
    seen = {user: set(items) for user, items in histories.items()}
    if any(len(items) >= num_items for items in seen.values()):
        raise ValueError("A user has no eligible training negatives.")

    users, targets, history_text, rating_features = build_training_examples(
        histories, ratings, text_vectors, has_text
    )
    print(f"Training examples: {len(users):,}", flush=True)

    config = {
        "num_users": num_users,
        "num_items": num_items,
        "text_size": text_vectors.shape[1],
        "factors": args.factors,
    }
    model = FactorizationMachine(**config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.regularization,
    )

    best_epoch = 0
    best_ndcg = float("-inf")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        order = torch.randperm(len(users))
        total_loss = 0.0
        total_examples = 0

        for batch_number, offset in enumerate(
            range(0, len(users), args.batch_size)
        ):
            if args.max_batches is not None and batch_number >= args.max_batches:
                break

            indices = order[offset : offset + args.batch_size]
            batch_users = users[indices]
            positives = targets[indices]
            negatives = sample_negatives(
                batch_users.tolist(), seen, num_items, rng
            )

            positive_scores = model(
                batch_users,
                positives,
                text_vectors[positives],
                history_text[indices],
                rating_features[indices],
            )
            negative_scores = model(
                batch_users,
                negatives,
                text_vectors[negatives],
                history_text[indices],
                rating_features[indices],
            )

            loss = F.softplus(negative_scores - positive_scores).mean()
            if not isfinite(loss.item()):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(indices)
            total_examples += len(indices)

        ranks = evaluate(
            model,
            histories,
            ratings,
            validation_targets,
            text_vectors,
            has_text,
        )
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
                    "model_type": "factorization_machine",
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