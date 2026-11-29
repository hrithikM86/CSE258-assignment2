import argparse
from pathlib import Path

import torch

from factorization_machine.data import (
    SPLIT_DIR,
    history_features,
    load_fm_data,
)
from factorization_machine.model import FactorizationMachine
from shared.evaluation import load_validation, rank_targets, report


@torch.inference_mode()
def evaluate(
    model,
    histories,
    ratings,
    targets,
    text_vectors,
    has_text,
    batch_size=64,
    candidate_batch_size=256,
):
    """Evaluate on CPU using the FM's expanded scoring formula."""
    model.eval()
    text_size = text_vectors.shape[1]

    # Candidate text occupies the first text_size dense features.
    candidate_factors = model.dense_factors[:text_size]
    context_factors = model.dense_factors[text_size:]
    dense_weights = model.dense_linear.weight.squeeze(0)

    candidate_text = text_vectors[1:]
    item_vectors = model.item_factors.weight[1:]

    candidate_vectors = (
        item_vectors + candidate_text @ candidate_factors
    )
    candidate_squared_terms = (
        item_vectors.square()
        + candidate_text.square() @ candidate_factors.square()
    )

    candidate_bias = (
        model.item_linear.weight[1:, 0]
        + candidate_text @ dense_weights[:text_size]
        + 0.5
        * (
            candidate_vectors.square() - candidate_squared_terms
        ).sum(dim=1)
    )

    users = list(targets)
    ranks = {}

    for offset in range(0, len(users), batch_size):
        batch_users = users[offset : offset + batch_size]
        features = [
            history_features(
                histories[user],
                ratings[user],
                text_vectors,
                has_text,
            )
            for user in batch_users
        ]
        history_text = torch.stack([text for text, _ in features])
        rating_features = torch.stack([stars for _, stars in features])
        context = torch.cat((history_text, rating_features), dim=1)

        user_ids = torch.tensor(batch_users, dtype=torch.long)
        user_vectors = model.user_factors(user_ids)
        context_vectors = user_vectors + context @ context_factors

        context_squared_terms = (
            user_vectors.square()
            + context.square() @ context_factors.square()
        )
        context_bias = (
            model.bias
            + model.user_linear(user_ids).squeeze(-1)
            + context @ dense_weights[text_size:]
            + 0.5
            * (
                context_vectors.square() - context_squared_terms
            ).sum(dim=1)
        )

        scores = (
            context_vectors @ candidate_vectors.T
            + context_bias.unsqueeze(1)
            + candidate_bias.unsqueeze(0)
        )

        batch_ranks = rank_targets(
            scores,
            [histories[user] for user in batch_users],
            [targets[user] for user in batch_users],
        )
        ranks.update(zip(batch_users, batch_ranks.tolist(), strict=True))

    return ranks


def main():
    parser = argparse.ArgumentParser(
        description="Validate the feature-aware factorization machine."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--text-embeddings",
        type=Path,
        default=SPLIT_DIR / "item_text_embeddings.npz",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    (
        histories,
        ratings,
        text_vectors,
        has_text,
        num_users,
        num_items,
    ) = load_fm_data(embeddings_path=args.text_embeddings)

    targets, no_ties = load_validation(SPLIT_DIR, histories, num_items)
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    if checkpoint.get("model_type") != "factorization_machine":
        raise ValueError("Expected a factorization-machine checkpoint.")

    config = checkpoint["model_config"]
    if config["num_users"] != num_users or config["num_items"] != num_items:
        raise ValueError("Checkpoint dimensions differ from the dataset.")

    model = FactorizationMachine(**config)
    model.load_state_dict(checkpoint["model_state_dict"])

    ranks = evaluate(
        model,
        histories,
        ratings,
        targets,
        text_vectors,
        has_text,
        batch_size=args.batch_size,
    )

    print(f"Selected epoch: {checkpoint['epochs']}")
    report("Validation", list(ranks.values()))
    report(
        "Validation without boundary ties",
        [rank for user, rank in ranks.items() if user in no_ties],
    )


if __name__ == "__main__":
    main()