import argparse
from pathlib import Path

import torch

from shared.evaluation import SPLIT_DIR, load_validation, report
from shared.evaluation import load_held_out


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate FPMC or the factorization machine on test."
    )
    parser.add_argument(
        "--model", choices=("fpmc", "factorization_machine"), required=True
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--text-embeddings",
        type=Path,
        default=SPLIT_DIR / "item_text_embeddings.npz",
    )
    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    if checkpoint.get("model_type") != args.model:
        raise ValueError("Checkpoint model type differs from --model.")

    ratings = None

    if args.model == "fpmc":
        from fpmc.data import load_fpmc_data
        from fpmc.evaluate import evaluate
        from fpmc.model import FPMC

        histories, _, num_users, num_items = load_fpmc_data()
        model_class = FPMC
    else:
        from factorization_machine.data import load_fm_data
        from factorization_machine.evaluate import evaluate
        from factorization_machine.model import FactorizationMachine

        (
            histories,
            ratings,
            text_vectors,
            has_text,
            num_users,
            num_items,
        ) = load_fm_data(embeddings_path=args.text_embeddings)
        model_class = FactorizationMachine

    _, no_ties = load_validation(SPLIT_DIR, histories, num_items)
    validation = load_held_out(
        SPLIT_DIR / "validation.csv", histories, num_items
    )
    test = load_held_out(
        SPLIT_DIR / "test.csv", histories, num_items
    )

    for user, (item, rating) in validation.items():
        if item in histories[user]:
            raise ValueError(
                f"Validation item repeats in training history for user {user}."
            )
        histories[user].append(item)
        if ratings is not None:
            ratings[user].append(rating)

    targets = {user: item for user, (item, _) in test.items()}

    config = checkpoint["model_config"]
    if config["num_users"] != num_users or config["num_items"] != num_items:
        raise ValueError("Checkpoint dimensions differ from the dataset.")

    model = model_class(**config)
    model.load_state_dict(checkpoint["model_state_dict"])

    if args.model == "fpmc":
        ranks = evaluate(model, histories, targets)
    else:
        ranks = evaluate(
            model,
            histories,
            ratings,
            targets,
            text_vectors,
            has_text,
        )

    print(f"Model: {args.model}, selected epoch: {checkpoint['epochs']}")
    report("Test", list(ranks.values()))
    report(
        "Test without boundary ties",
        [rank for user, rank in ranks.items() if user in no_ties],
    )


if __name__ == "__main__":
    main()