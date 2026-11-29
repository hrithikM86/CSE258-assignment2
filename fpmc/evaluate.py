import argparse
from pathlib import Path

import torch

from fpmc.data import SPLIT_DIR, load_fpmc_data
from fpmc.model import FPMC
from shared.evaluation import load_validation, rank_targets, report


@torch.inference_mode()
def evaluate(model, histories, targets, batch_size=64):
    model.eval()
    device = next(model.parameters()).device
    users = list(targets)
    ranks = {}

    for offset in range(0, len(users), batch_size):
        batch_users = users[offset : offset + batch_size]
        batch_histories = [histories[user] for user in batch_users]

        user_ids = torch.tensor(
            batch_users, dtype=torch.long, device=device
        )
        previous_items = torch.tensor(
            [history[-1] for history in batch_histories],
            dtype=torch.long,
            device=device,
        )

        scores = model.score_all_items(user_ids, previous_items)
        batch_targets = [targets[user] for user in batch_users]
        batch_ranks = rank_targets(
            scores, batch_histories, batch_targets
        )
        ranks.update(zip(batch_users, batch_ranks.tolist(), strict=True))

    return ranks


def main():
    parser = argparse.ArgumentParser(description="Evaluate FPMC on validation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    histories, _, num_users, num_items = load_fpmc_data()
    targets, no_ties = load_validation(SPLIT_DIR, histories, num_items)

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    if checkpoint.get("model_type") != "fpmc":
        raise ValueError("Expected an FPMC checkpoint.")

    config = checkpoint["model_config"]
    if config["num_users"] != num_users or config["num_items"] != num_items:
        raise ValueError("Checkpoint dimensions differ from the shared dataset.")

    model = FPMC(**config)
    model.load_state_dict(checkpoint["model_state_dict"])

    ranks = evaluate(model, histories, targets, args.batch_size)
    print(f"Selected epoch: {checkpoint['epochs']}")
    report("Validation", list(ranks.values()))
    report(
        "Validation without boundary ties",
        [rank for user, rank in ranks.items() if user in no_ties],
    )


if __name__ == "__main__":
    main()