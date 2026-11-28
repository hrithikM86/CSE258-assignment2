import torch
from torch import nn


class FactorizationMachine(nn.Module):
    def __init__(
        self,
        num_users,
        num_items,
        text_size=384,
        factors=64,
    ):
        super().__init__()

        # Candidate text + average history text + five rating proportions.
        self.num_dense_features = 2 * text_size + 5

        self.bias = nn.Parameter(torch.zeros(()))

        self.user_linear = nn.Embedding(num_users + 1, 1, padding_idx=0)
        self.item_linear = nn.Embedding(num_items + 1, 1, padding_idx=0)
        self.dense_linear = nn.Linear(
            self.num_dense_features, 1, bias=False
        )

        self.user_factors = nn.Embedding(
            num_users + 1, factors, padding_idx=0
        )
        self.item_factors = nn.Embedding(
            num_items + 1, factors, padding_idx=0
        )
        self.dense_factors = nn.Parameter(
            torch.empty(self.num_dense_features, factors)
        )

        nn.init.zeros_(self.user_linear.weight)
        nn.init.zeros_(self.item_linear.weight)
        nn.init.zeros_(self.dense_linear.weight)

        nn.init.normal_(self.user_factors.weight, std=0.01)
        nn.init.normal_(self.item_factors.weight, std=0.01)
        nn.init.normal_(self.dense_factors, std=0.01)

        with torch.no_grad():
            self.user_factors.weight[0].zero_()
            self.item_factors.weight[0].zero_()

    def forward(
        self,
        user_ids,
        candidate_ids,
        candidate_text,
        history_text,
        rating_proportions,
    ):
        """Return one ranking score per user–candidate pair."""
        features = torch.cat(
            (candidate_text, history_text, rating_proportions),
            dim=-1,
        )

        user_vectors = self.user_factors(user_ids)
        item_vectors = self.item_factors(candidate_ids)

        linear = (
            self.bias
            + self.user_linear(user_ids).squeeze(-1)
            + self.item_linear(candidate_ids).squeeze(-1)
            + self.dense_linear(features).squeeze(-1)
        )

        summed_vectors = (
            user_vectors
            + item_vectors
            + features @ self.dense_factors
        )

        summed_squares = (
            user_vectors.square()
            + item_vectors.square()
            + features.square() @ self.dense_factors.square()
        )

        interactions = 0.5 * (
            summed_vectors.square() - summed_squares
        ).sum(dim=-1)

        return linear + interactions