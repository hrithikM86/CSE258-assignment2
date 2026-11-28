import torch
from torch import nn


class FPMC(nn.Module):
    def __init__(self, num_users, num_items, embedding_size=64):
        super().__init__()

        self.num_users = num_users
        self.num_items = num_items

        # Learn the user's general product preferences.
        self.user_preferences = nn.Embedding(
            num_users + 1, embedding_size, padding_idx=0
        )
        self.item_preferences = nn.Embedding(
            num_items + 1, embedding_size, padding_idx=0
        )

        # Learn transitions from the previous product to the next product.
        self.previous_items = nn.Embedding(
            num_items + 1, embedding_size, padding_idx=0
        )
        self.next_items = nn.Embedding(
            num_items + 1, embedding_size, padding_idx=0
        )

        for table in (
            self.user_preferences,
            self.item_preferences,
            self.previous_items,
            self.next_items,
        ):
            nn.init.normal_(table.weight, mean=0.0, std=0.01)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, user_ids, previous_item_ids, candidate_ids):
        """Score one candidate per user. Each input has shape [batch]."""
        preference_scores = (
            self.user_preferences(user_ids)
            * self.item_preferences(candidate_ids)
        ).sum(dim=-1)

        transition_scores = (
            self.previous_items(previous_item_ids)
            * self.next_items(candidate_ids)
        ).sum(dim=-1)

        return preference_scores + transition_scores

    def score_all_items(self, user_ids, previous_item_ids):
        """Return [batch, num_items] scores. Column 0 represents item ID 1."""
        preference_scores = (
            self.user_preferences(user_ids)
            @ self.item_preferences.weight[1:].T
        )
        transition_scores = (
            self.previous_items(previous_item_ids)
            @ self.next_items.weight[1:].T
        )

        return preference_scores + transition_scores