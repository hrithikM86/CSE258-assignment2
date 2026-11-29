import numpy as np
import torch


class SemanticMixture:
    def __init__(self, mode, neighbors, histories, seed):
        self.mode = mode
        self.neighbors = neighbors
        self.seen = {user: set(items) for user, items in histories.items()}
        self.rng = np.random.default_rng(seed + 209759)
        self.pool_cache = {}
        self.begin_epoch(1)

    def begin_epoch(self, epoch):
        self.epoch = epoch
        self.stats = dict(requested_semantic=0, actual_semantic=0, fallback=0)

    def replace(self, model, states, positives, negatives, users):
        count = negatives.shape[1]
        if self.mode == 'fixed':
            counts = np.full(len(positives), int(count * 0.5 + 0.5))
        elif self.epoch <= 3:
            counts = np.zeros(len(positives), dtype=np.int64)
        elif self.mode == 'curriculum':
            fraction = 0.5 * min(1.0, (self.epoch - 3) / 10)
            counts = np.full(len(positives), int(count * fraction + 0.5))
        else:
            with torch.no_grad():
                pos_scores = (states.detach() * model.item_embeddings(positives)).sum(-1)
                neg_scores = (states.detach()[:, None] * model.item_embeddings(negatives)).sum(-1)
                confidence = torch.sigmoid(pos_scores - neg_scores.max(-1).values)
                fractions = 0.5 * (2 * confidence - 1).clamp(0, 1)
                counts = torch.floor(count * fractions + 0.5).long().numpy()
        result = negatives.clone()
        for row, (user, anchor, slots) in enumerate(zip(users.tolist(), positives.tolist(), counts.tolist(), strict=True)):
            slots = min(int(slots), count - 1)
            self.stats['requested_semantic'] += slots
            if slots == 0:
                continue
            key = (user, anchor)
            if key not in self.pool_cache:
                self.pool_cache[key] = np.array([
                    int(item) for item in self.neighbors[anchor]
                    if item != 0 and item != anchor and item not in self.seen[user]
                ], dtype=np.int64)
            pool = self.pool_cache[key]
            if not len(pool):
                self.stats['fallback'] += slots
                continue
            chosen = self.rng.choice(pool, size=slots, replace=True)
            result[row, -slots:] = torch.from_numpy(chosen)
            self.stats['actual_semantic'] += slots
        return result
