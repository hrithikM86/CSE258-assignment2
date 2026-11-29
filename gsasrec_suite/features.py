import math
import numpy as np
import torch
from torch import nn
from .model import SASRec


class FeatureModel(SASRec):
    def __init__(self, feature_type='baseline', text_path=None, **config):
        super().__init__(**config)
        self.feature_type = feature_type
        # Preserve the backbone/dropout RNG stream when adding feature layers.
        with torch.random.fork_rng():
            if feature_type != 'baseline':
                with np.load(text_path, allow_pickle=False) as data:
                    vectors = torch.tensor(data['embeddings'], dtype=torch.float32)
                    available = torch.tensor(data['has_text'], dtype=torch.bool)
                if vectors.shape != (config['num_items'] + 1, 384):
                    raise ValueError('Text embedding dimensions differ from catalog')
                if available.shape != (config['num_items'] + 1,) or available[0]:
                    raise ValueError('Invalid text availability mask')
                if not torch.isfinite(vectors).all():
                    raise ValueError('Non-finite text embeddings')
                vectors[~available] = 0
                self.register_buffer('text_vectors', vectors, persistent=False)
                self.register_buffer('has_text', available, persistent=False)
                self.text_projection = nn.Linear(384, self.hidden_size, bias=False)
                nn.init.xavier_uniform_(self.text_projection.weight)
            if feature_type == 'text_rating':
                self.rating_embeddings = nn.Embedding(6, self.hidden_size, padding_idx=0)
                nn.init.normal_(self.rating_embeddings.weight, std=0.01)
                with torch.no_grad():
                    self.rating_embeddings.weight[0].zero_()

    def forward(self, item_ids, rating_ids=None):
        if item_ids.ndim != 2 or item_ids.size(1) != self.max_length:
            raise ValueError('Expected fixed-length left-padded input')
        mask = item_ids.ne(0).unsqueeze(-1)
        positions = torch.arange(self.max_length, device=item_ids.device)
        sequence = self.item_embeddings(item_ids) * math.sqrt(self.hidden_size)
        if self.feature_type != 'baseline':
            text = self.text_projection(self.text_vectors[item_ids])
            sequence = sequence + text * self.has_text[item_ids].unsqueeze(-1)
        if self.feature_type == 'text_rating':
            if rating_ids is None or rating_ids.shape != item_ids.shape:
                raise ValueError('Aligned historical rating IDs are required')
            sequence = sequence + self.rating_embeddings(rating_ids)
        sequence = self.embedding_dropout(sequence + self.position_embeddings(positions))
        sequence = sequence * mask
        for block in self.blocks:
            sequence = block(sequence) * mask
        return self.final_norm(sequence)
