"""Root-specific temporal relation aggregation with strictly descending event times."""
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .history import HOUR
from .models import TransactionEncoder


class TemporalRelationAggregator(nn.Module):
    def __init__(self, config, relations):
        super().__init__()
        width = config["hidden"]
        self.transforms = nn.Parameter(torch.empty(relations, width, width))
        nn.init.uniform_(self.transforms, -1/math.sqrt(width), 1/math.sqrt(width))
        self.types = nn.Parameter(torch.zeros(relations, width))
        self.self_transform = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.aggregation = config.get("relation_aggregation", "available")
        if self.aggregation not in {"sum", "mean", "available"}:
            raise ValueError(f"Unknown normalization: {self.aggregation}")
        self.decay = config.get("decay", "uniform")
        if self.decay not in {"uniform", "fixed", "learned"}:
            raise ValueError(f"Unknown decay: {self.decay}")
        scales = torch.as_tensor(config.get("tau_hours", 24.), dtype=torch.float32).reshape(-1)
        if (len(scales) not in {1, relations} or not torch.isfinite(scales).all() or (scales <= 0).any()):
            raise ValueError("Supply one positive time scale or one per relation")
        if self.decay == "learned":
            if config.get("per_relation_tau", False):
                scales = scales.expand(relations).clone()
            self.scale_parameter = nn.Parameter(scales + torch.log(-torch.expm1(-scales)))
        else:
            self.register_buffer("scales", scales)
        self.gated = config.get("temporal_gate", False)
        if self.gated:
            self.gate_slope = nn.Parameter(torch.zeros(relations, 6))
            self.gate_bias = nn.Parameter(torch.zeros(relations))

    def time_scales(self):
        return F.softplus(self.scale_parameter).clamp_min(1e-5) if self.decay == "learned" else self.scales

    def forward(self, root, neighbor=None, ages=None, mask=None, context=None):
        self_update = self.self_transform(root)
        if neighbor is None:
            return self.norm(self_update)
        if self.decay == "uniform":
            weights = mask.to(torch.float32)
        else:
            weights = torch.exp(-ages/(self.time_scales()[:, None]*HOUR)).masked_fill(~mask, 0)
        denominator = weights.sum(dim=-1, keepdim=True)
        total = (neighbor*weights.unsqueeze(-1)).sum(dim=-2)
        message = (torch.einsum("...ri,rij->...rj", total, self.transforms) + self.types*denominator)/(denominator+1e-8)
        if self.gated:
            gate = 2*torch.sigmoid((context*self.gate_slope).sum(-1) + self.gate_bias)
            message = message*gate.unsqueeze(-1)
        aggregate = message.sum(dim=-2)
        if self.aggregation == "mean":
            aggregate = aggregate / message.shape[-2]
        elif self.aggregation == "available":
            aggregate = aggregate / (denominator > 0).sum(dim=-2).clamp_min(1)
        return self.norm(self_update+aggregate)


class TemporalRelationNet(nn.Module):
    def __init__(self, dataset, graph, config):
        super().__init__()
        width, relations = config["hidden"], len(graph.relations)
        self.encoder = TransactionEncoder(dataset, width)
        self.depth = config.get("temporal_depth", 0)
        if self.depth not in {0, 1, 2}:
            raise ValueError("Temporal depth must be 0, 1, or 2 transaction-to-transaction passes")
        self.entities = nn.ModuleList(nn.Embedding(size, width, padding_idx=0)
                                      for size in graph.embedding_sizes) if config["embeddings"] else nn.ModuleList()
        self.block = TemporalRelationAggregator(config, relations) if self.depth else nn.Sequential(
            nn.Linear(width, width), nn.LayerNorm(width),
        )
        self.dropout = nn.Dropout(config["dropout"])
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), self.dropout, nn.Linear(width, 1))

    def forward(self, numeric, category, root, entity, neighbor=None, ages=None, mask=None, root_context=None,
                earlier=None, earlier_ages=None, earlier_mask=None, earlier_context=None, representation=None):
        features = self.encoder(numeric, category)
        current = features[root]
        if self.entities:
            vectors = torch.stack([table(entity[:, i]) for i, table in enumerate(self.entities)], dim=1)
            current = current + vectors.sum(dim=1)/(entity != 0).sum(dim=1, keepdim=True).clamp_min(1)
        if self.depth:
            messages = features[neighbor]
            if self.depth == 2:
                # The same transformation is used at both levels to hold capacity fixed.
                messages = self.block(messages, features[earlier], earlier_ages, earlier_mask, earlier_context)
            hidden = self.block(current, messages, ages, mask, root_context)
        else:
            hidden = self.block(current)
        hidden = self.dropout(F.relu(hidden))
        output = self.head(hidden).squeeze(-1)
        return output if representation is None else (output, hidden)


def temporal_batch(dataset, graph, model, rows, features, tensor, stats=None):
    start = time.perf_counter()
    depth = model.get("temporal_depth", 0)
    if depth and model["sampling"]["method"] != "recent":
        raise ValueError("Temporal relation sampling currently supports recent per relation")
    if not depth:
        if stats is not None:
            empty = np.zeros(len(graph.relations), dtype=np.int64)
            used = (graph.nodes[rows] >= 0).sum(axis=0) if model["embeddings"] else empty
            stats.update(len(rows), len(rows), empty, None, used)
        return (*features(rows), tensor(np.arange(len(rows))), tensor(graph.entity_codes(rows))), 0.0
    fanout = model.get("temporal_fanout", 4)
    history = graph.recent_neighbors(fanout)
    horizon = model.get("horizon_hours")
    if horizon is not None and horizon <= 0:
        raise ValueError("The fixed history horizon must be positive")
    excluded = set(model.get("masked_message_relations", ()))
    active = np.array([name not in excluded for name, _, _ in graph.relations]) if excluded else None

    def previous(source):
        roots = np.maximum(source, 0)
        indices = history[roots]
        ages = (dataset.times[roots][..., None, None] - dataset.times[np.maximum(indices, 0)]).astype(np.float32)
        valid = (indices >= 0) & (source[..., None, None] >= 0)
        if active is not None:
            valid &= active[:, None]
        if horizon is not None:
            valid &= ages <= horizon*HOUR
        return indices, np.where(valid, ages, 0), valid

    neighbor, ages, mask = previous(rows)
    earlier = earlier_ages = earlier_mask = earlier_context = None
    if depth == 2:
        earlier, earlier_ages, earlier_mask = previous(np.where(mask, neighbor, -1))
        policy = model.get("cross_relations", "all")
        if policy not in {"all", "same", "different"}:
            raise ValueError(f"Unknown cross-relation policy: {policy}")
        if policy != "all":
            kinds = np.arange(len(graph.relations))
            same = kinds[None, :, None, None, None] == kinds[None, None, None, :, None]
            earlier_mask &= same if policy == "same" else ~same
        earlier_context = None if not model.get("temporal_gate") else tensor(dataset.relation_context[np.maximum(neighbor, 0)])
    sources = [rows, neighbor[mask]]
    if earlier is not None:
        sources.append(earlier[earlier_mask])
    pool, inverse = np.unique(np.concatenate(sources), return_inverse=True)
    neighbor_map = np.zeros(neighbor.shape, dtype=np.int64)
    neighbor_map[mask] = inverse[len(rows):len(rows)+len(sources[1])]
    if earlier is not None:
        earlier_map = np.zeros(earlier.shape, dtype=np.int64)
        earlier_map[earlier_mask] = inverse[len(rows)+len(sources[1]):]
        earlier = tensor(earlier_map)
        earlier_ages, earlier_mask = tensor(earlier_ages), tensor(earlier_mask)
    context = tensor(dataset.relation_context[rows]) if model.get("temporal_gate") else None
    if stats is not None:
        incident = graph.nodes[rows] >= 0 if model["embeddings"] else mask.any(axis=2)
        stats.update(len(rows), len(pool), mask.sum(axis=(0, 2)),
                     None if depth == 1 else np.asarray(sources[2]).size,
                     incident.sum(axis=0))
    return (*features(pool), tensor(inverse[:len(rows)]), tensor(graph.entity_codes(rows)), tensor(neighbor_map),
            tensor(ages), tensor(mask), context, earlier, earlier_ages, earlier_mask, earlier_context), time.perf_counter()-start
