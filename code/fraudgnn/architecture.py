"""Temporal transaction encoders on compact, strictly historical neighborhoods."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .adaptive_edges import LearnableEdgeScorer, edge_options, strict_top_k
from .history import HOUR
from .models import TransactionEncoder, classification_head


def _option(config, key, default, choices):
    value = config.get(key, default)
    if value not in choices:
        raise ValueError(f"{key} must be one of {', '.join(choices)}, got {value!r}")
    return value


def _sum(values, indices, size):
    return values.new_zeros((size, *values.shape[1:])).index_add_(0, indices, values)


def _softmax(scores, group, size):
    scores = scores.float()
    maxima = scores.new_full((size, *scores.shape[1:]), -torch.inf)
    index = group.view(-1, *([1] * (scores.ndim - 1))).expand_as(scores)
    maxima.scatter_reduce_(0, index, scores.detach(), reduce="amax", include_self=True)
    numerators = (scores - maxima[group]).exp()
    return numerators / _sum(numerators, group, size)[group].clamp_min(1e-20)


class TimeEncoding(nn.Module):
    """Relative time in hours. The Fourier periods range from one hour to four weeks."""

    def __init__(self, mode, width):
        super().__init__()
        self.mode = mode
        if mode == "log":
            self.projection = nn.Linear(1, width, bias=False)
        elif mode == "fourier":
            periods = torch.logspace(0, math.log10(28 * 24), 8)
            self.register_buffer("frequencies", 2 * math.pi / periods)
            self.projection = nn.Linear(16, width, bias=False)
        elif mode == "learned":
            self.projection = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, ages):
        hours = ages.float().unsqueeze(-1) / HOUR
        if self.mode == "fourier":
            phases = hours * self.frequencies
            return self.projection(torch.cat((phases.sin(), phases.cos()), dim=-1))
        return self.projection(hours.log1p())


class HistoricalAggregator(nn.Module):
    """Aggregate a sparse edge list into active parent/relation groups."""

    def __init__(self, config, relations):
        super().__init__()
        width = config["hidden"]
        self.aggregation = _option(config, "neighbor_aggregation", "mean",
                                   ("mean", "sum", "attention", "gru", "transformer"))
        self.decay = _option(config, "decay", "uniform", ("uniform", "fixed", "learned"))
        self.time_mode = _option(config, "time_encoding", "none", ("none", "log", "fourier", "learned"))
        self.sequence_mode = self.aggregation in {"gru", "transformer"}
        if self.sequence_mode and self.decay != "uniform":
            raise ValueError("Explicit decay is supported with mean, sum or attention aggregation")
        if self.time_mode != "none":
            self.time = TimeEncoding(self.time_mode, width)
        if self.decay != "uniform":
            scales = torch.as_tensor(config.get("tau_hours", 24.), dtype=torch.float32).reshape(-1)
            if scales.numel() not in {1, relations} or not torch.isfinite(scales).all() or (scales <= 0).any():
                raise ValueError("Supply one positive time scale or one per relation")
            if self.decay == "learned":
                if config.get("per_relation_tau", False):
                    scales = scales.expand(relations).clone()
                self.scale_parameter = nn.Parameter(scales + torch.log(-torch.expm1(-scales)))
            else:
                self.register_buffer("scales", scales)
        self.value = nn.Linear(width, width, bias=False)
        if self.aggregation in {"attention", "transformer"}:
            self.heads = config.get("heads", 4)
            if not isinstance(self.heads, int) or self.heads < 1 or width % self.heads:
                raise ValueError("Attention heads must divide hidden size")
            self.head_width = width // self.heads
            self.query = nn.Linear(width, width, bias=False)
            self.key = nn.Linear(width, width, bias=False)
        if self.aggregation == "gru":
            self.sequence = nn.GRU(width, width, batch_first=True)
        if self.aggregation == "transformer":
            self.sequence = nn.TransformerEncoderLayer(
                width, self.heads, dim_feedforward=2 * width, dropout=config["dropout"], batch_first=True,
                activation="gelu", norm_first=True,
            )
        self.attention_chunk = config.get("attention_chunk", 256)
        if not isinstance(self.attention_chunk, int) or self.attention_chunk < 1:
            raise ValueError("attention_chunk must be a positive integer")

    def scales_hours(self):
        if self.decay == "learned":
            return F.softplus(self.scale_parameter).clamp_min(1e-5)
        return self.scales

    def _packed_sequence(self, value, group, position, counts, width, query):
        padded = value.new_zeros((len(counts), width, value.shape[-1]))
        padded[group, position] = value
        if self.aggregation == "gru":
            encoded, _ = self.sequence(padded)
            return encoded[torch.arange(len(counts), device=value.device), counts - 1]
        valid = torch.arange(width, device=value.device)[None, :] < counts[:, None]
        # All sequence entries seen by a query are earlier than its own event time.
        encoded = self.sequence(padded, src_key_padding_mask=~valid)
        keys = self.key(encoded).unflatten(-1, (self.heads, self.head_width))
        queries = self.query(query).unflatten(-1, (self.heads, self.head_width))
        scores = (keys.float() * queries[:, None].float()).sum(dim=-1) / math.sqrt(self.head_width)
        weights = scores.masked_fill(~valid.unsqueeze(-1), -torch.inf).softmax(dim=1)
        vectors = encoded.unflatten(-1, (self.heads, self.head_width))
        return (vectors * weights.to(vectors.dtype).unsqueeze(-1)).sum(dim=1).flatten(-2)

    def _sequence_output(self, value, group, position, counts, width, query):
        size = len(counts)
        if size <= self.attention_chunk:
            return self._packed_sequence(value, group, position, counts, width, query)
        order = group.argsort()
        starts = torch.arange(0, size, self.attention_chunk, device=value.device)
        sorted_groups = group[order]
        boundaries = torch.searchsorted(sorted_groups, starts).tolist() + [len(group)]
        output = []
        for start, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
            first = start * self.attention_chunk
            last = min(first + self.attention_chunk, size)
            ids = order[left:right]
            args = (value[ids], group[ids] - first, position[ids], counts[first:last], width, query[first:last])
            if self.training and self.aggregation == "transformer":
                output.append(checkpoint(self._packed_sequence, *args, use_reentrant=False))
            else:
                output.append(self._packed_sequence(*args))
        return torch.cat(output)

    def forward(self, root, source, edges, group, group_parent, counts):
        parent, child, relation, ages, position, sequence_width = edges
        raw = source[child]
        if self.time_mode != "none":
            raw = raw + self.time(ages).to(raw.dtype)
        values = self.value(raw)
        size = len(counts)
        if self.sequence_mode:
            query = root[group_parent] if self.aggregation == "transformer" else root.new_empty((size, 0))
            return self._sequence_output(values, group, position, counts, sequence_width, query)
        decay_score = None
        if self.decay != "uniform":
            scales = self.scales_hours()
            edge_scales = scales if len(scales) == 1 else scales[relation]
            decay_score = -ages.float() / (edge_scales * HOUR)
        if self.aggregation == "attention":
            query = self.query(root).unflatten(-1, (self.heads, self.head_width))[parent]
            key = self.key(raw).unflatten(-1, (self.heads, self.head_width))
            scores = (query.float() * key.float()).sum(dim=-1) / math.sqrt(self.head_width)
            if decay_score is not None:
                scores = scores + decay_score[:, None]
            weights = _softmax(scores, group, size)
            vectors = values.unflatten(-1, (self.heads, self.head_width))
            return _sum(vectors * weights.to(vectors.dtype).unsqueeze(-1), group, size).flatten(-2)
        if self.aggregation == "sum":
            if decay_score is not None:
                values = values * decay_score.exp().to(values.dtype)[:, None]
            # Accumulate in FP32 before returning to the layer dtype.
            return _sum(values.float(), group, size).to(values.dtype)
        if decay_score is not None:
            weights = _softmax(decay_score, group, size)
            return _sum(values.float() * weights[:, None], group, size).to(values.dtype)
        return (_sum(values.float(), group, size) / counts[:, None]).to(values.dtype)


class AdaptiveAggregator(nn.Module):
    """Pool unique historical candidates by destination, with their origin flags in edge context."""

    def __init__(self, config, options, relation_features):
        super().__init__()
        width = config["hidden"]
        time_mode = _option(config, "time_encoding", "none", ("none", "log", "fourier", "learned"))
        self.time = TimeEncoding(time_mode, width) if time_mode != "none" else None
        self.value = nn.Linear(width, width, bias=False)
        self.scorer = (
            LearnableEdgeScorer(width, relation_features, options.get("hidden", 32))
            if options.get("method", "soft") == "soft" else None
        )

    def forward(self, root, source, edges, top_k):
        parent, child, ages, context, scores = edges
        destinations = len(root)
        if not len(parent):
            return torch.zeros_like(root), parent, ages
        if self.scorer is not None:
            scores = self.scorer(root, source, parent, child, context)
        if top_k is not None:
            if self.training or self.scorer is None:
                raise ValueError("Strict adaptive top-K requires evaluation of a soft-trained model")
            selected = strict_top_k(parent, scores, destinations, top_k)
            parent, child, ages, scores = parent[selected], child[selected], ages[selected], scores[selected]
        raw = source[child]
        if self.time is not None:
            raw = raw + self.time(ages).to(raw.dtype)
        values = self.value(raw)
        if scores is None:
            counts = _sum(torch.ones_like(parent), parent, destinations).clamp_min(1)
            result = _sum(values.float(), parent, destinations) / counts[:, None]
        else:
            weights = _softmax(scores, parent, destinations)
            result = _sum(values.float() * weights[:, None], parent, destinations)
        return result.to(values.dtype), parent, ages


class RelationMixer(nn.Module):
    def __init__(self, config, relations):
        super().__init__()
        width = config["hidden"]
        self.relations = relations
        self.relation_mix = _option(config, "relation_mix", "mean", ("sum", "mean", "weights", "attention", "untyped"))
        self.transform = _option(config, "relation_transform", "none", ("none", "shared", "separate"))
        self.typed = self.relation_mix != "untyped"
        if not self.typed and (self.transform == "separate" or config.get("relation_types", False)):
            raise ValueError("Untyped aggregation cannot use type-specific parameters")
        if self.transform == "shared":
            self.shared = nn.Linear(width, width, bias=False)
        elif self.transform == "separate":
            self.typed_transforms = nn.Parameter(torch.empty(relations, width, width))
            nn.init.uniform_(self.typed_transforms, -1 / math.sqrt(width), 1 / math.sqrt(width))
        if config.get("relation_types", False):
            self.type_vectors = nn.Parameter(torch.zeros(relations, width))
        if self.relation_mix == "weights":
            self.relation_logits = nn.Parameter(torch.zeros(relations))
        elif self.relation_mix == "attention":
            self.query = nn.Linear(width, width, bias=False)
            self.key = nn.Linear(width, width, bias=False)

    def forward(self, root, messages, parent, relation):
        n_roots = len(root)
        if self.transform == "shared":
            messages = self.shared(messages)
        elif self.transform == "separate":
            # One batched matmul per type. Avoid copying a W x W matrix per edge.
            dense = messages.new_zeros((n_roots, self.relations, messages.shape[-1]))
            dense[parent, relation] = messages
            messages = torch.einsum("prw,rwv->prv", dense, self.typed_transforms)[parent, relation]
        if hasattr(self, "type_vectors"):
            messages = messages + self.type_vectors[relation].to(messages.dtype)
        if self.relation_mix == "weights":
            scores = self.relation_logits[relation]
        elif self.relation_mix == "attention":
            query = self.query(root)[parent]
            scores = (query.float() * self.key(messages).float()).sum(-1) / math.sqrt(messages.shape[-1])
        elif self.relation_mix in {"untyped", "sum"}:
            return _sum(messages.float(), parent, n_roots).to(messages.dtype)
        else:
            counts = _sum(torch.ones_like(parent), parent, n_roots).clamp_min(1)
            return (_sum(messages.float(), parent, n_roots) / counts[:, None]).to(messages.dtype)
        weights = _softmax(scores, parent, n_roots)
        return _sum(messages.float() * weights[:, None], parent, n_roots).to(messages.dtype)


class RootMerge(nn.Module):
    def __init__(self, config, has_messages=True):
        super().__init__()
        width = config["hidden"]
        self.mode = _option(config, "root_fusion", "sum", ("sum", "concat", "gate")) if has_messages else "root"
        if self.mode == "concat":
            self.concat = nn.Linear(2 * width, width)
        else:
            self.own = nn.Linear(width, width)
        if self.mode in {"sum", "gate"}:
            self.neighbors = nn.Linear(width, width, bias=False)
        if self.mode == "gate":
            self.gate = nn.Linear(2 * width + 2, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        normalization = _option(config, "normalization", "layer", ("layer", "none"))
        self.norm = nn.LayerNorm(width) if normalization == "layer" else nn.Identity()
        self.residual = config.get("residual", False)
        self.dropout = nn.Dropout(config["dropout"])

    def forward(self, root, aggregate=None, degree=None, latest=None):
        if self.mode == "root":
            update = self.own(root)
        elif self.mode == "concat":
            update = self.concat(torch.cat((root, aggregate), dim=-1))
        elif self.mode == "sum":
            update = self.own(root) + self.neighbors(aggregate)
        else:
            status = torch.stack((degree.float().log1p(), (latest / HOUR).log1p()), dim=-1)
            gate = self.gate(torch.cat((root, aggregate, status.to(root.dtype)), dim=-1)).sigmoid()
            gate = torch.where(degree[:, None] > 0, gate, 1)
            update = gate * self.own(root) + (1 - gate) * self.neighbors(aggregate)
        if self.residual:
            update = update + root
        return self.dropout(F.relu(self.norm(update)))


class EntityMerge(nn.Module):
    def __init__(self, config, sizes):
        super().__init__()
        width = config["hidden"]
        dimension = config.get("entity_dim", width)
        if not isinstance(dimension, int) or dimension < 1:
            raise ValueError("entity_dim must be a positive integer")
        self.tables = nn.ModuleList(nn.Embedding(size, dimension, padding_idx=0) for size in sizes)
        self.mode = _option(config, "entity_merge", "mean", ("mean", "concat", "attention", "weights"))
        self.use_frequency = config.get("entity_frequency", False)
        if self.use_frequency:
            self.frequency = nn.Linear(1, dimension, bias=False)
        if self.mode == "concat":
            self.projection = nn.Linear(len(sizes) * dimension, width, bias=False)
        else:
            self.projection = nn.Linear(dimension, width, bias=False) if dimension != width else nn.Identity()
        if self.mode == "attention":
            self.query = nn.Linear(width, dimension, bias=False)
            self.key = nn.Linear(dimension, dimension, bias=False)
        elif self.mode == "weights":
            self.entity_logits = nn.Parameter(torch.zeros(len(sizes)))

    def forward(self, root, codes, frequency):
        vectors = torch.stack([table(codes[:, i]) for i, table in enumerate(self.tables)], dim=1)
        present = codes != 0
        if self.use_frequency:
            if frequency is None:
                raise ValueError("Entity frequency requires causal historical relation counts")
            vectors = vectors + self.frequency(frequency.float().log1p().unsqueeze(-1)).to(vectors.dtype)
            present = present | (frequency > 0)
        if self.mode == "concat":
            summary = vectors.flatten(1)
        elif self.mode == "mean":
            summary = vectors.sum(dim=1) / present.sum(dim=1, keepdim=True).clamp_min(1)
        else:
            if self.mode == "weights":
                scores = self.entity_logits.expand_as(codes)
            else:
                query = self.query(root).float().unsqueeze(1)
                keys = self.key(vectors).float()
                scores = (query * keys).sum(-1) / math.sqrt(keys.shape[-1])
            # Empty histories have zero vectors and therefore produce a zero summary.
            scores = scores.float().masked_fill(~present, -1e20)
            summary = (vectors * scores.softmax(dim=-1).to(vectors.dtype).unsqueeze(-1)).sum(dim=1)
        return root + self.projection(summary).to(root.dtype)


class NeighborhoodEncoder(nn.Module):
    """Aggregate chronological hops from leaves to roots.

    A batch supplies pooled features, transaction row maps by hop, and sparse local edges.
    Only recurrent and Transformer variants materialize padded per-relation sequences.
    """

    def __init__(self, dataset, graph, config):
        super().__init__()
        self.depth = config.get("temporal_depth", 1)
        if not isinstance(self.depth, int) or not 0 <= self.depth <= 4:
            raise ValueError("temporal_depth must be between zero and four")
        self.sharing = _option(config, "depth_sharing", "shared", ("shared", "independent", "partial"))
        width, relations = config["hidden"], len(graph.relations)
        if not relations and (self.depth or config.get("embeddings", False)):
            raise ValueError("Message passing and entity embeddings require graph relations")
        self.encoder = TransactionEncoder(dataset, width)
        self.relations = relations
        self.adaptive = edge_options(config)
        if self.adaptive is not None and (not self.depth or not hasattr(graph, "candidate_feature_dim")):
            raise ValueError("Adaptive messages require positive temporal_depth and an adaptive candidate index")
        self.entities = EntityMerge(config, graph.embedding_sizes) if config.get("embeddings", False) else None
        if self.depth:
            n_aggregators = self.depth if self.sharing == "independent" else 1
            n_merges = 1 if self.sharing == "shared" else self.depth
            if self.adaptive is not None:
                self.aggregators = nn.ModuleList(
                    AdaptiveAggregator(config, self.adaptive, graph.candidate_feature_dim) for _ in range(n_aggregators)
                )
            else:
                self.aggregators = nn.ModuleList(HistoricalAggregator(config, relations) for _ in range(n_aggregators))
                self.mixers = nn.ModuleList(RelationMixer(config, relations) for _ in range(n_merges))
                if not self.mixers[0].typed:
                    aggregator = self.aggregators[0]
                    if aggregator.sequence_mode:
                        raise ValueError("Chronological sequences require separate relation groups")
                    if aggregator.decay != "uniform" and aggregator.scales_hours().numel() > 1:
                        raise ValueError("Untyped aggregation cannot use relation-specific time scales")
        else:
            n_merges = 1
        self.merges = nn.ModuleList(RootMerge(config, has_messages=bool(self.depth)) for _ in range(n_merges))
        self.head = classification_head(width, config)

    def _update(self, root, source, edges, hop, edge_top_k):
        aggregator = self.aggregators[hop if self.sharing == "independent" else 0]
        block = 0 if self.sharing == "shared" else hop
        merge = self.merges[block]
        degree = latest = None
        if self.adaptive is not None:
            aggregate, parent, ages = aggregator(root, source, edges, edge_top_k)
        else:
            mixer = self.mixers[block]
            parent, _, relation, ages, _, _ = edges
            if len(parent):
                group_ids = parent * self.relations + relation if mixer.typed else parent
                groups, group, counts = torch.unique(group_ids, sorted=True, return_inverse=True, return_counts=True)
                if mixer.typed:
                    group_parent, group_relation = groups // self.relations, groups % self.relations
                else:
                    group_parent, group_relation = groups, groups.new_zeros(groups.shape)
                values = aggregator(root, source, edges, group, group_parent, counts)
                aggregate = mixer(root, values, group_parent, group_relation)
            else:
                aggregate = torch.zeros_like(root)
        if merge.mode == "gate":
            degree = _sum(torch.ones_like(parent), parent, len(root))
            latest = root.new_full((len(root),), float("inf"), dtype=torch.float32)
            latest.scatter_reduce_(0, parent, ages.float(), reduce="amin", include_self=True)
            latest = latest.masked_fill(degree == 0, 0)
        return merge(root, aggregate, degree, latest)

    def forward(self, numeric, category, indices, hops, entity=None, frequency=None, representation=None, edge_top_k=None):
        features = self.encoder(numeric, category)
        root = features[indices[0]]
        if self.entities is not None:
            root = self.entities(root, entity, frequency)
        if not self.depth:
            hidden = self.merges[0](root)
        else:
            if len(hops) != self.depth or len(indices) != self.depth + 1:
                raise ValueError("The sampled hop count must match temporal_depth")
            hidden = features[indices[-1]]
            for hop in reversed(range(self.depth)):
                own = root if hop == 0 else features[indices[hop]]
                hidden = self._update(own, hidden, hops[hop], hop, edge_top_k)
        logits = self.head(hidden).squeeze(-1)
        return logits if representation is None else (logits, root if representation == 0 else hidden)
