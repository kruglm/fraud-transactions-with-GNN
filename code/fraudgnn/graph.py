from copy import copy
from dataclasses import dataclass

import numpy as np

from .config import relations


@dataclass
class BatchGraph:
    nodes: np.ndarray
    node_type: np.ndarray
    embedding_id: np.ndarray
    edge_index: np.ndarray
    edge_type: np.ndarray
    roots: np.ndarray
    context: np.ndarray


class TransactionGraph:
    """One time-ordered incidence index, with a separate address range per type."""

    def __init__(self, dataset, config):
        self.n = len(dataset.ids)
        self.relations = relations(config)
        self.cutoffs = np.searchsorted(dataset.times, dataset.times, side="left")
        fit_end = self.n if config["data"]["preprocessing"]["fit_scope"] == "all" else dataset.train_end
        self.fit_end = getattr(dataset, "manifest", {}).get("fit_end", fit_end)
        self.nodes = np.full(dataset.entities.shape, -1, dtype=np.int32)
        self.offsets = [self.n]
        self.postings = []
        self.starts = []
        self.keys = []
        self._recent = {}
        excluded = set(config["graph"].get("excluded_relations", []))
        if excluded.difference(name for name, _, _ in self.relations):
            raise ValueError(f"Unknown excluded graph relations: {excluded}")
        for relation, (name, _, missing) in enumerate(self.relations):
            codes = np.array(dataset.entities[:, relation], copy=True)
            if name in excluded:
                codes.fill(-1)
                missing = "drop"
            count = int(codes.max(initial=-1)) + 1
            if missing == "node" and np.any(codes < 0):
                codes += 1
                count += 1
            valid = np.flatnonzero(codes >= 0)
            local = codes[valid]
            offset = self.offsets[-1]
            self.nodes[valid, relation] = offset + local
            self.offsets.append(offset + count)
            order = np.argsort(local, kind="stable")
            events = valid[order].astype(np.int32)
            degree = np.bincount(local, minlength=count)
            self.postings.append(events)
            self.starts.append(np.r_[0, np.cumsum(degree)])
            self.keys.append(local[order].astype(np.int64) * self.n + events)
        self.size = self.offsets[-1]
        self.offsets = np.asarray(self.offsets, dtype=np.int64)
        self._set_embedding_vocabulary(self.fit_end)

    def _set_embedding_vocabulary(self, fit_end):
        self.fit_end = fit_end
        self.embedding_ids = []
        self.embedding_sizes = []
        for i, offset in enumerate(self.offsets[:-1]):
            observed = self.nodes[:fit_end, i]
            known = np.unique(observed[observed >= 0]) - offset
            mapping = np.zeros(int(self.offsets[i+1] - offset), dtype=np.int32)
            mapping[known] = np.arange(1, len(known) + 1)
            self.embedding_ids.append(mapping)
            self.embedding_sizes.append(len(known) + 1)

    def with_fit_end(self, fit_end):
        """Share root-time adjacency while using a different learned vocabulary."""
        if self.fit_end == fit_end:
            return self
        graph = copy(self)
        graph._set_embedding_vocabulary(fit_end)
        return graph

    def historical_ranges(self, relation, rows, lower=None):
        codes = self.nodes[rows, relation] - self.offsets[relation]
        valid = codes >= 0
        begin = np.zeros(len(rows), dtype=np.int64)
        end = begin.copy()
        groups = codes[valid]
        if lower is None:
            begin[valid] = self.starts[relation][groups]
        else:
            begin[valid] = np.searchsorted(self.keys[relation], groups*self.n + lower[valid])
        end[valid] = np.searchsorted(self.keys[relation], groups*self.n + self.cutoffs[rows[valid]])
        return begin, end

    def recent_neighbors(self, fanout):
        """Return event row indices, ordered newest first, before each event's timestamp."""
        if not isinstance(fanout, int) or fanout < 1:
            raise ValueError("Temporal fanout must be a positive integer")
        if fanout not in self._recent:
            rows = np.arange(self.n)
            result = np.full((self.n, len(self.relations), fanout), -1, dtype=np.int32)
            for relation, events in enumerate(self.postings):
                begin, end = self.historical_ranges(relation, rows)
                positions = end[:, None] - np.arange(1, fanout+1)
                valid = positions >= begin[:, None]
                result[:, relation][valid] = events[positions[valid]]
            self._recent[fanout] = result
        return self._recent[fanout]

    def entity_codes(self, rows):
        result = np.zeros((len(rows), len(self.relations)), dtype=np.int64)
        for relation, lookup in enumerate(self.embedding_ids):
            codes = self.nodes[rows, relation] - self.offsets[relation]
            valid = codes >= 0
            result[valid, relation] = lookup[codes[valid]]
        return result

    def edge_arrays(self, representation):
        """Materialize full edge lists on request. Sampling operates on the index."""
        if representation not in {"hetero", "homo", "relational"}:
            raise ValueError(f"Unknown representation: {representation}")
        typed = {}
        edges, kinds = [], []
        for i, (name, _, _) in enumerate(self.relations):
            transactions = np.flatnonzero(self.nodes[:, i] >= 0)
            entities = self.nodes[transactions, i]
            if representation == "hetero":
                edge = np.stack((transactions, entities - self.offsets[i]))
                typed["transaction", f"has_{name}", name] = edge
                typed[name, f"rev_has_{name}", "transaction"] = edge[::-1].copy()
            else:
                edge = np.stack((transactions, entities))
                edges.extend((edge, edge[::-1]))
                if representation == "relational":
                    kinds.extend(np.full(len(transactions), kind, dtype=np.int32) for kind in (2*i, 2*i+1))
        if representation == "hetero":
            return typed
        edge_index = np.concatenate(edges, axis=1) if edges else np.empty((2, 0), dtype=np.int64)
        if representation == "homo":
            return edge_index
        return edge_index, np.concatenate(kinds) if kinds else np.empty(0, dtype=np.int32)

    def _induce(self, selected):
        tx = selected[selected % self.size < self.n]
        context, node = np.divmod(tx, self.size)
        edges, kinds = [], []
        for i in range(len(self.relations)):
            categories = self.nodes[node, i]
            candidate = context * self.size + categories
            positions = np.searchsorted(selected, candidate)
            positions = np.minimum(positions, len(selected) - 1)
            valid = (categories >= 0) & (selected[positions] == candidate)
            edge = np.stack((tx[valid], candidate[valid]))
            edges.extend((edge, edge[::-1]))
            kinds.extend(np.full(valid.sum(), kind) for kind in (2*i, 2*i+1))
        return edges, kinds

    def sample(self, roots, config, seed):
        if not len(roots) or np.any((roots < 0) | (roots >= self.n)):
            raise ValueError("A batch needs valid transaction roots")
        if len(np.unique(roots)) != len(roots):
            raise ValueError("A batch must contain distinct roots")
        model = config["model"]
        sampling = model["sampling"]
        temporal = config["protocol"] == "temporal"
        strict = temporal and sampling.get("strict_history", True)
        method, subgraph = sampling["method"], sampling["subgraph"]
        fanouts = sampling["fanout"]
        relation_limit = sampling.get("relations_per_transaction")
        if relation_limit is not None and (not isinstance(relation_limit, int) or relation_limit < 1):
            raise ValueError("relations_per_transaction must be a positive integer")
        if method not in {"recent", "uniform"} or subgraph not in {"directional", "bidirectional", "induced"}:
            raise ValueError("Unknown sampling method or subgraph type")
        if len(fanouts) != model["layers"] or any(not isinstance(f, int) or f < -1 for f in fanouts):
            raise ValueError("Provide one fanout of -1 or a nonnegative integer for each layer")
        root_keys = roots + (roots * self.size if temporal else 0)
        frontier = root_keys
        selected = np.unique(root_keys)
        edges, kinds = [], []
        for hop, fanout in enumerate(fanouts):
            if not len(frontier) or fanout == 0:
                break
            context, nodes = np.divmod(frontier, self.size)
            tx = nodes < self.n
            tx_neighbors = self.nodes[nodes[tx]]
            tx_dst = frontier[tx]
            columns = np.broadcast_to(np.arange(len(self.relations)), tx_neighbors.shape)
            valid = tx_neighbors >= 0
            hop_seed = (int(seed) + 104729 * (hop + 1)) % (2**63)
            legacy = sampling.get("legacy_relation_fanout", False) and model["mode"] == "homo"
            limit = fanout if legacy and fanout > 0 else relation_limit
            if limit is not None and limit < len(self.relations):
                sample_keys = context[tx] * 1000003 + nodes[tx]
                ties = _mix(sample_keys[:, None] + columns * 65537, hop_seed)
                if method == "uniform":
                    priority = np.where(valid, ties, np.iinfo(np.uint64).max)
                    picked = np.argsort(priority, axis=1, kind="stable")[:, :limit]
                elif legacy:
                    picked = np.argsort(np.where(valid, columns, len(self.relations)), axis=1, kind="stable")[:, :limit]
                else:
                    recent = np.full(tx_neighbors.shape, -1, dtype=np.int64)
                    for i, offset in enumerate(self.offsets[:-1]):
                        match = valid[:, i]
                        code = tx_neighbors[match, i] - offset
                        end = np.searchsorted(self.keys[i], code*self.n + self.cutoffs[nodes[tx][match]])
                        present = end > self.starts[i][code]
                        recent[np.flatnonzero(match)[present], i] = self.postings[i][end[present]-1]
                    picked = np.lexsort((ties, -recent, ~valid), axis=1)[:, :limit]
                allowed = np.zeros_like(valid)
                np.put_along_axis(allowed, picked, True, axis=1)
                valid &= allowed
            sources = [np.broadcast_to(context[tx, None], tx_neighbors.shape)[valid] * self.size + tx_neighbors[valid]]
            targets = [np.broadcast_to(tx_dst[:, None], tx_neighbors.shape)[valid]]
            relations_for_edges = [2 * columns[valid] + 1]

            category_types = np.searchsorted(self.offsets[1:], nodes[~tx], side="right")
            cat_context, cat_nodes, cat_dst = context[~tx], nodes[~tx], frontier[~tx]
            for i, offset in enumerate(self.offsets[:-1]):
                match = category_types == i
                if not match.any():
                    continue
                group = cat_nodes[match] - offset
                anchors = cat_context[match]
                destination = cat_dst[match]
                begin = self.starts[i][group]
                end = self.starts[i][group + 1]
                include_anchor = np.zeros(len(group), dtype=bool)
                if temporal:
                    end = np.searchsorted(self.keys[i], group * self.n + self.cutoffs[anchors])
                    if not strict:
                        include_anchor = self.nodes[anchors, i] == cat_nodes[match]
                degree = end - begin + include_anchor
                parent, position = _sample_offsets(
                    degree, fanout, method, anchors * 1000003 + group, (hop_seed + i * 65537) % (2**63),
                )
                where = begin[parent] + position
                original = where < end[parent]
                source = anchors[parent].copy()
                source[original] = self.postings[i][where[original]]
                sources.append(anchors[parent] * self.size + source)
                targets.append(destination[parent])
                relations_for_edges.append(np.full(len(source), 2*i, dtype=np.int64))
            source = np.concatenate(sources)
            target = np.concatenate(targets)
            edges.append(np.stack((source, target)))
            kinds.append(np.concatenate(relations_for_edges))
            frontier = np.setdiff1d(source, selected)
            selected = np.union1d(selected, frontier)

        if subgraph == "induced":
            edges, kinds = self._induce(selected)
        elif subgraph == "bidirectional":
            edges = edges + [edge[::-1] for edge in edges]
            kinds = kinds + [kind ^ 1 for kind in kinds]
        if edges:
            global_edges = np.concatenate(edges, axis=1)
            edge_kinds = np.concatenate(kinds)
            if strict:
                root_to_entity = (edge_kinds % 2 == 0) & (global_edges[0] % self.size == global_edges[0] // self.size)
                global_edges = global_edges[:, ~root_to_entity]
                edge_kinds = edge_kinds[~root_to_entity]
            local_edges = np.searchsorted(selected, global_edges)
            width = max(1, 2 * len(self.relations))
            size = len(selected)
            if size * size * width > np.iinfo(np.int64).max:
                raise OverflowError("Sampled graph too large. Reduce the batch size or fanout.")
            enc = (local_edges[0] * size + local_edges[1]) * width + edge_kinds
            location, edge_types = np.divmod(np.unique(enc), width)
            edge_index = np.stack(np.divmod(location, size))
        else:
            edge_index = np.empty((2, 0), dtype=np.int64)
            edge_types = np.empty(0, dtype=np.int64)
        context, nodes = np.divmod(selected, self.size)
        ty = np.searchsorted(self.offsets, nodes, side="right")
        embedding_id = np.zeros(len(selected), dtype=np.int32)
        for i, mapping in enumerate(self.embedding_ids):
            match = ty == i+1
            embedding_id[match] = mapping[nodes[match] - self.offsets[i]]
        return BatchGraph(nodes, ty, embedding_id, edge_index,
                          edge_types, np.searchsorted(selected, root_keys), context)


def _mix(values, seed):
    mixed = values.astype(np.uint64) ^ np.uint64(seed)
    mixed = (mixed ^ (mixed >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    mixed = (mixed ^ (mixed >> 27)) * np.uint64(0x94d049bb133111eb)
    return mixed ^ (mixed >> 31)


def _sample_offsets(degree, fanout, method, keys, seed):
    count = degree if fanout == -1 else np.minimum(degree, fanout)
    parents = np.repeat(np.arange(len(count)), count)
    if not len(parents):
        return parents, np.empty(0, dtype=np.int64)
    offsets = np.arange(len(parents)) - np.repeat(np.cumsum(count) - count, count)
    if method == "recent" or fanout == -1:
        return parents, offsets + degree[parents] - count[parents]
    # Floyd sampling without replacement, vectorized over the oversized neighborhoods.
    large = np.flatnonzero(degree > fanout)
    positions = np.empty((len(large), fanout), dtype=np.int64)
    for step in range(fanout):
        j = degree[large] - fanout + step
        random = _mix(keys[large], (seed + 1000003 * (step+1)) % (2**63))
        draw = (random % (j.astype(np.uint64) + 1)).astype(np.int64)
        duplicate = (positions[:, :step] == draw[:, None]).any(axis=1)
        positions[:, step] = np.where(duplicate, j, draw)
    offsets[degree[parents] > fanout] = positions.reshape(-1)
    return parents, offsets


def history_features(dataset, graph):
    """Prefix aggregates at strictly earlier timestamps, without transaction labels."""
    result = np.zeros((graph.n, 5 * len(graph.relations)), dtype=np.float32)
    result[:, 3::5] = -1
    for i, events in enumerate(graph.postings):
        if not len(events):
            continue
        category = graph.nodes[events, i]
        times = dataset.times[events]
        positions = np.arange(len(events))
        change = np.r_[True, category[1:] != category[:-1]]
        tied = np.r_[True, (times[1:] != times[:-1])] | change
        start = np.maximum.accumulate(np.where(change, positions, 0))
        end = np.maximum.accumulate(np.where(tied, positions, 0))
        transactions = end - start
        amount = dataset.amount[events].astype(np.float64)
        valid = np.isfinite(amount)
        amount[~valid] = 0
        prefix = [np.r_[0, np.cumsum(values)] for values in (valid, amount, amount**2)]
        count, total, squares = (values[end] - values[start] for values in prefix)
        mean = total / np.maximum(count, 1)
        std = np.sqrt(np.maximum(0, squares / np.maximum(count, 1) - mean**2))
        lag = np.where(transactions > 0, times - times[np.maximum(0, end-1)], -1)
        fraction = transactions / np.maximum(1, graph.cutoffs[events])
        result[events, 5*i:5*i+5] = np.column_stack((transactions, mean, std, lag, fraction))
    return result
