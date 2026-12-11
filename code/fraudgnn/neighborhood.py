"""Layered transaction neighborhoods with a strict cutoff at every destination."""

import time
from weakref import ref

import numpy as np

from .adaptive_edges import AdaptiveHop, edge_options
from .graph import _sample_offsets
from .history import HOUR


SAMPLERS = {"recent", "random", "stratified", "mixed"}


def _bounds(graph, times, horizon):
    # Store only posting-list bounds, regardless of fanout. The arrays for the
    # whole IEEE-CIS graph are much smaller than a dense neighbor cache at K=50.
    cache = graph.__dict__.setdefault("_neighborhood_bounds", {})
    if horizon not in cache:
        rows = np.arange(graph.n)
        lower = None if horizon is None else np.searchsorted(times, times-horizon*HOUR)
        cache[horizon] = tuple(np.asarray(graph.historical_ranges(r, rows, lower), dtype=np.int32)
                               for r in range(len(graph.relations)))
    return cache[horizon]


def _stratified(begin, end, hour, day, fanout):
    hour = hour.clip(begin, end)
    day = day.clip(begin, hour)
    starts = np.stack((hour, day, begin))
    lengths = np.stack((end-hour, hour-day, day-begin))
    quotas = np.minimum(lengths, ((fanout+2-np.arange(3))//3)[:, None])
    for grant, capacity in zip(quotas, lengths):
        grant += np.minimum(capacity-grant, fanout-quotas.sum(axis=0))
    parents, positions = [], []
    for start, count, length in zip(starts[::-1], quotas[::-1], lengths[::-1]):
        parent = np.repeat(np.arange(len(count)), count)
        rank = np.arange(len(parent)) - np.repeat(np.cumsum(count)-count, count)
        position = start[parent] + (2*rank+1)*length[parent]//(2*count[parent])
        parents.append(parent)
        positions.append(position)
    return np.concatenate(parents), np.concatenate(positions)


def _sample(begin, end, source, fanout, method, seed, bands):
    if method == "stratified":
        parent, position = _stratified(begin, end, *bands, fanout)
    elif method == "mixed":
        recent = (fanout+1)//2
        older_end = np.maximum(begin, end-recent)
        parent, older = _sample_offsets(older_end-begin, fanout-recent, "random", source, seed)
        newest, offsets = _sample_offsets(end-older_end, recent, "recent", source, seed)
        position = np.r_[begin[parent]+older, older_end[newest]+offsets]
        parent = np.r_[parent, newest]
    else:
        parent, offsets = _sample_offsets(end-begin, fanout, method, source, seed)
        position = begin[parent]+offsets
    if method != "recent":
        order = np.lexsort((position, parent))
        parent, position = parent[order], position[order]
    return parent, position


def _hop(graph, times, source, cache, band_cache, fanout, method, seed, ignored, relation_limits):
    parents, destinations, types, ages, steps = [], [], [], [], []
    relation_counts = np.zeros(len(graph.relations), dtype=np.int64)
    incident_counts = np.zeros_like(relation_counts)
    sequence_width = 0
    for relation, (name, _, _) in enumerate(graph.relations):
        size = relation_limits.get(name, fanout)
        if name in ignored or not size:
            continue
        begin, end = cache[relation][:, source]
        bands = [bounds[relation][0, source] for bounds in band_cache]
        parent, positions = _sample(begin, end, source, size, method, seed+1009*relation, bands)
        child = graph.postings[relation][positions]
        counts = np.bincount(parent, minlength=len(source))
        rank = np.arange(len(parent)) - np.repeat(np.cumsum(counts)-counts, counts)
        parents.append(parent)
        destinations.append(child)
        types.append(np.full(len(parent), relation, dtype=np.int64))
        ages.append((times[source[parent]]-times[child]).astype(np.float32))
        steps.append(rank)
        relation_counts[relation] = len(parent)
        incident_counts[relation] = np.count_nonzero(counts)
        sequence_width = max(sequence_width, int(counts.max(initial=0)))
    if not parents:
        integer = np.empty(0, dtype=np.int64)
        return integer, (integer, integer, integer, np.empty(0, dtype=np.float32), integer, 0), relation_counts, incident_counts
    following, child_indices = np.unique(np.concatenate(destinations), return_inverse=True)
    return following, (np.concatenate(parents), child_indices, np.concatenate(types), np.concatenate(ages),
                       np.concatenate(steps), sequence_width), relation_counts, incident_counts


def _fixed_message_rows(graph, roots, method, fanout):
    # Keep only deterministic neighbor indices. Evaluation still measures the
    # full candidate path, including attribution and edge statistics.
    stored = graph.__dict__.get('_fixed_message_rows')
    if stored is None or stored[0]() is not graph:
        stored = graph.__dict__['_fixed_message_rows'] = (ref(graph), {})
    cache = stored[1]
    key = method, fanout
    if key not in cache:
        width = min(fanout, graph.candidate_cap)
        cache[key] = (np.full((graph.n, width), -1, dtype=np.int32), np.zeros(graph.n, dtype=bool))
    indexed, ready = cache[key]
    missing = np.unique(roots[~ready[roots]])
    if len(missing):
        candidates = graph.candidate_edges(missing, select=method, fanout=fanout)
        slots = np.arange(len(candidates.child)) - candidates.indptr[candidates.parent]
        indexed[missing[candidates.parent], slots] = candidates.child
        ready[missing] = True
    selected = indexed[roots]
    parent, slot = np.nonzero(selected >= 0)
    child = selected[parent, slot]
    ages = (graph.times[roots[parent]] - graph.times[child]).astype(np.float32)
    return parent, child, ages


def _adaptive_hop(graph, source, options, seed, tensor, use_cache=False):
    method = options.get("method", "soft")
    learned = method == "soft"
    fanout = options.get("fanout", 10)
    if use_cache and method in ('recent', 'matches', 'specificity', 'similarity') and not options.get('fixed_weights'):
        parent, child, ages = _fixed_message_rows(graph, source, method, fanout)
        following, child_indices = np.unique(child, return_inverse=True)
        return following, AdaptiveHop(tensor(parent), tensor(child_indices), tensor(ages), None, None), None
    candidates = graph.candidate_edges(source, seed=seed, select=None if learned else method,
                                       fanout=None if learned else fanout)
    following, child_indices = np.unique(candidates.child, return_inverse=True)
    ages = candidates.age_seconds.astype(np.float32, copy=False)
    fixed_logits = None
    if options.get("fixed_weights", False):
        if method == "recent":
            fixed_logits = -ages / (options.get("fixed_tau_hours", 24.) * HOUR)
        else:
            fixed_logits = getattr(candidates, method).astype(np.float32, copy=False)
            if method in {"matches", "specificity"}:
                fixed_logits = np.log1p(fixed_logits)
    hop = AdaptiveHop(tensor(candidates.parent.astype(np.int64, copy=False)), tensor(child_indices),
                      tensor(ages), tensor(candidates.features) if learned else None,
                      tensor(fixed_logits) if fixed_logits is not None else None)
    return following, hop, candidates


def neighborhood_batch(dataset, graph, model, rows, seed, features, tensor, stats=None):
    start = time.perf_counter()
    depth = model.get("temporal_depth", 1)
    method = model.get("temporal_sampler", "recent")
    fanout = model.get("temporal_fanout", 5)
    deeper = model.get("temporal_deeper_fanout", 1)
    horizon = model.get("horizon_hours")
    relation_limits = model.get("temporal_relation_fanout", {})
    ignored = set(model.get("masked_message_relations", ()))
    adaptive = edge_options(model)
    names = {name for name, _, _ in graph.relations}
    if method not in SAMPLERS or type(depth) is not int or not 0 <= depth <= 4:
        raise ValueError("Unsupported temporal sampler or neighborhood depth outside 0–4")
    if any(type(value) is not int or value < 1 for value in (fanout, deeper)):
        raise ValueError("Temporal fanout must be a positive integer")
    if any(type(value) is not int or value < 0 for value in relation_limits.values()) or set(relation_limits)-names:
        raise ValueError("Per-relation fanout requires known relations and nonnegative integers")
    if horizon is not None and (not np.isfinite(horizon) or horizon <= 0):
        raise ValueError("Temporal horizon must be positive and finite")
    if adaptive is not None and (not depth or ignored or not hasattr(graph, "candidate_edges")):
        raise ValueError("Adaptive sampling requires positive depth and relation filtering in its candidate index")
    # Seed is shared by all batches in an epoch. Sampling depends on the event,
    # relation and hop, so grouping the same roots into different batches is safe.
    nodes, hops = [rows], []
    first_counts = np.zeros(len(graph.relations), dtype=np.int64)
    incident = np.zeros_like(first_counts)
    deeper_edges = encoded_edges = message_edges = 0
    if adaptive is not None:
        use_cache = stats is None and adaptive.get('cache_training_candidates', False)
        for layer in range(depth):
            current = nodes[-1]
            following, hop, candidates = _adaptive_hop(graph, current, adaptive, seed+104729*layer, tensor, use_cache)
            nodes.append(following)
            hops.append(hop)
            if stats is not None:
                edges = len(candidates.parent)
                k = adaptive.get("eval_top_k")
                messages = edges if k is None else int(np.minimum(np.bincount(candidates.parent), k).sum())
                encoded_edges += edges
                message_edges += messages
                if layer == 0:
                    base_types = {name: index for index, name in enumerate(graph.relationship_names)}
                    for i, (name, _, _) in enumerate(graph.relations):
                        if name in base_types:
                            matched = candidates.matched[:, base_types[name]]
                            first_counts[i] = matched.sum()
                            incident[i] = len(np.unique(candidates.parent[matched]))
                else:
                    deeper_edges += edges
    elif depth:
        bounds = _bounds(graph, dataset.times, horizon)
        bands = [_bounds(graph, dataset.times, limit) for limit in (1, 24)] if method == "stratified" else []
        for layer in range(depth):
            following, hop, counts, active = _hop(graph, dataset.times, nodes[-1], bounds, bands,
                                                  fanout if layer == 0 else deeper, method, seed+104729*layer,
                                                  ignored, relation_limits if layer == 0 else {})
            nodes.append(following)
            hops.append((*map(tensor, hop[:-1]), hop[-1]))
            if layer == 0:
                first_counts = counts
                incident = active
            else:
                deeper_edges += int(counts.sum())
    pool, inverse = np.unique(np.concatenate(nodes), return_inverse=True)
    offsets = np.cumsum([len(level) for level in nodes[:-1]])
    maps = tuple(tensor(part) for part in np.split(inverse, offsets))
    entity = tensor(graph.entity_codes(rows)) if model["embeddings"] else None
    frequency = None
    if model["embeddings"] and model.get("entity_frequency", False):
        frequencies = np.stack([bounds[1, rows]-bounds[0, rows] for bounds in _bounds(graph, dataset.times, None)], axis=-1)
        frequency = tensor(frequencies.astype(np.float32))
    if stats is not None:
        if model["embeddings"]:
            incident = (graph.nodes[rows] >= 0).sum(axis=0)
        stats.update(len(rows), len(pool), first_counts, deeper_edges, incident,
                     edges=encoded_edges if adaptive is not None else None)
        if adaptive is not None:
            stats.record_adaptive(encoded_edges, message_edges)
    return (*features(pool), maps, tuple(hops), entity, frequency), time.perf_counter()-start
