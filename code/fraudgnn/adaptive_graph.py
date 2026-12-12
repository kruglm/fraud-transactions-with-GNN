"""Causal, bounded candidate sets shared by tabular controls and adaptive GNNs."""

from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .graph import _mix, _sample_offsets
from .history import HOUR


DEFAULT_COMPOSITES = (
    ("card1", "card2"), ("card1", "card2", "card3"), ("card1", "addr1"),
    ("card1", "P_emaildomain"), ("card1", "card2", "addr1"), ("card1", "addr1", "addr2"),
)
GRAPH_KINDS = frozenset(f"G{i}" for i in range(7))
SELECTIONS = frozenset(("recent", "random", "matches", "specificity", "similarity", "stratified_random"))


@dataclass(frozen=True)
class CandidateBatch:
    """CSR by root, with one edge per transaction pair and separate attribution."""

    roots: np.ndarray
    indptr: np.ndarray
    parent: np.ndarray
    child: np.ndarray
    features: np.ndarray
    age_seconds: np.ndarray
    matches: np.ndarray
    specificity: np.ndarray
    similarity: np.ndarray
    origin: np.ndarray
    matched: np.ndarray
    available: np.ndarray


@dataclass(frozen=True)
class _Relationship:
    name: str
    codes: np.ndarray
    postings: np.ndarray
    starts: np.ndarray
    keys: np.ndarray
    composite: bool

    def ranges(self, root_codes, cutoff, n):
        begin = np.zeros(len(root_codes), dtype=np.int64)
        end = begin.copy()
        observed = root_codes >= 0
        eligible = root_codes[observed].astype(np.int64)
        begin[observed] = self.starts[eligible]
        end[observed] = np.searchsorted(self.keys, eligible*n + cutoff[observed])
        return begin, end


def _composite_codes(parts):
    observed = np.logical_and.reduce([column >= 0 for column in parts])
    codes = np.full(len(observed), -1, dtype=np.int32)
    if observed.any():
        _, inverse = np.unique(np.column_stack([column[observed] for column in parts]), axis=0, return_inverse=True)
        codes[observed] = inverse
    return codes


def _new_relationship(name, codes):
    events = np.flatnonzero(codes >= 0)
    ordered = np.argsort(codes[events], kind="stable")
    postings = events[ordered].astype(np.int32)
    sorted_codes = codes[postings]
    return _Relationship(name, codes, postings, np.r_[0, np.cumsum(np.bincount(sorted_codes))],
                         sorted_codes.astype(np.int64)*len(codes) + postings, True)


def _positive_integer(settings, name, default, minimum=1):
    value = settings.get(name, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def _top(parent, child, scores, cap, roots):
    # For equal scores the more recent transaction wins. This is stable under
    # batch regrouping, since row indices preserve chronological order.
    order = np.lexsort((-child, -scores, parent))
    count = np.bincount(parent, minlength=roots)
    rank = np.arange(len(parent)) - np.repeat(count.cumsum() - count, count)
    return order[rank < cap]


def _recent(begin, end, cap):
    parent, offset = _sample_offsets(end - begin, cap, "recent", begin, 0)
    return parent, begin[parent] + offset


def _similarity_inputs(dataset, columns):
    if columns:
        names = dataset.manifest["numeric_names"]
        missing = set(columns) - set(names)
        if missing or {"TransactionDT", "TransactionID", "isFraud"} & set(columns):
            raise ValueError(f"Unknown or metadata similarity columns: {columns}")
        return np.nan_to_num(dataset.numeric[:, [names.index(name) for name in columns]], copy=True).astype(np.float32)
    # Fit-free features for blocked similarity. They can also be reused by an
    # A-only encoder, whose tabular feature vocabulary stops earlier.
    amount = np.nan_to_num(dataset.amount, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    log_amount = np.sign(amount)*np.log1p(np.abs(amount))
    hours = dataset.times.astype(np.float64, copy=False) / HOUR
    phase = hours*(2*np.pi/24)
    weekly = hours*(2*np.pi/(7*24))
    return np.column_stack((log_amount, np.sin(phase), np.cos(phase), np.sin(weekly), np.cos(weekly))).astype(np.float32)


class AdaptiveGraphIndex:
    """One bounded-prefix generator for G0--G6; no labels are read here.

    The historical graph retains all past counts for rarity. Relation channels
    search bounded recent windows independently. The final union is deduplicated
    per root, while origin and attribute matches are preserved separately.
    Comparisons of selectors apply to that same union after the candidate cap.
    """

    def __init__(self, dataset, graph, config):
        settings = config.get("adaptive_graph", config)
        self.settings = dict(settings)
        self.kind = settings.get("kind", "G0")
        if self.kind not in GRAPH_KINDS:
            raise ValueError(f"Unknown graph kind: {self.kind}")
        self.base = graph
        self.times = dataset.times
        self.n = len(self.times)
        self.cutoffs = graph.cutoffs
        self.source_cap = _positive_integer(settings, "source_cap", 8)
        self.candidate_cap = _positive_integer(settings, "candidate_cap", 48)
        self.min_degree = _positive_integer(settings, "min_degree", 1)
        self.max_degree = settings.get("max_degree", 512 if self.kind == "G1" else None)
        self.max_past_fraction = settings.get("max_past_fraction")
        self.min_matches = _positive_integer(settings, "min_matches", 2 if self.kind == "G3" else 0, minimum=0)
        self.horizon_hours = settings.get("horizon_hours")
        self.time_cap = _positive_integer(settings, "time_cap", 6, minimum=0)
        self.similarity_cap = _positive_integer(settings, "similarity_cap", 8, minimum=0)
        self.similarity_candidates = _positive_integer(settings, "similarity_candidates", 32)
        self.rare_cap = _positive_integer(settings, "rare_cap", 12, minimum=0)
        self.rare_threshold = float(settings.get("rare_threshold", 2.0))
        self.specificity_decay = settings.get("specificity_decay_hours")
        self.specificity_normalized = settings.get("specificity_normalized", False)
        if self.max_degree is not None and (type(self.max_degree) is not int or self.max_degree < self.min_degree):
            raise ValueError("max_degree must be no smaller than min_degree")
        if self.max_past_fraction is not None and not 0 < self.max_past_fraction <= 1:
            raise ValueError("max_past_fraction must be in (0, 1]")
        if self.horizon_hours is not None and (not np.isfinite(self.horizon_hours) or self.horizon_hours <= 0):
            raise ValueError("horizon_hours must be positive and finite")
        if not np.isfinite(self.rare_threshold) or self.rare_threshold < 0:
            raise ValueError("rare_threshold must be nonnegative and finite")
        if self.specificity_decay is not None and (not np.isfinite(self.specificity_decay) or self.specificity_decay <= 0):
            raise ValueError("specificity_decay_hours must be positive and finite")
        self.similarity_columns = tuple(settings.get("similarity_columns", ()))
        self.similarity_metric = settings.get("similarity_metric", "cosine")
        if self.similarity_metric not in {"cosine", "l2"}:
            raise ValueError("similarity_metric must be cosine or l2")
        self.similarity_input = _similarity_inputs(dataset, self.similarity_columns)

        base_names = [name for name, _, _ in graph.relations]
        included = set(settings.get("relations", base_names))
        excluded = set(settings.get("excluded_relations", ()))
        if (included | excluded) - set(base_names):
            raise ValueError("Included or excluded relation names were not prepared")
        singles = []
        for index, name in enumerate(base_names):
            if name in included - excluded:
                # The base keys may assign a shared node to missing values.
                # Query validity follows raw codes, and observed nodes use
                # the index's own offset so both legacy policies agree.
                codes = graph.nodes[:, index] - graph.offsets[index]
                codes = np.where(dataset.entities[:, index] >= 0, codes, -1).astype(np.int32)
                singles.append(_Relationship(name, codes, graph.postings[index], graph.starts[index],
                                             graph.keys[index], False))

        composites = []
        if self.kind in {"G2", "G6"}:
            codes_by_name = {name: dataset.entities[:, index] for index, name in enumerate(base_names)}
            for index, (name, columns, _) in enumerate(graph.relations):
                if len(columns) == 1:
                    codes_by_name.setdefault(columns[0], dataset.entities[:, index])
            # Category tables reserve 0 for unseen and 1 for missing. A field
            # not prepared as a graph key can participate without aliasing OOVs.
            categorical = {name: i for i, name in enumerate(dataset.manifest.get("category_maps", {}))}
            combinations = settings.get("composites") or [key for key in DEFAULT_COMPOSITES if set(key) <= codes_by_name.keys()]
            for key in combinations:
                if len(key) < 2 or len(set(key)) != len(key):
                    raise ValueError(f"A composite key needs distinct fields: {key}")
                parts = []
                for field in key:
                    if field in codes_by_name:
                        parts.append(codes_by_name[field])
                    elif field in categorical:
                        code = dataset.category[:, categorical[field]]
                        parts.append(np.where(code >= 2, code, -1))
                    else:
                        raise ValueError(f"Unprepared composite field: {field}")
                composites.append(_new_relationship("+".join(key), _composite_codes(parts)))
        if self.kind == "G2" and not composites:
            raise ValueError("G2 requires at least one prepared complete composite key")
        self.relationships = tuple(singles + composites)
        self.relationship_names = tuple(item.name for item in self.relationships)
        if len(set(self.relationship_names)) != len(self.relationship_names):
            raise ValueError("Duplicate adaptive graph relationship names")
        self.composite = np.array([item.composite for item in self.relationships], dtype=bool)

        self.source_relations = tuple(
            i for i, item in enumerate(self.relationships)
            if self.kind != "G5" and (self.kind != "G2" or item.composite or settings.get("include_singles", False))
        )
        self.use_time = self.kind == "G6" and self.time_cap > 0
        self.use_similarity = self.kind in {"G5", "G6"} and self.similarity_cap > 0
        self.use_rare = self.kind == "G6" and self.rare_cap > 0 and bool(self.source_relations)
        self.source_names = tuple(self.relationship_names[i] for i in self.source_relations)
        self.source_names += ("rare_history",) if self.use_rare else ()
        self.source_names += ("recent_time",) if self.use_time else ()
        self.source_names += ("blocked_similarity",) if self.use_similarity else ()
        if not self.source_names:
            raise ValueError(f"{self.kind} has no candidate generators enabled")
        self.candidate_feature_names = (
            "log_age_hours", "matches", "composite_matches", "specificity", "composite_specificity",
            "normalized_specificity", "similarity", "log_matched_degree", "rare_match",
            *("match_" + name for name in self.relationship_names),
            *("source_" + name for name in self.source_names),
        )
        self.candidate_feature_dim = len(self.candidate_feature_names)

    @property
    def relations(self):
        return self.base.relations

    @property
    def embedding_sizes(self):
        return self.base.embedding_sizes

    @property
    def nodes(self):
        return self.base.nodes

    @property
    def fit_end(self):
        return self.base.fit_end

    def entity_codes(self, rows):
        return self.base.entity_codes(rows)

    def historical_ranges(self, relation, rows, lower=None):
        return self.base.historical_ranges(relation, rows, lower)

    def with_fit_end(self, fit_end, dataset=None):
        if fit_end == self.fit_end:
            return self
        result = copy(self)
        result.base = self.base.with_fit_end(fit_end)
        if self.similarity_columns:
            if dataset is None or dataset.manifest.get("fit_end") != fit_end:
                raise ValueError("Configured numeric similarity needs the same training-prefix preprocessing as the encoder")
            result.similarity_input = _similarity_inputs(dataset, self.similarity_columns)
        return result

    def _similarity(self, roots, parent, child):
        x, y = self.similarity_input[roots[parent]], self.similarity_input[child]
        if self.similarity_metric == "l2":
            return np.exp(-np.sqrt(np.mean((x-y)**2, axis=1))).astype(np.float32)
        dot = np.einsum("ij,ij->i", x, y)
        norm = np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1)
        return (0.5 + 0.5*np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)).clip(0, 1)

    def _eligible(self, available, cutoff):
        active = available >= self.min_degree
        if self.max_degree is not None:
            active &= available <= self.max_degree
        if self.max_past_fraction is not None:
            active &= available <= self.max_past_fraction*cutoff[:, None]
        return active

    def _sources(self, roots, cutoff, lower, ranges, active, idf):
        encodings = []
        priorities = []
        rare_edges, rare_priorities = [], []
        for relation_id in self.source_relations:
            index = self.relationships[relation_id]
            begin, end = ranges[relation_id]
            if self.horizon_hours is not None:
                codes = index.codes[roots].astype(np.int64)
                observed = codes >= 0
                boundary = np.searchsorted(index.keys, codes[observed]*self.n + lower[observed])
                begin = begin.copy()
                begin[observed] = np.maximum(begin[observed], boundary)
            begin = np.where(active[:, relation_id], begin, end)
            parent, positions = _recent(begin, end, self.source_cap)
            encodings.append(parent*self.n + index.postings[positions])
            priorities.append(end[parent] - positions - 1)
            if self.use_rare:
                rare_begin = np.where(idf[:, relation_id] >= self.rare_threshold, begin, end)
                rare_parent, rare_positions = _recent(rare_begin, end, self.rare_cap)
                rare_edges.append(rare_parent*self.n + index.postings[rare_positions])
                rare_priorities.append(end[rare_parent] - rare_positions - 1)
        if self.use_rare:
            encodings.append(np.concatenate(rare_edges))
            priorities.append(np.concatenate(rare_priorities))
        if self.use_time:
            parent, child = _recent(lower, cutoff, self.time_cap)
            encodings.append(parent*self.n + child)
            priorities.append(cutoff[parent] - child - 1)
        if self.use_similarity:
            parent, child = _recent(lower, cutoff, self.similarity_candidates)
            similarity = self._similarity(roots, parent, child)
            selected = _top(parent, child, similarity, self.similarity_cap, len(roots))
            parent, child = parent[selected], child[selected]
            sizes = np.bincount(parent, minlength=len(roots))
            rank = np.arange(len(parent)) - np.repeat(sizes.cumsum() - sizes, sizes)
            encodings.append(parent*self.n + child)
            priorities.append(rank)
        unique, inverse = np.unique(np.concatenate(encodings), return_inverse=True)
        provenance = np.zeros((len(unique), len(encodings)), dtype=bool)
        provenance[inverse, np.repeat(np.arange(len(encodings)), [len(part) for part in encodings])] = True
        rank = np.full(len(unique), np.iinfo(np.int32).max, dtype=np.int32)
        np.minimum.at(rank, inverse, np.concatenate(priorities))
        return unique, provenance, rank

    def candidate_edges(self, rows, *, seed=0, select=None, fanout=None):
        """Return identical broad candidates before an optional fixed-budget selector."""
        roots = np.asarray(rows, dtype=np.int64)
        if roots.ndim != 1 or np.any((roots < 0) | (roots >= self.n)):
            raise ValueError("Candidate queries require valid transaction row indices")
        if select is not None and select not in SELECTIONS:
            raise ValueError(f"Unknown candidate selector {select}")
        if fanout is not None and (type(fanout) is not int or fanout < 1):
            raise ValueError("Message fanout must be a positive integer")
        cutoff = self.cutoffs[roots]
        lower = np.zeros(len(roots), dtype=np.int64)
        if self.horizon_hours is not None:
            lower = np.searchsorted(self.times, self.times[roots]-self.horizon_hours*HOUR)
        ranges = [item.ranges(item.codes[roots], cutoff, self.n) for item in self.relationships]
        available = np.column_stack([end-begin for begin, end in ranges]) if ranges else np.empty((len(roots), 0), dtype=np.int64)
        active = self._eligible(available, cutoff)
        idf = np.log1p(cutoff[:, None]) - np.log1p(available)
        unique, origin, rank = self._sources(roots, cutoff, lower, ranges, active, idf)
        parent, child = np.divmod(unique, self.n)
        matched = np.zeros((len(parent), len(self.relationships)), dtype=bool)
        for i, relation in enumerate(self.relationships):
            code = relation.codes[roots[parent]]
            matched[:, i] = active[parent, i] & (code >= 0) & (code == relation.codes[child])
        matches = matched[:, ~self.composite].sum(axis=1).astype(np.int32)
        keep = matches >= self.min_matches
        parent, child, origin, rank, matched, matches = (value[keep] for value in (parent, child, origin, rank, matched, matches))
        age_seconds = (self.times[roots[parent]] - self.times[child]).astype(np.float32)
        similarity = self._similarity(roots, parent, child)
        weighted = matched*idf[parent]
        specificity = weighted[:, ~self.composite].sum(axis=1).astype(np.float32)
        composite_specificity = weighted[:, self.composite].sum(axis=1).astype(np.float32)
        ncomposite = matched[:, self.composite].sum(axis=1)
        normalize = np.maximum(matches, 1)*np.log1p(cutoff[parent])
        normalized = np.divide(specificity, normalize, out=np.zeros_like(specificity), where=normalize > 0)
        selection_specificity = normalized if self.specificity_normalized else specificity
        if self.kind in {"G2", "G6"}:
            composite_score = composite_specificity
            if self.specificity_normalized:
                denominator = np.maximum(ncomposite, 1)*np.log1p(cutoff[parent])
                composite_score = np.divide(composite_score, denominator, out=np.zeros_like(composite_score), where=denominator > 0)
            selection_specificity = composite_score if self.kind == "G2" and not self.settings.get("include_singles", False) \
                else selection_specificity + composite_score
        if self.specificity_decay is not None:
            selection_specificity = selection_specificity*np.exp(-age_seconds/(self.specificity_decay*HOUR))
        score = {"G3": matches, "G4": selection_specificity, "G5": similarity}.get(self.kind, -rank)
        keep = _top(parent, child, score, self.candidate_cap, len(roots))
        if fanout is not None:
            chosen = _select(*(value[keep] for value in (parent, child, age_seconds, matches, selection_specificity, similarity)),
                             roots, fanout, select or "recent", seed)
            keep = keep[chosen]
        parent, child, age_seconds, origin, matched, matches, similarity, specificity, composite_specificity, ncomposite, normalized, selection_specificity = (
            value[keep] for value in (parent, child, age_seconds, origin, matched, matches, similarity, specificity,
                                       composite_specificity, ncomposite, normalized, selection_specificity)
        )
        degree_feature = (matched*np.log1p(available[parent])).sum(axis=1)/np.maximum(matches+ncomposite, 1)
        rare = (matched & (idf[parent] >= self.rare_threshold)).any(axis=1)
        features = np.column_stack((
            np.log1p(age_seconds/HOUR), matches, ncomposite, specificity, composite_specificity, normalized,
            similarity, degree_feature, rare, matched, origin,
        )).astype(np.float32)
        indptr = np.r_[0, np.bincount(parent, minlength=len(roots)).cumsum()]
        return CandidateBatch(roots, indptr, parent, child, features, age_seconds, matches, selection_specificity,
                              similarity, origin, matched, available)


def _select(parent, child, ages, matches, specificity, similarity, roots, fanout, method, seed):
    if method in {"random", "stratified_random"}:
        pair_keys = roots[parent].astype(np.uint64)*np.uint64(0x9E3779B97F4A7C15) + child.astype(np.uint64)
        # The generated integers keep their exact order on conversion to float.
        score = (_mix(pair_keys, seed % (2**63)) >> np.uint64(11)).astype(np.float64)
    else:
        score = {"recent": child, "matches": matches, "specificity": specificity, "similarity": similarity}[method]
    if method == "stratified_random":
        # Preserve the age-bin counts of the recent selector on this same
        # candidate set. Empty bins and groups with <K candidates are safe.
        bins = np.searchsorted([HOUR, 24*HOUR, 168*HOUR], ages, side="left")
        combined = 4*parent + bins
        recent = _top(parent, child, child, fanout, len(roots))
        quotas = np.bincount(combined[recent], minlength=4*len(roots))
        order = np.lexsort((-child, -score, combined))
        counts = np.bincount(combined, minlength=len(quotas))
        rank = np.arange(len(parent)) - np.repeat(counts.cumsum()-counts, counts)
        selected = order[rank < quotas[combined[order]]]
        return selected[np.lexsort((-child[selected], parent[selected]))]
    return _top(parent, child, score, fanout, len(roots))


def history_columns(index):
    names = (
        "history_count", "nearest_hours", "mean_age_hours", "mean_amount", "std_amount",
        "mean_matches", "mean_specificity", "mean_similarity", "composite_share",
        "history_1h", "history_24h", "history_7d",
    )
    return names + tuple("source_count_" + name for name in index.source_names)


def graph_diagnostics(index, rows, *, chunk_size=1024, select=None, fanout=None, seed=0):
    """Measure bounded edges and unwindowed relation incidences on explicit roots."""
    roots = np.asarray(rows, dtype=np.int64)
    if not len(roots) or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Graph diagnostics require nonempty roots and a positive chunk size")
    degree = np.empty(len(roots), dtype=np.int32)
    available = np.zeros(len(index.relationship_names), dtype=np.int64)
    attributed = np.zeros(len(index.source_names), dtype=np.int64)
    matched = np.zeros(len(index.relationship_names), dtype=np.int64)
    age_sum = multi_source = 0
    for start in range(0, len(roots), chunk_size):
        batch = index.candidate_edges(roots[start:start+chunk_size], seed=seed, select=select, fanout=fanout)
        degree[start:start+len(batch.roots)] = np.diff(batch.indptr)
        available += batch.available.sum(axis=0)
        attributed += batch.origin.sum(axis=0)
        matched += batch.matched.sum(axis=0)
        multi_source += np.count_nonzero(batch.origin.sum(axis=1) > 1)
        age_sum += batch.age_seconds.sum(dtype=np.float64)
    edges = int(degree.sum())
    return {
        "kind": index.kind, "roots": len(roots), "unique_edges": edges,
        "empty_fraction": float(np.mean(degree == 0)), "mean_unique_neighbors": float(degree.mean()),
        "degree_quantiles": {f"p{p}": float(np.percentile(degree, p)) for p in (0, 25, 50, 75, 90, 99, 100)},
        "mean_age_hours": float(age_sum/edges/HOUR) if edges else None,
        "multi_source_edge_fraction": multi_source/edges if edges else None,
        "full_past_relation_incidences": dict(zip(index.relationship_names, available.tolist())),
        "selected_edges_with_match": dict(zip(index.relationship_names, matched.tolist())),
        "selected_edges_by_origin": dict(zip(index.source_names, attributed.tolist())),
        "candidate_cap": index.candidate_cap, "selector": select, "fanout": fanout,
    }


def same_edge_history(dataset, index, rows=None, *, chunk_size=1024, select=None, fanout=None, seed=0, out=None):
    """Compute label-free aggregates over precisely the selected candidate edges."""
    roots = np.arange(index.n) if rows is None else np.asarray(rows, dtype=np.int64)
    names = history_columns(index)
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("A positive history chunk size is required")
    shape = len(roots), len(names)
    result = np.empty(shape, dtype=np.float32) if out is None else np.lib.format.open_memmap(
        Path(out), mode="w+", dtype=np.float32, shape=shape)
    for start in range(0, len(roots), chunk_size):
        edges = index.candidate_edges(roots[start:start+chunk_size], seed=seed, select=select, fanout=fanout)
        view = result[start:start+len(edges.roots)]
        counts = np.diff(edges.indptr)
        denominator = counts.clip(min=1)
        hours = edges.age_seconds/HOUR
        closest = np.full(len(counts), np.inf, dtype=np.float32)
        np.minimum.at(closest, edges.parent, hours)
        amount = dataset.amount[edges.child].astype(np.float64)
        observed = np.isfinite(amount)
        amount[~observed] = 0

        def summarize(values):
            return np.bincount(edges.parent, weights=values, minlength=len(counts))

        n_amounts = summarize(observed).clip(min=1)
        average_amount = summarize(amount)/n_amounts
        variance_amount = np.maximum(summarize(amount**2)/n_amounts - average_amount**2, 0)
        view[:, :12] = np.column_stack((
            counts, np.where(counts > 0, closest, 0), summarize(hours)/denominator, average_amount, np.sqrt(variance_amount),
            summarize(edges.matches)/denominator, summarize(edges.specificity)/denominator,
            summarize(edges.similarity)/denominator, summarize(edges.matched[:, index.composite].any(axis=1))/denominator,
            *(summarize(hours <= bound) for bound in (1, 24, 168)),
        ))
        for column in range(len(index.source_names)):
            view[:, 12+column] = summarize(edges.origin[:, column])
    if out is not None:
        result.flush()
    return result, names
