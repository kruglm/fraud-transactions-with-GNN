"""Causal multi-window transaction history shared by tabular controls and gates."""
import numpy as np

HOUR = 3600
DAY = 24 * HOUR
HORIZONS = (HOUR, DAY, 7*DAY, 30*DAY, None)


def temporal_history(dataset, graph):
    """Counts, rates, recency and amount moments for each relation and horizon."""
    times = dataset.times
    rows = np.arange(graph.n)
    lower = [np.searchsorted(times, times-window, side="left") for window in HORIZONS[:-1]]
    lower.append(None)
    extended = np.empty((len(rows), len(graph.relations), len(HORIZONS)*7+2), dtype=np.float32)
    gate = np.zeros((len(rows), len(graph.relations), 6), dtype=np.float32)
    compact = np.empty((len(rows), len(graph.relations), len(HORIZONS)*3+2), dtype=np.float32)
    for relation, events in enumerate(graph.postings):
        begin, stop = graph.historical_ranges(relation, rows)
        amount = dataset.amount[events].astype(np.float64)
        finite = np.isfinite(amount)
        amount[~finite] = 0
        prefix_n = np.r_[0, np.cumsum(finite)]
        prefix_sum = np.r_[0., np.cumsum(amount)]
        prefix_sq = np.r_[0., np.cumsum(amount**2)]
        present = stop > begin
        recent = np.zeros(len(rows), dtype=np.float64)
        recent[present] = times[rows[present]] - times[events[stop[present]-1]]
        age_days = np.ones(len(rows), dtype=np.float64)
        age_days[present] = np.maximum(1/24, (times[rows[present]]-times[events[begin[present]]])/DAY)
        available = graph.nodes[:, relation] >= 0
        novel = available & ~present
        previous_rate = np.zeros(len(rows), dtype=np.float64)
        for i, (window, cutoff) in enumerate(zip(HORIZONS, lower)):
            lo, hi = graph.historical_ranges(relation, rows, cutoff) if cutoff is not None else (begin, stop)
            count = hi-lo
            rate = count/(window/DAY if window is not None else age_days)
            recency = np.where(count > 0, np.log1p(recent/HOUR), -1)
            total = prefix_sum[hi] - prefix_sum[lo]
            count_amount = np.maximum(prefix_n[hi] - prefix_n[lo], 1)
            mean = total/count_amount
            variance = (prefix_sq[hi]-prefix_sq[lo])/count_amount - mean**2
            extended[:, relation, i*7:(i+1)*7] = np.column_stack((
                np.log1p(count), np.log1p(rate), recency, mean, np.sqrt(np.maximum(variance, 0)),
                total, np.log1p(rate)-np.log1p(previous_rate),
            ))
            compact[:, relation, i*3:(i+1)*3] = extended[:, relation, i*7:i*7+3]
            previous_rate = rate
        compact[:, relation, -2:] = np.column_stack((novel, ~available))
        extended[:, relation, -2:] = compact[:, relation, -2:]
        gate[:, relation] = np.column_stack((np.log1p(stop-begin), np.log1p(recent/HOUR),
            np.log1p(previous_rate), novel, ~available, present))
    global_features = np.column_stack(((graph.nodes >= 0).sum(axis=1),
                                      np.log1p(np.expm1(gate[:, :, 0]).sum(axis=1)))).astype(np.float32)
    compact = np.column_stack((compact.reshape(len(rows), -1), global_features))
    extended = np.column_stack((extended.reshape(len(rows), -1), global_features))
    return compact, extended, gate


def second_order_history(graph, gate):
    """Summarize other relations observed before each relation's latest predecessor."""
    recent = graph.recent_neighbors(1)[:, :, 0]
    valid = recent >= 0
    degree = gate[:, :, 0]
    happened = gate[:, :, -1]
    relation = np.arange(degree.shape[1])
    safe = np.maximum(recent, 0)
    counts = degree.sum(axis=1)[safe] - degree[safe, relation]
    types = happened.sum(axis=1)[safe] - happened[safe, relation]
    return np.concatenate((np.where(valid, counts, 0), np.where(valid, types, 0)), axis=1)
