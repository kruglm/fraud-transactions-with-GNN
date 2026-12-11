"""Compact edge scoring and strict inference-time sparsification."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

HEURISTICS = {"recent", "random", "matches", "specificity", "similarity", "stratified_random"}
WEIGHTED_HEURISTICS = {"recent", "matches", "specificity", "similarity"}


class AdaptiveHop(NamedTuple):
    parent: torch.Tensor
    child: torch.Tensor
    ages: torch.Tensor
    context: torch.Tensor | None
    fixed_logits: torch.Tensor | None


def edge_options(model):
    options = model.get("adaptive_edges")
    if options is None:
        return None
    method = options.get("method", "soft")
    if method not in HEURISTICS | {"soft"}:
        raise ValueError(f"Unknown adaptive edge method: {method}")
    fanout = options.get("fanout", 10)
    if method != "soft" and (type(fanout) is not int or fanout < 1):
        raise ValueError("Heuristic adaptive edge fanout must be a positive integer")
    top_k = options.get("eval_top_k")
    if top_k is not None and (method != "soft" or type(top_k) is not int or top_k < 1):
        raise ValueError("eval_top_k is a positive integer for soft-trained adaptive edges")
    if options.get("fixed_weights", False):
        if method not in WEIGHTED_HEURISTICS:
            raise ValueError("Fixed weights require a deterministic edge heuristic")
        hours = options.get("fixed_tau_hours", 24.)
        if method == "recent" and (not math.isfinite(hours) or hours <= 0):
            raise ValueError("Fixed recency weights require positive finite fixed_tau_hours")
    return options


class LearnableEdgeScorer(nn.Module):
    """An edge MLP with a factorized projection of source and destination features."""

    def __init__(self, feature_width, relation_features, width=32):
        super().__init__()
        if type(width) is not int or width < 1:
            raise ValueError("Adaptive edge scorer width must be a positive integer")
        self.destination = nn.Linear(feature_width, width, bias=False)
        self.source = nn.Linear(feature_width, width, bias=False)
        self.context = nn.Linear(relation_features, width)
        self.final = nn.Linear(width, 1)

    def forward(self, root, source, parent, child, context):
        if context is None:
            raise ValueError("Learned adaptive edges require candidate context")
        # Candidate context includes the observed pair, log age, and prior frequencies.
        hidden = self.destination(root)[parent] + self.source(source)[child] + self.context(context)
        return self.final(F.silu(hidden)).squeeze(1).float()


def strict_top_k(parent, scores, destinations, limit):
    """Keep up to K edges per parent. Ties follow deterministic candidate order."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Adaptive top-K requires a positive integer")
    if not len(parent):
        return parent
    by_score = scores.argsort(descending=True, stable=True)
    ranked = by_score[parent[by_score].argsort(stable=True)]
    sizes = torch.bincount(parent, minlength=destinations)
    starts = sizes.cumsum(0) - sizes
    ranks = torch.arange(len(ranked), device=parent.device) - starts[parent[ranked]]
    return ranked[ranks < limit]
