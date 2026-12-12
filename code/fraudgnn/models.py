import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, GINConv, GraphConv, SAGEConv
from torch_geometric.utils import scatter


def mlp(width):
    return nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))


def classification_head(width, config, activate_input=False):
    depth = config.get("head_layers", 1)
    if not isinstance(depth, int) or depth < 1:
        raise ValueError("The classifier head needs a positive number of hidden layers")
    dropout = config["dropout"]
    layers = [nn.ReLU(), nn.Dropout(dropout)] if activate_input else []
    for _ in range(depth):
        layers.extend((nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout)))
    return nn.Sequential(*layers, nn.Linear(width, 1))


class TransactionEncoder(nn.Module):
    """Factorized linear projection of dense features and sparse one-hot columns."""

    def __init__(self, dataset, width, embedding_dim=None):
        super().__init__()
        sizes = [len(v) + 1 for v in dataset.manifest["category_maps"].values()]
        self.register_buffer("offsets", torch.tensor(np.cumsum([0, *sizes[:-1]])[:len(sizes)], dtype=torch.long))
        self.embedding_dim = embedding_dim
        self.has_categories = bool(sizes)
        extra = getattr(dataset, "extra_numeric", None)
        num_width = dataset.numeric.shape[1] + (extra.shape[1] if extra is not None else 0)
        table_rows = sum(sizes) + 1
        self.categorical = nn.Embedding(table_rows, embedding_dim or width, padding_idx=0)
        self.linear = nn.Linear(num_width + (len(sizes) * embedding_dim if embedding_dim else 0), width)
        if not embedding_dim:
            span = max(1, num_width + table_rows - 1) ** -0.5
            nn.init.uniform_(self.linear.weight, -span, span)
            nn.init.uniform_(self.linear.bias, -span, span)
            nn.init.uniform_(self.categorical.weight, -span, span)
            with torch.no_grad():
                self.categorical.weight[0].zero_()

    def forward(self, numeric, category):
        if not self.has_categories:
            return self.linear(numeric)
        code = torch.where(category > 0, category + self.offsets, 0)
        if self.embedding_dim:
            return self.linear(torch.cat((numeric, self.categorical(code).flatten(1)), dim=1))
        # EmbeddingBag adds only active one-hot columns and avoids a [batch, fields, width] temporary.
        categorical = F.embedding_bag(code, self.categorical.weight, mode="sum", padding_idx=0)
        return self.linear(numeric) + categorical


class TabularNet(nn.Module):
    def __init__(self, dataset, config):
        super().__init__()
        name = config["name"]
        width = 1 if name == "logistic" else config["hidden"]
        dimension = config["embedding_dim"] if name == "mlp_embeddings" else None
        self.encoder = TransactionEncoder(dataset, width, dimension)
        self.head = nn.Identity() if name == "logistic" else classification_head(width, config, activate_input=True)

    def forward(self, numeric, category, representation=None):
        features = self.encoder(numeric, category)
        if representation is None:
            return self.head(features).squeeze(-1)
        if isinstance(self.head, nn.Identity):
            return features.squeeze(-1), features
        for layer in list(self.head)[:-1]:
            features = layer(features)
        return self.head[-1](features).squeeze(-1), features


class RelationMessages(nn.Module):
    """Neighbor-only operators. GraphLayer owns the one self transform."""

    def __init__(self, operator, width, heads, aggregation):
        super().__init__()
        self.operator = operator
        self.aggregation = aggregation
        if operator == "gatv2":
            self.conv = GATv2Conv(width, width, heads=heads, concat=False, add_self_loops=False, bias=False)
        elif operator == "sage":
            self.conv = SAGEConv((width, width), width, aggr=aggregation, root_weight=False, bias=False)
        elif operator == "gin":
            self.conv = mlp(width)
        else:
            self.conv = nn.Linear(width, width, bias=False)

    def forward(self, features, edge, weights=None):
        senders, receivers = edge
        destinations, inverse = torch.unique(receivers, sorted=True, return_inverse=True)
        if weights is not None:
            message = features[senders] * weights[:, None]
            totals = scatter(message, inverse, dim=0, dim_size=len(destinations), reduce="sum")
            denominator = scatter(weights, inverse, dim_size=len(destinations), reduce="sum")
            return destinations, self.conv.lin_l(totals / denominator[:, None].clamp_min(1e-8))
        if self.operator in {"gatv2", "sage"}:
            if self.operator == "gatv2":
                sources, senders = torch.unique(senders, sorted=True, return_inverse=True)
                source = features[sources]
            else:
                source = features
            output = self.conv((source, features[destinations]), torch.stack((senders, inverse)))
        else:
            message = features[senders]
            if self.operator == "gcn":
                send_degree = scatter(torch.ones_like(senders), senders, dim_size=len(features), reduce="sum")
                recv_degree = scatter(torch.ones_like(inverse), inverse, dim_size=len(destinations), reduce="sum")
                norm = (send_degree[senders] * recv_degree[inverse]).to(features.dtype).rsqrt()
                message = message * norm[:, None]
                aggregate = "sum"
            else:
                aggregate = self.aggregation
            output = self.conv(scatter(message, inverse, dim=0, dim_size=len(destinations), reduce=aggregate))
        return destinations, output


class GraphLayer(nn.Module):
    def __init__(self, config, n_relations):
        super().__init__()
        self.mode = config["mode"]
        operator = config["operator"]
        width, heads = config["hidden"], config["heads"]
        self.gating = config.get("relation_gate", "none")
        self.risk_edges = config.get("risk_edges", False)
        self.relation_aggregation = config["relation_aggregation"]
        aggregation = config["aggregation"]
        if self.mode not in {"homo", "hetero", "relational"}:
            raise ValueError(f"Unknown GNN mode: {self.mode}")
        if operator not in {"gcn", "sage", "gatv2", "graphconv", "gin"}:
            raise ValueError(f"Unknown operator: {operator}")
        if aggregation == "auto":
            aggregation = "mean" if operator == "sage" else "sum"
        if aggregation not in {"mean", "max", "sum"} or (operator in {"gcn", "gin", "gatv2"} and aggregation != "sum"):
            raise ValueError(f"Unsupported aggregation {aggregation} for {operator}")
        if self.relation_aggregation not in {"sum", "mean"}:
            raise ValueError("relation_aggregation must be sum or mean")
        if self.gating not in {"none", "learned", "fixed"}:
            raise ValueError(f"Unknown relation gate: {self.gating}")
        if (self.gating != "none" or self.risk_edges) and self.mode == "homo":
            raise ValueError("Relation gates and risk-weighted edges require typed edges")
        if self.risk_edges and (operator != "sage" or aggregation != "mean"):
            raise ValueError("Risk weights are supported by typed mean GraphSAGE")
        if self.gating == "learned":
            self.gates = nn.ModuleList(nn.Sequential(nn.Linear(config["relation_context_width"], 8), nn.ReLU(),
                                                     nn.Linear(8, 1)) for _ in range(n_relations))
        if self.mode == "homo":
            self.conv = {
                "gcn": lambda: GCNConv(width, width),
                "sage": lambda: SAGEConv(width, width, aggr=aggregation),
                "gatv2": lambda: GATv2Conv(width, width, heads=heads, concat=False),
                "graphconv": lambda: GraphConv(width, width, aggr=aggregation),
                "gin": lambda: GINConv(mlp(width)),
            }[operator]()
        else:
            self.messages = nn.ModuleList(
                RelationMessages(operator, width, heads, aggregation) for _ in range(2*n_relations)
            )
            root_types = n_relations + 1 if self.mode == "hetero" else 1
            self.root = nn.ModuleList(nn.Linear(width, width) for _ in range(root_types))

    def forward(self, features, by_type, edges, context=None, transaction_only=False):
        if self.mode == "homo":
            return self.conv(features, edges)
        if self.mode == "hetero":
            root = torch.empty_like(features)
            for transform, ids in zip(self.root, by_type):
                if ids.numel():
                    root[ids] = transform(features[ids]).to(root.dtype)
        else:
            root = self.root[0](features)
        indices, updates = [], []
        for kind, (conv, edge) in enumerate(zip(self.messages, edges)):
            if transaction_only and kind % 2 == 0:
                # The classifier and exposed representations only consume transactions.
                continue
            if edge.numel():
                weights = None
                if self.risk_edges and kind % 2 == 0:
                    lookup, _, risk = context
                    weights = risk[lookup[edge[0]]].to(features.dtype)
                destination, message = conv(features, edge, weights)
                if self.gating != "none" and kind % 2 == 1:
                    lookup, relation, _ = context
                    relation_id = kind//2
                    inputs = relation[lookup[destination], relation_id]
                    if self.gating == "learned":
                        confidence = self.gates[relation_id](inputs).sigmoid()
                    else:
                        count = inputs[:, :1].expm1()
                        confidence = count/(count+5)
                    message = message * confidence.to(message.dtype)
                indices.append(destination)
                updates.append(message)
        if updates:
            return root + scatter(torch.cat(updates), torch.cat(indices), dim=0,
                                  dim_size=len(features), reduce=self.relation_aggregation)
        return root


class GraphNet(nn.Module):
    def __init__(self, dataset, graph, config):
        super().__init__()
        width = config["hidden"]
        self.width = width
        self.dropout = config["dropout"]
        self.encoder = TransactionEncoder(dataset, width)
        init = config["node_init"]
        if init not in {"normal", "zeros", "type"}:
            raise ValueError(f"Unknown node initialization: {init}")
        self.use_embeddings = config["embeddings"] and init != "type"
        self.category = nn.ModuleList()
        for size in graph.embedding_sizes:
            if self.use_embeddings:
                table = nn.Embedding(size, width, padding_idx=0)
                if init == "zeros":
                    nn.init.zeros_(table.weight)
                self.category.append(table)
            elif init == "type":
                self.category.append(nn.Embedding(1, width))
        self.convs = nn.ModuleList(GraphLayer(config, len(graph.relations)) for _ in range(config["layers"]))
        self.head = classification_head(width, config)

    def forward(self, numeric, categories, trx_inverse, by_type, embedding_ids, edges, roots, relation_data=None,
                representation=None):
        transaction = self.encoder(numeric, categories)[trx_inverse]
        features = transaction.new_zeros((len(embedding_ids), self.width))
        features[by_type[0]] = transaction
        for table, nodes in zip(self.category, by_type[1:]):
            if nodes.numel():
                codes = embedding_ids[nodes] if self.use_embeddings else torch.zeros_like(nodes)
                features[nodes] = table(codes).to(features.dtype)
        selected = features[roots] if representation == 0 else None
        context = None
        if relation_data is not None:
            lookup = torch.zeros_like(embedding_ids)
            lookup[by_type[0]] = trx_inverse
            context = (lookup, *relation_data)
        last = len(self.convs)
        for layer, conv in enumerate(self.convs, 1):
            updates = conv(features, by_type, edges, context, transaction_only=layer == last)
            features = F.dropout(F.relu(updates), self.dropout, self.training)
            if representation == layer:
                selected = features[roots]
        logits = self.head(features[roots]).squeeze(-1)
        if representation is not None:
            if selected is None:
                raise ValueError(f"No representation at graph layer {representation}")
            return logits, selected
        return logits


def build_neural(dataset, graph, config):
    if config["name"] != "gnn":
        return TabularNet(dataset, config)
    if config.get("architecture") == "temporal_relation":
        from .temporal import TemporalRelationNet
        return TemporalRelationNet(dataset, graph, config)
    if config.get("architecture") == "neighborhood":
        from .architecture import NeighborhoodEncoder
        return NeighborhoodEncoder(dataset, graph, config)
    return GraphNet(dataset, graph, config)


class SamplingStats:
    def __init__(self, relations):
        self.relations = [name for name, _, _ in relations]
        self.roots = self.nodes = self.batches = self.max_nodes = self.edges = self.max_edges = 0
        self.historical = np.zeros(len(relations), dtype=np.int64)
        self.incident = np.zeros(len(relations), dtype=np.int64)
        self.deeper = 0
        self.adaptive = None

    def update(self, roots, nodes, historical, deeper, incident, edges=None):
        self.roots += roots
        self.batches += 1
        self.nodes += nodes
        self.max_nodes = max(self.max_nodes, nodes)
        self.historical += historical
        self.incident += incident
        self.deeper += deeper or 0
        edges = edges if edges is not None else int(historical.sum()) + (deeper or 0)
        self.edges += edges
        self.max_edges = max(self.max_edges, edges)

    def record_adaptive(self, encoded_edges, message_edges):
        if self.adaptive is None:
            self.adaptive = {"encoded_candidate_edges": 0, "message_edges": 0, "max_batch_message_edges": 0}
        self.adaptive["encoded_candidate_edges"] += encoded_edges
        self.adaptive["message_edges"] += message_edges
        self.adaptive["max_batch_message_edges"] = max(self.adaptive["max_batch_message_edges"], message_edges)

    def summary(self):
        return {
            "roots": self.roots, "batches": self.batches, "sampled_nodes": self.nodes,
            "max_batch_nodes": self.max_nodes, "sampled_edges": self.edges, "max_batch_edges": self.max_edges,
            "historical_edges_by_relation": dict(zip(self.relations, self.historical.tolist())),
            "selected_relations": dict(zip(self.relations, self.incident.tolist())),
            "deeper_edges": self.deeper,
            **(self.adaptive or {}),
        }


def tensor_batch(dataset, graph, config, rows, seed, device, feature_store=None, sampling_stats=None):
    def tensor(array):
        return torch.as_tensor(np.asarray(array)).to(device, non_blocking=device == "cuda")

    def features(ids):
        if feature_store is None:
            data = [tensor(dataset.numeric[ids]), tensor(dataset.category[ids])]
            extra = getattr(dataset, "extra_numeric", None)
            if extra is not None:
                data.append(tensor(extra[ids]))
        else:
            indices = tensor(ids)
            data = [values.index_select(0, indices) for values in feature_store]
        numeric, category, *extras = data
        if extras:
            extra = extras[0]
            scale = getattr(dataset, "extra_scale", None)
            if scale is not None:
                center, width = map(tensor, scale)
                extra = (extra-center)/width
            numeric = torch.cat((numeric, extra), dim=1)
        return numeric, category

    if config["model"]["name"] != "gnn":
        return features(rows), 0.0
    if config["model"].get("architecture") == "temporal_relation":
        from .temporal import temporal_batch
        return temporal_batch(dataset, graph, config["model"], rows, features, tensor, sampling_stats)
    if config["model"].get("architecture") == "neighborhood":
        from .neighborhood import neighborhood_batch
        return neighborhood_batch(dataset, graph, config["model"], rows, seed, features, tensor, sampling_stats)
    import time
    start = time.perf_counter()
    batch = graph.sample(rows, config, seed)
    elapsed = time.perf_counter() - start
    if sampling_stats is not None:
        counts = np.bincount(batch.edge_type, minlength=2*len(graph.relations))
        destinations = np.isin(batch.edge_index[1], batch.roots)
        incident = np.bincount(batch.edge_type[destinations], minlength=len(counts))
        sampling_stats.update(len(rows), len(batch.nodes), counts[::2], None, incident[1::2],
                              edges=len(batch.edge_type))
    by_type = [np.flatnonzero(batch.node_type == kind) for kind in range(len(graph.relations) + 1)]
    trx, inverse = np.unique(batch.nodes[by_type[0]], return_inverse=True)
    if config["model"]["mode"] == "homo":
        edges = tensor(batch.edge_index)
    else:
        edges = tuple(tensor(batch.edge_index[:, batch.edge_type == kind]) for kind in range(2*len(graph.relations)))
    arguments = (
        *features(trx), tensor(inverse),
        tuple(tensor(ids) for ids in by_type), tensor(batch.embedding_id.astype(np.int64)), edges, tensor(batch.roots),
    )
    model = config["model"]
    if model.get("relation_gate", "none") != "none" or model.get("risk_edges", False):
        relation = None if dataset.relation_context is None else tensor(dataset.relation_context[trx])
        risk = None if dataset.edge_risk is None else tensor(dataset.edge_risk[trx])
        if model.get("relation_gate", "none") != "none" and relation is None:
            raise ValueError("The configured relation gate needs causal relation context")
        if model.get("risk_edges", False) and risk is None:
            raise ValueError("Risk-weighted edges need out-of-fold risks")
        arguments = (*arguments, (relation, risk))
    return arguments, elapsed
