import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, GINConv, GraphConv, SAGEConv
from torch_geometric.utils import scatter


def mlp(width):
    return nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))


class TransactionEncoder(nn.Module):
    """Factorized linear projection of dense features and sparse one-hot columns."""

    def __init__(self, dataset, width, embedding_dim=None):
        super().__init__()
        sizes = [len(v) + 1 for v in dataset.manifest["category_maps"].values()]
        self.register_buffer("offsets", torch.tensor(np.cumsum([0, *sizes[:-1]])[:len(sizes)], dtype=torch.long))
        self.embedding_dim = embedding_dim
        self.has_categories = bool(sizes)
        num_width = dataset.numeric.shape[1]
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
        self.head = nn.Identity() if name == "logistic" else nn.Sequential(
            nn.ReLU(), nn.Dropout(config["dropout"]), nn.Linear(width, width),
            nn.ReLU(), nn.Dropout(config["dropout"]), nn.Linear(width, 1),
        )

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

    def forward(self, features, edge):
        senders, receivers = edge
        destinations, inverse = torch.unique(receivers, sorted=True, return_inverse=True)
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

    def forward(self, features, by_type, edges):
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
        for conv, edge in zip(self.messages, edges):
            if edge.numel():
                destination, message = conv(features, edge)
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
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(self.dropout), nn.Linear(width, 1))

    def forward(self, numeric, categories, trx_inverse, by_type, embedding_ids, edges, roots, representation=None):
        transaction = self.encoder(numeric, categories)[trx_inverse]
        features = transaction.new_zeros((len(embedding_ids), self.width))
        features[by_type[0]] = transaction
        for table, nodes in zip(self.category, by_type[1:]):
            if nodes.numel():
                codes = embedding_ids[nodes] if self.use_embeddings else torch.zeros_like(nodes)
                features[nodes] = table(codes).to(features.dtype)
        selected = features[roots] if representation == 0 else None
        for layer, conv in enumerate(self.convs, 1):
            features = F.dropout(F.relu(conv(features, by_type, edges)), self.dropout, self.training)
            if representation == layer:
                selected = features[roots]
        logits = self.head(features[roots]).squeeze(-1)
        if representation is not None:
            if selected is None:
                raise ValueError(f"No representation at graph layer {representation}")
            return logits, selected
        return logits


def tensor_batch(dataset, graph, config, rows, seed, device, feature_store=None):
    def tensor(array):
        return torch.as_tensor(np.asarray(array)).to(device, non_blocking=device == "cuda")

    def features(ids):
        if feature_store is None:
            return tensor(dataset.numeric[ids]), tensor(dataset.category[ids])
        indices = tensor(ids)
        return tuple(values.index_select(0, indices) for values in feature_store)

    if config["model"]["name"] != "gnn":
        return features(rows), 0.0
    import time
    start = time.perf_counter()
    batch = graph.sample(rows, config, seed)
    elapsed = time.perf_counter() - start
    by_type = [np.flatnonzero(batch.node_type == kind) for kind in range(len(graph.relations) + 1)]
    trx, inverse = np.unique(batch.nodes[by_type[0]], return_inverse=True)
    if config["model"]["mode"] == "homo":
        edges = tensor(batch.edge_index)
    else:
        edges = tuple(tensor(batch.edge_index[:, batch.edge_type == kind]) for kind in range(2*len(graph.relations)))
    return (
        *features(trx), tensor(inverse),
        tuple(tensor(ids) for ids in by_type), tensor(batch.embedding_id.astype(np.int64)), edges, tensor(batch.roots),
    ), elapsed
