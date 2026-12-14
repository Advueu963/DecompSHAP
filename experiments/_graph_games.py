"""GraphSHAP-IQ game family for the budget-vs-MSE benchmark.

Wraps a pre-trained GNN (GraphSHAP-IQ checkpoints vendored under
``graphshapiq/shapiq/explainer/graph``) and a TU molecule dataset as shapiq
``Game`` instances, one game per molecule. Ground truth is exact SII computed
via the GraphSHAP-IQ sparsity routine (Möbius transform over the union of
k-hop-neighborhood powersets) — no ``2^n`` enumeration — so molecules with
20-40 nodes are feasible.

torch / torch_geometric are imported lazily, so benchmark tasks on other game
families never load them.
"""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from shapiq import Game, InteractionValues
from shapiq.game_theory.moebius_converter import MoebiusConverter
from shapiq.utils import powerset

_REPO_ROOT = Path(__file__).resolve().parent.parent
_GRAPH_ROOT = _REPO_ROOT / "graphshapiq" / "shapiq" / "explainer" / "graph"
GNN_PRED_FILE = _GRAPH_ROOT / "graph_models" / "graph_prediction.py"
TU_DATA_ROOT = _GRAPH_ROOT / "graph_datasets"
CKPT_ROOT = _GRAPH_ROOT / "ckpt" / "graph_prediction"

# Seed for the molecule subsample.
GRAPH_SEED = 1234

# Hyperparameters of the pre-trained GraphSHAP-IQ checkpoints (must match the
# checkpoint filename encoding, see _model_id below).
_HYPERPARAMS: dict[tuple[str, str, int], dict] = {
    ("GIN", "Mutagenicity", 1): {"hidden": 128},
    ("GIN", "Mutagenicity", 2): {"hidden": 32},
    ("GIN", "Mutagenicity", 3): {"hidden": 32},
    ("GIN", "Benzene", 2): {"hidden": 128},
}
_DEFAULT_FLAGS = {
    "node_bias": True,
    "graph_bias": True,
    "dropout": True,
    "batch_norm": True,
    "jumping_knowledge": True,
    "deep_readout": False,
}


def _load_gnn_module():
    """Import GraphSHAP-IQ's ``graph_prediction.py`` as a private module.

    Loaded from its file path (not as a package) to avoid clashing with the
    vendored ``shapiq`` package that owns the ``shapiq.explainer`` namespace.
    """
    spec = importlib.util.spec_from_file_location("_graphsiq_gnn", GNN_PRED_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_graphsiq_gnn"] = mod
    spec.loader.exec_module(mod)
    return mod


class GraphGame(Game):
    """GNN local-explanation game with feature-removal node masking.

    Players are the nodes of one molecule graph; a coalition keeps the member
    nodes' features and replaces absentees with the graph's mean node feature
    vector. The value is the model logit of the molecule's true class.
    """

    def __init__(
        self,
        model,
        x_graph,
        *,
        class_id: int,
        max_neighborhood_size: int,
        baseline=None,
        instance_id: int,
        device,
    ) -> None:
        import torch  # noqa: PLC0415

        self.model = model.eval()
        self.device = device
        self.max_neighborhood_size = max_neighborhood_size
        self.x_graph = x_graph.clone()
        self.baseline = baseline
        self.edge_index_np = self.x_graph.edge_index.detach().cpu().numpy()
        self.y_index = int(class_id)
        self._torch = torch
        n_players = int(x_graph.num_nodes)

        normalization_value = float(
            self._raw_value_function(np.zeros(n_players, dtype=np.int8))[0]
        )
        super().__init__(
            n_players=n_players,
            normalize=True,
            normalization_value=normalization_value,
        )
        self.game_id = f"{type(self).__name__}_{instance_id}"

    def _mask_input(self, coalition: np.ndarray):
        """Return a copy of the graph with the absent nodes' features replaced."""
        x_masked = self.x_graph.clone()
        c = self._torch.tensor(
            coalition.reshape(-1, 1), dtype=self._torch.float32, device=x_masked.x.device
        )
        if self.baseline is None:
            x_masked.x = x_masked.x * c
        else:
            base = self.baseline.to(x_masked.x.device)
            x_masked.x = x_masked.x * c + base * (1.0 - c)
        return x_masked

    def _raw_value_function(self, coalitions: np.ndarray) -> np.ndarray:
        """Unnormalised model output of the target class for a batch of coalitions."""
        from torch_geometric.data import Batch  # noqa: PLC0415

        if coalitions.ndim == 1:
            coalitions = coalitions.reshape(1, -1)
        graphs = [self._mask_input(c.astype(np.int8)) for c in coalitions]
        batch = Batch.from_data_list(graphs).to(self.device)
        with self._torch.no_grad():
            preds = self.model(batch.x, batch.edge_index, batch.batch)
        return preds.detach().cpu().numpy()[:, self.y_index]

    def value_function(self, coalitions: np.ndarray) -> np.ndarray:
        """Evaluate the masked-GNN prediction for a batch of coalitions."""
        return self._raw_value_function(coalitions)


@lru_cache(maxsize=4)
def _load_graph_setup(
    model_type: str, dataset_name: str, n_layers: int
) -> tuple[object, object, object]:
    """Load the TU dataset and the pre-trained GNN once per (model, dataset, layers).

    Returns:
        Tuple of ``(model, dataset, device)``.
    """
    import torch  # noqa: PLC0415
    from torch_geometric.datasets import TUDataset  # noqa: PLC0415

    device = torch.device("cpu")
    dataset = TUDataset(root=str(TU_DATA_ROOT), name=dataset_name)

    gnn_module = _load_gnn_module()
    key = (model_type, dataset_name, n_layers)
    if key not in _HYPERPARAMS:
        msg = f"No hyperparameter entry for {key}. Add it to `_HYPERPARAMS`."
        raise KeyError(msg)
    params = {**_DEFAULT_FLAGS, **_HYPERPARAMS[key]}
    model = gnn_module.GNN(
        model_type=model_type,
        in_channels=dataset[0].num_node_features,
        hidden_channels=params["hidden"],
        out_channels=int(dataset.num_classes),
        n_layers=n_layers,
        node_bias=params["node_bias"],
        graph_bias=params["graph_bias"],
        dropout=params["dropout"],
        batch_norm=params["batch_norm"],
        jumping_knowledge=params["jumping_knowledge"],
        deep_readout=params["deep_readout"],
    ).to(device)
    model.node_model.to(device)
    model_id = "_".join(
        [
            model_type,
            dataset_name,
            str(n_layers),
            str(params["node_bias"]),
            str(params["graph_bias"]),
            str(params["hidden"]),
            str(params["dropout"]),
            str(params["batch_norm"]),
            str(params["jumping_knowledge"]),
        ]
    )
    if params["deep_readout"]:
        model_id += "_DR"
    ckpt_path = CKPT_ROOT / model_type / dataset_name / f"{model_id}.pth"
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, dataset, device


@lru_cache(maxsize=16)
def select_molecule_ids(
    model_type: str,
    dataset_name: str,
    n_layers: int,
    n_players: int,
    n_molecules: int,
    seed: int = GRAPH_SEED,
) -> tuple[int, ...]:
    """Sample ``n_molecules`` dataset indices of graphs with exactly ``n_players`` nodes."""
    _, dataset, _ = _load_graph_setup(model_type, dataset_name, n_layers)
    rng = np.random.RandomState(seed)
    candidates = [
        i for i in range(len(dataset)) if int(dataset[i].num_nodes) == n_players
    ]
    if len(candidates) < n_molecules:
        msg = (
            f"Only {len(candidates)} graphs with n_players={n_players} in "
            f"{dataset_name}, requested {n_molecules}."
        )
        raise RuntimeError(msg)
    return tuple(
        int(i) for i in rng.choice(candidates, size=n_molecules, replace=False)
    )


def build_graph_game(game_cfg: dict, data_id: int) -> GraphGame:
    """Build the GraphGame for one molecule (``data_id`` = TU dataset index)."""
    model, dataset, device = _load_graph_setup(
        game_cfg["model_type"], game_cfg["dataset_name"], game_cfg["n_layers"]
    )
    x_graph = dataset[int(data_id)]
    return GraphGame(
        model=model,
        x_graph=x_graph,
        class_id=int(x_graph.y.item()),
        max_neighborhood_size=game_cfg["n_layers"],
        baseline=x_graph.x.mean(0),
        instance_id=int(data_id),
        device=device,
    )


# ---------------------------------------------------------------------------
# Exact ground truth via GraphSHAP-IQ sparsity (k-hop neighborhood enumeration)
# ---------------------------------------------------------------------------


def _k_hop_neighborhoods(
    edge_index: np.ndarray, n_nodes: int, k: int
) -> dict[int, tuple[int, ...]]:
    """Return a dict mapping node → tuple of nodes within ``k`` hops (inclusive)."""
    adj: list[set[int]] = [set() for _ in range(n_nodes)]
    for i in range(edge_index.shape[1]):
        u, v = int(edge_index[0, i]), int(edge_index[1, i])
        adj[u].add(v)

    neighbors: dict[int, tuple[int, ...]] = {}
    for node in range(n_nodes):
        seen = {node}
        frontier = {node}
        for _ in range(k):
            nxt: set[int] = set()
            for u in frontier:
                nxt |= adj[u] - seen
            seen |= nxt
            frontier = nxt
            if not frontier:
                break
        neighbors[node] = tuple(sorted(seen))
    return neighbors


def graph_shapiq_exact(
    game: GraphGame,
    *,
    index: str = "SII",
    order: int = 2,
    max_total_budget: int = 2**20,
) -> tuple[InteractionValues, int]:
    """Compute exact SII (or another Möbius-convertible index) via k-hop sparsity.

    A GNN with ``k`` message-passing layers has Möbius support only on subsets of
    single-node ``k``-hop neighborhoods, so enumerating the union of those
    powersets yields the exact game decomposition without a ``2^n`` sweep.

    Returns:
        Tuple of ``(interaction_values, n_model_calls)``.
    """
    n = game.n_players
    neighbors = _k_hop_neighborhoods(game.edge_index_np, n, game.max_neighborhood_size)
    max_size_neighbors = max(len(s) for s in neighbors.values())

    moebius_set: set[tuple[int, ...]] = set()
    for node_neighbors in neighbors.values():
        for s in powerset(node_neighbors, max_size=max_size_neighbors):
            moebius_set.add(tuple(s))

    if len(moebius_set) > max_total_budget:
        msg = (
            f"GraphSHAP-IQ exact budget = {len(moebius_set)} exceeds limit "
            f"{max_total_budget} (max_size_neighbors={max_size_neighbors})."
        )
        raise RuntimeError(msg)

    moebius_list = sorted(moebius_set, key=lambda t: (len(t), t))
    moebius_lookup = {s: i for i, s in enumerate(moebius_list)}

    coal_matrix = np.zeros((len(moebius_list), n), dtype=np.int8)
    for i, s in enumerate(moebius_list):
        if s:
            coal_matrix[i, list(s)] = 1

    # Single batched call; Game.__call__ already subtracts the normalization value.
    masked_predictions = game(coal_matrix)
    n_model_calls = coal_matrix.shape[0]

    # Möbius transform via inclusion-exclusion over each support set.
    moebius_values = np.zeros(len(moebius_list), dtype=float)
    for i, s in enumerate(moebius_list):
        v = 0.0
        for sub in powerset(s):
            j = moebius_lookup[tuple(sub)]
            v += ((-1) ** (len(s) - len(sub))) * masked_predictions[j]
        moebius_values[i] = v

    sparsify_threshold = 1e-10
    keep = np.abs(moebius_values) > sparsify_threshold
    if not keep.any():
        keep[0] = True
    kept_coals = [s for s, k in zip(moebius_list, keep, strict=False) if k]
    kept_lookup = {s: i for i, s in enumerate(kept_coals)}
    kept_values = moebius_values[keep]
    baseline = float(kept_values[kept_lookup[()]]) if () in kept_lookup else 0.0

    moebius = InteractionValues(
        values=kept_values,
        interaction_lookup=kept_lookup,
        min_order=0,
        max_order=n,
        n_players=n,
        index="Moebius",
        baseline_value=baseline,
        estimated=False,
    )
    converter = MoebiusConverter(moebius)
    interactions = converter.compute(index=index, order=order)
    interactions.estimated = False
    interactions.estimation_budget = n_model_calls
    return interactions, n_model_calls
