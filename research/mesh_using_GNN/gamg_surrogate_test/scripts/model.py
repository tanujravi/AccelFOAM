"""
model.py

The cost regressor of cost_regressor_design.md: a GNN over the pressure
matrix graph, a scalar physics path, and a GAMG-config path, merged to
predict relative pressure-solve cost.

    matrix graph  --GNN-->  embedding  ---+
    physics scalars --------------------- +--> MLP --> predicted log(rel_cost)
    GAMG config x ----------------------- +

No PyTorch Geometric: message passing here is a scatter-add over an edge
list, which is ~30 lines and removes a heavy, version-fragile dependency
for machinery this test barely stresses (3 graphs, <=112k nodes, CPU).

Design choices worth stating
----------------------------
* Edge-conditioned convolution, not plain GCN. input_map.md's step-0
  finding is that `alpha` is a boundary-adjacency signal and the real
  conditioning signal lives in the EDGE feature `A_ij`. A plain GCN ignores
  edge features entirely, so it would discard the one graph input the
  step-0 report identified as carrying conditioning information. Each
  message is therefore `MLP([h_src, e_ij])`.

* Predict log(rel_cost), not rel_cost. The target spans 0.19 to 10.0
  (the failure penalty); in linear space a single penalized row contributes
  as much squared error as ~100 good rows, so the fit would be dominated by
  the failures. Log space also makes the loss symmetric in speedup/slowdown,
  which matches how the recommendation is actually used (a config 2x slower
  is as wrong as one 2x faster is right).

* Mean AND max pooling, concatenated. Mean pooling alone washes out rare
  nodes, and the boundary nodes that carry the BC features are rare by
  construction (57 of 12,225 cells are p_bc_fixed on pitzDaily). Max pooling
  preserves "there exists a node like this", which is what a BC flag is.

* Per-case graph embedding is computed ONCE per forward pass over a batch,
  not once per row. All 206 rows of a case share one graph, so recomputing
  it per row would be 206x wasted work on identical input.

* Deterministic seeding. With 3 cases, run-to-run variance is comparable to
  the effect being measured, so seeds are explicit and reported.

An honest limit, stated here because the code cannot state it
------------------------------------------------------------
There are 3 distinct graphs in this dataset. The graph path therefore has
3 training examples, whatever the row count says. It can memorize which of
3 graphs it is looking at trivially. Leave-one-case-out (2 train graphs)
is the only evaluation that means anything, and even then a "win" on n=3
is suggestive, not conclusive. The ablation against a scalars-only model is
what distinguishes "the matrix helped" from "the 2D/3D bit helped", and it
is the number to read first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


def mlp(sizes: list[int], out_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or out_act:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class EdgeConv(nn.Module):
    """One edge-conditioned message-passing layer.

        m_ij = MLP_msg([h_j, e_ij])
        h_i' = MLP_upd([h_i, sum_j m_ij / deg_i])

    Degree-normalized mean aggregation rather than sum: node degree varies
    4 (2D) to 6 (3D) here, and with sum aggregation that difference would
    enter every hidden activation as a scale factor -- handing the network
    the 2D/3D distinction through the back door, when `is_3d` is already an
    explicit scalar input and the point of the ablation is to keep those
    two signals separable.
    """

    def __init__(self, in_dim: int, edge_dim: int, out_dim: int):
        super().__init__()
        self.msg = mlp([in_dim + edge_dim, out_dim, out_dim])
        self.upd = mlp([in_dim + out_dim, out_dim])
        self.norm = nn.LayerNorm(out_dim)
        self.out_dim = out_dim

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
        deg: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        m = self.msg(torch.cat([h[src], edge_attr], dim=1))
        agg = torch.zeros(h.shape[0], m.shape[1], dtype=m.dtype, device=m.device)
        agg.index_add_(0, dst, m)
        agg = agg / deg.clamp(min=1).unsqueeze(1)
        out = self.upd(torch.cat([h, agg], dim=1))
        return self.norm(out)


class GraphEncoder(nn.Module):
    """Matrix graph -> fixed-size embedding."""

    def __init__(self, node_dim: int, edge_dim: int, hidden: int = 32,
                 n_layers: int = 3, out_dim: int = 16):
        super().__init__()
        self.inp = mlp([node_dim, hidden], out_act=True)
        self.convs = nn.ModuleList([
            EdgeConv(hidden, edge_dim, hidden) for _ in range(n_layers)
        ])
        # mean+max pooling -> 2*hidden into the readout
        self.readout = mlp([2 * hidden, out_dim])
        self.out_dim = out_dim

    def forward(self, node_features, edge_index, edge_attr, deg) -> torch.Tensor:
        h = self.inp(node_features)
        for conv in self.convs:
            h = h + conv(h, edge_index, edge_attr, deg)   # residual
        pooled = torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=0)
        return self.readout(pooled)


class CostRegressor(nn.Module):
    """Full model. `use_graph` / `use_scalars` drive the ablation described
    in README.md -- graph-only, scalars-only, both."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        scalar_dim: int,
        config_dim: int,
        hidden: int = 32,
        graph_out: int = 16,
        n_layers: int = 3,
        use_graph: bool = True,
        use_scalars: bool = True,
    ):
        super().__init__()
        self.use_graph = use_graph
        self.use_scalars = use_scalars

        ctx_dim = 0
        if use_graph:
            self.encoder = GraphEncoder(node_dim, edge_dim, hidden, n_layers, graph_out)
            ctx_dim += graph_out
        if use_scalars:
            self.scalar_mlp = mlp([scalar_dim, hidden, graph_out])
            ctx_dim += graph_out

        self.config_mlp = mlp([config_dim, hidden, hidden])
        self.head = mlp([ctx_dim + hidden, hidden, hidden, 1])

    def case_context(self, case: "CaseTensors") -> torch.Tensor:
        """Per-case context vector, computed once and reused across all of
        that case's rows."""
        parts = []
        if self.use_graph:
            parts.append(self.encoder(
                case.node_features, case.edge_index, case.edge_features, case.deg
            ))
        if self.use_scalars:
            parts.append(self.scalar_mlp(case.scalars))
        if not parts:
            raise ValueError("model has neither graph nor scalar path enabled")
        return torch.cat(parts, dim=0)

    def forward(self, context: torch.Tensor, config_vecs: torch.Tensor) -> torch.Tensor:
        n = config_vecs.shape[0]
        cfg = self.config_mlp(config_vecs)
        ctx = context.unsqueeze(0).expand(n, -1)
        return self.head(torch.cat([ctx, cfg], dim=1)).squeeze(1)


@dataclass
class CaseTensors:
    """One case's graph, as tensors, precomputed once."""
    base_case: str
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    scalars: torch.Tensor
    deg: torch.Tensor

    @staticmethod
    def from_npz(base_case: str, path) -> "CaseTensors":
        d = np.load(path)
        edge_index = torch.from_numpy(d["edge_index"]).long()
        n_nodes = d["node_features"].shape[0]
        deg = torch.zeros(n_nodes, dtype=torch.float32)
        deg.index_add_(0, edge_index[1], torch.ones(edge_index.shape[1]))
        return CaseTensors(
            base_case=base_case,
            node_features=torch.from_numpy(d["node_features"]).float(),
            edge_index=edge_index,
            edge_features=torch.from_numpy(d["edge_features"]).float(),
            scalars=torch.from_numpy(d["scalars"]).float(),
            deg=deg,
        )
