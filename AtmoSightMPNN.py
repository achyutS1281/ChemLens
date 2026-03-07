from abc import ABC

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, BatchNorm


class MPNN_Layer(MessagePassing, ABC):
    def __init__(self, channels, edge_dim):
        super().__init__(aggr='max') # 'Max' is often better for identifying "Toxic functional groups"
        self.edge_net = nn.Sequential(
            nn.Linear(edge_dim, channels),
            nn.GELU(),
            nn.Linear(channels, channels)
        )
        self.node_net = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.LayerNorm(channels),
            nn.GELU()
        )

    def forward(self, x, edge_index, edge_attr):
        return x + self.propagate(edge_index, x=x, edge_attr=edge_attr)
    def message(self, x_j, edge_attr):
        edge_emb = self.edge_net(edge_attr)
        return x_j * edge_emb
    def update(self, aggr_out, x):
        return self.node_net(torch.cat([x, aggr_out], dim=1))
class AtmoSightUltra(nn.Module):
    def __init__(self, node_in, edge_in, hidden_dim=512):
        super().__init__()
        self.node_emb = nn.Linear(node_in, hidden_dim)
        self.layers = nn.ModuleList([
            MPNN_Layer(hidden_dim, edge_in) for _ in range(6)
        ])
        self.fda_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.tox_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, data):
        x = self.node_emb(data.x.float())
        for layer in self.layers:
            x = layer(x, data.edge_index, data.edge_attr.float())
        mol_vec = global_add_pool(x, data.batch)

        return torch.sigmoid(self.fda_head(mol_vec)), torch.sigmoid(self.tox_head(mol_vec))
