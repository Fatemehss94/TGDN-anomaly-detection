# models/GDN_PROJTCN.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from util.env import get_device
from .graph_layers.graph_layer_conv import GraphLayerConv


def get_batch_edge_index(org_edge_index, batch_num, node_num):
    # org_edge_index:(2, edge_num)
    edge_index = org_edge_index.clone().detach()
    edge_num   = org_edge_index.shape[1]
    batch_edge_index = edge_index.repeat(1, batch_num).contiguous()
    for i in range(batch_num):
        batch_edge_index[:, i * edge_num:(i + 1) * edge_num] += i * node_num
    return batch_edge_index.long()


class OutLayer(nn.Module):
    def __init__(self, in_num, node_num, layer_num, inter_num=512):
        super().__init__()
        modules = []
        for i in range(layer_num):
            if i == layer_num - 1:
                modules.append(nn.Linear(in_num if layer_num == 1 else inter_num, 1))
            else:
                layer_in_num = in_num if i == 0 else inter_num
                modules += [nn.Linear(layer_in_num, inter_num),
                            nn.BatchNorm1d(inter_num),
                            nn.ReLU()]
        self.mlp = nn.ModuleList(modules)

    def forward(self, x):
        out = x
        for mod in self.mlp:
            if isinstance(mod, nn.BatchNorm1d):
                out = out.permute(0, 2, 1)
                out = mod(out)
                out = out.permute(0, 2, 1)
            else:
                out = mod(out)
        return out


class GNNLayer(nn.Module):
    def __init__(self, in_channel, out_channel, inter_dim=0, heads=1, kernel_size=3, use_bn=True):
        super().__init__()
        self.gnn = GraphLayerConv(
            in_channels=in_channel,
            out_channels=out_channel,
            inter_dim=inter_dim,
            heads=heads,
            concat=False,
            kernel_size=kernel_size,
            use_bn=use_bn
        )
        self.bn   = nn.BatchNorm1d(out_channel)
        self.relu = nn.ReLU()

    def forward(self, x, edge_index, embedding=None, node_num=0):
        out, (new_edge_index, att_weight) = self.gnn(
            x, edge_index, embedding, return_attention_weights=True
        )
        self.att_weight_1 = att_weight
        self.edge_index_1 = new_edge_index
        out = self.bn(out)
        return self.relu(out)


class GDN_CONV(nn.Module):
  
    def __init__(
        self,
        edge_index_sets,
        node_num,
        dim=64,
        out_layer_inter_dim=256,
        input_dim=10,
        out_layer_num=1,
        topk=20,
        kernel_size=3,
        conv_use_bn=True,
    ):
        super().__init__()
        self.edge_index_sets = edge_index_sets
        self.topk            = topk
        self.learned_graph   = None

        embed_dim = dim
        self.embedding       = nn.Embedding(node_num, embed_dim)
        self.bn_outlayer_in  = nn.BatchNorm1d(embed_dim)

        edge_set_num = len(edge_index_sets)
        self.gnn_layers = nn.ModuleList([
            GNNLayer(
                in_channel=input_dim,
                out_channel=dim,
                inter_dim=dim + embed_dim,
                heads=1,
                kernel_size=kernel_size,
                use_bn=conv_use_bn
            ) for _ in range(edge_set_num)
        ])

        self.node_embedding = None
        self.out_layer      = OutLayer(dim * edge_set_num, node_num, out_layer_num, inter_num=out_layer_inter_dim)
        self.cache_edge_index_sets = [None] * edge_set_num
        self.cache_embed_index     = None
        self.dp = nn.Dropout(0.2)

        self.init_params()

    def init_params(self):
        nn.init.kaiming_uniform_(self.embedding.weight, a=math.sqrt(5))

    def forward(self, data, org_edge_index):
        # data: [batch, node_num, slide_win]
        x = data.clone().detach()
        edge_index_sets = self.edge_index_sets
        device = data.device

        batch_num, node_num, all_feature = x.shape
        x = x.view(-1, all_feature).contiguous()  # [batch*node, slide_win]

        gcn_outs = []
        for i, edge_index in enumerate(edge_index_sets):
            edge_num = edge_index.shape[1]
            cache_edge_index = self.cache_edge_index_sets[i]
            if cache_edge_index is None or cache_edge_index.shape[1] != edge_num * batch_num:
                self.cache_edge_index_sets[i] = get_batch_edge_index(edge_index, batch_num, node_num).to(device)
            batch_edge_index = self.cache_edge_index_sets[i]

            all_embeddings = self.embedding(torch.arange(node_num).to(device))
            weights_arr    = all_embeddings.detach().clone()
            all_embeddings = all_embeddings.repeat(batch_num, 1)

            weights   = weights_arr.view(node_num, -1)
            cos_ji    = torch.matmul(weights, weights.T)
            denom     = torch.matmul(weights.norm(dim=-1).view(-1, 1), weights.norm(dim=-1).view(1, -1))
            cos_ji    = cos_ji / denom.clamp_min(1e-12)

            topk_num = self.topk
            topk_idx = torch.topk(cos_ji, topk_num, dim=-1)[1]
            self.learned_graph = topk_idx

            gated_i = torch.arange(0, node_num, device=device).unsqueeze(1).repeat(1, topk_num).flatten().unsqueeze(0)
            gated_j = topk_idx.flatten().unsqueeze(0)
            gated_edge_index = torch.cat((gated_j, gated_i), dim=0)  # edges j->i

            batch_gated_edge_index = get_batch_edge_index(gated_edge_index, batch_num, node_num).to(device)

            gcn_out = self.gnn_layers[i](
                x, batch_gated_edge_index, node_num=node_num * batch_num, embedding=all_embeddings
            )
            gcn_outs.append(gcn_out)

        x = torch.cat(gcn_outs, dim=1)                 # [batch*node, dim * edge_set_num]
        x = x.view(batch_num, node_num, -1)            # [batch, node, dim * edge_set_num]

        idx = torch.arange(0, node_num).to(device)
        out = torch.mul(x, self.embedding(idx))        # inject node embeddings

        out = out.permute(0, 2, 1)
        out = F.relu(self.bn_outlayer_in(out))
        out = out.permute(0, 2, 1)

        out = self.dp(out)
        out = self.out_layer(out)                      # [batch, node, 1]
        out = out.view(-1, node_num)                   # [batch, node]
        return out
