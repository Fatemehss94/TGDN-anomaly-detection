# models/graph_layer_lstm.py
import torch
from torch.nn import Parameter
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import remove_self_loops, add_self_loops, softmax
from torch_geometric.nn.inits import glorot, zeros

class GraphLayerLSTM(MessagePassing):
    """
    Projection W x is replaced by an LSTM over the window.
    Input x: [N_total, T] (T = slide_win). We reshape to [N_total, T, 1],
    run LSTM, take final hidden state -> [N_total, heads*out_channels].
    """
    def __init__(self, in_channels, out_channels, heads=1, concat=True,
                 negative_slope=0.2, dropout=0, bias=True, inter_dim=-1, **kwargs):
        super().__init__(aggr='add', **kwargs)
        self.in_channels   = in_channels
        self.out_channels  = out_channels
        self.heads         = heads
        self.concat        = concat
        self.negative_slope= negative_slope
        self.dropout       = dropout

        self.__alpha__ = None

      
        self.lstm_hidden = heads * out_channels
        self.lstm = nn.LSTM(input_size=1, hidden_size=self.lstm_hidden,
                            num_layers=1, batch_first=True)

        # Attention params 
        self.att_i    = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_j    = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_em_i = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_em_j = Parameter(torch.Tensor(1, heads, out_channels))

        if bias and concat:
            self.bias = Parameter(torch.Tensor(heads * out_channels))
        elif bias and not concat:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        for n, p in self.lstm.named_parameters():
            if "bias" in n: nn.init.zeros_(p)
            elif "weight" in n: nn.init.xavier_uniform_(p)
        glorot(self.att_i);  glorot(self.att_j)
        zeros(self.att_em_i); zeros(self.att_em_j)
        zeros(self.bias)

    def _proj_with_lstm(self, x_2d: torch.Tensor) -> torch.Tensor:
        # x_2d: [N_total, T] -> [N_total, T, 1] -> LSTM -> final h: [N_total, heads*out_channels]
        N_total, T = x_2d.shape
        x_seq = x_2d.view(N_total, T, 1)
        _, (h_n, _) = self.lstm(x_seq)
        last_h = h_n[-1]  # [N_total, lstm_hidden]
        return last_h

    def forward(self, x, edge_index, embedding, return_attention_weights=False):
        if torch.is_tensor(x):
            proj = self._proj_with_lstm(x)   # [N, heads*out_channels]
            x = (proj, proj)
        else:
            x = (self._proj_with_lstm(x[0]), self._proj_with_lstm(x[1]))

        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=x[1].size(self.node_dim))

        out = self.propagate(edge_index, x=x, embedding=embedding, edges=edge_index,
                             return_attention_weights=return_attention_weights)

        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.view(-1, self.heads, self.out_channels).mean(dim=1)

        if out.dim() == 1: out = out.unsqueeze(1)
        if self.bias is not None: out = out + self.bias

        if return_attention_weights:
            alpha, self.__alpha__ = self.__alpha__, None
            return out, (edge_index, alpha)
        else:
            return out

    def message(self, x_i, x_j, edge_index_i, size_i, embedding, edges, return_attention_weights):
        x_i = x_i.view(-1, self.heads, self.out_channels)
        x_j = x_j.view(-1, self.heads, self.out_channels)

        if embedding is not None:
            embedding_i, embedding_j = embedding[edge_index_i], embedding[edges[0]]
            embedding_i = embedding_i.unsqueeze(1).repeat(1, self.heads, 1)
            embedding_j = embedding_j.unsqueeze(1).repeat(1, self.heads, 1)
            key_i = torch.cat((x_i, embedding_i), dim=-1)
            key_j = torch.cat((x_j, embedding_j), dim=-1)
        else:
            key_i, key_j = x_i, x_j

        cat_att_i = torch.cat((self.att_i, self.att_em_i), dim=-1)
        cat_att_j = torch.cat((self.att_j, self.att_em_j), dim=-1)

        alpha = (key_i * cat_att_i).sum(-1) + (key_j * cat_att_j).sum(-1)
        alpha = F.leaky_relu(alpha.view(-1, self.heads, 1), self.negative_slope)
        alpha = softmax(alpha, edge_index_i, num_nodes=size_i)
        if return_attention_weights: self.__alpha__ = alpha
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return (x_j * alpha.view(-1, self.heads, 1)).view(-1, self.heads * self.out_channels)
