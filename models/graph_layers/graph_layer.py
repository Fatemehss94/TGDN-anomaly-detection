import torch
from torch.nn import Parameter, Linear
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import remove_self_loops, add_self_loops, softmax
from torch_geometric.nn.inits import glorot, zeros

class GraphLayer(MessagePassing):
    def __init__(self, in_channels, out_channels, heads=1, concat=True,
                 negative_slope=0.2, dropout=0, bias=True, inter_dim=-1, **kwargs):
         # MessagePassing with "add" aggregation (sum neighbors)         
        super(GraphLayer, self).__init__(aggr='add', **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout

        self.__alpha__ = None

        # Linear projection: W*x
        self.lin = Linear(in_channels, heads * out_channels, bias=False)
        # Attention parameters (for node features)
        self.att_i = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_j = Parameter(torch.Tensor(1, heads, out_channels))
        # Attention parameters (for embeddings / extra features)
        self.att_em_i = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_em_j = Parameter(torch.Tensor(1, heads, out_channels))
        # Bias handling
        if bias and concat:
            self.bias = Parameter(torch.Tensor(heads * out_channels))
        elif bias and not concat:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weights
        glorot(self.lin.weight)
        glorot(self.att_i)
        glorot(self.att_j)
        zeros(self.att_em_i)
        zeros(self.att_em_j)
        zeros(self.bias)

    def forward(self, x, edge_index, embedding, return_attention_weights=False):
        # Apply linear transformation W*x
        if torch.is_tensor(x):
            x = self.lin(x)
            x = (x, x) # source and target
        else:
            x = (self.lin(x[0]), self.lin(x[1]))

        # Remove self-loops and add them again (clean + controlled)
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index,
                                       num_nodes=x[1].size(self.node_dim))

        # Message passing
        out = self.propagate(edge_index, x=x, embedding=embedding, edges=edge_index,
                             return_attention_weights=return_attention_weights)

        # Combine multi-head outputs
        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        # ensure out is 2D before adding bias
        if out.dim() == 1:
            out = out.unsqueeze(1)  # shape [N, 1]

        if self.bias is not None:
            # bias shape: [feature_dim], out shape: [N, feature_dim]
            out = out + self.bias

        # return attention weights
        if return_attention_weights:
            alpha, self.__alpha__ = self.__alpha__, None
            return out, (edge_index, alpha)
        else:
            return out

    def message(self, x_i, x_j, edge_index_i, size_i,
                embedding,
                edges,
                return_attention_weights):

        x_i = x_i.view(-1, self.heads, self.out_channels)    # x_i is already W x_i
        x_j = x_j.view(-1, self.heads, self.out_channels)

        # If embeddings exist → include them in attention
        if embedding is not None:
            embedding_i, embedding_j = embedding[edge_index_i], embedding[edges[0]]
            # Repeat for each head
            embedding_i = embedding_i.unsqueeze(1).repeat(1, self.heads, 1)
            embedding_j = embedding_j.unsqueeze(1).repeat(1, self.heads, 1)

            # Concatenate node features + embeddings
            key_i = torch.cat((x_i, embedding_i), dim=-1)    # ≈ v_i ⊕ (W x_i)
            key_j = torch.cat((x_j, embedding_j), dim=-1)
        # Combine attention parameters
        cat_att_i = torch.cat((self.att_i, self.att_em_i), dim=-1)
        cat_att_j = torch.cat((self.att_j, self.att_em_j), dim=-1)
        # Compute attention score α_ij
        alpha = (key_i * cat_att_i).sum(-1) + (key_j * cat_att_j).sum(-1)
        alpha = alpha.view(-1, self.heads, 1)
        # Apply activation
        alpha = F.leaky_relu(alpha, self.negative_slope)

        # Debug prints before softmax
        #print(f"edge_index_i type: {type(edge_index_i)}, shape: {edge_index_i.shape}")
        #print(f"size_i type: {type(size_i)}, value: {size_i}")
        #print(f"alpha shape before softmax: {alpha.shape}")

        # Normalize across neighbors
        alpha = softmax(alpha, edge_index_i, num_nodes=size_i)

        if return_attention_weights:
            self.__alpha__ = alpha
        # Dropout on attention
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # Reshape to [num_edges, heads * out_channels] for aggregation compatibility
        return (x_j * alpha.view(-1, self.heads, 1)).view(-1, self.heads * self.out_channels)

    def aggregate(self, inputs, index, ptr=None, dim_size=None):
        # Debug prints before aggregation
        #print(f"aggregate inputs shape: {inputs.shape}")
        #print(f"aggregate index shape: {index.shape}")
        #print(f"aggregate ptr: {ptr}")
        #print(f"aggregate dim_size: {dim_size}")

        return super().aggregate(inputs, index, ptr=ptr, dim_size=dim_size)

    def __repr__(self):
        return '{}({}, {}, heads={})'.format(self.__class__.__name__,
                                             self.in_channels,
                                             self.out_channels, self.heads)
