import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks (conv, attention, GRU, decoders)
# These are adapted from the common MTAD-GAT PyTorch implementations
# but wrapped so they fit into your existing GDN-style pipeline.
# ---------------------------------------------------------------------------

class ConvLayer(nn.Module):
    """
    1D convolution over the temporal dimension.
    Expects input [B, T, N] and returns [B, T, N] with the same feature dim.
    """

    def __init__(self, n_features: int, kernel_size: int = 7):
        super().__init__()
        self.n_features = n_features
        self.kernel_size = kernel_size

        # pad only in time dimension
        self.pad = nn.ConstantPad1d((kernel_size - 1) // 2, 0.0)
        self.conv = nn.Conv1d(
            in_channels=n_features,
            out_channels=n_features,
            kernel_size=kernel_size,
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N]
        x = x.permute(0, 2, 1)  # [B, N, T]
        x = self.pad(x)
        x = self.conv(x)
        x = self.act(x)
        x = x.permute(0, 2, 1)  # [B, T, N]
        return x


class FeatureAttentionLayer(nn.Module):
    """
    Feature-oriented GAT: each node is a feature vector over the window.
    Input / output shape: [B, T, N].
    """

    def __init__(
        self,
        n_features: int,
        window_size: int,
        dropout: float,
        alpha: float,
        embed_dim: int | None = None,
        use_gatv2: bool = True,
        use_bias: bool = True,
    ):
        super().__init__()
        self.n_features = n_features
        self.num_nodes = n_features
        self.window_size = window_size
        self.dropout = dropout
        self.use_gatv2 = use_gatv2
        self.use_bias = use_bias

        if embed_dim is None:
            embed_dim = window_size

        # In GATv2 we first form concatenated windows and then apply a linear layer.
        if self.use_gatv2:
            self.embed_dim = embed_dim * 2
            lin_input_dim = 2 * window_size
            a_input_dim = self.embed_dim
        else:
            self.embed_dim = embed_dim
            lin_input_dim = window_size
            a_input_dim = 2 * self.embed_dim

        self.lin = nn.Linear(lin_input_dim, self.embed_dim)
        self.att_vector = nn.Parameter(torch.empty(a_input_dim, 1))
        nn.init.xavier_uniform_(self.att_vector.data, gain=1.414)

        if self.use_bias:
            # attention bias between feature pairs
            self.bias = nn.Parameter(torch.empty(n_features, n_features))
            nn.init.zeros_(self.bias)

        self.leaky_relu = nn.LeakyReLU(alpha)
        self.sigmoid = nn.Sigmoid()

    def _make_attention_input(self, v: torch.Tensor) -> torch.Tensor:
        """
        v: [B, N, W]
        Create all concatenations (vi || vj) for all pairs of features.
        Result: [B, N, N, 2*W] or [B, N, N, 2*embed_dim] depending on path.
        """
        B, K, D = v.shape  # K = num features
        # left side: v1,v1,... v1,v2,... repeated by feature
        blocks_repeating = v.repeat_interleave(K, dim=1)   # [B, K*K, D]
        # right side: v1,v2,...,vK repeated blocks
        blocks_alternating = v.repeat(1, K, 1)             # [B, K*K, D]
        combined = torch.cat([blocks_repeating, blocks_alternating], dim=-1)  # [B, K*K, 2D]

        if self.use_gatv2:
            return combined.view(B, K, K, 2 * self.window_size)
        else:
            return combined.view(B, K, K, 2 * self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N]
        # interpret as: for each feature, node = temporal window
        x_feat = x.permute(0, 2, 1)  # [B, N, T]

        if self.use_gatv2:
            # build concatenated windows first
            a_input = self._make_attention_input(x_feat)         # [B, N, N, 2*T]
            a_input = self.leaky_relu(self.lin(a_input))         # [B, N, N, embed_dim]
            e = torch.matmul(a_input, self.att_vector).squeeze(-1)  # [B, N, N]
        else:
            # project windows then concatenate
            Wx = self.lin(x_feat)                                # [B, N, embed_dim]
            a_input = self._make_attention_input(Wx)             # [B, N, N, 2*embed_dim]
            e = self.leaky_relu(torch.matmul(a_input, self.att_vector)).squeeze(-1)  # [B, N, N]

        if self.use_bias:
            e = e + self.bias  # broadcast over batch

        # attention over neighbors (softmax over "source" dimension)
        attn = F.softmax(e, dim=2)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        # update node representations
        h = self.sigmoid(torch.matmul(attn, x_feat))  # [B, N, T]
        return h.permute(0, 2, 1)  # back to [B, T, N]


class TemporalAttentionLayer(nn.Module):
    """
    Time-oriented GAT: each node is the multivariate snapshot at a time step.
    Input / output shape: [B, T, N].
    """

    def __init__(
        self,
        n_features: int,
        window_size: int,
        dropout: float,
        alpha: float,
        embed_dim: int | None = None,
        use_gatv2: bool = True,
        use_bias: bool = True,
    ):
        super().__init__()
        self.n_features = n_features
        self.window_size = window_size
        self.num_nodes = window_size
        self.dropout = dropout
        self.use_gatv2 = use_gatv2
        self.use_bias = use_bias

        if embed_dim is None:
            embed_dim = n_features

        if self.use_gatv2:
            self.embed_dim = embed_dim * 2
            lin_input_dim = 2 * n_features
            a_input_dim = self.embed_dim
        else:
            self.embed_dim = embed_dim
            lin_input_dim = n_features
            a_input_dim = 2 * self.embed_dim

        self.lin = nn.Linear(lin_input_dim, self.embed_dim)
        self.att_vector = nn.Parameter(torch.empty(a_input_dim, 1))
        nn.init.xavier_uniform_(self.att_vector.data, gain=1.414)

        if self.use_bias:
            # temporal bias across timestamps
            self.bias = nn.Parameter(torch.empty(window_size, window_size))
            nn.init.zeros_(self.bias)

        self.leaky_relu = nn.LeakyReLU(alpha)
        self.sigmoid = nn.Sigmoid()

    def _make_attention_input(self, v: torch.Tensor) -> torch.Tensor:
        """
        v: [B, T, N]
        Build all concatenations (vt || vs) for all pairs of times.
        Result: [B, T, T, 2*N] or [B, T, T, 2*embed_dim].
        """
        B, K, D = v.shape  # K = window_size
        blocks_repeating = v.repeat_interleave(K, dim=1)   # [B, K*K, D]
        blocks_alternating = v.repeat(1, K, 1)             # [B, K*K, D]
        combined = torch.cat([blocks_repeating, blocks_alternating], dim=-1)

        if self.use_gatv2:
            return combined.view(B, K, K, 2 * self.n_features)
        else:
            return combined.view(B, K, K, 2 * self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N]
        if self.use_gatv2:
            a_input = self._make_attention_input(x)            # [B, T, T, 2*N]
            a_input = self.leaky_relu(self.lin(a_input))       # [B, T, T, embed_dim]
            e = torch.matmul(a_input, self.att_vector).squeeze(-1)  # [B, T, T]
        else:
            Wx = self.lin(x)                                   # [B, T, embed_dim]
            a_input = self._make_attention_input(Wx)           # [B, T, T, 2*embed_dim]
            e = self.leaky_relu(torch.matmul(a_input, self.att_vector)).squeeze(-1)

        if self.use_bias:
            e = e + self.bias

        attn = F.softmax(e, dim=2)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        h = self.sigmoid(torch.matmul(attn, x))                # [B, T, N]
        return h


class GRULayer(nn.Module):
    """
    Wrapper around nn.GRU that returns a flattened last hidden state.
    Input: [B, T, D]  -> output: [B, n_layers * hid_dim]
    """

    def __init__(self, in_dim: int, hid_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.dropout = 0.0 if n_layers == 1 else dropout

        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=hid_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=self.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        _, h = self.gru(x)                     # h: [n_layers, B, hid_dim]
        h = h.transpose(0, 1).contiguous()     # [B, n_layers, hid_dim]
        h = h.view(x.size(0), -1)              # [B, n_layers * hid_dim]
        return h


class RNNDecoder(nn.Module):
    """
    GRU decoder used in the reconstruction branch.
    """

    def __init__(self, in_dim: int, hid_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.dropout = 0.0 if n_layers == 1 else dropout
        self.rnn = nn.GRU(
            input_size=in_dim,
            hidden_size=hid_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=self.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return out


class ReconstructionModel(nn.Module):
    """
    Reconstruction head: tries to reconstruct the whole window.
    """

    def __init__(
        self,
        window_size: int,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        n_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.window_size = window_size
        self.decoder = RNNDecoder(in_dim, hid_dim, n_layers, dropout)
        self.out_proj = nn.Linear(hid_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H] (flattened GRU state)
        B = x.size(0)
        # repeat hidden state across time dimension
        x_rep = x.unsqueeze(1).repeat(1, self.window_size, 1)  # [B, T, H]
        dec_out = self.decoder(x_rep)                          # [B, T, H]
        out = self.out_proj(dec_out)                           # [B, T, out_dim]
        return out


class ForecastingModel(nn.Module):
    """
    Forecasting head: predicts next-step values per feature from GRU state.
    """

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        n_layers: int,
        dropout: float,
    ):
        super().__init__()
        layers = [nn.Linear(in_dim, hid_dim)]
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hid_dim, hid_dim))
        layers.append(nn.Linear(hid_dim, out_dim))
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H]
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
            x = self.dropout(x)
        return self.layers[-1](x)  # [B, out_dim]


# ---------------------------------------------------------------------------
# Core MTAD-GAT model (operating on [B, T, N])
# ---------------------------------------------------------------------------

class MTADGATCore(nn.Module):
    """
    Core MTAD-GAT architecture:
    - temporal 1D conv
    - feature- and time-oriented attention
    - GRU over concatenated representations
    - parallel forecasting + reconstruction heads
    """

    def __init__(
        self,
        n_features: int,
        window_size: int,
        out_dim: int,
        kernel_size: int = 7,
        feat_gat_embed_dim: int | None = None,
        time_gat_embed_dim: int | None = None,
        use_gatv2: bool = True,
        gru_n_layers: int = 1,
        gru_hid_dim: int = 150,
        forecast_n_layers: int = 1,
        forecast_hid_dim: int = 150,
        recon_n_layers: int = 1,
        recon_hid_dim: int = 150,
        dropout: float = 0.2,
        alpha: float = 0.2,
    ):
        super().__init__()

        self.n_features = n_features
        self.window_size = window_size
        self.out_dim = out_dim

        self.conv = ConvLayer(n_features, kernel_size)
        self.feature_gat = FeatureAttentionLayer(
            n_features=n_features,
            window_size=window_size,
            dropout=dropout,
            alpha=alpha,
            embed_dim=feat_gat_embed_dim,
            use_gatv2=use_gatv2,
        )
        self.temporal_gat = TemporalAttentionLayer(
            n_features=n_features,
            window_size=window_size,
            dropout=dropout,
            alpha=alpha,
            embed_dim=time_gat_embed_dim,
            use_gatv2=use_gatv2,
        )

        # GRU over concatenated [conv, feature-att, time-att] embeddings
        gru_input_dim = 3 * n_features
        self.gru = GRULayer(
            in_dim=gru_input_dim,
            hid_dim=gru_hid_dim,
            n_layers=gru_n_layers,
            dropout=dropout,
        )

        gru_output_dim = gru_n_layers * gru_hid_dim
        self.forecast_head = ForecastingModel(
            in_dim=gru_output_dim,
            hid_dim=forecast_hid_dim,
            out_dim=out_dim,
            n_layers=forecast_n_layers,
            dropout=dropout,
        )
        self.recon_head = ReconstructionModel(
            window_size=window_size,
            in_dim=gru_output_dim,
            hid_dim=recon_hid_dim,
            out_dim=out_dim,
            n_layers=recon_n_layers,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor):
        """
        x: [B, T, N]  (T = window_size, N = n_features)
        returns:
            preds: [B, out_dim]
            recons: [B, T, out_dim]
        """
        # 1) temporal conv smoothing
        x_conv = self.conv(x)                    # [B, T, N]

        # 2) graph attention in feature & temporal domains
        h_feat = self.feature_gat(x_conv)        # [B, T, N]
        h_temp = self.temporal_gat(x_conv)       # [B, T, N]

        # 3) concat and feed into GRU
        h_cat = torch.cat([x_conv, h_feat, h_temp], dim=2)  # [B, T, 3N]
        h_end = self.gru(h_cat)                             # [B, H]

        # 4) forecasting + reconstruction
        preds = self.forecast_head(h_end)                   # [B, out_dim]
        recons = self.recon_head(h_end)                     # [B, T, out_dim]
        return preds, recons


# ---------------------------------------------------------------------------
# Wrapper that matches your existing GDN-style interface
# ---------------------------------------------------------------------------

class MTAD_GAT(nn.Module):
    """
    Wrapper so that MTAD-GAT can be dropped into the existing codebase.
    Interface matches your GDN variants:

        __init__(edge_index_sets, node_num, dim, input_dim, out_layer_num, ...)

    Forward signature:

        forward(data, org_edge_index)  # org_edge_index is ignored

    Expected input from your TimeDataset / train.py:

        data: [batch, node_num, slide_win]

    Returned prediction:

        preds: [batch, node_num]   (next-step forecast per sensor)
    """

    def __init__(
        self,
        edge_index_sets,
        node_num: int,
        dim: int = 64,
        input_dim: int = 15,
        out_layer_num: int = 1,
        out_layer_inter_dim: int = 256,
        topk: int = 10,
        # MTAD-GAT specific hyperparameters (with sensible defaults)
        kernel_size: int = 7,
        feat_gat_embed_dim: int | None = None,
        time_gat_embed_dim: int | None = None,
        use_gatv2: bool = True,
        gru_n_layers: int = 1,
        gru_hid_dim: int | None = None,
        forecast_n_layers: int = 1,
        forecast_hid_dim: int | None = None,
        recon_n_layers: int = 1,
        recon_hid_dim: int | None = None,
        dropout: float = 0.2,
        alpha: float = 0.2,
    ):
        super().__init__()

        # map your "dim" to GRU / MLP sizes if not provided
        if gru_hid_dim is None:
            gru_hid_dim = dim
        if forecast_hid_dim is None:
            forecast_hid_dim = dim
        if recon_hid_dim is None:
            recon_hid_dim = dim

        self.node_num = node_num
        self.window_size = input_dim

        # we ignore edge_index_sets and topk here; MTAD-GAT
        # uses fully connected graphs internally.
        self.core = MTADGATCore(
            n_features=node_num,
            window_size=input_dim,
            out_dim=node_num,
            kernel_size=kernel_size,
            feat_gat_embed_dim=feat_gat_embed_dim,
            time_gat_embed_dim=time_gat_embed_dim,
            use_gatv2=use_gatv2,
            gru_n_layers=gru_n_layers,
            gru_hid_dim=gru_hid_dim,
            forecast_n_layers=forecast_n_layers,
            forecast_hid_dim=forecast_hid_dim,
            recon_n_layers=recon_n_layers,
            recon_hid_dim=recon_hid_dim,
            dropout=dropout,
            alpha=alpha,
        )

        # optionally expose last reconstruction for debugging
        self.last_reconstruction = None

    def forward(self, data: torch.Tensor, org_edge_index=None) -> torch.Tensor:
        """
        data: [B, node_num, window_size]
        org_edge_index: unused (kept for compatibility with GDN train/test code)
        """
        if data.dim() != 3:
            raise ValueError(
                f"MTAD_GAT expected input of shape [B, N, T], got {tuple(data.shape)}"
            )

        B, N, T = data.shape
        if N != self.node_num or T != self.window_size:
            # we keep a soft check instead of failing hard
            # to make debugging easier.
            pass

        # core MTAD-GAT expects [B, T, N]
        x = data.permute(0, 2, 1)                # [B, T, N]
        preds, recons = self.core(x)             # [B, N], [B, T, N]
        self.last_reconstruction = recons        # for optional analysis

        # your train/test pipeline expects [B, node_num] forecast
        return preds
