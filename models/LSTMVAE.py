# models/LSTMVAE.py
import torch
import torch.nn as nn


class LSTMVAE(nn.Module):
    """
    Variational LSTM Autoencoder tailored to your current pipeline.

    Input  x: [batch, node_num, slide_win]  or [batch, slide_win, node_num]
    Output y: [batch, node_num]  (one-step prediction per node)
    """

    def __init__(
        self,
        node_num: int,
        input_dim: int,          # slide_win
        hidden_dim: int = 128,
        latent_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.name = "LSTMVAE"
        self.lr = 0.001

        self.node_num = node_num
        self.window_size = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers

        # Encoder: we treat each node's window as a univariate sequence of length window_size.
        # Shape passed to encoder: [B * N, window_size, 1]
        self.encoder_lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )

        # VAE latent space
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, hidden_dim)

        # Decoder LSTM
        self.decoder_lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )

        # Predict next value (one scalar per node)
        self.output_layer = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def encode(self, x_seq: torch.Tensor):
        """
        x_seq: [B * N, window_size, 1]
        """
        _, (h_n, _) = self.encoder_lstm(x_seq)
        h_last = h_n[-1]                      # [B * N, hidden_dim]
        mu = self.fc_mu(h_last)              # [B * N, latent_dim]
        logvar = self.fc_logvar(h_last)      # [B * N, latent_dim]
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, x_seq: torch.Tensor):
        """
        z:     [B * N, latent_dim]
        x_seq: [B * N, window_size, 1] (used as decoder input / teacher forcing)

        returns next_val: [B * N, 1]
        """
        # Map z to initial hidden state
        h0 = self.fc_decode(z)               # [B * N, hidden_dim]
        h0 = h0.unsqueeze(0).repeat(self.num_layers, 1, 1)  # [L, B * N, hidden_dim]
        c0 = torch.zeros_like(h0)

        dec_out, _ = self.decoder_lstm(x_seq, (h0, c0))     # [B * N, window_size, hidden_dim]

        # Use last time step to predict next value
        last_step = dec_out[:, -1, :]        # [B * N, hidden_dim]
        next_val = self.output_layer(self.dropout(last_step))  # [B * N, 1]
        return next_val

    def forward(self, x: torch.Tensor, edge_index=None):
        """
        x: [batch, node_num, window_size]  or [batch, window_size, node_num]
        edge_index is ignored (kept only for API compatibility).

        Returns:
            out: [batch, node_num]  (matches labels shape)
        """
        B = x.size(0)

        # Make sure x is [B, node_num, window_size]
        if x.shape[1] == self.node_num and x.shape[2] == self.window_size:
            x_nodes_first = x  # [B, N, W]
        elif x.shape[1] == self.window_size and x.shape[2] == self.node_num:
            x_nodes_first = x.transpose(1, 2)  # [B, N, W]
        else:
            raise ValueError(
                f"Unexpected input shape {tuple(x.shape)}; "
                f"expected [B,{self.node_num},{self.window_size}] "
                f"or [B,{self.window_size},{self.node_num}]."
            )

        # Reshape to (B * N, W, 1) for LSTM
        x_seq = x_nodes_first.reshape(B * self.node_num, self.window_size, 1)

        # VAE steps
        mu, logvar = self.encode(x_seq)
        z = self.reparameterize(mu, logvar)
        next_val = self.decode(z, x_seq)      # [B * N, 1]

        # Back to [B, N]
        out = next_val.view(B, self.node_num)

        # Your train.py expects a single tensor for mse_loss(out, labels)
        # KL term is not included here; if you want a true VAE loss,
        # we would need to extend train.py.
        return out
