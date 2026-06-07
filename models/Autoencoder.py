import torch
import torch.nn as nn
import torch.nn.functional as F


class Autoencoder(nn.Module):
    """
    Simple Autoencoder for multivariate time-series reconstruction.
    Compatible with your GDN pipeline:
    - Input shape:  (batch, node_num, window)
    - Output shape: (batch, node_num)
    The model reconstructs the final timestamp of each node.
    """

    def __init__(
        self,
        node_num: int,
        input_dim: int,                # slide_win
        enc_hidden_dim: int = 64,
        bottleneck_dim: int = 32,
        dec_hidden_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.node_num = node_num
        self.input_dim = input_dim

        # ---- Encoder ----
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, enc_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(enc_hidden_dim, bottleneck_dim),
            nn.ReLU(),
        )

        # ---- Decoder ----
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, dec_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(dec_hidden_dim, 1),   # reconstruct one value per node
        )

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, data, *args, **kwargs):
        """
        data shape: (batch, node_num, window)
        returns reconstruction: (batch, node_num)
        """

        batch, node_num, window = data.shape
        assert window == self.input_dim, (
            f"Autoencoder expected window={self.input_dim}, got {window}"
        )

        # Flatten nodes: (batch*node_num, window)
        x = data.reshape(batch * node_num, window)

        # encode → decode
        z = self.encoder(x)
        out = self.decoder(z)  # (batch*node_num, 1)

        # reshape back: (batch, node_num)
        out = out.view(batch, node_num)

        return out
