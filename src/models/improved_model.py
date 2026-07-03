from __future__ import annotations

import torch
from torch import nn

from .transformer_model import SinusoidalPositionalEncoding


class CNNTransformerForecaster(nn.Module):
    """Local temporal convolution plus Transformer encoder.

    The convolution branch captures short-term power usage motifs, while the
    Transformer branch models longer dependencies over the 90-day input window.
    """

    def __init__(
        self,
        input_dim: int,
        horizon: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
        conv_kernel: int = 5,
    ) -> None:
        super().__init__()
        padding = conv_kernel // 2
        self.input_proj = nn.Linear(input_dim, d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=padding),
            nn.GELU(),
            nn.BatchNorm1d(d_model),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=padding),
            nn.GELU(),
            nn.BatchNorm1d(d_model),
        )
        self.position = SinusoidalPositionalEncoding(d_model=d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.input_proj(x)
        conv_in = z.transpose(1, 2)
        local = self.conv(conv_in).transpose(1, 2)
        fused = z + local
        encoded = self.encoder(self.position(fused))
        mean_pool = encoded.mean(dim=1)
        max_pool = encoded.max(dim=1).values
        gate = self.gate(torch.cat([mean_pool, max_pool], dim=-1))
        pooled = gate * mean_pool + (1.0 - gate) * max_pool
        return self.head(pooled)
