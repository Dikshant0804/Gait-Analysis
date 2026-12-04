"""Bidirectional LSTM with temporal attention for Parkinson's vs. control gait classification."""
from __future__ import annotations

import torch
from torch import nn

from . import config


class GaitLSTM(nn.Module):
    """Input: (batch, time, 18 force channels) -> output: logit of P(Parkinson's).

    Architecture
        stacked (bi)LSTM  ->  attention pooling over time  ->  MLP head
    The attention layer learns which moments of the gait cycle (e.g. heel strike,
    push-off) are most informative and averages the LSTM states with those weights.
    """

    def __init__(
        self,
        n_features: int = config.N_CHANNELS,
        hidden: int = config.HIDDEN_SIZE,
        layers: int = config.NUM_LAYERS,
        dropout: float = config.DROPOUT,
        bidirectional: bool = config.BIDIRECTIONAL,
    ):
        super().__init__()
        self.hparams = dict(n_features=n_features, hidden=hidden, layers=layers,
                            dropout=dropout, bidirectional=bidirectional)
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.attention = nn.Sequential(nn.Linear(out_dim, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        seq, _ = self.lstm(x)                                  # (B, T, H)
        weights = torch.softmax(self.attention(seq).squeeze(-1), dim=1)   # (B, T)
        context = torch.sum(seq * weights.unsqueeze(-1), dim=1)          # (B, H)
        logits = self.head(context).squeeze(-1)                # (B,)
        return (logits, weights) if return_attention else logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
