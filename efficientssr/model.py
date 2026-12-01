"""The paper's eight-level NGP field with a dropout-regularized scalar readout."""

import torch
from torch import nn
from torch.nn import functional as F

from . import ep
from .ansa import ANSA


class EfficientSSR(nn.Module):
    def __init__(self, shape_zyx, scale=4, dropout=0.3, use_ansa=True, fused=False):
        super().__init__()
        import tinycudann as tcnn

        if not 0 <= dropout < 1:
            raise ValueError("Dropout probability must be in [0, 1).")
        self.encoding = tcnn.Encoding(3, dict(
            otype="HashGrid", n_levels=8, n_features_per_level=2, log2_hashmap_size=16,
            base_resolution=8, per_level_scale=1.8114473285278132,
        ))
        self.decoder = tcnn.Network(19, 32, dict(
            otype="FullyFusedMLP", activation="ReLU", output_activation="None",
            n_neurons=64, n_hidden_layers=1,
        ))
        self.readout = nn.Linear(32, 1)
        with torch.no_grad():
            self.readout.weight.uniform_(-1 / 32, 1 / 32)
        self.register_buffer("mask", torch.ones(16))
        self.ansa = ANSA(shape_zyx, scale, fused=fused) if use_ansa else None
        self.dropout = dropout
        self.set_epoch(0)

    def set_epoch(self, index):
        self.mask.zero_()
        self.mask[:2 * min(2 + index // 3, 8)] = 1

    def _encode(self, coordinates):
        return self.encoding(0.5 * (coordinates + 1))

    def features(self, coordinates):
        if self.ansa is None:
            grid = self._encode(coordinates) * self.mask
        else:
            grid = self.ansa(coordinates, self.encoding, self.mask)
        return self.decoder(torch.cat((coordinates, grid), dim=-1)).float().relu()

    def forward(self, coordinates):
        features = self.features(coordinates)
        features = F.dropout(features, p=self.dropout, training=self.training)
        return self.readout(features)

    def moments(self, coordinates):
        features = self.features(coordinates)
        return ep.linear(features, self.readout.weight, self.readout.bias, self.dropout)
