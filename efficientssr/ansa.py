"""Adaptive neighborhood sampling and feature aggregation."""

import torch
from torch import nn

from .native import extension

# Preserve the neighbor order used by the paper's K26 implementation.
MOORE = (
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
    (1, -1, 0), (-1, 1, 0), (1, 1, 0), (-1, -1, 0),
    (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1),
    (1, 0, 1), (1, 0, -1), (-1, 0, -1), (-1, 0, 1),
    (1, -1, -1), (-1, 1, 1), (-1, -1, 1), (1, 1, -1),
    (-1, 1, -1), (1, -1, 1), (1, 1, 1), (-1, -1, -1),
)


class _Geometry(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinates, directions, radius, spacing):
        ctx.save_for_backward(coordinates, directions, radius, spacing)
        result = extension("ansa").geometry(coordinates.contiguous(), directions.contiguous(),
                                            radius.contiguous(), spacing.contiguous())
        return tuple(result)

    @staticmethod
    def backward(ctx, grad_neighbors, grad_inverse_distance):
        coordinates, directions, radius, spacing = ctx.saved_tensors
        delta, center = extension("ansa").geometry_backward(
            coordinates.contiguous(), directions.contiguous(), radius.contiguous(),
            spacing.contiguous(), grad_neighbors.contiguous(), grad_inverse_distance.contiguous(),
        )
        return (center.sum(1), (delta * spacing) * radius,
                ((delta * spacing) * directions).sum((1, 2), keepdim=True),
                (delta * (directions * radius)).sum((0, 1)))


class _Weighted(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, mask, weight):
        ctx.save_for_backward(features, mask, weight)
        return extension("ansa").weighted(features.contiguous(), mask.contiguous(), weight.contiguous())

    @staticmethod
    def backward(ctx, gradient):
        features, mask, weight = ctx.saved_tensors
        grad_features = grad_mask = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_features = extension("ansa").weighted_backward(
                gradient, features.contiguous(), mask.contiguous(), weight.contiguous(),
            )
        if any(ctx.needs_input_grad[1:]):
            encoded = features.reshape(*weight.shape, -1).float()
            if ctx.needs_input_grad[1]:
                grad_mask = (gradient * weight[..., None] * encoded).sum((0, 1))
            if ctx.needs_input_grad[2]:
                grad_weight = (gradient * encoded * mask).sum(-1)
        return grad_features, grad_mask, grad_weight


class ANSA(nn.Module):
    def __init__(self, shape_zyx, scale, fused=False):
        super().__init__()
        spacing = torch.tensor([2.0 * scale / size for size in reversed(shape_zyx)])
        self.register_buffer("spacing", spacing, persistent=False)
        self.register_buffer("offsets", 0.5 * torch.tensor(MOORE) * spacing, persistent=False)
        self.fused = fused

    def forward(self, coordinates, encode, mask):
        """Aggregate neighbors using an encoder that accepts coordinates in [0, 1]."""
        if not self.training:
            if self.fused:
                ops = extension("fusion")
                neighbors = ops.neighbors(coordinates.contiguous(), self.offsets.contiguous())
                features = encode(neighbors)
                weighted = ops.weighted(features.contiguous(), mask.contiguous())
                return weighted.reshape(len(coordinates), 26, -1).sum(dim=1)
            neighbors = (coordinates[:, None] + self.offsets).clamp(-1, 1)
            features = encode(0.5 * (neighbors.reshape(-1, 3) + 1)) * mask
            return (features.reshape(len(coordinates), 26, -1) * (1.0 / 26)).sum(dim=1)

        options = dict(device=coordinates.device, dtype=coordinates.dtype)
        radius = torch.rand(len(coordinates), 1, 1, **options)
        directions = torch.randn(len(coordinates), 20, 3, **options)
        if self.fused:
            neighbors, inverse_distance = _Geometry.apply(coordinates, directions, radius, self.spacing)
        else:
            delta = directions * radius * self.spacing
            neighbors = (coordinates[:, None] + delta).clamp(-1, 1)
            inverse_distance = 1.0 / (delta.square().sum(dim=-1).sqrt() + 1e-15)
        weight = inverse_distance / inverse_distance.sum(dim=1, keepdim=True)
        points = neighbors.reshape(-1, 3)
        if not self.fused:
            points = 0.5 * (points + 1)
        features = encode(points)
        if self.fused:
            return _Weighted.apply(features, mask, weight).sum(dim=1)
        return ((features * mask).reshape(len(coordinates), 20, -1) * weight[..., None]).sum(dim=1)
