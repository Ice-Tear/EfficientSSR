"""Analytic error propagation for linear and sinusoidal scalar readouts."""

import torch
from torch.nn import functional as F


def dropout_variance(features, probability):
    """Variance of independent inverted dropout applied to fixed features."""
    if not 0 <= probability < 1:
        raise ValueError("Dropout probability must be in [0, 1).")
    return features.square() * (probability / (1 - probability))


def linear(features, weight, bias, probability):
    variance = dropout_variance(features, probability)
    return F.linear(features, weight, bias), F.linear(variance, weight.square())


def sinusoidal(features, phase_weight, phase_bias, read_weight, read_bias,
               probability, omega=30.0):
    """Return the smoothed mean and first-order variance for a sinusoidal head.

    Weights use torch.nn.Linear layout. The effective derivative holds the
    Gaussian surrogate covariance fixed and contracts with the scalar readout
    before squaring, accounting for the dropout inputs shared by the phases.
    """
    input_variance = dropout_variance(features, probability)
    phase = omega * F.linear(features, phase_weight, phase_bias)
    transform = omega * phase_weight
    phase_variance = F.linear(input_variance, transform.square())
    damping = torch.exp(-0.5 * phase_variance)
    mean = F.linear(damping * phase.sin(), read_weight, read_bias)
    effective_gradient = (damping * phase.cos() * read_weight.squeeze(0)) @ transform
    variance = (input_variance * effective_gradient.square()).sum(dim=-1, keepdim=True)
    return mean, variance
