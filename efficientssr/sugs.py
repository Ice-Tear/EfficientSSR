"""Spatial uncertainty-guided allocation under a fixed two-epoch budget."""

import numpy as np
import torch


def allocation_rates(variance, population, exposure, rho=0.9):
    """Solve the population-weighted constraint for the clipped rates."""
    active = population > 0
    variance = np.asarray(variance, dtype=np.float64)[active]
    history = exposure[active]
    fractions = population[active] / population.sum()
    peak = variance.max()
    root = np.sqrt(variance / peak + 1e-12) if peak > 0 else np.ones_like(variance)
    score = root / np.dot(fractions, root)

    
    low, high = 0.0, 1.01 * (3.0 + rho * history.max()) / score.min()
    for _ in range(60):
        level = (low + high) * 0.5
        rates = np.clip(level * score - rho * history, 1.5, 3.0)
        if np.dot(fractions, rates) < 2.0:
            low = level
        else:
            high = level
    result = np.zeros(len(population))
    result[active] = np.clip((low + high) * 0.5 * score - rho * history, 1.5, 3.0)
    if np.ptp(variance) == 0 and np.ptp(history) == 0:
        result[active] = 2.0
    return result


class SpatialSampler:
    def __init__(self, coordinates, seed, probe_batch=8192):
        bins = torch.floor((coordinates + 1) * 4).long().clamp(0, 7)
        cell_ids = bins[:, 0] * 64 + bins[:, 1] * 8 + bins[:, 2]
        self.cell_ids = cell_ids
        self.population = np.bincount(cell_ids.cpu().numpy(), minlength=512)
        self.size = len(coordinates)
        self.by_cell = np.argsort(cell_ids.cpu().numpy(), kind="stable")
        self.offset = self.population.cumsum() - self.population
        self.exposure = np.where(self.population > 0, 20.0, 0.0)
        allocation_seed, probe_seed = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(allocation_seed)
        # The asynchronous probe thread owns this stream, so it cannot affect training draws.
        probe_key = int(probe_seed.generate_state(1, dtype=np.uint64)[0])
        self.probe_rng = torch.Generator().manual_seed(probe_key)
        self.probe_batch = probe_batch
        self.variance = torch.zeros(512, device=coordinates.device)
        self.visited = torch.zeros(512, device=coordinates.device, dtype=torch.bool)
        self.refreshes = 0
        self.scorer = None

    def enable_cuda_graph(self, model, coordinates):
        from .scoring import GraphScorer

        if self.probe_batch != 8192:
            raise ValueError("CUDA-graph scoring uses eight groups of 8192 probes.")
        self.scorer = GraphScorer(model, coordinates, self.cell_ids, self.probe_rng)

    def close(self):
        if self.scorer is not None:
            self.scorer.close()

    @torch.no_grad()
    def refresh(self, model, coordinates):
        if self.scorer is not None:
            self.scorer.refresh()
            self.refreshes += 1
            return
        # Scoring uses deterministic K26 and leaves the training RNG untouched.
        training = model.training
        model.eval()
        try:
            sampled = torch.randint(self.size, (8 * self.probe_batch,), generator=self.probe_rng)
            unique, inverse = torch.unique(sampled, return_inverse=True)
            unique = unique.to(coordinates.device)
            variances = torch.cat([
                model.moments(coordinates[part])[1].flatten() for part in unique.split(self.probe_batch)
            ])
            scores = variances[inverse.to(coordinates.device)]
            cells = self.cell_ids[sampled.to(coordinates.device)]
            if not torch.isfinite(scores).all():
                raise FloatingPointError("SUGS received nonfinite variances.")
            for group, values in zip(cells.split(self.probe_batch), scores.split(self.probe_batch)):
                maxima = torch.full_like(self.variance, -torch.inf)
                maxima.scatter_reduce_(0, group, values, reduce="amax", include_self=True)
                present = maxima.isfinite()
                updated = torch.where(self.visited, 0.9 * self.variance + 0.1 * maxima, maxima)
                self.variance = torch.where(present, updated, self.variance)
                self.visited |= present
            self.refreshes += 1
        finally:
            model.train(training)

    def window(self):
        variance = self.variance.cpu().numpy() if self.scorer is None else self.scorer.scores()
        rates = allocation_rates(variance, self.population, self.exposure)
        target = self.population * rates
        quotas = np.floor(target).astype(np.int64)
        remaining = 2 * self.size - quotas.sum()
        if not 0 <= remaining <= np.count_nonzero(self.population):
            raise RuntimeError("Unexpected quota rounding residual.")
        if remaining:
            eligible = np.flatnonzero(quotas < 3 * self.population)
            scores = target[eligible] - quotas[eligible] + self.rng.uniform(0, 1e-12, len(eligible))
            chosen = eligible[np.argsort(-scores, kind="stable")[:remaining]]
            quotas[chosen] += 1

        first = quotas // 2
        odd = np.flatnonzero(quotas % 2)
        first[self.rng.choice(odd, len(odd) // 2, replace=False)] += 1
        epochs = [[], []]
        for cell in np.flatnonzero(self.population):
            start, count = self.offset[cell], self.population[cell]
            points = self.rng.permutation(self.by_cell[start:start + count])
            sequence = np.resize(points, quotas[cell])
            epochs[0].append(sequence[:first[cell]])
            epochs[1].append(sequence[first[cell]:])
        order = tuple(self.rng.permutation(np.concatenate(parts)) for parts in epochs)
        if any(len(epoch) != self.size for epoch in order):
            raise RuntimeError("The two-epoch allocation changed the supervision budget.")
        active = self.population > 0
        self.exposure[active] = 0.9 * self.exposure[active] + quotas[active] / self.population[active]
        return order
