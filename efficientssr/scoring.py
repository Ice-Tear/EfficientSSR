"""CUDA-graph scoring for the paper's SUGS probe and uncertainty grid."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .native import extension


class GraphScorer:
    probe_count = 65536
    pack_size = 32768

    def __init__(self, model, coordinates, cell_ids, probe_rng):
        self.model = model
        self.coordinates = coordinates
        self.cell_ids = cell_ids
        self.probe_rng = probe_rng
        self.dense = len(coordinates) <= self.pack_size
        self.ops = extension("score")
        self.neighbors = extension("fusion").neighbors if model.ansa is not None else None
        device = coordinates.device
        self.probes = torch.empty(self.probe_count, dtype=torch.long, device=device)
        self.host = [torch.empty_like(self.probes, device="cpu", pin_memory=True) for _ in range(2)]
        self.transferred = [torch.cuda.Event() for _ in self.host]
        self.table = torch.full((512,), -1.0, device=device)
        self.bins = torch.empty((8, 512), device=device)
        self.invalid = torch.zeros(1, dtype=torch.int32, device=device)
        self.table_cpu = torch.empty_like(self.table, device="cpu", pin_memory=True)
        self.invalid_cpu = torch.empty_like(self.invalid, device="cpu", pin_memory=True)
        self.count = 0
        self._capture()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.next_probes = self.pool.submit(self._sample, 0, False)

    @torch.no_grad()
    def _capture(self):
        # Calibration does not consume the sampler RNG or the training RNGs.
        device = self.coordinates.device
        self.probes.copy_(torch.arange(self.probe_count, device=device) % len(self.coordinates))
        self.fixed_neighbors = None
        if self.dense and self.neighbors is not None:
            self.fixed_neighbors = self.neighbors(self.coordinates, self.model.ansa.offsets)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._compute()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="relaxed"):
            self._compute()
        self.table.fill_(-1)
        self.invalid.zero_()

    def _compute(self):
        model = self.model
        xyz = self.coordinates if self.dense else self.coordinates.index_select(0, self.probes)
        scores = torch.empty(len(xyz), device=xyz.device)
        weight = model.readout.weight
        ratio = model.dropout / (1 - model.dropout)
        for start in range(0, len(xyz), self.pack_size):
            points = xyz[start:start + self.pack_size]
            if self.neighbors is None:
                inputs = torch.cat((points, model._encode(points) * model.mask), dim=-1)
            else:
                neighbors = self.fixed_neighbors
                if neighbors is None:
                    neighbors = self.neighbors(points, model.ansa.offsets)
                inputs = self.ops.pack_k26(model.encoding(neighbors), model.mask, points)
            self.ops.ep32(model.decoder(inputs), weight, scores[start:start + len(points)], ratio)
        self.bins.fill_(-1)
        self.ops.reduce_grid(scores, self.probes, self.cell_ids, self.bins,
                             self.table, self.invalid, self.dense)

    def _sample(self, buffer, reused):
        if reused:
            self.transferred[buffer].synchronize()
        torch.randint(len(self.coordinates), (self.probe_count,), generator=self.probe_rng,
                      out=self.host[buffer])

    def refresh(self):
        buffer = self.count % 2
        self.next_probes.result()
        self.probes.copy_(self.host[buffer], non_blocking=True)
        self.transferred[buffer].record()
        self.graph.replay()
        self.count += 1
        self.next_probes = self.pool.submit(self._sample, 1 - buffer, self.count >= 2)

    def scores(self):
        self.table_cpu.copy_(self.table, non_blocking=True)
        self.invalid_cpu.copy_(self.invalid, non_blocking=True)
        torch.cuda.current_stream(self.coordinates.device).synchronize()
        if self.invalid_cpu[0]:
            raise FloatingPointError("SUGS received a nonfinite or negative variance.")
        return np.maximum(self.table_cpu.numpy(), 0)

    def close(self):
        self.pool.shutdown(wait=True)
        # Keep the graph and pinned buffers alive until their transfers have completed.
        torch.cuda.current_stream(self.coordinates.device).synchronize()
