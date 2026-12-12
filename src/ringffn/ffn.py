from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def ring_window_indices(d_in: int, d_out: int, n: int, step: int) -> torch.Tensor:
    if not 1 <= n <= d_in:
        raise ValueError(f"n must be in [1, d_in], got n={n}, d_in={d_in}")
    if step < 1:
        raise ValueError("step must be positive")
    position = torch.arange(d_out, dtype=torch.long) * d_in // d_out
    start = position // step * step
    return (start[:, None] + torch.arange(n, dtype=torch.long)) % d_in


def _grouped_ring_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    starts: torch.Tensor,
    n: int,
    target_elements: int = 32_000_000,
) -> torch.Tensor:
    """Apply compact row-wise local projections without materializing a dense mask."""
    batch, time, d_in = x.shape
    d_out = weight.shape[0]
    if starts.numel() != d_out:
        raise ValueError("starts length must equal output width")

    unique_starts, counts = torch.unique_consecutive(starts, return_counts=True)
    groups = unique_starts.numel()

    if groups <= 64:
        outputs = []
        offset = 0
        for start, count in zip(unique_starts.tolist(), counts.tolist()):
            cols = (start + torch.arange(n, device=x.device)) % d_in
            x_window = x.index_select(-1, cols)
            rows = weight[offset : offset + count]
            outputs.append(F.linear(x_window, rows))
            offset += count
        return torch.cat(outputs, dim=-1)

    if bool(torch.all(counts == counts[0])):
        rows_per_group = int(counts[0])
        grouped_weight = weight.reshape(groups, rows_per_group, n)
        cols = (
            unique_starts[:, None] + torch.arange(n, device=x.device)
        ) % d_in
        per_group = max(1, target_elements // max(1, batch * time * n))
        chunk_size = max(1, min(groups, per_group))
        outputs = []
        for first in range(0, groups, chunk_size):
            last = min(first + chunk_size, groups)
            group_cols = cols[first:last].reshape(-1)
            x_window = x.index_select(-1, group_cols)
            x_window = x_window.reshape(batch, time, last - first, n)
            x_window = x_window.permute(2, 0, 1, 3).reshape(
                last - first, batch * time, n
            )
            w = grouped_weight[first:last].transpose(1, 2)
            y = torch.bmm(x_window, w)
            y = y.reshape(last - first, batch, time, rows_per_group)
            y = y.permute(1, 2, 0, 3).reshape(
                batch, time, (last - first) * rows_per_group
            )
            outputs.append(y)
        return torch.cat(outputs, dim=-1)

    # Irregular graphs: chunk output rows and gather only their live windows.
    row_chunk = max(1, min(128, target_elements // max(1, batch * time * n)))
    outputs = []
    for first in range(0, d_out, row_chunk):
        last = min(first + row_chunk, d_out)
        idx = (
            starts[first:last, None]
            + torch.arange(n, device=x.device)
        ) % d_in
        flat_idx = idx.reshape(-1)
        x_window = x.index_select(-1, flat_idx).reshape(
            batch, time, last - first, n
        )
        outputs.append(torch.einsum("btrn,rn->btr", x_window, weight[first:last]))
    return torch.cat(outputs, dim=-1)


def _sparse_ring_linear(
    x: torch.Tensor, weight: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """COO sparse projection used by the row-wise graph on MPS."""
    d_out, n = weight.shape
    rows = torch.arange(d_out, device=x.device)[:, None].expand_as(indices)
    sparse_indices = torch.stack((rows.reshape(-1), indices.reshape(-1)))
    compute_dtype = (
        torch.bfloat16
        if torch.is_autocast_enabled(x.device.type)
        else x.dtype
    )
    x_compute = x.to(compute_dtype)
    weight_compute = weight.to(compute_dtype)
    with torch.autocast(device_type=x.device.type, enabled=False):
        sparse_weight = torch.sparse_coo_tensor(
            sparse_indices,
            weight_compute.reshape(-1),
            (d_out, x.shape[-1]),
            device=x.device,
        )
        flat = torch.sparse.mm(
            sparse_weight, x_compute.reshape(-1, x.shape[-1]).T
        )
    return flat.T.reshape(*x.shape[:-1], d_out)


class DenseSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class RingSwiGLU(nn.Module):
    """Compact SwiGLU with fixed local windows along hidden-channel rings."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        window: int,
        step: int,
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.window = window
        self.step = step
        self.gate_weight = nn.Parameter(torch.empty(d_ff, window))
        self.up_weight = nn.Parameter(torch.empty(d_ff, window))
        self.down_weight = nn.Parameter(torch.empty(d_model, window))
        if bias:
            raise NotImplementedError("RingFFN parameter accounting assumes no bias")
        gate_idx = ring_window_indices(d_model, d_ff, window, step)
        down_idx = ring_window_indices(d_ff, d_model, window, step)
        self.register_buffer("gate_idx", gate_idx, persistent=True)
        self.register_buffer("down_idx", down_idx, persistent=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in (self.gate_weight, self.up_weight, self.down_weight):
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))

    @property
    def gate_starts(self) -> torch.Tensor:
        return self.gate_idx[:, 0]

    @property
    def down_starts(self) -> torch.Tensor:
        return self.down_idx[:, 0]

    def _linear(self, x: torch.Tensor, weight: torch.Tensor, indices: torch.Tensor):
        if self.step == 1 and x.device.type == "mps":
            return _sparse_ring_linear(x, weight, indices)
        return _grouped_ring_linear(x, weight, indices[:, 0], self.window)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x.unsqueeze(0)
        gate = self._linear(x, self.gate_weight, self.gate_idx)
        up = self._linear(x, self.up_weight, self.gate_idx)
        hidden = F.silu(gate) * up
        output = self._linear(hidden, self.down_weight, self.down_idx)
        return output.squeeze(0) if squeeze_batch else output

    def num_parameters(self) -> int:
        return self.window * (2 * self.d_ff + self.d_model)


class RandomRingSwiGLU(RingSwiGLU):
    """Degree-preserving random starts, with Gate/Up sharing each row's graph."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        window: int,
        seed: int,
        bias: bool = False,
    ):
        super().__init__(d_model, d_ff, window, step=1, bias=bias)
        generator = torch.Generator().manual_seed(seed)
        gate_starts = self.gate_starts[torch.randperm(d_ff, generator=generator)]
        down_starts = self.down_starts[torch.randperm(d_model, generator=generator)]
        offsets = torch.arange(window)
        self.gate_idx = (gate_starts[:, None] + offsets) % d_model
        self.down_idx = (down_starts[:, None] + offsets) % d_ff


class LowRankSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, rank: int, bias: bool = False):
        super().__init__()
        if bias:
            raise NotImplementedError("Low-rank baseline assumes no bias")
        self.gate_in = nn.Linear(d_model, rank, bias=False)
        self.gate_out = nn.Linear(rank, d_ff, bias=False)
        self.up_in = nn.Linear(d_model, rank, bias=False)
        self.up_out = nn.Linear(rank, d_ff, bias=False)
        self.down_in = nn.Linear(d_ff, rank, bias=False)
        self.down_out = nn.Linear(rank, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_out(self.gate_in(x))
        up = self.up_out(self.up_in(x))
        return self.down_out(self.down_in(F.silu(gate) * up))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass(frozen=True)
class FFNSpec:
    kind: str
    d_ff: int
    window: int = 384
    step: int = 192
    rank: int = 232
    seed: int = 0


def build_ffn(d_model: int, spec: FFNSpec) -> nn.Module:
    if spec.kind == "dense":
        return DenseSwiGLU(d_model, spec.d_ff)
    if spec.kind == "ring_row":
        return RingSwiGLU(d_model, spec.d_ff, spec.window, step=1)
    if spec.kind == "ring_block":
        return RingSwiGLU(d_model, spec.d_ff, spec.window, spec.step)
    if spec.kind == "random_ring":
        return RandomRingSwiGLU(d_model, spec.d_ff, spec.window, spec.seed)
    if spec.kind == "low_rank":
        return LowRankSwiGLU(d_model, spec.d_ff, spec.rank)
    raise ValueError(f"unknown FFN kind: {spec.kind}")
