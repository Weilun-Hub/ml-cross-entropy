# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Model-dtype tensor-core inputs with FP32 hidden-gradient accumulation/output."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dgrad_kernel(
    DZ,
    W,
    OUT,
    M: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,
    DZ0: tl.constexpr,
    DZ1: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BV: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    cols = (tl.program_id(1) * BH + tl.arange(0, BH)).to(tl.int64)
    vocab = tl.arange(0, BV).to(tl.int64)
    accum = tl.full((BM, BH), 0, tl.float32)
    for block in range(tl.cdiv(V, BV)):
        k = block * BV + vocab
        dz = tl.load(
            DZ + rows[:, None] * DZ0 + k[None, :] * DZ1,
            (rows[:, None] < M) & (k[None, :] < V),
            other=0,
        )
        w = tl.load(
            W + k[:, None] * W0 + cols[None, :] * W1,
            (k[:, None] < V) & (cols[None, :] < H),
            other=0,
        )
        accum = tl.dot(dz, w, accum)
    if ACCUMULATE:
        accum += tl.load(
            OUT + rows[:, None] * O0 + cols[None, :] * O1,
            (rows[:, None] < M) & (cols[None, :] < H),
            other=0,
        )
    tl.store(
        OUT + rows[:, None] * O0 + cols[None, :] * O1,
        accum,
        (rows[:, None] < M) & (cols[None, :] < H),
    )


def dgrad_fp32(
    dz: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, *, accumulate: bool = False
) -> None:
    """Write dz @ weight directly to FP32 without a model-dtype intermediate."""
    if dz.shape[0] == 0:
        return
    _dgrad_kernel[(triton.cdiv(dz.shape[0], 32), triton.cdiv(weight.shape[1], 64))](
        dz,
        weight,
        out,
        dz.shape[0],
        weight.shape[1],
        weight.shape[0],
        *dz.stride(),
        *weight.stride(),
        *out.stride(),
        32,
        64,
        32,
        accumulate,
    )
