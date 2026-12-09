# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused projection and row statistics; vocabulary logits never leave the CTA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _logit_gradient_kernel(
    LOGITS,
    TARGETS,
    UPSTREAM,
    MAXIMUM,
    SHIFTED_LSE,
    OUT,
    M,
    V,
    L0,
    L1,
    T0,
    U0,
    MAX0,
    LSE0,
    BLOCK: tl.constexpr,
):
    offsets = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    rows, columns = offsets // V, offsets % V
    valid = rows < M
    logits = tl.load(LOGITS + rows * L0 + columns * L1, valid, other=0).to(tl.float32)
    target = tl.load(TARGETS + rows * T0, valid, other=-1)
    scale = tl.load(UPSTREAM + rows * U0, valid, other=0).to(tl.float32)
    maximum = tl.load(MAXIMUM + rows * MAX0, valid, other=0).to(tl.float32)
    shifted_lse = tl.load(SHIFTED_LSE + rows * LSE0, valid, other=0).to(tl.float32)
    probability = tl.exp((logits - maximum) - shifted_lse)
    gradient = (probability - (target == columns).to(tl.float32)) * scale
    tl.store(OUT + offsets, tl.where(target != -1, gradient, 0.0), valid)


def logit_gradient(logits, local_targets, upstream, row_max, shifted_lse):
    """Compute a tile's dZ without Dynamo shape/view specialization or cache limits.

    -1 denotes ignored rows; a non-owned target is an out-of-range local ID.
    Vocabulary width, token count, and strides are runtime kernel arguments.
    """
    out = torch.empty(logits.shape, dtype=logits.dtype, device=logits.device)
    if logits.numel():
        _logit_gradient_kernel[(triton.cdiv(logits.numel(), 256),)](
            logits,
            local_targets,
            upstream,
            row_max,
            shifted_lse,
            out,
            *logits.shape,
            *logits.stride(),
            local_targets.stride(0),
            upstream.stride(0),
            row_max.stride(0),
            shifted_lse.stride(0),
            256,
        )
    return out


@triton.jit
def _project_stats(
    X,
    W,
    TARGET,
    MAX,
    SUM,
    SELECTED,
    PRED,
    M: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    START: tl.constexpr,
    IGNORE: tl.constexpr,
    PREDICT: tl.constexpr,
    BM: tl.constexpr,
    BV: tl.constexpr,
    BH: tl.constexpr,
):
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    vocab = (tl.program_id(1) * BV + tl.arange(0, BV)).to(tl.int64)
    hs = tl.arange(0, BH).to(tl.int64)
    accum = tl.full((BM, BV), 0, tl.float32)
    for block in range(tl.cdiv(H, BH)):
        h = block * BH + hs
        x = tl.load(
            X + rows[:, None] * X0 + h[None, :] * X1,
            (rows[:, None] < M) & (h[None, :] < H),
            other=0,
        )
        w = tl.load(
            W + vocab[None, :] * W0 + h[:, None] * W1,
            (vocab[None, :] < V) & (h[:, None] < H),
            other=0,
        )
        accum = tl.dot(x, w, accum)
    # Match the existing model-dtype projection followed by FP32 normalization.
    logits = accum.to(X.dtype.element_ty).to(tl.float32)
    logits = tl.where(vocab[None, :] < V, logits, -float("inf"))
    maximum = tl.max(logits, 1)
    total = tl.sum(tl.exp(logits - maximum[:, None]), 1)
    target = tl.load(TARGET + rows, rows < M, other=IGNORE)
    selected = tl.sum(
        tl.where(
            (vocab[None, :] + START == target[:, None])
            & (target[:, None] != IGNORE)
            & (vocab[None, :] < V),
            logits,
            0.0,
        ),
        1,
    )
    offset = tl.program_id(1).to(tl.int64) * M + rows
    tl.store(MAX + offset, maximum, rows < M)
    tl.store(SUM + offset, total, rows < M)
    tl.store(SELECTED + offset, selected, rows < M)
    if PREDICT:
        winner = tl.min(
            tl.where(logits == maximum[:, None], vocab[None, :] + START, 0x7FFFFFFFFFFFFFFF), 1
        )
        tl.store(PRED + offset, winner, rows < M)


def project_stats(x, weight, targets, start, ignore_index, return_predictions):
    """Return compact [vocabulary_tiles, tokens] statistics, never vocabulary logits."""
    tiles = triton.cdiv(weight.shape[0], 128)
    shape = (tiles, x.shape[0])
    maximum = torch.empty(shape, dtype=torch.float32, device=x.device)
    total = torch.empty_like(maximum)
    selected = torch.empty_like(maximum)
    predictions = (
        torch.empty(shape, dtype=torch.int64, device=x.device) if return_predictions else None
    )
    _project_stats[(triton.cdiv(x.shape[0], 16), tiles)](
        x,
        weight,
        targets,
        maximum,
        total,
        selected,
        predictions,
        x.shape[0],
        x.shape[1],
        weight.shape[0],
        *x.stride(),
        *weight.stride(),
        start,
        ignore_index,
        return_predictions,
        16,
        128,
        64,
    )
    return maximum, total, selected, predictions
