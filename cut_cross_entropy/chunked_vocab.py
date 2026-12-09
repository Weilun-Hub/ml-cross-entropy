# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Vocabulary-tiled CE orchestration with a CPU reference for distributed tests."""

import torch
import torch.nn.functional as F


def _cpu_project_stats(x, weight, targets, start, ignore_index, return_predictions):
    """Reference tile math; CUDA uses a fused projection/statistics Triton kernel."""
    maxima, totals, selected, predictions = [], [], [], []
    for offset in range(0, weight.shape[0], 128):
        logits = F.linear(x, weight[offset : offset + 128]).float()
        maximum, winner = logits.max(-1)
        maxima.append(maximum)
        totals.append((logits - maximum[:, None]).exp().sum(-1))
        local_target = targets - start - offset
        owns = (local_target >= 0) & (local_target < logits.shape[1]) & (targets != ignore_index)
        chosen = logits.gather(1, local_target.clamp(0, logits.shape[1] - 1)[:, None]).flatten()
        selected.append(torch.where(owns, chosen, 0))
        if return_predictions:
            predictions.append(winner + start + offset)
    return (
        torch.stack(maxima),
        torch.stack(totals),
        torch.stack(selected),
        torch.stack(predictions) if return_predictions else None,
    )


def tiled_loss(x, weight, targets, ignore_index, options, return_predictions=False):
    """Merge tile statistics and TP shards using a stable split normalizer."""
    start = options.start if options is not None else 0
    if x.is_cuda:
        from cut_cross_entropy.chunked_vocab_kernels import project_stats
    else:
        project_stats = _cpu_project_stats
    maxima, sums, chosen, predictions = project_stats(
        x, weight, targets, start, ignore_index, return_predictions
    )
    row_max = maxima.max(0).values
    if options is not None:
        torch.distributed.all_reduce(
            row_max, op=torch.distributed.ReduceOp.MAX, group=options.group
        )
    local_sum = (sums * (maxima - row_max[None, :]).exp()).sum(0)
    owns = (targets >= start) & (targets < start + weight.shape[0]) & (targets != ignore_index)
    target_shifted = torch.where(owns, chosen.sum(0) - row_max, 0)
    merged = torch.stack((local_sum, target_shifted))
    if options is not None:
        torch.distributed.all_reduce(merged, group=options.group)
    shifted_lse = merged[0].log()
    loss = torch.where(targets != ignore_index, shifted_lse - merged[1], 0)
    if predictions is not None:
        predictions.masked_fill_(maxima != row_max[None, :], torch.iinfo(torch.int64).max)
        predictions = predictions.min(0).values
        if options is not None:
            torch.distributed.all_reduce(
                predictions, op=torch.distributed.ReduceOp.MIN, group=options.group
            )
    return loss, row_max, shifted_lse, predictions


def tiled_backward(
    x,
    weight,
    targets,
    upstream,
    row_max,
    shifted_lse,
    ignore_index,
    options,
    tile_size,
    de,
    dc,
    gradient_fn,
):
    """Recompute bounded vocabulary tiles; accumulate both gradients in FP32."""
    start = options.start if options is not None else 0
    hidden_grad = torch.zeros_like(x, dtype=torch.float32) if de is not None else None
    for offset in range(0, weight.shape[0], tile_size):
        stop = min(offset + tile_size, weight.shape[0])
        shard = weight[offset:stop]
        logits = F.linear(x, shard)
        # A non-owned target is a nonnegative out-of-range class, not ignore_index.
        local_target = targets - start - offset
        local_target = torch.where(
            (local_target >= 0) & (local_target < stop - offset), local_target, stop - offset
        )
        local_target = torch.where(targets == ignore_index, -1, local_target)
        if x.is_cuda:
            from cut_cross_entropy.chunked_vocab_kernels import logit_gradient

            # Varying vocabulary tails and sparse token counts must not share the
            # dense helper's Dynamo cache (whose vocabulary dimension is static).
            dz = logit_gradient(logits, local_target, upstream, row_max, shifted_lse)
        else:
            dz = gradient_fn(logits, local_target, upstream, -1, row_max, shifted_lse)
        if hidden_grad is not None:
            if x.is_cuda:
                from cut_cross_entropy.chunked_dgrad import dgrad_fp32

                dgrad_fp32(dz, shard, hidden_grad, accumulate=True)
            else:
                hidden_grad.addmm_(dz.float(), shard.float())
        if dc is not None:
            import fused_weight_gradient_mlp_cuda

            fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(x, dz, dc[offset:stop])
        del logits, dz
    if de is not None:
        de.copy_(hidden_grad)
