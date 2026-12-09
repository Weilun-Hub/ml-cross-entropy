# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unfiltered token-chunked CE using cuBLAS and FP32 APEX weight gradients."""

import os

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

FP32_DGRAD_SUPPORTED = True
VOCAB_TILING_SUPPORTED = True


def _dgrad_fp32_enabled():
    value = os.environ.get("CCE_DGRAD_FP32", "0")
    if value not in ("0", "1"):
        raise ValueError("CCE_DGRAD_FP32 must be 0 or 1")
    return value == "1"


def _vocab_tile_size():
    size = int(os.environ.get("CCE_VOCAB_TILE_SIZE", "0"))
    if size not in (0, 128, 256, 512, 1024, 2048, 4096):
        raise ValueError("CCE_VOCAB_TILE_SIZE must be 0,128,256,512,1024,2048,4096")
    return size


def validate_chunked_runtime(require_weight_grad=True):
    """Validate the optional APEX dependency and bounded workspace setting."""
    _dgrad_fp32_enabled()
    _vocab_tile_size()
    chunk_size = int(os.environ.get("CCE_CHUNK_SIZE", "1024"))
    if chunk_size not in (256, 512, 1024, 2048, 4096, 8192, 16384):
        raise ValueError("CCE_CHUNK_SIZE must be one of 256,512,1024,2048,4096,8192,16384")
    if os.environ.get("CCE_SAVE_LOGSUMEXP", "0") not in ("0", "1"):
        raise ValueError("CCE_SAVE_LOGSUMEXP must be 0 or 1")
    if require_weight_grad:
        import fused_weight_gradient_mlp_cuda

        if not hasattr(fused_weight_gradient_mlp_cuda, "wgrad_gemm_accum_fp32"):
            raise RuntimeError("torch_chunked_exact requires APEX FP32 wgrad accumulation")
    return chunk_size


@torch.compile(fullgraph=True, dynamic=True)
def _loss(logits, targets, ignore_index):
    # Packed token counts vary; vocabulary width is fixed for a model and
    # specializing it lets Inductor select an efficient reduction schedule.
    torch._dynamo.mark_static(logits, 1)
    return F.cross_entropy(logits.float(), targets, ignore_index=ignore_index, reduction="none")


@torch.compile(fullgraph=True, dynamic=True)
def _loss_and_normalizer(logits, targets, ignore_index):
    torch._dynamo.mark_static(logits, 1)
    values = logits.float()
    row_max = values.amax(-1)
    shifted = values - row_max[:, None]
    log_sum_exp = shifted.exp().sum(-1).log()
    safe_targets = torch.where(targets == ignore_index, 0, targets)
    selected = shifted.gather(1, safe_targets[:, None]).squeeze(1)
    loss = torch.where(targets != ignore_index, log_sum_exp - selected, 0)
    return loss, row_max, log_sum_exp


@torch.compile(fullgraph=True, dynamic=True)
def _logit_gradient(logits, targets, upstream, ignore_index):
    torch._dynamo.mark_static(logits, 1)
    probabilities = logits.float().softmax(-1)
    columns = torch.arange(logits.shape[-1], device=logits.device)
    gradient = probabilities - (targets[:, None] == columns[None, :]).to(probabilities.dtype)
    gradient = gradient * upstream[:, None]
    return torch.where(targets[:, None] != ignore_index, gradient, 0).to(logits.dtype)


@torch.compile(fullgraph=True, dynamic=True)
def _logit_gradient_from_normalizer(logits, targets, upstream, ignore_index, row_max, log_sum_exp):
    torch._dynamo.mark_static(logits, 1)
    probabilities = ((logits.float() - row_max[:, None]) - log_sum_exp[:, None]).exp()
    columns = torch.arange(logits.shape[-1], device=logits.device)
    target_mask = (targets[:, None] == columns[None, :]).to(probabilities.dtype)
    gradient = (probabilities - target_mask) * upstream[:, None]
    return torch.where(targets[:, None] != ignore_index, gradient, 0).to(logits.dtype)


def _vocab_parallel_loss(logits, targets, ignore_index, options, return_predictions=False):
    """Normalize across vocabulary shards without gathering vocabulary logits.

    Keep the global maximum separate from log(sum(exp(logit - max))) to preserve
    accuracy even when all logits have a large common offset.
    """
    values = logits.float()
    local_max, local_argmax = values.max(-1)
    row_max = local_max.clone()
    torch.distributed.all_reduce(row_max, op=torch.distributed.ReduceOp.MAX, group=options.group)
    shifted = values - row_max[:, None]
    owns_target = (targets >= options.start) & (targets < options.stop)
    selected = shifted.gather(
        1, (targets - options.start).clamp(0, logits.shape[1] - 1)[:, None]
    ).squeeze(1)
    selected = torch.where(owns_target & (targets != ignore_index), selected, 0)
    totals = torch.stack((shifted.exp().sum(-1), selected))
    torch.distributed.all_reduce(totals, group=options.group)
    log_sum_exp = totals[0].log()
    loss = torch.where(targets != ignore_index, log_sum_exp - totals[1], 0)
    predictions = None
    if return_predictions:
        predictions = local_argmax + options.start
        predictions.masked_fill_(local_max != row_max, torch.iinfo(torch.int64).max)
        torch.distributed.all_reduce(
            predictions, op=torch.distributed.ReduceOp.MIN, group=options.group
        )
    return loss, row_max, log_sum_exp, predictions


def _local_targets(targets, ignore_index, options):
    """Use separate sentinels for ignored tokens and targets on another shard."""
    local = torch.where(
        (targets >= options.start) & (targets < options.stop),
        targets - options.start,
        options.stop - options.start,
    )
    # Do not reuse a positive global ignore_index as a local vocabulary ID.
    return torch.where(targets == ignore_index, -1, local)


class _ChunkedExact(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        e,
        c,
        targets,
        buffer,
        chunk_size,
        ignore_index,
        return_predictions,
        save_logsumexp,
        vocab_parallel_options,
    ):
        ctx.input_dtype = e.dtype
        ctx.dgrad_fp32 = _dgrad_fp32_enabled()
        ctx.vocab_tile_size = _vocab_tile_size()
        # SP may supply an FP32 autograd carrier; forward values stay in model dtype.
        e = e.to(c.dtype)
        ctx.vocab_parallel_options = vocab_parallel_options
        ctx.buffer = buffer
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        result = torch.empty(targets.shape, dtype=torch.float32, device=e.device)
        predictions = torch.empty_like(targets) if return_predictions else None
        # Keep the maximum separate from shifted log-sum-exp: adding them in
        # FP32 can erase the normalizer for logits with a large common offset.
        normalizer = (
            torch.empty((2, e.shape[0]), dtype=torch.float32, device=e.device)
            if save_logsumexp
            else None
        )
        with torch.cuda.device(e.device), torch.autocast(device_type="cuda", enabled=False):
            for start in range(0, e.shape[0], chunk_size):
                stop = min(start + chunk_size, e.shape[0])
                if ctx.vocab_tile_size:
                    from cut_cross_entropy.chunked_vocab import tiled_loss

                    loss, row_max, log_sum_exp, prediction = tiled_loss(
                        e[start:stop],
                        c,
                        targets[start:stop],
                        ignore_index,
                        vocab_parallel_options,
                        return_predictions,
                    )
                    result[start:stop] = loss
                    if normalizer is not None:
                        normalizer[0, start:stop] = row_max
                        normalizer[1, start:stop] = log_sum_exp
                    if predictions is not None:
                        predictions[start:stop] = prediction
                    del loss, row_max, log_sum_exp, prediction
                    continue
                logits = F.linear(e[start:stop], c)
                if vocab_parallel_options is not None:
                    loss, row_max, log_sum_exp, prediction = _vocab_parallel_loss(
                        logits,
                        targets[start:stop],
                        ignore_index,
                        vocab_parallel_options,
                        return_predictions,
                    )
                    result[start:stop] = loss
                    if normalizer is not None:
                        normalizer[0, start:stop] = row_max
                        normalizer[1, start:stop] = log_sum_exp
                    if predictions is not None:
                        predictions[start:stop] = prediction
                    del loss, row_max, log_sum_exp, prediction
                elif normalizer is None:
                    result[start:stop] = _loss(logits, targets[start:stop], ignore_index)
                else:
                    loss, row_max, log_sum_exp = _loss_and_normalizer(
                        logits, targets[start:stop], ignore_index
                    )
                    result[start:stop] = loss
                    normalizer[0, start:stop] = row_max
                    normalizer[1, start:stop] = log_sum_exp
                    del loss, row_max, log_sum_exp
                if predictions is not None and vocab_parallel_options is None:
                    predictions[start:stop] = logits.argmax(-1)
                del logits
        ctx.save_for_backward(e, c, targets, normalizer)
        if predictions is not None:
            ctx.mark_non_differentiable(predictions)
        return result, predictions

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream, _prediction_grad):
        e, c, targets, normalizer = ctx.saved_tensors
        upstream = upstream.reshape(-1).contiguous()
        de = (
            torch.empty_like(e, dtype=torch.float32 if ctx.dgrad_fp32 else e.dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        dc = None
        if ctx.needs_input_grad[1]:
            import fused_weight_gradient_mlp_cuda

            # Round into a BF16 sink once per head backward, not once per token
            # chunk. FP32 sinks can still be accumulated into directly.
            dc = (
                ctx.buffer
                if ctx.buffer is not None and ctx.buffer.dtype == torch.float32
                else torch.zeros_like(c, dtype=torch.float32)
            )
        with torch.cuda.device(e.device), torch.autocast(device_type="cuda", enabled=False):
            for start in range(0, e.shape[0], ctx.chunk_size):
                stop = min(start + ctx.chunk_size, e.shape[0])
                x = e[start:stop]
                if ctx.vocab_tile_size:
                    from cut_cross_entropy.chunked_vocab import tiled_backward, tiled_loss

                    if normalizer is None:
                        _, row_max, log_sum_exp, _ = tiled_loss(
                            x, c, targets[start:stop], ctx.ignore_index, ctx.vocab_parallel_options
                        )
                    else:
                        row_max = normalizer[0, start:stop].clone()
                        log_sum_exp = normalizer[1, start:stop].clone()
                    tiled_backward(
                        x,
                        c,
                        targets[start:stop],
                        upstream[start:stop],
                        row_max,
                        log_sum_exp,
                        ctx.ignore_index,
                        ctx.vocab_parallel_options,
                        ctx.vocab_tile_size,
                        de[start:stop] if de is not None else None,
                        dc,
                        _logit_gradient_from_normalizer,
                    )
                    del row_max, log_sum_exp
                    continue
                logits = F.linear(x, c)
                if ctx.vocab_parallel_options is not None:
                    options = ctx.vocab_parallel_options
                    if normalizer is None:
                        _, row_max, log_sum_exp, _ = _vocab_parallel_loss(
                            logits, targets[start:stop], ctx.ignore_index, options
                        )
                    else:
                        row_max = normalizer[0, start:stop].clone()
                        log_sum_exp = normalizer[1, start:stop].clone()
                    dz = _logit_gradient_from_normalizer(
                        logits,
                        _local_targets(targets[start:stop], ctx.ignore_index, options),
                        upstream[start:stop].detach(),
                        -1,
                        row_max,
                        log_sum_exp,
                    )
                    del row_max, log_sum_exp
                elif normalizer is None:
                    dz = _logit_gradient(
                        logits, targets[start:stop], upstream[start:stop], ctx.ignore_index
                    )
                else:
                    # Do not specialize the compiled pointwise kernel on the
                    # saved buffer's base shape or slice storage offsets. These
                    # tiny independent vectors also avoid alias/view guards
                    # changing between full chunks, tails, and packed batches.
                    dz = _logit_gradient_from_normalizer(
                        logits,
                        targets[start:stop].detach(),
                        upstream[start:stop].detach(),
                        ctx.ignore_index,
                        normalizer[0, start:stop].clone(),
                        normalizer[1, start:stop].clone(),
                    )
                if de is not None:
                    if ctx.dgrad_fp32:
                        if dz.is_cuda:
                            from cut_cross_entropy.chunked_dgrad import dgrad_fp32

                            dgrad_fp32(dz, c, de[start:stop])
                        else:
                            torch.mm(dz.float(), c.float(), out=de[start:stop])
                    else:
                        torch.mm(dz, c, out=de[start:stop])
                if dc is not None:
                    fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(x, dz, dc)
                del logits, dz
        options = ctx.vocab_parallel_options
        if de is not None and de.numel() and options is not None and options.reduce_e_grad:
            # SP callers disable this: their gather backward performs reduce-scatter.
            reduced_de = de.float()
            torch.distributed.all_reduce(reduced_de, group=options.group)
            de = reduced_de
        if de is not None:
            de = de.to(ctx.input_dtype)
        if dc is not None:
            if ctx.buffer is not None and dc is not ctx.buffer:
                ctx.buffer.add_(dc)
            dc = torch.zeros_like(c) if ctx.buffer is not None else dc.to(c.dtype)
        return de, dc, None, None, None, None, None, None, None


def chunked_linear_cross_entropy(
    e,
    c,
    targets,
    ignore_index=-100,
    c_grad_buffer=None,
    *,
    return_predictions=False,
    vocab_parallel_options=None,
    loss_mask=None,
):
    """Return unfiltered per-token CE, retaining only inputs for backward.

    Recompute BF16/FP16 logits per token chunk in backward. APEX accumulates
    classifier gradients in FP32. A BF16 buffer receives the completed FP32
    gradient once per backward; FP32 buffers are accumulated into directly.
    The caller owns initialization/clearing of a supplied buffer. This backend
    supports first-order gradients only.

    CCE_VOCAB_TILE_SIZE=128/256/512/1024/2048/4096 enables fused vocabulary-tiled
    forward projection/normalization and bounds backward logits to that many
    vocabulary columns per token chunk. Default 0 retains the cuBLAS full-shard
    path. Forward uses 128-column tiles and stores only per-tile row statistics;
    backward accumulates vocabulary-tile contributions in FP32 before casting.

    CCE_DGRAD_FP32=1 accumulates hidden gradients in FP32, including TP reduction,
    before casting to the input dtype. The default 0 retains model-dtype storage.
    SP adapters may pass FP32 hidden carriers (holding BF16/FP16 values) so the
    gradient remains FP32 until their reduce-scatter. Forward math uses c.dtype.

    With loss_mask supplied, only nonzero-mask, non-ignored rows are projected.
    Loss weighting remains with the caller; skipped losses/gradients are zero and
    skipped prediction IDs are -1. Masks must describe the same gathered tokens
    on every rank of a vocabulary-parallel group.

    With return_predictions=True, also return detached int64 argmax IDs with
    targets' shape, computed from the same logits before discarding each chunk.
    Without loss_mask, predictions include ignored tokens; metric masking belongs
    to the caller.
    With vocab_parallel_options, classifier rows are a vocabulary shard and
    predictions are global IDs (ties choose the lowest ID). Normalization and
    optional embedding-gradient reduction use the supplied group. SP callers
    must set reduce_e_grad=False when their gather backward reduce-scatters.
    CCE_SAVE_LOGSUMEXP=1 retains the FP32 row maximum and shifted
    log-sum-exp for backward, avoiding another normalization reduction. This
    costs eight bytes per token. The default 0 preserves recomputed normalization;
    set it to 1 to select saved normalizers.
    """
    fp32_carrier = _dgrad_fp32_enabled() and e.dtype == torch.float32
    if (
        e.ndim < 2
        or not e.is_cuda
        or c.dtype not in (torch.bfloat16, torch.float16)
        or (c.dtype != e.dtype and not fp32_carrier)
        or c.device != e.device
        or targets.device != e.device
        or targets.dtype != torch.int64
        or e.shape[:-1] != targets.shape
        or c.ndim != 2
        or e.shape[-1] != c.shape[-1]
    ):
        raise ValueError(
            "Chunked exact CE requires aligned CUDA BF16/FP16 inputs and int64 targets"
        )
    if vocab_parallel_options is not None:
        options = vocab_parallel_options
        if options.start < 0 or options.stop - options.start != c.shape[0] or c.shape[0] == 0:
            raise ValueError("vocab_parallel_options must describe the local classifier shard")
        if not torch.distributed.is_initialized():
            raise RuntimeError(
                "Vocabulary-parallel chunked CE requires initialized torch.distributed"
            )
    chunk_size = validate_chunked_runtime(c.requires_grad and torch.is_grad_enabled())
    if not torch.is_grad_enabled():
        c_grad_buffer = None
    if c_grad_buffer is not None and (
        not isinstance(c_grad_buffer, torch.Tensor)
        or not c.requires_grad
        or c_grad_buffer.requires_grad
        or c_grad_buffer.dtype not in (torch.float32, torch.bfloat16)
        or (c_grad_buffer.dtype == torch.bfloat16 and c.dtype != torch.bfloat16)
        or c_grad_buffer.device != c.device
        or c_grad_buffer.shape != c.shape
        or not c_grad_buffer.is_contiguous()
    ):
        raise ValueError(
            "c_grad_buffer must be a detached, contiguous CUDA FP32/BF16 classifier buffer; "
            "a BF16 buffer requires a BF16 classifier"
        )
    return _apply_chunked(
        e,
        c,
        targets,
        c_grad_buffer,
        chunk_size,
        ignore_index,
        return_predictions,
        torch.is_grad_enabled()
        and (e.requires_grad or c.requires_grad)
        and os.environ.get("CCE_SAVE_LOGSUMEXP", "0") == "1",
        vocab_parallel_options,
        loss_mask,
    )


def _apply_chunked(
    e,
    c,
    targets,
    buffer,
    chunk_size,
    ignore_index,
    return_predictions,
    save_logsumexp,
    vocab_parallel_options,
    loss_mask=None,
):
    """Select supervised rows and scatter outputs through differentiable indexing."""
    flat_e = e.contiguous().flatten(0, -2)
    flat_targets = targets.contiguous().flatten()
    active = None
    if loss_mask is not None:
        if loss_mask.shape != targets.shape or loss_mask.device != targets.device:
            raise ValueError("loss_mask must match targets' shape and device")
        active = ((loss_mask.reshape(-1) != 0) & (flat_targets != ignore_index)).nonzero().flatten()
        flat_e = flat_e.index_select(0, active)
        flat_targets = flat_targets.index_select(0, active)
    loss, predictions = _ChunkedExact.apply(
        flat_e,
        c.contiguous(),
        flat_targets,
        buffer,
        chunk_size,
        ignore_index,
        return_predictions,
        save_logsumexp,
        vocab_parallel_options,
    )
    if active is not None:
        loss = loss.new_zeros(targets.numel()).index_copy(0, active, loss)
        if predictions is not None:
            predictions = predictions.new_full((targets.numel(),), -1).index_copy(
                0, active, predictions
            )
    if return_predictions:
        return loss.reshape(targets.shape), predictions.reshape(targets.shape)
    return loss.reshape(targets.shape)
