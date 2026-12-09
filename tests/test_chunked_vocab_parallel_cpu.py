# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Real Gloo collectives and chunked autograd; CPU math substitutes CUDA/APEX only."""

import sys
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import cut_cross_entropy.chunked_exact as chunked
from cut_cross_entropy import VocabParallelOptions, linear_cross_entropy


def _worker(rank, path):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    # As in the existing CPU normalizer tests, execute the actual autograd Function
    # with eager versions of the same pointwise formulas and a CPU FP32 wgrad GEMM.
    torch.cuda.device = lambda device: nullcontext()
    for name in (
        "_loss",
        "_loss_and_normalizer",
        "_logit_gradient",
        "_logit_gradient_from_normalizer",
    ):
        setattr(chunked, name, getattr(chunked, name)._torchdynamo_orig_callable)
    sys.modules["fused_weight_gradient_mlp_cuda"] = SimpleNamespace(
        wgrad_gemm_accum_fp32=lambda x, dz, dc: dc.addmm_(dz.float().T, x.float())
    )
    group = torch.distributed.group.WORLD
    try:
        for saved in (False, True):
            for reduce_grad in (False, True):
                for ignored in (-7, 3):
                    for sink_dtype in (None, torch.float32, torch.bfloat16):
                        _compare(rank, group, saved, reduce_grad, ignored, sink_dtype)
        _large_offset_and_ties(rank, group)
    finally:
        torch.distributed.destroy_process_group()


def _compare(rank, group, saved, reduce_grad, ignored, sink_dtype):
    torch.manual_seed(29)
    # Unequal vocabulary shards and a token tail exercise explicit start/stop ranges.
    start, stop = (0, 9) if rank == 0 else (9, 20)
    options = VocabParallelOptions(start, stop, group, reduce_grad)
    dtype = torch.bfloat16 if sink_dtype == torch.bfloat16 else torch.float32
    h0 = (torch.randn(11, 8) / 4).to(dtype)
    w0 = (torch.randn(20, 8) / 4).to(dtype)
    weight = w0[start:stop].clone().requires_grad_()
    sink = torch.zeros_like(weight, dtype=sink_dtype) if sink_dtype is not None else None
    targets = torch.tensor([0, 19, ignored, 9, 8, 5, 17, 1, 10, ignored, 11])
    upstream = torch.linspace(-1, 1, 22)[::2]
    # Multiple forward/backward calls must accumulate FP32/BF16 sinks correctly.
    for all_ignored in (False, True, False):
        target = torch.full_like(targets, ignored) if all_ignored else targets
        hidden = h0.clone().requires_grad_()
        reference_h = h0.clone().requires_grad_()
        reference_w = w0.clone().requires_grad_()
        logits = F.linear(reference_h, reference_w)
        expected = F.cross_entropy(logits.float(), target, ignore_index=ignored, reduction="none")
        expected.backward(upstream)
        before = sink if sink is not None else weight.grad
        before = torch.zeros_like(weight).float() if before is None else before.float().clone()
        actual, predictions = chunked._ChunkedExact.apply(
            hidden, weight, target, sink, 4, ignored, True, saved, options
        )
        torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)
        torch.testing.assert_close(predictions, logits.detach().argmax(-1), atol=0, rtol=0)
        assert not predictions.requires_grad
        actual.backward(upstream)
        if reduce_grad:
            torch.testing.assert_close(hidden.grad, reference_h.grad, atol=0.003, rtol=0.03)
        else:
            # The backend must return only the local-vocabulary contribution for SP.
            ref_logits = logits.detach().float().requires_grad_()
            ref_loss = F.cross_entropy(ref_logits, target, ignore_index=ignored, reduction="none")
            dz = torch.autograd.grad(ref_loss, ref_logits, upstream)[0].to(dtype)
            expected_local = dz[:, start:stop] @ w0[start:stop]
            torch.testing.assert_close(hidden.grad, expected_local, atol=0.003, rtol=0.03)
        grad = sink if sink is not None else weight.grad
        torch.testing.assert_close(
            grad.float() - before, reference_w.grad[start:stop].float(), atol=0.003, rtol=0.03
        )
        if sink is not None:
            assert torch.count_nonzero(weight.grad) == 0
        if all_ignored:
            assert torch.count_nonzero(actual) == torch.count_nonzero(hidden.grad) == 0
            torch.testing.assert_close(grad.float(), before, atol=0, rtol=0)


def _large_offset_and_ties(rank, group):
    options = VocabParallelOptions(rank * 8, (rank + 1) * 8, group, True)
    for offset in (1e8, -1e8):
        logits = torch.full((5, 8), offset)
        target = torch.tensor([0, 15, -7, 8, 1])
        loss, maximum, shifted_lse, predictions = chunked._vocab_parallel_loss(
            logits, target, -7, options, True
        )
        expected = torch.full((5,), torch.log(torch.tensor(16.0)))
        expected[2] = 0
        torch.testing.assert_close(loss, expected)
        assert torch.count_nonzero(predictions) == 0
        torch.testing.assert_close(shifted_lse, torch.full((5,), torch.log(torch.tensor(16.0))))
        local_target = chunked._local_targets(target, -7, options)
        grad = chunked._logit_gradient_from_normalizer(
            logits, local_target, torch.ones(5), -1, maximum, shifted_lse
        )
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad[2]) == 0


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_chunked_parallel_autograd_with_real_collectives(tmp_path):
    torch.multiprocessing.spawn(_worker, args=(str(tmp_path / "chunked_vp"),), nprocs=2)


def test_public_dispatch_forwards_vocab_options(monkeypatch):
    options = VocabParallelOptions(5, 12)
    calls = []

    def backend(
        e, c, targets, ignore_index, c_grad_buffer, *, vocab_parallel_options, loss_mask=None
    ):
        assert vocab_parallel_options is options
        calls.append(True)
        return torch.ones_like(targets, dtype=torch.float32)

    monkeypatch.setattr(chunked, "chunked_linear_cross_entropy", backend)
    result = linear_cross_entropy(
        torch.ones(3, 8),
        torch.ones(7, 8),
        torch.tensor([5, 8, 11]),
        reduction="none",
        impl="torch_chunked_exact",
        vocab_parallel_options=options,
    )
    assert calls == [True]
    torch.testing.assert_close(result, torch.ones(3))
