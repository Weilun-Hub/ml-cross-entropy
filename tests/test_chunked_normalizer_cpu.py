# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU algebra checks; these do not validate generated CUDA kernels."""

from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

import cut_cross_entropy.chunked_exact as chunked


@pytest.mark.parametrize(
    "dtype,offset",
    [
        (torch.bfloat16, 0.0),
        (torch.bfloat16, 1e8),
        (torch.bfloat16, -1e8),
        (torch.float16, 0.0),
        (torch.float16, 1000.0),
        (torch.float16, -1000.0),
    ],
)
@pytest.mark.parametrize("all_ignored", [False, True])
def test_saved_normalizer_algebra_matches_stable_ce(dtype, offset, all_ignored):
    generator = torch.Generator().manual_seed(83)
    logits = (torch.randn(7, 97, generator=generator) * 3 + offset).to(dtype)
    targets = torch.tensor([0, 3, -7, 42, 96, 0, 7])
    if all_ignored:
        targets.fill_(-7)
    upstream = torch.linspace(-1, 1, 14)[::2]
    assert not upstream.is_contiguous()
    reference_logits = logits.float().requires_grad_()
    reference_loss = F.cross_entropy(reference_logits, targets, ignore_index=-7, reduction="none")
    reference_dz = torch.autograd.grad(reference_loss, reference_logits, upstream)[0].to(dtype)

    # Execute the exact Python expressions without compiling or initializing CUDA.
    loss_fn = chunked._loss_and_normalizer._torchdynamo_orig_callable
    grad_fn = chunked._logit_gradient_from_normalizer._torchdynamo_orig_callable
    loss, row_max, shifted_lse = loss_fn(logits, targets, -7)
    dz = grad_fn(logits, targets, upstream, -7, row_max, shifted_lse)
    assert loss.dtype == row_max.dtype == shifted_lse.dtype == torch.float32
    assert dz.dtype == dtype and torch.isfinite(dz).all()
    torch.testing.assert_close(loss, reference_loss.detach(), rtol=1e-3, atol=1e-3)
    if reference_dz.count_nonzero() == 0:
        assert dz.count_nonzero() == 0
    else:
        error = (dz.float() - reference_dz.float()).norm() / reference_dz.float().norm()
        assert error < 0.01
    assert loss[targets == -7].count_nonzero() == 0
    assert dz[targets == -7].count_nonzero() == 0
    if abs(offset) == 1e8:
        # A single FP32 LSE badly rounds log(V); the split representation retains it.
        recovered = (row_max + shifted_lse) - row_max
        assert (recovered - shifted_lse).abs().min() > 1
        expected = torch.tensor(97.0).log().expand(7)
        torch.testing.assert_close(shifted_lse, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("flag", ["", "2", "-1", "true", "false"])
def test_invalid_normalizer_flag_fails_without_gpu(monkeypatch, flag):
    monkeypatch.setenv("CCE_CHUNK_SIZE", "256")
    monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", flag)
    with pytest.raises(ValueError, match="CCE_SAVE_LOGSUMEXP must be 0 or 1"):
        chunked.validate_chunked_runtime(require_weight_grad=False)


@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_valid_normalizer_flag_preflight_without_gpu(monkeypatch, flag):
    monkeypatch.setenv("CCE_CHUNK_SIZE", "256")
    if flag is None:
        monkeypatch.delenv("CCE_SAVE_LOGSUMEXP", raising=False)
    else:
        monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", flag)
    assert chunked.validate_chunked_runtime(require_weight_grad=False) == 256


@pytest.mark.parametrize("save_normalizer", [False, True])
@pytest.mark.parametrize("return_predictions", [False, True])
def test_custom_autograd_plumbing_on_cpu(monkeypatch, save_normalizer, return_predictions):
    # Exercise the actual custom Function with native CPU math. Only the CUDA
    # device context and compile wrappers are substituted; this is not a CUDA
    # kernel or APEX test. Freezing c avoids any optional APEX dependency.
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    for name in (
        "_loss",
        "_loss_and_normalizer",
        "_logit_gradient",
        "_logit_gradient_from_normalizer",
    ):
        monkeypatch.setattr(chunked, name, getattr(chunked, name)._torchdynamo_orig_callable)
    generator = torch.Generator().manual_seed(93)
    e = (torch.randn(7, 16, generator=generator) / 4).bfloat16().requires_grad_()
    c = (torch.randn(97, 16, generator=generator) / 4).bfloat16()
    targets = torch.tensor([0, 3, -7, 42, 96, 0, 7])
    upstream = torch.linspace(-1, 1, 7)
    reference_e = e.detach().clone().requires_grad_()
    logits = F.linear(reference_e, c)
    reference_loss = F.cross_entropy(logits.float(), targets, ignore_index=-7, reduction="none")
    reference_loss.backward(upstream)
    loss, predictions = chunked._ChunkedExact.apply(
        e, c, targets, None, 3, -7, return_predictions, save_normalizer, None
    )
    torch.testing.assert_close(loss, reference_loss.detach(), rtol=1e-3, atol=1e-3)
    if return_predictions:
        torch.testing.assert_close(predictions, logits.detach().argmax(-1), rtol=0, atol=0)
        assert not predictions.requires_grad
    else:
        assert predictions is None
    loss.backward(upstream)
    error = (e.grad.float() - reference_e.grad.float()).norm() / reference_e.grad.float().norm()
    assert error < 0.01
    assert e.grad[targets == -7].count_nonzero() == 0


@pytest.mark.parametrize("save_normalizer", [False, True])
@pytest.mark.parametrize("ignore_index", [-7, 3])
@pytest.mark.parametrize("empty", [False, True])
def test_sparse_compaction_preserves_ignored_rows_and_weights(
    monkeypatch, save_normalizer, ignore_index, empty
):
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    for name in (
        "_loss",
        "_loss_and_normalizer",
        "_logit_gradient",
        "_logit_gradient_from_normalizer",
    ):
        monkeypatch.setattr(chunked, name, getattr(chunked, name)._torchdynamo_orig_callable)
    generator = torch.Generator().manual_seed(109)
    e = (torch.randn(2, 4, 16, generator=generator) / 4).bfloat16().requires_grad_()
    c = (torch.randn(97, 16, generator=generator) / 4).bfloat16()
    targets = torch.tensor([[0, ignore_index, 42, 96], [7, 3, ignore_index, 20]])
    mask = torch.tensor([[0.0, 1.0, 0.5, 0.0], [2.0, 1.0, 0.0, 0.25]])
    if empty:
        mask.zero_()
    active = (mask != 0) & (targets != ignore_index)
    reference_e = e.detach().clone().requires_grad_()
    logits = F.linear(reference_e, c)
    reference = F.cross_entropy(
        logits.float().flatten(0, 1), targets.flatten(), ignore_index=ignore_index, reduction="none"
    ).view_as(targets)
    (reference * mask).sum().backward()
    loss, predictions = chunked._apply_chunked(
        e, c, targets, None, 3, ignore_index, True, save_normalizer, None, mask
    )
    torch.testing.assert_close(loss, reference.detach() * active, rtol=1e-3, atol=1e-3)
    assert predictions[~active].eq(-1).all()
    torch.testing.assert_close(predictions[active], logits.detach().argmax(-1)[active])
    (loss * mask).sum().backward()
    torch.testing.assert_close(e.grad, reference_e.grad, rtol=0.03, atol=5e-4)
    assert e.grad[~active].count_nonzero() == 0
