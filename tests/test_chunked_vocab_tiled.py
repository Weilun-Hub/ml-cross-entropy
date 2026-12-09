# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Vocabulary tails, bounded projection widths, stable statistics, and gradients."""

import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import cut_cross_entropy.chunked_exact as chunked
from cut_cross_entropy.chunked_vocab import tiled_loss


@pytest.fixture
def cpu_runtime(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    for name in (
        "_loss",
        "_loss_and_normalizer",
        "_logit_gradient",
        "_logit_gradient_from_normalizer",
    ):
        monkeypatch.setattr(chunked, name, getattr(chunked, name)._torchdynamo_orig_callable)
    monkeypatch.setitem(
        sys.modules,
        "fused_weight_gradient_mlp_cuda",
        SimpleNamespace(wgrad_gemm_accum_fp32=lambda x, dz, dc: dc.addmm_(dz.float().T, x.float())),
    )


@pytest.mark.parametrize("value", ["1", "-1", "129", "true"])
def test_invalid_vocab_tile(monkeypatch, value):
    monkeypatch.setenv("CCE_VOCAB_TILE_SIZE", value)
    with pytest.raises(ValueError, match="CCE_VOCAB_TILE_SIZE|invalid literal"):
        chunked.validate_chunked_runtime(require_weight_grad=False)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("saved,fp32", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("mode", ["dense", "sparse", "empty"])
def test_tiled_loss_gradients_and_workspace(monkeypatch, request, device, dtype, saved, fp32, mode):
    if device == "cpu":
        request.getfixturevalue("cpu_runtime")
    else:
        if os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1":
            pytest.skip("Set CCE_INTEGRATION_GPU_TESTS=1")
        assert torch.cuda.is_available()
        __import__("fused_weight_gradient_mlp_cuda")
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)

        def fail_compiled_gradient(*args, **kwargs):
            pytest.fail("Tiled CUDA backward must not use the dense Dynamo gradient helper")

        monkeypatch.setattr(chunked, "_logit_gradient_from_normalizer", fail_compiled_gradient)
    monkeypatch.setenv("CCE_DGRAD_FP32", str(int(fp32)))
    monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", str(int(saved)))
    monkeypatch.setenv("CCE_CHUNK_SIZE", "256")
    monkeypatch.setenv("CCE_VOCAB_TILE_SIZE", "128")
    torch.manual_seed(739)
    h = (torch.randn(2, 131, 33, device=device) / 4).to(dtype)
    h = (h.float() if fp32 else h).requires_grad_()
    w = (torch.randn(385, 33, device=device) / 4).to(dtype).requires_grad_()
    target = torch.randint(385, (2, 131), device=device)
    target[0, 0] = -7
    mask = torch.ones_like(target, dtype=torch.float32)
    if mode == "sparse":
        mask[:, ::3] = 0
        mask[:, 1::4] = 0.5
    elif mode == "empty":
        mask.zero_()
    upstream = torch.randn_like(mask) * mask
    logits = F.linear(h.detach().to(dtype), w.detach()).float().requires_grad_()
    ref_loss = F.cross_entropy(
        logits.flatten(0, 1), target.flatten(), ignore_index=-7, reduction="none"
    ).view_as(mask)
    dz = torch.autograd.grad(ref_loss, logits, upstream)[0].to(dtype).flatten(0, 1)
    ref_dh = (dz.float() @ w.detach().float()).reshape_as(h)
    ref_dw = dz.float().T @ h.detach().to(dtype).flatten(0, 1).float()
    sink = torch.zeros_like(w, dtype=torch.bfloat16 if dtype == torch.bfloat16 else torch.float32)
    expected_sink = sink.clone()
    widths = []
    linear = F.linear

    def bounded_linear(x, weight, *args, **kwargs):
        widths.append(weight.shape[0])
        assert weight.shape[0] <= 128, "Materialized a full-vocabulary projection"
        return linear(x, weight, *args, **kwargs)

    monkeypatch.setattr(F, "linear", bounded_linear)
    for iteration in range(2):
        h.grad = None
        if device == "cpu":
            loss, pred = chunked._apply_chunked(
                h, w, target, sink, 256, -7, True, saved, None, mask if mode != "dense" else None
            )
        else:
            loss, pred = chunked.chunked_linear_cross_entropy(
                h,
                w,
                target,
                -7,
                sink,
                return_predictions=True,
                loss_mask=mask if mode != "dense" else None,
            )
            assert not widths, "CUDA forward must fuse projection with normalization"
        torch.testing.assert_close(loss, ref_loss.detach() * mask.bool(), atol=0.004, rtol=0.003)
        active = (mask != 0) & (target != -7)
        # Random argmax gaps can be smaller than a low-precision GEMM rounding step.
        winners = logits.detach().argmax(-1)
        top2 = logits.detach().topk(2, -1).values
        unambiguous = active & ((top2[..., 0] - top2[..., 1]) > 0.03)
        torch.testing.assert_close(pred[unambiguous], winners[unambiguous])
        if mode != "dense":
            assert pred[~active].eq(-1).all()
        loss.backward(upstream)
        torch.testing.assert_close(h.grad.float(), ref_dh.to(h.dtype).float(), atol=5e-4, rtol=0.03)
        expected_sink.add_(ref_dw)
        torch.testing.assert_close(sink.float(), expected_sink.float(), atol=0.004, rtol=0.04)
        assert w.grad.count_nonzero() == 0
        if mode == "empty":
            assert not widths and h.grad.count_nonzero() == 0
        widths.clear()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("offset", [0.0, 1e8, -1e8])
@pytest.mark.parametrize("ignore", [-7, 3])
def test_tiled_large_offset_and_ties(device, offset, ignore):
    if device == "cuda" and os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1":
        pytest.skip("Set CCE_INTEGRATION_GPU_TESTS=1")
    h = torch.ones(7, 1, device=device).bfloat16()
    w = torch.full((385, 1), offset, device=device).bfloat16()
    targets = torch.tensor([0, 384, 129, ignore, 7, 3, 255], device=device)
    loss, maximum, shifted, pred = tiled_loss(h, w, targets, ignore, None, True)
    expected = torch.full((7,), 385.0, device=device).log()
    expected[targets == ignore] = 0
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(shifted, torch.full((7,), 385.0, device=device).log())
    assert pred.eq(0).all()
    assert maximum.eq(w[0, 0].float()).all()


@pytest.mark.parametrize("tile_size", [128, 256, 512, 1024, 2048, 4096])
def test_tile_sizes_frozen_weight_and_forward_flag_snapshot(cpu_runtime, monkeypatch, tile_size):
    monkeypatch.setenv("CCE_VOCAB_TILE_SIZE", str(tile_size))
    monkeypatch.setenv("CCE_DGRAD_FP32", "1")
    torch.manual_seed(18)
    h = (torch.randn(5, 17) / 4).bfloat16().float().requires_grad_()
    w = (torch.randn(641, 17) / 4).bfloat16()
    targets = torch.tensor([0, 640, 128, 257, -7])
    loss = chunked._apply_chunked(h, w, targets, None, 3, -7, False, True, None)
    logits = F.linear(h.detach().bfloat16(), w).float().requires_grad_()
    expected = F.cross_entropy(logits, targets, ignore_index=-7, reduction="none")
    dz = torch.autograd.grad(expected.sum(), logits)[0].bfloat16()
    expected_grad = dz.float() @ w.float()
    # Backward must use the mode selected by this forward even if the environment changes.
    monkeypatch.setenv("CCE_VOCAB_TILE_SIZE", "0")
    monkeypatch.setenv("CCE_DGRAD_FP32", "0")
    loss.sum().backward()
    torch.testing.assert_close(loss, expected, atol=0.002, rtol=0.002)
    torch.testing.assert_close(h.grad, expected_grad, atol=2e-5, rtol=0.02)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gpu_tiled_gradient_mixed_shapes_and_views(dtype):
    """Exercise >8 shape variants in one process, without resets or cache-limit changes."""
    if os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1":
        pytest.skip("Set CCE_INTEGRATION_GPU_TESTS=1")
    from cut_cross_entropy.chunked_vocab_kernels import logit_gradient

    torch.manual_seed(732)
    for index, width in enumerate((128, 1, 2, 127, 129, 256, 257, 385, 770, 1024, 2049)):
        rows = (1, 17, 256, 3)[index % 4]
        # Vary strides and storage offsets as well as sizes and singleton tails.
        logits = torch.randn(rows + 1, width * 2, device="cuda", dtype=dtype)[1:, ::2]
        targets = torch.randint(width, (rows * 2 + 1,), device="cuda")[1::2]
        targets[0] = -1
        if rows > 1:
            targets[-1] = width  # A target owned by another vocabulary tile.
        upstream = torch.randn(rows * 3 + 2, device="cuda")[2::3]
        if index == 8:
            targets.fill_(-1)
        values = logits.float()
        maximum = values.max(-1).values
        shifted = (values - maximum[:, None]).exp().sum(-1).log()
        # Saved-normalizer views in one call, separately allocated vectors in another.
        normalizers = torch.zeros(2, rows * 2, device="cuda")
        normalizers[0, ::2] = maximum
        normalizers[1, ::2] = shifted
        if index % 2:
            maximum, shifted = normalizers[0, ::2], normalizers[1, ::2]
        expected = ((values - maximum[:, None]) - shifted[:, None]).exp()
        expected -= (targets[:, None] == torch.arange(width, device="cuda")[None, :]).float()
        expected *= upstream[:, None]
        expected[targets == -1] = 0
        actual = logit_gradient(logits, targets, upstream, maximum, shifted)
        torch.testing.assert_close(actual, expected.to(dtype), atol=1e-4, rtol=0.008)
        assert actual[targets == -1].count_nonzero() == 0
