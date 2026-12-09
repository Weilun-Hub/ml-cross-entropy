# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FP32 dgrad output, quantized forward math, and sparse/autograd regressions."""

import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import cut_cross_entropy.chunked_exact as chunked
from cut_cross_entropy import linear_cross_entropy
from cut_cross_entropy.cce_utils import LinearCrossEntropyImpl


@pytest.mark.parametrize("value", ["", "2", "true", "-1"])
def test_invalid_dgrad_flag(monkeypatch, value):
    monkeypatch.setenv("CCE_DGRAD_FP32", value)
    with pytest.raises(ValueError, match="CCE_DGRAD_FP32"):
        chunked.validate_chunked_runtime(require_weight_grad=False)


@pytest.mark.parametrize(
    "impl", ["torch_chunked_exact", LinearCrossEntropyImpl.TORCH_CHUNKED_EXACT]
)
def test_public_dispatch_preserves_carrier_and_classifier_dtype(monkeypatch, impl):
    monkeypatch.setenv("CCE_DGRAD_FP32", "1")
    e = torch.randn(2, 3, 8).bfloat16().float().requires_grad_()
    c = torch.randn(17, 8).bfloat16().requires_grad_()
    targets = torch.zeros(2, 3, dtype=torch.int64)
    buffer = torch.zeros_like(c, dtype=torch.float32)

    def backend(hidden, weight, labels, ignore_index, c_grad_buffer, **kwargs):
        assert hidden is e and weight is c and c_grad_buffer is buffer
        assert hidden.dtype == torch.float32 and weight.dtype == torch.bfloat16
        return torch.zeros_like(labels, dtype=torch.float32)

    monkeypatch.setattr(chunked, "chunked_linear_cross_entropy", backend)
    linear_cross_entropy(e, c, targets, impl=impl, reduction="none", c_grad_buffer=buffer)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("mask_kind", ["dense", "sparse", "empty"])
def test_fp32_dgrad_precision_and_buffers(monkeypatch, device, dtype, saved, mask_kind):
    if device == "cuda":
        if os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1":
            pytest.skip("Set CCE_INTEGRATION_GPU_TESTS=1")
        assert torch.cuda.is_available()
        __import__("fused_weight_gradient_mlp_cuda")
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    else:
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
            SimpleNamespace(
                wgrad_gemm_accum_fp32=lambda x, dz, dc: dc.addmm_(dz.float().T, x.float())
            ),
        )
    monkeypatch.setenv("CCE_DGRAD_FP32", "1")
    monkeypatch.setenv("CCE_CHUNK_SIZE", "256")
    monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", str(int(saved)))
    torch.manual_seed(831)
    # A float carrier mimics SP. Neither the logits nor dZ become FP32 GEMM inputs.
    e = (torch.randn(2, 131, 33, device=device) / 8).to(dtype).float().requires_grad_()
    c = (torch.randn(97, 33, device=device) / 8).to(dtype).requires_grad_()
    targets = torch.randint(97, (2, 131), device=device)
    targets[0, 1] = -7
    mask = torch.ones_like(targets, dtype=torch.float32)
    if mask_kind == "sparse":
        mask[:, ::3] = 0
        mask[:, 1::4] = 0.5
    elif mask_kind == "empty":
        mask.zero_()
    upstream = torch.randn_like(mask) * mask
    logits = F.linear(e.detach().to(dtype), c.detach()).float().requires_grad_()
    reference = F.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), ignore_index=-7, reduction="none"
    ).view_as(mask)
    dz = torch.autograd.grad(reference, logits, upstream)[0].to(dtype).flatten(0, 1)
    expected_de = (dz.float() @ c.detach().float()).view_as(e)
    expected_dc = dz.float().T @ e.detach().flatten(0, 1)
    buffer = torch.zeros_like(c, dtype=torch.float32)
    loss_mask = None if mask_kind == "dense" else mask
    for iteration in range(2):
        if device == "cuda":
            loss = linear_cross_entropy(
                e,
                c,
                targets,
                ignore_index=-7,
                c_grad_buffer=buffer,
                loss_mask=loss_mask,
                impl="torch_chunked_exact",
                reduction="none",
            )
        else:
            loss = chunked._apply_chunked(
                e, c, targets, buffer, 256, -7, False, saved, None, loss_mask
            )
        loss.backward(upstream)
        torch.testing.assert_close(loss, reference.detach() * mask.bool(), atol=0.002, rtol=0.002)
        torch.testing.assert_close(e.grad, expected_de * (iteration + 1), atol=2e-5, rtol=0.01)
        torch.testing.assert_close(buffer, expected_dc * (iteration + 1), atol=3e-5, rtol=0.01)
        assert c.grad.count_nonzero() == 0
    if mask_kind != "empty":
        # The carrier must contain precision beyond BF16/FP16, not just upcast output.
        assert (e.grad != e.grad.to(dtype).float()).any()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gpu_dgrad_kernel_strides_and_tail(monkeypatch, dtype):
    if os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1":
        pytest.skip("Set CCE_INTEGRATION_GPU_TESTS=1")
    from cut_cross_entropy.chunked_dgrad import dgrad_fp32

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(37)
    dz = torch.randn(35, 202, device="cuda", dtype=dtype)[:, ::2]
    weight = torch.randn(101, 134, device="cuda", dtype=dtype)[:, ::2]
    out = torch.empty(35, 134, device="cuda", dtype=torch.float32)[:, ::2]
    dgrad_fp32(dz, weight, out)
    torch.testing.assert_close(out, dz.float() @ weight.float(), atol=3e-5, rtol=3e-5)
