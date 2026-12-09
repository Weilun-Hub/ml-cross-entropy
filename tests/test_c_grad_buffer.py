# Copyright (C) 2024 Apple Inc. All Rights Reserved.
import os

import pytest
import torch

from cut_cross_entropy import LinearCrossEntropy, linear_cross_entropy
from cut_cross_entropy import cce as cce_module
from cut_cross_entropy.tl_utils import is_triton_greater_or_equal_3_2_0

pytestmark = pytest.mark.skipif(
    os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1",
    reason="Set CCE_INTEGRATION_GPU_TESTS=1 to run GPU integration tests",
)


@pytest.fixture
def inputs():
    # Do not query or initialize CUDA during collection.
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("Requires an Ampere or newer CUDA GPU")
    if not is_triton_greater_or_equal_3_2_0():
        pytest.skip("FP32 accumulation requires Triton >= 3.2")
    torch.manual_seed(123)
    e = (torch.randn(2, 4, 32, device="cuda", dtype=torch.bfloat16) / 8).requires_grad_()
    c = (torch.randn(64, 32, device="cuda", dtype=torch.bfloat16) / 8).requires_grad_()
    targets = torch.randint(64, (2, 4), device="cuda")
    targets[0, 2] = -100
    bias = torch.zeros(64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    return e, c, targets, bias


@pytest.mark.parametrize("reduction", ["mean", "none"])
@pytest.mark.parametrize("buffer_dtype", [torch.float32, torch.bfloat16])
def test_accumulation_twice_preserves_other_grads_and_hooks(
    inputs, monkeypatch, reduction, buffer_dtype
):
    e, c, targets, bias = inputs
    options = dict(impl="cce_exact", reduction=reduction, shift=1, return_lse=True)
    reference_loss, reference_lse = linear_cross_entropy(e, c, targets, bias, **options)
    (reference_loss.mean() + 0.01 * reference_lse.mean()).backward()
    reference_grads = [t.grad.clone() for t in (e, c, bias)]
    assert torch.count_nonzero(reference_grads[1]) > 0
    for t in (e, c, bias):
        t.grad = None

    fp32_grads = []
    kernel = cce_module.cce_backward_kernel

    def capture_dc(*args, **kwargs):
        assert kwargs["c_info"].dtype == torch.float32
        assert kwargs["c_info"].requires_grad
        torch.testing.assert_close(buffer, before, rtol=0, atol=0)
        result = kernel(*args, **kwargs)
        assert result[1].dtype == torch.float32
        torch.testing.assert_close(buffer, before, rtol=0, atol=0)
        fp32_grads.append(result[1].clone())
        return result

    monkeypatch.setattr(cce_module, "cce_backward_kernel", capture_dc)
    # Keep the BF16 initial value near the gradient scale so premature gradient
    # rounding is observable instead of being swallowed by a large buffer ULP.
    initial = 0.125 if buffer_dtype == torch.float32 else 2**-9
    buffer = torch.full_like(c, initial, dtype=buffer_dtype)
    before = buffer.clone()
    seen_grads = []
    c.register_hook(lambda grad: seen_grads.append(grad.clone()))

    # A view exercises the autograd path used by an external weight-view proxy.
    # Both graphs are outstanding before either backward changes the shared buffer.
    outputs = [
        linear_cross_entropy(e, c.view_as(c), targets, bias, c_grad_buffer=buffer, **options)
        for _ in range(2)
    ]
    assert not fp32_grads
    torch.testing.assert_close(buffer, before, rtol=0, atol=0)
    buffer.add_(0.25 if buffer_dtype == torch.float32 else 2**-9)
    expected_buffer = buffer.clone()
    saw_double_rounding_difference = False
    for index, (loss, lse) in enumerate(outputs, start=1):
        before = buffer.clone()
        torch.testing.assert_close(loss, reference_loss)
        torch.testing.assert_close(lse, reference_lse)
        assert loss.dtype == lse.dtype == torch.float32
        (loss.mean() + 0.01 * lse.mean()).backward()
        assert len(fp32_grads) == index
        # Add the FP32 kernel result before the single intended storage cast.
        expected_buffer = (expected_buffer.float() + fp32_grads[-1]).to(buffer_dtype)
        torch.testing.assert_close(buffer, expected_buffer, rtol=0, atol=0)
        if buffer_dtype == torch.bfloat16:
            rounded_dc_first = (before.float() + fp32_grads[-1].bfloat16().float()).bfloat16()
            saw_double_rounding_difference |= bool(torch.any(buffer != rounded_dc_first))
        assert len(seen_grads) == index
        assert seen_grads[-1].dtype == c.dtype
        assert torch.count_nonzero(seen_grads[-1]) == 0
        assert c.grad is not None and torch.count_nonzero(c.grad) == 0
        for t, expected in ((e, reference_grads[0]), (bias, reference_grads[2])):
            torch.testing.assert_close(t.grad, expected * index, rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(
            fp32_grads[-1].to(c.dtype), reference_grads[1], rtol=1e-2, atol=1e-3
        )

    # Verify that the buffer receives values before the BF16 classifier cast.
    assert torch.any(fp32_grads[0] != fp32_grads[0].to(c.dtype).float())
    if buffer_dtype == torch.bfloat16:
        assert saw_double_rounding_difference
    assert buffer.dtype == buffer_dtype
    assert buffer.grad_fn is None and not buffer.requires_grad
    assert not hasattr(c, "grad_added_to_main_grad")


@pytest.mark.parametrize(
    "invalid,match",
    [
        ("impl", "only supported by the CCE"),
        ("accum", "accum_c_fp32=True"),
        ("frozen_c", "c.requires_grad=True"),
        ("not_tensor", "must be a torch.Tensor"),
        ("requires_grad", "must be detached"),
        ("nonleaf", "must be detached"),
        ("cpu", "CUDA tensor"),
        ("shape", "same shape"),
        ("fp16", r"dtype torch\.float32 or torch\.bfloat16"),
        ("mismatched_dtype", "A BF16 c_grad_buffer requires a BF16 classifier"),
        ("fp64", r"dtype torch\.float32 or torch\.bfloat16"),
        ("noncontiguous", "contiguous"),
        ("device", "same device"),
        ("old_triton", "Triton >= 3.2"),
    ],
)
def test_invalid_buffer(inputs, monkeypatch, invalid, match):
    e, c, targets, bias = inputs
    buffer = torch.zeros_like(c, dtype=torch.float32)
    options = dict(impl="cce_exact")
    if invalid == "impl":
        options["impl"] = "torch_compile"
    elif invalid == "accum":
        options["impl"] = "cce"
    elif invalid == "frozen_c":
        c = c.detach()
    elif invalid == "not_tensor":
        buffer = object()
    elif invalid == "requires_grad":
        buffer.requires_grad_()
    elif invalid == "nonleaf":
        buffer = buffer.requires_grad_() * 2
    elif invalid == "cpu":
        buffer = buffer.cpu()
    elif invalid == "shape":
        buffer = buffer[:-1]
    elif invalid == "fp16":
        buffer = buffer.half()
    elif invalid == "mismatched_dtype":
        e = e.detach().half().requires_grad_()
        c = c.detach().half().requires_grad_()
        bias = bias.detach().half().requires_grad_()
        buffer = buffer.bfloat16()
    elif invalid == "fp64":
        buffer = buffer.double()
    elif invalid == "noncontiguous":
        buffer = torch.zeros(c.size(1), c.size(0), device=c.device).T
    elif invalid == "device":
        if torch.cuda.device_count() < 2:
            pytest.skip("Device mismatch requires two GPUs")
        buffer = buffer.to(f"cuda:{(c.device.index + 1) % torch.cuda.device_count()}")
    elif invalid == "old_triton":
        monkeypatch.setattr(cce_module, "is_triton_greater_or_equal_3_2_0", lambda: False)
    with pytest.raises(ValueError, match=match):
        linear_cross_entropy(e, c, targets, bias, c_grad_buffer=buffer, **options)


@pytest.mark.parametrize("buffer_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["mean", "none"])
def test_all_ignored_preserves_buffer(inputs, buffer_dtype, reduction):
    e, c, targets, bias = inputs
    targets.fill_(-100)
    buffer = torch.randn_like(c, dtype=buffer_dtype)
    before = buffer.clone()
    seen_grads = []
    c.register_hook(lambda grad: seen_grads.append(grad.detach().clone()))
    loss = linear_cross_entropy(
        e, c, targets, bias, impl="cce_exact", reduction=reduction, c_grad_buffer=buffer
    )
    torch.testing.assert_close(buffer, before, rtol=0, atol=0)
    loss.backward(torch.ones_like(loss))
    torch.testing.assert_close(buffer, before, rtol=0, atol=0)
    for t in (e, c, bias):
        assert t.grad is not None and torch.count_nonzero(t.grad) == 0
    assert len(seen_grads) == 1
    assert seen_grads[0].dtype == c.dtype
    assert torch.count_nonzero(seen_grads[0]) == 0


def test_c_version_guard_with_buffer(inputs):
    e, c, targets, bias = inputs
    buffer = torch.zeros_like(c, dtype=torch.float32)
    loss = linear_cross_entropy(e, c, targets, bias, impl="cce_exact", c_grad_buffer=buffer)
    with torch.no_grad():
        c.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
    assert torch.count_nonzero(buffer) == 0


def test_no_grad_ignores_buffer(inputs):
    e, c, targets, bias = inputs
    buffer = torch.ones_like(c, dtype=torch.float32)
    with torch.no_grad():
        expected = linear_cross_entropy(e, c, targets, bias, impl="cce_exact")
        actual = linear_cross_entropy(e, c, targets, bias, impl="cce_exact", c_grad_buffer=buffer)
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad
    torch.testing.assert_close(buffer, torch.ones_like(buffer))


def test_module_explicit_fp32_accumulation(inputs):
    e, c, targets, bias = inputs
    buffer = torch.zeros_like(c, dtype=torch.float32)
    criterion = LinearCrossEntropy(impl="cce", accum_c_fp32=True, filter_eps=None)
    criterion(e, c, targets, bias, c_grad_buffer=buffer).backward()
    assert torch.count_nonzero(buffer) > 0
    assert c.grad is not None and torch.count_nonzero(c.grad) == 0
