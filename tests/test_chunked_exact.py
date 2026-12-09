# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import os
import sys

import pytest
import torch
import torch.nn.functional as F

from cut_cross_entropy import linear_cross_entropy
from cut_cross_entropy.chunked_exact import chunked_linear_cross_entropy

pytestmark = pytest.mark.skipif(
    os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1",
    reason="Set CCE_INTEGRATION_GPU_TESTS=1 to run GPU integration tests",
)

IMPL = "torch_chunked_exact"
IGNORE_INDEX = -7


@pytest.fixture
def gpu(monkeypatch):
    # Keep collection CUDA-free, including capability checks and APEX imports.
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("Requires an Ampere or newer CUDA GPU")
    torch.manual_seed(123)
    monkeypatch.setenv("CCE_CHUNK_SIZE", "256")
    # The independent FP32 wgrad reference must not use TF32.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)


@pytest.fixture
def apex(gpu):
    return pytest.importorskip("fused_weight_gradient_mlp_cuda")


def _inputs(dtype=torch.bfloat16, chunk_size=256, strided=False):
    # Two full-dimensional batches, with six tokens in the final chunk.
    shape = (2, chunk_size // 2 + 3)
    stride = 2 if strided else 1
    e = torch.randn(*shape, 32 * stride, device="cuda", dtype=dtype) / 8
    c = torch.randn(96, 32 * stride, device="cuda", dtype=dtype) / 8
    e = e[..., ::stride].detach().requires_grad_()
    c = c[:, ::stride].detach().requires_grad_()
    targets = torch.randint(96, (shape[0], shape[1] * stride), device="cuda")[:, ::stride]
    targets[0, 1] = IGNORE_INDEX
    targets[-1, -1] = IGNORE_INDEX
    upstream = torch.randn(shape[0], shape[1] * stride, device="cuda")[:, ::stride]
    return e, c, targets, upstream


def _reference(e, c, targets, upstream, reduction="none"):
    # Project in BF16/FP16, then evaluate CE in FP32. Autograd through the cast
    # gives the low-precision dZ used by both dE and FP32 APEX accumulation.
    ref_e = e.detach().contiguous().requires_grad_()
    with torch.autocast(device_type="cuda", enabled=False):
        logits = F.linear(ref_e.flatten(0, -2), c.detach().contiguous())
        loss = F.cross_entropy(
            logits.float(), targets.flatten(), ignore_index=IGNORE_INDEX, reduction=reduction
        )
        if reduction == "none":
            loss = loss.reshape(targets.shape)
        de, dz = torch.autograd.grad(loss, (ref_e, logits), grad_outputs=upstream)
        dc = dz.float().T @ ref_e.detach().flatten(0, -2).float()
    assert dz.dtype == e.dtype
    return loss.detach(), de, dc


def _assert_grad(actual, expected):
    assert actual is not None
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    norm = torch.linalg.vector_norm(expected.float())
    if norm == 0:
        assert torch.count_nonzero(actual) == 0
    else:
        rel_l2 = torch.linalg.vector_norm(actual.float() - expected.float()) / norm
        assert rel_l2.item() < 0.01, f"gradient relL2={rel_l2.item():.6g}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("chunk_size", [256, 512, 1024, 2048, 4096, 8192, 16384])
def test_weighted_unreduced_strided_tail(apex, monkeypatch, dtype, chunk_size):
    monkeypatch.setenv("CCE_CHUNK_SIZE", str(chunk_size))
    e, c, targets, upstream = _inputs(dtype, chunk_size, strided=True)
    assert all(not t.is_contiguous() for t in (e, c, targets, upstream))
    assert (upstream > 0).any() and (upstream < 0).any()
    expected_loss, expected_de, expected_dc = _reference(e, c, targets, upstream)

    loss = linear_cross_entropy(
        e, c, targets, impl=IMPL, reduction="none", ignore_index=IGNORE_INDEX
    )
    assert loss.shape == targets.shape
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
    loss.backward(upstream)
    _assert_grad(e.grad, expected_de)
    _assert_grad(c.grad, expected_dc.to(c.dtype))
    assert torch.count_nonzero(loss[targets == IGNORE_INDEX]) == 0
    assert torch.count_nonzero(e.grad[targets == IGNORE_INDEX]) == 0
    # Check the small tail independently so aggregate norms cannot hide its loss.
    _assert_grad(e.grad.flatten(0, -2)[chunk_size:], expected_de.flatten(0, -2)[chunk_size:])


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("all_ignored", [False, True])
def test_reductions_and_ignored_tokens(apex, reduction, all_ignored):
    e, c, targets, upstream = _inputs()
    if all_ignored:
        targets.fill_(IGNORE_INDEX)
    if reduction != "none":
        upstream = torch.tensor(-0.75, device=e.device)
    expected_loss, expected_de, expected_dc = _reference(e, c, targets, upstream, reduction)

    loss = linear_cross_entropy(
        e, c, targets, impl=IMPL, reduction=reduction, ignore_index=IGNORE_INDEX
    )
    assert loss.shape == (targets.shape if reduction == "none" else torch.Size([]))
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3, equal_nan=True)
    if all_ignored:
        if reduction == "mean":
            assert torch.isnan(loss)
        else:
            assert torch.count_nonzero(loss) == 0
    loss.backward(upstream)
    _assert_grad(e.grad, expected_de)
    _assert_grad(c.grad, expected_dc.to(c.dtype))
    assert torch.count_nonzero(e.grad[targets == IGNORE_INDEX]) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_shared_buffer_accumulates_across_outstanding_graphs(apex, dtype):
    e, c, targets, upstream = _inputs(dtype)
    e2, _, targets2, upstream2 = _inputs(dtype)
    batches = [(e, targets, upstream), (e2, targets2, upstream2)]
    references = [_reference(x, c, y, weight) for x, y, weight in batches]
    buffer = torch.full_like(c, 0.125, dtype=torch.float32)
    seen_grads = []
    c.register_hook(lambda grad: seen_grads.append(grad.detach().clone()))
    # Both graphs hold the same caller-owned buffer, through a classifier view.
    losses = [
        linear_cross_entropy(
            x,
            c.view_as(c),
            y,
            impl=IMPL,
            reduction="none",
            ignore_index=IGNORE_INDEX,
            c_grad_buffer=buffer,
        )
        for x, y, _ in batches
    ]
    torch.testing.assert_close(buffer, torch.full_like(buffer, 0.125), atol=0, rtol=0)
    buffer.add_(0.25)
    expected_buffer = buffer.clone()
    for index, (loss, (x, _, weight), reference) in enumerate(
        zip(losses, batches, references), start=1
    ):
        expected_loss, expected_de, expected_dc = reference
        before = buffer.clone()
        torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
        loss.backward(weight)
        expected_buffer.add_(expected_dc)
        # Check each increment separately; a nonzero initial buffer must not
        # mask a missing, overwritten, or low-precision classifier gradient.
        _assert_grad(buffer - before, expected_dc)
        _assert_grad(buffer, expected_buffer)
        _assert_grad(x.grad, expected_de)
        assert len(seen_grads) == index
        _assert_grad(seen_grads[-1], torch.zeros_like(c))
        _assert_grad(c.grad, torch.zeros_like(c))
    assert buffer.dtype == torch.float32
    assert not buffer.requires_grad and buffer.grad_fn is None
    assert torch.any(buffer != buffer.to(dtype).float())


def test_bf16_shared_buffer_rounds_once_after_all_chunks(apex, monkeypatch):
    # With CCE_CHUNK_SIZE=256, each graph has two full chunks and a six-token tail.
    e, c, targets, upstream = _inputs(chunk_size=512)
    e2, _, targets2, upstream2 = _inputs(chunk_size=512)
    batches = [(e, targets, upstream), (e2, targets2, upstream2)]
    references = [_reference(x, c, y, weight) for x, y, weight in batches]
    buffer = torch.full_like(c, 0.125)
    before = buffer.clone()
    seen_grads = []
    c.register_hook(lambda grad: seen_grads.append(grad.detach().clone()))
    scratches, snapshots, chunk_sizes = [], [], []
    kernel = apex.wgrad_gemm_accum_fp32

    def capture_scratch(x, dz, scratch):
        assert x.dtype == dz.dtype == torch.bfloat16
        assert scratch.dtype == torch.float32
        assert scratch.shape == c.shape and scratch.device == c.device
        assert scratch.is_contiguous()
        assert not scratch.requires_grad and scratch.grad_fn is None
        assert scratch.data_ptr() != buffer.data_ptr()
        torch.testing.assert_close(buffer, before, atol=0, rtol=0)
        if not snapshots:
            assert torch.count_nonzero(scratch) == 0
            assert all(scratch.data_ptr() != previous.data_ptr() for previous in scratches)
            scratches.append(scratch)
        else:
            assert scratch.data_ptr() == scratches[-1].data_ptr()
            torch.testing.assert_close(scratch, snapshots[-1], atol=0, rtol=0)
        result = kernel(x, dz, scratch)
        snapshots.append(scratch.clone())
        chunk_sizes.append(x.shape[0])
        # Even the final APEX call must accumulate into scratch, not the BF16 sink.
        torch.testing.assert_close(buffer, before, atol=0, rtol=0)
        return result

    monkeypatch.setattr(apex, "wgrad_gemm_accum_fp32", capture_scratch)
    losses = [
        linear_cross_entropy(
            x,
            c.view_as(c),
            y,
            impl=IMPL,
            reduction="none",
            ignore_index=IGNORE_INDEX,
            c_grad_buffer=buffer,
        )
        for x, y, _ in batches
    ]
    assert not scratches
    torch.testing.assert_close(buffer, before, atol=0, rtol=0)
    # Mutating the shared sink after both forwards must not invalidate either graph.
    buffer.add_(0.25)
    for index, (loss, (x, _, weight), reference) in enumerate(
        zip(losses, batches, references), start=1
    ):
        before = buffer.clone()
        snapshots.clear()
        chunk_sizes.clear()
        expected_loss, expected_de, expected_dc = reference
        assert loss.dtype == torch.float32
        torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
        loss.backward(weight)
        assert chunk_sizes == [256, 256, 6]
        assert len(scratches) == index
        # Keep the independent strict FP32 gradient gate; only the storage oracle
        # uses the captured APEX sum to avoid conflating GEMM error with rounding.
        _assert_grad(snapshots[-1], expected_dc)
        expected_buffer = (before.float() + snapshots[-1]).to(buffer.dtype)
        torch.testing.assert_close(buffer, expected_buffer, atol=0, rtol=0)
        rounded_each_chunk = before.clone()
        previous = torch.zeros_like(snapshots[0])
        for snapshot in snapshots:
            rounded_each_chunk = (rounded_each_chunk.float() + (snapshot - previous)).to(
                buffer.dtype
            )
            previous = snapshot
        assert torch.any(expected_buffer != rounded_each_chunk)
        rounded_dc_first = (before.float() + snapshots[-1].bfloat16().float()).bfloat16()
        assert torch.any(expected_buffer != rounded_dc_first)
        _assert_grad(x.grad, expected_de)
        assert len(seen_grads) == index
        _assert_grad(seen_grads[-1], torch.zeros_like(c))
        _assert_grad(c.grad, torch.zeros_like(c))
    assert buffer.dtype == torch.bfloat16
    assert not buffer.requires_grad and buffer.grad_fn is None


@pytest.mark.parametrize("buffer_dtype", [torch.float32, torch.bfloat16])
def test_all_ignored_preserves_buffer(apex, buffer_dtype):
    e, c, targets, upstream = _inputs()
    targets.fill_(IGNORE_INDEX)
    buffer = torch.randn_like(c, dtype=buffer_dtype)
    before = buffer.clone()
    loss = linear_cross_entropy(
        e,
        c,
        targets,
        impl=IMPL,
        reduction="none",
        ignore_index=IGNORE_INDEX,
        c_grad_buffer=buffer,
    )
    torch.testing.assert_close(buffer, before, atol=0, rtol=0)
    loss.backward(upstream)
    assert torch.count_nonzero(loss) == 0
    _assert_grad(e.grad, torch.zeros_like(e))
    _assert_grad(c.grad, torch.zeros_like(c))
    torch.testing.assert_close(buffer, before, atol=0, rtol=0)


@pytest.mark.parametrize("frozen", ["classifier", "embeddings"])
def test_frozen_inputs_and_default_chunk_size(gpu, monkeypatch, frozen):
    monkeypatch.delenv("CCE_CHUNK_SIZE")
    e, c, targets, upstream = _inputs(chunk_size=1024)
    expected_loss, expected_de, expected_dc = _reference(e, c, targets, upstream)
    if frozen == "classifier":
        c.requires_grad_(False)
        # dE-only execution should not even import APEX.
        monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", None)
    else:
        pytest.importorskip("fused_weight_gradient_mlp_cuda")
        e.requires_grad_(False)
    loss = linear_cross_entropy(
        e, c, targets, impl=IMPL, reduction="none", ignore_index=IGNORE_INDEX
    )
    torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
    loss.backward(upstream)
    if frozen == "classifier":
        assert c.grad is None
        _assert_grad(e.grad, expected_de)
    else:
        assert e.grad is None
        _assert_grad(c.grad, expected_dc.to(c.dtype))


@pytest.mark.parametrize("entrypoint", ["public", "direct"])
@pytest.mark.parametrize("invalid_buffer", ["object", "tensor"])
def test_no_grad_ignores_invalid_buffer(gpu, monkeypatch, entrypoint, invalid_buffer):
    e, c, targets, _ = _inputs()
    # This tensor violates device, dtype, shape, and requires_grad constraints.
    buffer = object() if invalid_buffer == "object" else torch.ones(1, requires_grad=True)
    monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", None)
    with torch.no_grad():
        expected = F.cross_entropy(
            F.linear(e, c).flatten(0, -2).float(),
            targets.flatten(),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).reshape(targets.shape)
        if entrypoint == "public":
            actual = linear_cross_entropy(
                e,
                c,
                targets,
                impl=IMPL,
                reduction="none",
                ignore_index=IGNORE_INDEX,
                c_grad_buffer=buffer,
            )
        else:
            actual = chunked_linear_cross_entropy(
                e, c, targets, ignore_index=IGNORE_INDEX, c_grad_buffer=buffer
            )
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
    assert not actual.requires_grad and actual.grad_fn is None
    assert e.grad is None and c.grad is None
    if isinstance(buffer, torch.Tensor):
        torch.testing.assert_close(buffer, torch.ones_like(buffer), atol=0, rtol=0)
        assert buffer.grad is None


@pytest.mark.parametrize("option", ["bias", "softcap", "shift", "return_lse", "reduction"])
def test_unsupported_options(gpu, option):
    e, c, targets, _ = _inputs()
    values = {
        "bias": torch.zeros(c.shape[0], device=c.device, dtype=c.dtype),
        "softcap": 20.0,
        "shift": 1,
        "return_lse": True,
        "reduction": "batchmean",
    }
    match = "Unsupported reduction" if option == "reduction" else "torch_chunked_exact requires"
    with pytest.raises(ValueError, match=match):
        linear_cross_entropy(e, c, targets, impl=IMPL, **{option: values[option]})


@pytest.mark.parametrize("chunk_size", ["0", "255", "257", "32768", "not-an-int"])
def test_invalid_chunk_size(gpu, monkeypatch, chunk_size):
    monkeypatch.setenv("CCE_CHUNK_SIZE", chunk_size)
    e, c, targets, _ = _inputs()
    match = "invalid literal" if chunk_size == "not-an-int" else "CCE_CHUNK_SIZE must be one of"
    with pytest.raises(ValueError, match=match):
        linear_cross_entropy(e, c, targets, impl=IMPL)


@pytest.mark.parametrize(
    "invalid",
    [
        "frozen_c",
        "requires_grad",
        "cpu",
        "shape",
        "fp16",
        "mismatched_dtype",
        "fp64",
        "noncontiguous",
    ],
)
def test_invalid_grad_buffer(gpu, invalid):
    e, c, targets, _ = _inputs()
    buffer = torch.zeros_like(c, dtype=torch.float32)
    if invalid == "frozen_c":
        c.requires_grad_(False)
    elif invalid == "requires_grad":
        buffer.requires_grad_()
    elif invalid == "cpu":
        buffer = buffer.cpu()
    elif invalid == "shape":
        buffer = buffer[:-1]
    elif invalid == "fp16":
        buffer = buffer.half()
    elif invalid == "mismatched_dtype":
        e = e.detach().half().requires_grad_()
        c = c.detach().half().requires_grad_()
        buffer = buffer.bfloat16()
    elif invalid == "fp64":
        buffer = buffer.double()
    elif invalid == "noncontiguous":
        buffer = torch.zeros(c.shape[1], c.shape[0], device=c.device).T
    with pytest.raises(ValueError, match="detached, contiguous CUDA FP32/BF16 classifier buffer"):
        linear_cross_entropy(e, c, targets, impl=IMPL, c_grad_buffer=buffer)
