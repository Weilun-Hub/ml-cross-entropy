# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import os
import sys

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from cut_cross_entropy import linear_cross_entropy
from cut_cross_entropy.chunked_exact import chunked_linear_cross_entropy

pytestmark = pytest.mark.skipif(
    os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1",
    reason="Set CCE_INTEGRATION_GPU_TESTS=1 to run GPU integration tests",
)

CHUNK_SIZE = 256
IGNORE_INDEX = -7


@pytest.fixture
def gpu(monkeypatch):
    # Capability checks and optional APEX imports must stay out of collection.
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("Requires an Ampere or newer CUDA GPU")
    torch.manual_seed(123)
    monkeypatch.setenv("CCE_CHUNK_SIZE", str(CHUNK_SIZE))
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)


@pytest.fixture
def apex(gpu):
    return pytest.importorskip("fused_weight_gradient_mlp_cuda")


def _inputs(dtype):
    # 262 tokens: one full chunk and a six-token tail, with strided leaves.
    e = (torch.randn(2, 131, 64, device="cuda", dtype=dtype) / 8)[..., ::2]
    c = (torch.randn(96, 64, device="cuda", dtype=dtype) / 8)[:, ::2]
    targets = torch.randint(96, (2, 262), device="cuda")[:, ::2]
    upstream = torch.randn(2, 262, device="cuda")[:, ::2]
    targets[0, 1] = targets[-1, -1] = IGNORE_INDEX
    assert all(not t.is_contiguous() for t in (e, c, targets, upstream))
    return e.detach().requires_grad_(), c.detach().requires_grad_(), targets, upstream


def _reference(e, c, targets, upstream):
    # Match the adjacent test's independent loss and FP32 wgrad oracle.
    ref_e = e.detach().contiguous().requires_grad_()
    with torch.autocast(device_type="cuda", enabled=False):
        logits = F.linear(ref_e.flatten(0, -2), c.detach().contiguous())
        loss = F.cross_entropy(
            logits.float(), targets.flatten(), ignore_index=IGNORE_INDEX, reduction="none"
        ).reshape(targets.shape)
        de, dz = torch.autograd.grad(loss, (ref_e, logits), grad_outputs=upstream)
        dc = dz.float().T @ ref_e.detach().flatten(0, -2).float()
    return loss.detach(), de, dc


def _predictions(e, c, targets):
    # Exact argmax comparisons need the same GEMM shapes, including the tail.
    # A full-batch GEMM can round differently and change a near-tied winner.
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        flat = e.contiguous().flatten(0, -2)
        return torch.cat(
            [F.linear(x, c.contiguous()).argmax(-1) for x in flat.split(CHUNK_SIZE)]
        ).reshape(targets.shape)


def _assert_grad(actual, expected):
    # Keep the existing 1% relative-L2 gate, including a strict zero case.
    assert actual is not None
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    norm = torch.linalg.vector_norm(expected.float())
    if norm == 0:
        assert torch.count_nonzero(actual) == 0
    else:
        rel_l2 = torch.linalg.vector_norm(actual.float() - expected.float()) / norm
        assert rel_l2.item() < 0.01, f"gradient relL2={rel_l2.item():.6g}"


def _assert_predictions(actual, expected, targets):
    assert actual.shape == targets.shape and actual.dtype == torch.int64
    assert actual.device == targets.device
    assert not actual.requires_grad and actual.grad_fn is None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # Ignored CE rows must still receive the actual classifier prediction.
    ignored = targets == IGNORE_INDEX
    torch.testing.assert_close(actual[ignored], expected[ignored], atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype,buffer_dtype",
    [
        (torch.bfloat16, None),
        (torch.float16, None),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("use_reentrant", [None, True, False])
def test_loss_gradient_and_prediction_parity(apex, dtype, buffer_dtype, use_reentrant):
    e, c, targets, upstream = _inputs(dtype)
    expected_loss, expected_de, expected_dc = _reference(e, c, targets, upstream)
    expected_predictions = _predictions(e, c, targets)
    results = []
    for return_predictions in (False, True):
        x = e.detach().requires_grad_()
        weight = c.detach().requires_grad_()
        buffer = None if buffer_dtype is None else torch.zeros_like(c, dtype=buffer_dtype)

        def forward(x, weight):
            return chunked_linear_cross_entropy(
                x,
                weight,
                targets,
                ignore_index=IGNORE_INDEX,
                c_grad_buffer=buffer,
                return_predictions=return_predictions,
            )

        if use_reentrant is None:
            output = forward(x, weight)
        else:
            output = checkpoint(forward, x, weight, use_reentrant=use_reentrant)
        if return_predictions:
            assert isinstance(output, tuple) and len(output) == 2
            loss, predictions = output
            _assert_predictions(predictions, expected_predictions, targets)
        else:
            assert isinstance(output, torch.Tensor)
            loss = output
        assert loss.shape == targets.shape and loss.dtype == torch.float32
        torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
        if buffer is not None:
            assert torch.count_nonzero(buffer) == 0
        loss.backward(upstream)
        _assert_grad(x.grad, expected_de)
        _assert_grad(x.grad.flatten(0, -2)[CHUNK_SIZE:], expected_de.flatten(0, -2)[CHUNK_SIZE:])
        assert torch.count_nonzero(loss[targets == IGNORE_INDEX]) == 0
        assert torch.count_nonzero(x.grad[targets == IGNORE_INDEX]) == 0
        if buffer is None:
            _assert_grad(weight.grad, expected_dc.to(dtype))
        else:
            _assert_grad(weight.grad, torch.zeros_like(weight))
            _assert_grad(buffer, expected_dc.to(buffer_dtype))
            assert not buffer.requires_grad and buffer.grad_fn is None
        results.append((loss.detach(), x.grad, weight.grad, buffer))

    # Turning predictions on must not perturb loss, gradients, or accumulation.
    for without_predictions, with_predictions in zip(*results):
        if without_predictions is None:
            assert with_predictions is None
        else:
            torch.testing.assert_close(with_predictions, without_predictions, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_frozen_classifier_and_public_default(gpu, monkeypatch, dtype):
    e, c, targets, upstream = _inputs(dtype)
    c.requires_grad_(False)
    monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", None)
    expected_loss, expected_de, _ = _reference(e, c, targets, upstream)
    expected_predictions = _predictions(e, c, targets)
    results = []
    for mode in ("default", "false", "true", "public"):
        x = e.detach().requires_grad_()
        if mode == "public":
            output = linear_cross_entropy(
                x,
                c,
                targets,
                impl="torch_chunked_exact",
                reduction="none",
                ignore_index=IGNORE_INDEX,
            )
        else:
            options = {} if mode == "default" else {"return_predictions": mode == "true"}
            output = chunked_linear_cross_entropy(
                x, c, targets, ignore_index=IGNORE_INDEX, **options
            )
        if mode == "true":
            loss, predictions = output
            _assert_predictions(predictions, expected_predictions, targets)
        else:
            assert isinstance(output, torch.Tensor)
            loss = output
        torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
        loss.backward(upstream)
        _assert_grad(x.grad, expected_de)
        assert c.grad is None
        results.append((loss.detach(), x.grad))
    for loss, de in results[1:]:
        torch.testing.assert_close(loss, results[0][0], atol=0, rtol=0)
        torch.testing.assert_close(de, results[0][1], atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("all_ignored", [False, True])
def test_no_grad_ties_and_ignored_predictions(gpu, monkeypatch, dtype, all_ignored):
    e, c, targets, _ = _inputs(dtype)
    # Positive rows tie at classes 3 and 7; zero rows tie across the vocabulary.
    with torch.no_grad():
        e.zero_()
        e[..., 0] = 1
        e[0, 0] = e[-1, -2] = 0
        c.zero_()
        c[3, 0] = c[7, 0] = 2
        if all_ignored:
            targets.fill_(IGNORE_INDEX)
    expected_predictions = torch.full_like(targets, 3)
    expected_predictions[0, 0] = expected_predictions[-1, -2] = 0
    torch.testing.assert_close(_predictions(e, c, targets), expected_predictions, atol=0, rtol=0)
    buffer = torch.ones_like(c, dtype=torch.float32)
    monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", None)
    with torch.no_grad():
        plain = chunked_linear_cross_entropy(
            e,
            c,
            targets,
            ignore_index=IGNORE_INDEX,
            c_grad_buffer=buffer,
            return_predictions=False,
        )
        loss, predictions = chunked_linear_cross_entropy(
            e,
            c,
            targets,
            ignore_index=IGNORE_INDEX,
            c_grad_buffer=buffer,
            return_predictions=True,
        )
    assert loss.shape == targets.shape and loss.dtype == torch.float32
    assert not loss.requires_grad and loss.grad_fn is None
    assert not plain.requires_grad and plain.grad_fn is None
    torch.testing.assert_close(loss, plain, atol=0, rtol=0)
    _assert_predictions(predictions, expected_predictions, targets)
    assert torch.count_nonzero(loss[targets == IGNORE_INDEX]) == 0
    torch.testing.assert_close(buffer, torch.ones_like(buffer), atol=0, rtol=0)
    assert e.grad is None and c.grad is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("save_normalizer", [False, True])
def test_forward_reuses_projection_and_saves_only_inputs(gpu, monkeypatch, dtype, save_normalizer):
    monkeypatch.delenv("CCE_SAVE_LOGSUMEXP", raising=False)
    if save_normalizer:
        monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", "1")
    e, c, targets, _ = _inputs(dtype)
    c.requires_grad_(False)
    expected_predictions = _predictions(e, c, targets)
    linear = F.linear
    calls = []
    saved = []

    def counted_linear(x, weight, *args, **kwargs):
        calls.append((tuple(x.shape), tuple(weight.shape), x.dtype))
        return linear(x, weight, *args, **kwargs)

    def pack(tensor):
        # Store metadata only: the test must not itself retain full logits.
        saved.append((tuple(tensor.shape), tensor.dtype))
        return tensor

    monkeypatch.setattr(F, "linear", counted_linear)
    results = []
    for return_predictions in (False, True):
        calls.clear()
        saved.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            output = chunked_linear_cross_entropy(
                e,
                c,
                targets,
                ignore_index=IGNORE_INDEX,
                return_predictions=return_predictions,
            )
        assert calls == [((256, 32), (96, 32), dtype), ((6, 32), (96, 32), dtype)]
        # This excludes full [262, 96] logits, logits chunks, and their FP32 casts.
        expected_saved = [
            ((262, 32), dtype),
            ((96, 32), dtype),
            ((262,), torch.int64),
        ]
        if save_normalizer:
            expected_saved.append(((2, 262), torch.float32))
        assert saved == expected_saved
        if return_predictions:
            loss, predictions = output
            _assert_predictions(predictions, expected_predictions, targets)
        else:
            assert isinstance(output, torch.Tensor)
            loss = output
        results.append(loss.detach())
    torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)
