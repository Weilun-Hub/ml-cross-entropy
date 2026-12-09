# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import os
import sys
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import cut_cross_entropy.chunked_exact as chunked

pytestmark = pytest.mark.skipif(
    os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1",
    reason="Set CCE_INTEGRATION_GPU_TESTS=1 to run GPU integration tests",
)

CHUNK_SIZE = 256
IGNORE_INDEX = -7


@pytest.fixture
def gpu(monkeypatch):
    # Keep CUDA capability checks and the optional APEX import out of collection.
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("Requires an Ampere or newer CUDA GPU")
    torch.manual_seed(123)
    monkeypatch.setenv("CCE_CHUNK_SIZE", str(CHUNK_SIZE))
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)


@pytest.fixture
def apex(gpu):
    return pytest.importorskip("fused_weight_gradient_mlp_cuda")


def _inputs(dtype=torch.bfloat16):
    # Strided leaves, signed noncontiguous upstream, and a six-token tail.
    e = (torch.randn(2, 131, 64, device="cuda", dtype=dtype) / 8)[..., ::2]
    c = (torch.randn(96, 64, device="cuda", dtype=dtype) / 8)[:, ::2]
    targets = torch.randint(96, (2, 262), device="cuda")[:, ::2]
    upstream = torch.randn(2, 262, device="cuda")[:, ::2]
    targets[0, 1] = targets[-1, -1] = IGNORE_INDEX
    assert all(not t.is_contiguous() for t in (e, c, targets, upstream))
    assert (upstream > 0).any() and (upstream < 0).any()
    return e.detach().requires_grad_(), c.detach().requires_grad_(), targets, upstream


def _reference(e, c, targets, upstream):
    # Independent stable native CE: low-precision projection, FP32 loss, and
    # FP32 wgrad accumulation from the low-precision dZ, matching the APEX sink.
    ref_e = e.detach().contiguous().requires_grad_()
    with torch.autocast(device_type="cuda", enabled=False):
        logits = F.linear(ref_e.flatten(0, -2), c.detach().contiguous())
        loss = F.cross_entropy(
            logits.float(), targets.flatten(), ignore_index=IGNORE_INDEX, reduction="none"
        ).reshape(targets.shape)
        de, dz = torch.autograd.grad(loss, (ref_e, logits), grad_outputs=upstream)
        dc = dz.float().T @ ref_e.detach().flatten(0, -2).float()
    return loss.detach(), de, dc


def _assert_grad(actual, expected):
    assert actual is not None
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    norm = torch.linalg.vector_norm(expected.float())
    if norm == 0:
        assert torch.count_nonzero(actual) == 0
    else:
        rel_l2 = torch.linalg.vector_norm(actual.float() - expected.float()) / norm
        assert rel_l2.item() < 0.01, f"gradient relL2={rel_l2.item():.6g}"


def test_saved_normalizer_mixed_view_and_precision_guards(apex, monkeypatch):
    """Packed tails and different upstream bases must not exhaust Dynamo's cache."""
    monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", "1")
    for allow_tf32 in (False, True):
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", allow_tf32)
        for dtype in (torch.bfloat16, torch.float16):
            for weighted in (True, False):
                e, c, targets, upstream = _inputs(dtype)
                with torch.no_grad():
                    reference = F.cross_entropy(
                        F.linear(e, c).float().flatten(0, -2),
                        targets.flatten(),
                        ignore_index=IGNORE_INDEX,
                        reduction="none",
                    ).reshape(targets.shape)
                loss = chunked.chunked_linear_cross_entropy(
                    e, c, targets, ignore_index=IGNORE_INDEX
                )
                torch.testing.assert_close(loss, reference, rtol=1e-3, atol=1e-3)
                if weighted:
                    loss.backward(upstream)
                else:
                    loss.mean().backward()
                assert torch.isfinite(e.grad).all() and torch.isfinite(c.grad).all()


def _compare_modes(monkeypatch, e, c, targets, upstream, buffer_dtype=None, reentrant=None):
    expected_loss, expected_de, expected_dc = _reference(e, c, targets, upstream)
    results = []
    for flag in ("0", "1"):
        monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", flag)
        x = e.detach().requires_grad_(e.requires_grad)
        weight = c.detach().requires_grad_(c.requires_grad)
        buffer = None if buffer_dtype is None else torch.zeros_like(c, dtype=buffer_dtype)

        def forward(x, weight):
            return chunked.chunked_linear_cross_entropy(
                x,
                weight,
                targets,
                ignore_index=IGNORE_INDEX,
                c_grad_buffer=buffer,
                return_predictions=True,
            )

        if reentrant is None:
            loss, predictions = forward(x, weight)
        else:
            loss, predictions = checkpoint(forward, x, weight, use_reentrant=reentrant)
        assert loss.shape == targets.shape and loss.dtype == torch.float32
        torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
        assert predictions.dtype == torch.int64 and predictions.shape == targets.shape
        assert not predictions.requires_grad and predictions.grad_fn is None
        if buffer is not None:
            assert torch.count_nonzero(buffer) == 0
        loss.backward(upstream)
        assert torch.count_nonzero(loss[targets == IGNORE_INDEX]) == 0
        if x.requires_grad:
            _assert_grad(x.grad, expected_de)
            _assert_grad(
                x.grad.flatten(0, -2)[CHUNK_SIZE:],
                expected_de.flatten(0, -2)[CHUNK_SIZE:],
            )
            assert torch.count_nonzero(x.grad[targets == IGNORE_INDEX]) == 0
        else:
            assert x.grad is None
        if not weight.requires_grad:
            assert weight.grad is None
        elif buffer is None:
            _assert_grad(weight.grad, expected_dc.to(c.dtype))
        else:
            _assert_grad(weight.grad, torch.zeros_like(weight))
            _assert_grad(buffer, expected_dc.to(buffer_dtype))
            assert not buffer.requires_grad and buffer.grad_fn is None
        results.append((loss.detach(), x.grad, weight.grad, buffer, predictions))
    torch.testing.assert_close(results[1][0], results[0][0], atol=1e-3, rtol=1e-3)
    for saved, recomputed in zip(results[1][1:4], results[0][1:4]):
        if recomputed is None:
            assert saved is None
        else:
            _assert_grad(saved, recomputed)
    # The normalizer flag must not change argmax IDs, including ignored rows.
    torch.testing.assert_close(results[1][-1], results[0][-1], atol=0, rtol=0)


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
@pytest.mark.parametrize("all_ignored", [False, True])
def test_saved_and_recomputed_normalizer_parity(
    apex, monkeypatch, dtype, buffer_dtype, all_ignored
):
    e, c, targets, upstream = _inputs(dtype)
    if all_ignored:
        targets.fill_(IGNORE_INDEX)
    _compare_modes(monkeypatch, e, c, targets, upstream, buffer_dtype)


@pytest.mark.parametrize(
    "dtype,frozen",
    [
        (torch.bfloat16, "classifier"),
        (torch.float16, "classifier"),
        (torch.bfloat16, "embeddings"),
    ],
)
def test_single_trainable_input(gpu, monkeypatch, dtype, frozen):
    e, c, targets, upstream = _inputs(dtype)
    if frozen == "classifier":
        c.requires_grad_(False)
        monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", None)
    else:
        pytest.importorskip("fused_weight_gradient_mlp_cuda")
        e.requires_grad_(False)
    _compare_modes(monkeypatch, e, c, targets, upstream)


@pytest.mark.parametrize("use_reentrant", [True, False])
@pytest.mark.parametrize("buffer_dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_normalizer_parity(apex, monkeypatch, use_reentrant, buffer_dtype):
    _compare_modes(monkeypatch, *_inputs(), buffer_dtype=buffer_dtype, reentrant=use_reentrant)


@pytest.mark.parametrize("flag", [None, "0", "1"], ids=["default", "recomputed", "saved"])
@pytest.mark.parametrize("frozen", ["classifier", "embeddings"])
def test_saved_tensor_budget_and_backward_path(gpu, monkeypatch, flag, frozen):
    if flag is None:
        monkeypatch.delenv("CCE_SAVE_LOGSUMEXP", raising=False)
    else:
        monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", flag)
    e, c, targets, upstream = _inputs()
    if frozen == "classifier":
        c.requires_grad_(False)
        monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", None)
    else:
        pytest.importorskip("fused_weight_gradient_mlp_cuda")
        e.requires_grad_(False)
    expected_loss, expected_de, expected_dc = _reference(e, c, targets, upstream)
    metadata, stats, calls = [], [], []
    saved_mode = flag == "1"

    def pack(tensor):
        metadata.append((tuple(tensor.shape), tensor.dtype, tensor.numel() * tensor.element_size()))
        if tensor.shape == (2, targets.numel()):
            stats.append(tensor.detach().clone())
        return tensor

    def forbidden(*args, **kwargs):
        pytest.fail("The invocation used the wrong normalizer path")

    forward_name = "_loss_and_normalizer" if saved_mode else "_loss"
    backward_name = "_logit_gradient_from_normalizer" if saved_mode else "_logit_gradient"
    original_forward = getattr(chunked, forward_name)
    original_backward = getattr(chunked, backward_name)

    def forward_spy(logits, *args):
        calls.append(("forward", logits.shape[0]))
        return original_forward(logits, *args)

    def backward_spy(logits, *args):
        calls.append(("backward", logits.shape[0]))
        return original_backward(logits, *args)

    monkeypatch.setattr(chunked, forward_name, forward_spy)
    monkeypatch.setattr(chunked, backward_name, backward_spy)
    monkeypatch.setattr(chunked, "_loss" if saved_mode else "_loss_and_normalizer", forbidden)
    monkeypatch.setattr(
        chunked, "_logit_gradient" if saved_mode else "_logit_gradient_from_normalizer", forbidden
    )
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = chunked.chunked_linear_cross_entropy(e, c, targets, ignore_index=IGNORE_INDEX)
    expected_metadata = [
        ((262, 32), e.dtype, 262 * 32 * 2),
        ((96, 32), c.dtype, 96 * 32 * 2),
        ((262,), torch.int64, 262 * 8),
    ]
    if saved_mode:
        expected_metadata.append(((2, 262), torch.float32, 2 * 262 * 4))
    # Exact list and byte budget exclude full logits, chunks, casts, and a
    # redundant single LSE. Hooks keep metadata only, apart from the small stats.
    assert metadata == expected_metadata
    assert len(stats) == int(saved_mode)
    if saved_mode:
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            logits = torch.cat(
                [
                    F.linear(x, c.contiguous()).float()
                    for x in e.contiguous().flatten(0, -2).split(CHUNK_SIZE)
                ]
            )
            row_max = logits.amax(-1)
            shifted_lse = torch.logsumexp(logits - row_max[:, None], dim=-1)
            torch.testing.assert_close(stats[0][0], row_max, atol=0, rtol=0)
            torch.testing.assert_close(stats[0][1], shifted_lse, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
    loss.backward(upstream)
    if frozen == "classifier":
        _assert_grad(e.grad, expected_de)
        assert c.grad is None
    else:
        _assert_grad(c.grad, expected_dc.to(c.dtype))
        assert e.grad is None
    assert calls == [("forward", 256), ("forward", 6), ("backward", 256), ("backward", 6)]


@pytest.mark.parametrize("flag", ["0", "1"])
@pytest.mark.parametrize("context", ["no_grad", "frozen_inputs"])
def test_no_grad_uses_old_loss_without_saving_stats(gpu, monkeypatch, flag, context):
    monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", flag)
    monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", None)
    e, c, targets, _ = _inputs()
    if context == "frozen_inputs":
        e.requires_grad_(False)
        c.requires_grad_(False)
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        expected = F.cross_entropy(
            F.linear(e, c).flatten(0, -2).float(),
            targets.flatten(),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).reshape(targets.shape)
    saved, calls = [], []
    old_loss = chunked._loss

    def forbidden(*args, **kwargs):
        pytest.fail("No-grad execution must not compute saved normalizers")

    def counted_loss(logits, *args):
        calls.append(logits.shape[0])
        return old_loss(logits, *args)

    def pack(tensor):
        saved.append((tuple(tensor.shape), tensor.dtype))
        return tensor

    monkeypatch.setattr(chunked, "_loss_and_normalizer", forbidden)
    monkeypatch.setattr(chunked, "_loss", counted_loss)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        with torch.no_grad() if context == "no_grad" else nullcontext():
            loss = chunked.chunked_linear_cross_entropy(e, c, targets, ignore_index=IGNORE_INDEX)
    assert saved == []
    assert calls == [256, 6]
    assert not loss.requires_grad and loss.grad_fn is None
    assert e.grad is None and c.grad is None
    torch.testing.assert_close(loss, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("sign", [-1, 1])
def test_large_finite_common_offset(apex, monkeypatch, sign):
    e, c, targets, upstream = _inputs()
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        e[..., 0] = 1
        c[:, 0] = sign * 2**40
        logits = F.linear(e, c).float()
        assert torch.isfinite(logits).all()
        row_max = logits.amax(-1)
        torch.testing.assert_close(logits, row_max[..., None].expand_as(logits), atol=0, rtol=0)
        # Demonstrate that this fixture erases log(V) in a single FP32 LSE.
        single_lse = torch.logsumexp(logits, dim=-1)
        assert torch.count_nonzero(single_lse - row_max) == 0
        native = F.cross_entropy(
            logits.flatten(0, -2),
            targets.flatten(),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).reshape(targets.shape)
        log_vocab = torch.tensor(c.shape[0], device=e.device, dtype=torch.float32).log()
        torch.testing.assert_close(
            native[targets != IGNORE_INDEX],
            log_vocab.expand_as(native[targets != IGNORE_INDEX]),
            atol=1e-3,
            rtol=1e-3,
        )
    _compare_modes(monkeypatch, e, c, targets, upstream, buffer_dtype=torch.float32)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_normalizer_mode_is_captured_for_each_outstanding_graph(gpu, monkeypatch, dtype):
    e, c, targets, upstream = _inputs(dtype)
    c.requires_grad_(False)
    expected_loss, expected_de, _ = _reference(e, c, targets, upstream)
    graphs, calls = [], []
    old_backward = chunked._logit_gradient
    saved_backward = chunked._logit_gradient_from_normalizer

    def recomputed_spy(*args):
        calls.append("0")
        return old_backward(*args)

    def saved_spy(*args):
        calls.append("1")
        return saved_backward(*args)

    monkeypatch.setattr(chunked, "_logit_gradient", recomputed_spy)
    monkeypatch.setattr(chunked, "_logit_gradient_from_normalizer", saved_spy)
    for flag in ("0", "1"):
        monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", flag)
        x = e.detach().requires_grad_()
        loss = chunked.chunked_linear_cross_entropy(x, c, targets, ignore_index=IGNORE_INDEX)
        torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
        graphs.append((flag, x, loss))
    for flag, x, loss in reversed(graphs):
        monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", "1" if flag == "0" else "0")
        calls.clear()
        loss.backward(upstream)
        assert calls == [flag, flag]
        _assert_grad(x.grad, expected_de)


def test_invalid_normalizer_flags(monkeypatch):
    # Validation is CPU-safe and must reject malformed flags before any APEX import.
    monkeypatch.setenv("CCE_CHUNK_SIZE", str(CHUNK_SIZE))
    monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", None)
    for flag in ("", "-1", "2", "true", "0.0", " 1"):
        monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", flag)
        for require_weight_grad in (False, True):
            with pytest.raises(ValueError, match="CCE_SAVE_LOGSUMEXP must be 0 or 1"):
                chunked.validate_chunked_runtime(require_weight_grad=require_weight_grad)
