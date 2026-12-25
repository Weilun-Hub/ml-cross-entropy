"""Case C regression tests, including an optional CUDA/APEX run."""

import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import cut_cross_entropy.chunked_exact as ce


@pytest.mark.parametrize("flag,logits,save", [("yes", "1", "1"), ("1", "0", "1"), ("1", "1", "0")])
def test_target_grad_settings(monkeypatch, flag, logits, save):
    monkeypatch.setenv("CCE_FP32_TARGET_GRAD", flag)
    monkeypatch.setenv("CCE_FP32_LOGITS", logits)
    monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", save)
    with pytest.raises(ValueError, match="CCE_FP32_TARGET_GRAD"):
        ce.validate_chunked_runtime(False)


def _cpu_backend(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    for name in ("_loss_and_normalizer", "_logit_gradient_from_normalizer"):
        monkeypatch.setattr(ce, name, getattr(ce, name)._torchdynamo_orig_callable)
    mm = torch.mm

    def cpu_mm(a, b, **kwargs):
        if "out_dtype" in kwargs:
            assert kwargs["out_dtype"] == torch.float32
            return mm(a.float(), b.float())
        return mm(a, b, **kwargs)

    def accumulate(x, dz, dc):
        assert x.dtype == dz.dtype == torch.bfloat16
        dc.addmm_(dz.float().T, x.float())

    monkeypatch.setattr(torch, "mm", cpu_mm)
    monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda",
                        SimpleNamespace(wgrad_gemm_accum_fp32=accumulate))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("grad", ["both", "hidden", "weight"])
def test_target_grad(monkeypatch, device, sparse, grad):
    if device == "cuda":
        if os.getenv("CCE_INTEGRATION_GPU_TESTS") != "1":
            pytest.skip("Set CCE_INTEGRATION_GPU_TESTS=1 for CUDA/APEX")
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    else:
        _cpu_backend(monkeypatch)
    monkeypatch.setenv("CCE_CHUNK_SIZE", "256")
    monkeypatch.setenv("CCE_FP32_LOGITS", "1")
    monkeypatch.setenv("CCE_SAVE_LOGSUMEXP", "1")
    torch.manual_seed(25)
    x = (torch.randn(293, 32, device=device) / 4).bfloat16().requires_grad_(grad != "weight")
    w = (torch.randn(96, 32, device=device) / 4).bfloat16().requires_grad_(grad != "hidden")
    y = torch.arange(len(x), device=device) % 13
    y[::37] = -7
    mask = torch.ones_like(y) if sparse else None
    active = y != -7
    if sparse:
        mask[::19] = 0
        active &= mask.bool()
    assert active.sum() > 256
    buf = torch.full_like(w, 0.125, dtype=torch.float32) if w.requires_grad else None
    # Eager softmax and compiled split-LSE can land on opposite sides of a
    # BF16 rounding boundary. Observe the GEMM operands before any correction.
    operands = []
    gradient = ce._logit_gradient_from_normalizer

    def record_gradient(*args):
        dz = gradient(*args)
        operands.append(dz.detach().clone())
        return dz

    monkeypatch.setattr(ce, "_logit_gradient_from_normalizer", record_gradient)

    def forward(hidden, classifier, sink):
        if device == "cuda":
            return ce.chunked_linear_cross_entropy(hidden, classifier, y, -7, sink, loss_mask=mask)
        return ce._apply_chunked(hidden, classifier, y, sink, 256, -7, False, True, None, mask)

    a, b = x.detach().float(), w.detach().float()
    logits = a @ b.T
    p = logits.softmax(1)
    rows = torch.where(active)[0]
    for scale in (1.0, -0.0037):
        monkeypatch.setenv("CCE_FP32_TARGET_GRAD", "1")
        operands.clear()
        if buf is not None:
            baseline = buf.clone()
            expected = buf.clone()
        loss = forward(x, w, buf)
        # Backward must use the policy captured in forward.
        monkeypatch.setenv("CCE_FP32_TARGET_GRAD", "0")
        upstream = torch.linspace(-1, 1, len(y), device=device) * scale
        x.grad = None
        loss.backward(upstream)
        assert loss[~active].count_nonzero() == 0
        raw = p.clone()
        raw[rows, y[rows]] -= 1
        raw *= upstream[:, None]
        raw[~active] = 0
        assert all(dz.dtype == torch.bfloat16 for dz in operands)
        rounded = torch.cat(operands).float()
        corrected = torch.zeros_like(raw)
        if sparse:
            corrected[active] = rounded
        else:
            corrected.copy_(rounded)
        # Independently check every dense entry against eager FP32 within
        # half a BF16 relative spacing plus FP32 softmax roundoff.
        torch.testing.assert_close(corrected, raw, atol=0, rtol=0.004)
        corrected[rows, y[rows]] = raw[rows, y[rows]]
        if x.requires_grad:
            ref = (corrected @ b).bfloat16()
            assert x.grad[~active].count_nonzero() == 0
            assert (x.grad.float() - ref.float()).norm() < 0.001 * ref.float().norm()
        if buf is not None:
            # Run the disabled path from exactly the same accumulated buffer.
            control = forward(x.detach(), w.detach().requires_grad_(), baseline)
            control.backward(upstream)
            untouched = torch.ones(len(w), dtype=torch.bool, device=device)
            untouched[y[rows]] = False
            torch.testing.assert_close(buf[untouched], baseline[untouched], atol=0, rtol=0)
            expected.addmm_(corrected.T, a)
            torch.testing.assert_close(buf, expected, atol=3e-6, rtol=1e-5)
            assert not torch.equal(buf[~untouched], baseline[~untouched])
