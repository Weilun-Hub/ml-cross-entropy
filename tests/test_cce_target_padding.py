# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Remote TP targets must not select padded vocabulary columns in CCE forward."""

import os

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(
    os.environ.get("CCE_INTEGRATION_GPU_TESTS") != "1",
    reason="Set CCE_INTEGRATION_GPU_TESTS=1",
)
@pytest.mark.parametrize("vocab", [64, 129, 257])
@pytest.mark.parametrize("use_valids", [False, True])
def test_remote_targets_preserve_zero_contribution(vocab, use_valids):
    from cut_cross_entropy.cce_lse_forward import cce_lse_forward_kernel

    assert torch.cuda.is_available()
    torch.manual_seed(73)
    # Both token and vocabulary dimensions exercise partial tiles.
    hidden = torch.randn(137, 64, device="cuda", dtype=torch.bfloat16) / 8
    weight = torch.randn(vocab, 64, device="cuda", dtype=torch.bfloat16) / 8
    targets = torch.arange(137, device="cuda", dtype=torch.int64) % vocab
    targets[::2] = vocab + 1  # Same sentinel as CutCrossEntropyFunction.forward.
    valids = torch.tensor([0, 1, 7, 130, 136], device="cuda") if use_valids else None

    result = cce_lse_forward_kernel(hidden, weight, targets=targets, valids=valids)
    logits = F.linear(hidden, weight).float()
    selected_targets = targets
    if valids is not None:
        logits = logits.index_select(0, valids)
        selected_targets = targets.index_select(0, valids)
    local = selected_targets < vocab
    expected = -logits.gather(1, selected_targets.clamp_max(vocab - 1)[:, None]).squeeze(1)
    expected = torch.where(local, expected, 0)

    assert torch.isfinite(result.neg_correct_logit).all()
    assert torch.count_nonzero(result.neg_correct_logit[~local]) == 0
    torch.testing.assert_close(result.neg_correct_logit, expected, atol=0.002, rtol=0.01)
    torch.testing.assert_close(result.lse, logits.logsumexp(-1), atol=0.002, rtol=0.002)
