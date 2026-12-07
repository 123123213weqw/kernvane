# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import pytest
import torch

from vllm.platforms import current_platform
from vllm_metax.model_executor.layers.attention.mla_attention import _use_masked_mha
from vllm_metax.model_executor.layers.fused_moe.sage_w4a8_a2 import shape_supported


def test_use_masked_mha_requires_opt_in_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KERNVANE_SAGE21_MASKED_MHA", raising=False)
    monkeypatch.setattr(current_platform, "is_maca", lambda: True)
    assert not _use_masked_mha(
        qk_head_dim=256,
        v_head_dim=256,
        backend_name="FLASHMLA_SPARSE",
        tensor_parallel_size=4,
        query_len=8192,
        seq_len=8192,
        has_context=False,
    )


@pytest.mark.parametrize(
    ("query_len", "seq_len", "has_context", "expected"),
    [
        (8192, 8192, False, True),
        (49152, 49152, False, True),
        (65536, 65536, False, False),
        (1024, 34816, True, True),
        (512, 34816, True, False),
        (4096, 65536, True, True),
        (2048, 65536, True, False),
        (4096, 70000, True, False),
    ],
)
def test_use_masked_mha_thresholds_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    query_len: int,
    seq_len: int,
    has_context: bool,
    expected: bool,
) -> None:
    monkeypatch.setenv("KERNVANE_SAGE21_MASKED_MHA", "1")
    monkeypatch.setattr(current_platform, "is_maca", lambda: True)
    assert (
        _use_masked_mha(
            qk_head_dim=256,
            v_head_dim=256,
            backend_name="FLASHMLA_SPARSE",
            tensor_parallel_size=4,
            query_len=query_len,
            seq_len=seq_len,
            has_context=has_context,
        )
        is expected
    )


def test_sage_w4a8_a2_rejects_cpu_or_bad_shape() -> None:
    assert not shape_supported(torch.empty((8, 1024), dtype=torch.bfloat16))
    assert not shape_supported(torch.empty((8, 512), dtype=torch.bfloat16))


@pytest.mark.skipif(
    not current_platform.is_maca() or not torch.cuda.is_available(),
    reason="requires the MetaX GPU target",
)
def test_triton_prefill_kernels_parity() -> None:
    from vllm_metax.models.glm5next.metax.sage21_prefill_kernels import (
        fast_moe_sum8,
        fused_rms_norm_gated_maca,
    )

    x = torch.randn((512, 16, 128), device="cuda", dtype=torch.bfloat16)
    g = torch.randn_like(x)
    w = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
    got = fused_rms_norm_gated_maca(x, g, w, eps=1e-5, activation="sigmoid")
    xf = x.float()
    ref = (
        xf
        * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        * w.float()
        * torch.sigmoid(g.float())
    ).to(torch.bfloat16)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    moe_in = torch.randn((256, 8, 4096), device="cuda", dtype=torch.bfloat16)
    moe_out = torch.empty((256, 4096), device="cuda", dtype=torch.bfloat16)
    fast_moe_sum8(moe_in, moe_out)
    torch.testing.assert_close(
        moe_out, moe_in.float().sum(dim=1).to(torch.bfloat16), rtol=0, atol=0
    )
