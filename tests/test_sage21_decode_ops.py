# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU-safe unit tests for C550 native decode fusion ops and autotune config."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_DIR = REPO_ROOT / "vllm_metax/models/glm5next/metax/csrc"
_MOD_PATH = REPO_ROOT / "vllm_metax/models/glm5next/metax/sage21_decode_ops.py"
_SPEC = importlib.util.spec_from_file_location("sage21_decode_ops", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
dop = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dop)


def test_default_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KERNVANE_SAGE21_FAST_DECODE_OPS", raising=False)
    assert dop.is_fast_decode_ops_enabled() is False


def test_opt_in_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KERNVANE_SAGE21_FAST_DECODE_OPS", "1")
    assert dop.is_fast_decode_ops_enabled() is True


def test_autotune_config_lookup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = {
        "gate_linear:M=3,N=288,K=4096": 256,
        "silu_int8": 128,
    }
    cfg_file = tmp_path / "c550_tuned.json"
    cfg_file.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("KERNVANE_C550_AUTOTUNE_CONFIG", str(cfg_file))
    monkeypatch.setattr(dop, "_TUNED_CFG", None)

    assert dop.select_block_threads("gate_linear", "M=3,N=288,K=4096") == 256
    assert dop.select_block_threads("silu_int8", "M=12,D=512") == 128
    assert dop.select_block_threads("rmsnorm_int8", "M=3,H=4096", default=512) == 512


def test_csrc_primitives_and_kernels_present() -> None:
    prim = (CSRC_DIR / "c550_primitives.cuh").read_text(encoding="utf-8")
    cu = (CSRC_DIR / "sage21_decode_ops.cu").read_text(encoding="utf-8")

    assert "constexpr int WARP_SIZE = 64;" in prim
    assert "small_m_bf16_gemv_fp32_kernel" in prim
    assert "warp_reduce_sum" in prim
    assert "warp_reduce_max" in prim

    assert '#include "c550_primitives.cuh"' in cu
    assert "fused_gate_linear_fp32" in cu
    assert "fused_silu_mul_clamp_int8_quant" in cu
    assert "fused_rmsnorm_int8_quant" in cu
