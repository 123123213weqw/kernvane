# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Verify or stage the optional GLM5Next H32 Prefill overlay in a private venv."""

import argparse
import hashlib
import json
import shutil
import sys
import sysconfig
import tempfile
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

PROVIDER_VERSION = "0.5.0+maca0.0.0.0torch2.13"
TORCH_VERSION = "2.13.0+metax3.10.1.3"
MODULE = Path("kernels/mqa/int8/tilelang_non_paged.py")
BASE_SHA256 = "1a4c3b31146a5ceb44cb5a4e872e90ab5c793a3768032a6835569bc5a5ba8a25"
TESTED_SHA256 = "d90a08aa939c207cefa4786d9410db4e33af3d71b4d4b3c4eb7b0dbcfe8c4ae2"
OVERLAY_SHA256 = "3704df1c9363ae1c95257b288088efb70f4cb1b630d1f9e3b6579aba84924c55"


def digest(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def repair(source: bytes) -> bytes:
    if digest(source) != BASE_SHA256:
        raise ValueError("Unsupported provider source hash; do not apply this overlay.")
    # Splices are bound to the exact file digest. Apply them backwards so each
    # offset remains a line in the unmodified provider source.
    content = source.decode("utf-8").splitlines(keepends=True)
    content[448:448] = """    if use_h32_verylongkv_kernel and is_xcore1000_family():
        use_h32_verylongkv_kernel = (
            os.getenv("DG_KERNVANE_H32_VERIFIED") == "1"
            and head_dim == 128
            and 127 <= seq_len <= 1280
            and seq_len_kv <= 196608
        )
        global _KERNVANE_H32_LOGGED
        if use_h32_verylongkv_kernel and not _KERNVANE_H32_LOGGED:
            print("KERNVANE_H32_FIXED_ACTIVE", flush=True)
            _KERNVANE_H32_LOGGED = True
""".splitlines(keepends=True)
    content[325:328] = """                        if q_idx < seq_len:
                            # A parallel loop cannot address a thread-local
                            # array using its parallel row index.
                            row_start = T.min(cu_seq_len_k_start[q_idx], seq_len_kv)
                            row_end = T.min(cu_seq_len_k_end[q_idx], seq_len_kv)
                            if row_start <= col and col < row_end:
                                logits[q_idx, col] = reduced[ni, qb] * kv_scale[ni]
""".splitlines(keepends=True)
    content[
        256:263
    ] = """                    row_min[0] = T.min(row_min[0], T.min(cu_seq_len_k_start[q_idx], seq_len_kv))
                    row_max[0] = T.max(row_max[0], T.min(cu_seq_len_k_end[q_idx], seq_len_kv))
""".splitlines(keepends=True)
    del content[245:247]
    content[16:16] = ["_KERNVANE_H32_LOGGED = False\n"]
    content[1:1] = ["import os\n", "\n"]
    result = "".join(content).encode("utf-8")
    if digest(result) != TESTED_SHA256:
        raise ValueError("Overlay differs from the GPU-tested implementation.")
    # Keep the tested kernel; narrow only dispatch so other architectures
    # cannot enter the modified specialization, even with the flag set.
    result = result.replace(
        b"    if use_h32_verylongkv_kernel and is_xcore1000_family():\n"
        b"        use_h32_verylongkv_kernel = (\n"
        b'            os.getenv("DG_KERNVANE_H32_VERIFIED") == "1"\n',
        b"    if use_h32_verylongkv_kernel:\n"
        b"        use_h32_verylongkv_kernel = (\n"
        b"            is_xcore1000_family()\n"
        b'            and os.getenv("DG_KERNVANE_H32_VERIFIED") == "1"\n',
        1,
    )
    if digest(result) != OVERLAY_SHA256:
        raise ValueError("Overlay differs from the qualified dispatch build.")
    compile(result, str(MODULE), "exec")
    return result


def isolated_purelib() -> Path:
    prefix, base = map(lambda p: Path(p).resolve(), (sys.prefix, sys.base_prefix))
    site = Path(sysconfig.get_path("purelib")).resolve()
    if prefix == base or site == prefix or not site.is_relative_to(prefix):
        raise ValueError("Installation requires an isolated Prefill virtualenv.")
    if not site.is_dir():
        raise ValueError("The isolated virtualenv has no site-packages directory.")
    return site


def install_overlay(
    package: Path, site: Path, repaired: bytes, license_path: Path
) -> Path:
    if digest(repaired) != OVERLAY_SHA256:
        raise ValueError("Refusing to install unverified overlay bytes.")
    dest = site / "deep_gemm"
    if dest.exists() or dest.is_symlink():
        raise ValueError("The target already has deep_gemm; use a fresh isolated venv.")
    lock = site / ".kernvane-h32-overlay-install"
    lock.mkdir()
    try:
        with tempfile.TemporaryDirectory(prefix=".h32-overlay-", dir=site) as tmp:
            staged = Path(tmp) / dest.name
            shutil.copytree(
                package, staged, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
            if digest((staged / MODULE).read_bytes()) != BASE_SHA256:
                raise ValueError(
                    "The provider source changed while staging the overlay."
                )
            (staged / MODULE).write_bytes(repaired)
            shutil.copyfile(license_path, staged / "LICENSE.kernvane-provider")
            if dest.exists() or dest.is_symlink():
                raise ValueError(
                    "The target appeared while staging; no files replaced."
                )
            staged.rename(dest)
    finally:
        lock.rmdir()
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--install",
        action="store_true",
        help="Stage in the current isolated Prefill venv; otherwise only verify.",
    )
    args = parser.parse_args()
    try:
        site = isolated_purelib() if args.install else None
        provider = distribution("deep-gemm")
        if provider.version != PROVIDER_VERSION or version("torch") != TORCH_VERSION:
            raise ValueError("The installed provider and Torch builds do not match.")
        package = Path(provider.locate_file("deep_gemm")).resolve()
        body = repair((package / MODULE).read_bytes())
        evidence: dict[str, str] = {
            "provider_version": provider.version,
            "input_sha256": BASE_SHA256,
            "tested_module_sha256": TESTED_SHA256,
            "overlay_sha256": digest(body),
        }
        if site is not None:
            license_files = [
                path
                for path in provider.files or []
                if path.parts[-2:] == ("licenses", "LICENSE")
            ]
            if len(license_files) != 1:
                raise ValueError("Expected a single provider license file.")
            license_path = Path(provider.locate_file(license_files[0]))
            dest = install_overlay(package, site, body, license_path)
            evidence["installed_at"] = str(dest)
    except (OSError, ValueError, PackageNotFoundError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
