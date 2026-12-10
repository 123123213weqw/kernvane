# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import argparse
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parent.parent / "kernvane.py"
spec = importlib.util.spec_from_file_location("kernvane_cli", SCRIPT)
kernvane = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernvane)


class Dist:
    """Stand-in for an installed distribution."""

    def __init__(self, name, version):
        self.metadata = {"Name": name}
        self.version = version


# A MetaX Torch build that kernvane.lock.json does not list.
DEV_TORCH = "2.0.0+metax0.0.0.0"
IMAGE_DISTS = [Dist("torch", DEV_TORCH), Dist("mcoplib", "0.4.16")]


class KernvaneTest(unittest.TestCase):
    def test_plan_has_both_sources(self):
        info = json.loads(
            subprocess.check_output((sys.executable, str(SCRIPT), "plan"), text=True)
        )
        marker = f"kernvane.g{info['checkout'][:12]}"
        self.assertTrue(info["engine_version"].endswith(marker))
        self.assertTrue(info["backend_version_base"].endswith(f"{marker}.precompiled"))
        self.assertEqual(info["lock"]["engine"]["ref"], "v0.33.0")

    def test_build_rejects_non_linux(self):
        with patch.object(kernvane.sys, "platform", "darwin"):
            with self.assertRaisesRegex(ValueError, "Linux build host"):
                kernvane.require_build_environment(kernvane.plan())

    def test_build_does_not_resolve_wheels(self):
        cmd = kernvane.wheel_command(Path("/src/engine"), Path("/tmp/wheels"))
        for arg in ("--no-index", "--no-deps", "--no-build-isolation"):
            self.assertIn(arg, cmd)
        self.assertEqual(cmd[-1], "/src/engine")

    def test_build_ignores_inherited_upstream_wheel_override(self):
        with patch.dict(
            os.environ,
            {
                "VLLM_PRECOMPILED_WHEEL_LOCATION": "/foreign.whl",
                "VLLM_USE_PRECOMPILED": "1",
                "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM": "9.9.9",
            },
        ):
            env = kernvane.build_environment(2, "source")
        self.assertNotIn("VLLM_PRECOMPILED_WHEEL_LOCATION", env)
        self.assertNotIn("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM", env)
        self.assertEqual(env["VLLM_USE_PRECOMPILED"], "0")
        self.assertEqual(env["USE_PRECOMPILED_KERNEL"], "0")

    def test_serve_uses_local_wheel_versions(self):
        args = argparse.Namespace(
            model="local-model",
            host="127.0.0.1",
            port=8000,
            provider=None,
            extra=["--", "--max-num-seqs", "1"],
        )
        info = kernvane.plan()
        with (
            patch.object(
                kernvane,
                "version",
                side_effect=[
                    info["engine_version"],
                    info["backend_version_base"] + ".maca3.10.1.3.torch2.13.0",
                ],
            ),
            patch.object(kernvane.os, "execve") as execve,
        ):
            kernvane.serve(args)
        _, cmd, env = execve.call_args.args
        self.assertIn("vllm.entrypoints.openai.api_server", cmd)
        self.assertIn("-I", cmd)
        self.assertEqual(cmd[-2:], ["--max-num-seqs", "1"])
        self.assertEqual(env["USE_PRECOMPILED_KERNEL"], "1")

    def test_source_profile_is_distinct(self):
        precompiled = kernvane.plan("precompiled")
        source = kernvane.plan("source")
        self.assertEqual(precompiled["engine_version"], source["engine_version"])
        self.assertTrue(source["backend_version_base"].endswith(".source"))
        self.assertEqual(kernvane.PROVIDERS[source["provider"]], "0")

    def test_serve_refuses_unbundled_engine(self):
        with patch.object(kernvane, "version", return_value="0.33.0"):
            with self.assertRaisesRegex(ValueError, "both Kernvane wheels"):
                kernvane.serve(argparse.Namespace(provider=None))

    def plan_with_dev_runtime(self):
        info = kernvane.plan()
        dev = {"id": "dev-image", "status": "dev", "torch": DEV_TORCH}
        info["lock"]["build"]["runtimes"].append(dev)
        info["lock"]["build"]["python"] = [
            f"{sys.version_info.major}.{sys.version_info.minor}"
        ]
        return info, dev

    def test_plan_defaults_to_the_validated_runtime(self):
        info = kernvane.plan()
        self.assertEqual(info["runtime"]["status"], "validated")
        self.assertEqual(info["runtime"]["torch"], "2.13.0+metax3.10.1.3")

    def test_plan_rejects_an_unknown_runtime(self):
        with self.assertRaisesRegex(ValueError, "Unknown runtime"):
            kernvane.plan(runtime_id="no-such-runtime")

    def test_lock_lists_one_validated_runtime(self):
        lock = json.loads(kernvane.LOCK.read_text(encoding="utf-8"))
        lock["build"]["runtimes"].append(
            {"id": "other", "status": "validated", "torch": "0"}
        )
        with self.assertRaisesRegex(ValueError, "exactly one validated"):
            kernvane.select_runtime(lock)

    def test_build_names_the_runtime_of_an_unselected_torch(self):
        info, _ = self.plan_with_dev_runtime()
        with (
            patch.object(kernvane.sys, "platform", "linux"),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
        ):
            with self.assertRaisesRegex(
                ValueError, "select it with --runtime dev-image"
            ):
                kernvane.require_build_environment(info)

    def test_build_accepts_a_selected_dev_runtime(self):
        info, dev = self.plan_with_dev_runtime()
        info["runtime"] = dev
        with (
            patch.object(kernvane.sys, "platform", "linux"),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
            patch.dict(os.environ, {"MACA_PATH": sys.base_prefix}),
            patch.object(kernvane.shutil, "which", return_value="/tools/cmake_maca"),
        ):
            kernvane.require_build_environment(info)

    def test_jobs_are_bounded_by_the_cgroup_quota(self):
        cpus = set(range(160))
        with (
            patch.object(
                kernvane.os, "sched_getaffinity", return_value=cpus, create=True
            ),
            patch.object(kernvane, "cgroup_cpu_quota", return_value=12),
            patch.dict(os.environ, {"MAX_JOBS": ""}),
        ):
            self.assertEqual(kernvane.resolve_jobs(), 12)
            self.assertEqual(kernvane.resolve_jobs(160), 12)
            self.assertEqual(kernvane.resolve_jobs(4), 4)
            with patch.dict(os.environ, {"MAX_JOBS": "6"}):
                self.assertEqual(kernvane.resolve_jobs(), 6)

    def test_jobs_use_the_affinity_without_a_quota(self):
        with (
            patch.object(
                kernvane.os,
                "sched_getaffinity",
                return_value=set(range(8)),
                create=True,
            ),
            patch.object(kernvane, "cgroup_cpu_quota", return_value=None),
            patch.dict(os.environ, {"MAX_JOBS": ""}),
        ):
            self.assertEqual(kernvane.resolve_jobs(), 8)
            self.assertEqual(kernvane.resolve_jobs(160), 8)

    def test_cgroup_quota_is_read_from_v2_or_v1(self):
        v2, quota, period = (
            "/sys/fs/cgroup/cpu.max",
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
            "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
        )
        files = {v2: "max 100000\n", quota: "1500000\n", period: "100000\n"}

        def read_text(path, *args, **kwargs):
            if str(path) not in files:
                raise FileNotFoundError(path)
            return files[str(path)]

        with patch.object(kernvane.Path, "read_text", read_text):
            self.assertEqual(kernvane.cgroup_cpu_quota(), 15)
            files[v2] = "1200000 100000\n"
            self.assertEqual(kernvane.cgroup_cpu_quota(), 12)
            del files[v2]
            files[quota] = "-1\n"
            self.assertIsNone(kernvane.cgroup_cpu_quota())

    def test_build_passes_a_detected_offload_arch(self):
        with (
            patch.dict(os.environ, {"CUCC_TARGETS": "", "MACA_PATH": "/opt/maca"}),
            patch.object(
                kernvane.subprocess, "check_output", return_value="xcore1002\n"
            ),
        ):
            env = kernvane.build_environment(2, "source")
        self.assertEqual(env["CUCC_TARGETS"], "xcore1002")

    def test_build_keeps_the_callers_offload_arch(self):
        with patch.dict(os.environ, {"CUCC_TARGETS": "xcore1000"}):
            env = kernvane.build_environment(2, "source")
        self.assertEqual(env["CUCC_TARGETS"], "xcore1000")

    def test_build_leaves_the_arch_to_cu_bridge_without_a_helper(self):
        with (
            patch.dict(os.environ, {"CUCC_TARGETS": "", "MACA_PATH": "/opt/maca"}),
            patch.object(kernvane.subprocess, "check_output", side_effect=OSError),
        ):
            env = kernvane.build_environment(2, "source")
        self.assertFalse(env.get("CUCC_TARGETS"))

    def test_public_requirements_skip_private_wheels(self):
        lines = list(kernvane.public_requirements())
        self.assertIn("numba == 0.65.0", lines)
        self.assertIn("regex", lines)
        self.assertFalse([line for line in lines if kernvane.is_private(line)])

    def test_private_wheels_come_from_the_private_requirements(self):
        names = kernvane.private_wheel_names()
        self.assertIn("torch", names)
        self.assertIn("mcoplib", names)
        self.assertTrue(all(not name.startswith("-") for name in names))

    def test_private_pins_freeze_the_image_wheels(self):
        dists = IMAGE_DISTS + [
            Dist("flash_attn", "2.6.3+metax3.10.2.6torch2.10"),
            Dist("numpy", "1.26.4"),
        ]
        with patch.object(kernvane, "distributions", return_value=dists):
            pins = kernvane.installed_private_wheels()
            gaps = kernvane.missing_private_wheels(pins)
        self.assertEqual(pins["torch"], f"torch=={DEV_TORCH}")
        self.assertEqual(pins["mcoplib"], "mcoplib==0.4.16")
        self.assertNotIn("numpy", pins)
        self.assertIn("deep_gemm", gaps)
        self.assertNotIn("mcoplib", gaps)

    def test_deps_write_filtered_files(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(kernvane, "distributions", return_value=IMAGE_DISTS),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
            redirect_stderr(io.StringIO()),
        ):
            command = kernvane.deps("source", Path(tmp), dry_run=True)
            constraints = (Path(tmp) / "constraints.txt").read_text()
            runtime = (Path(tmp) / "requirements.txt").read_text()
            build = (Path(tmp) / "build-requirements.txt").read_text()
        self.assertEqual(
            command[command.index("-c") + 1], str(Path(tmp) / "constraints.txt")
        )
        self.assertEqual(
            command[-4:],
            [
                "-r",
                str(Path(tmp) / "requirements.txt"),
                "-r",
                str(Path(tmp) / "build-requirements.txt"),
            ],
        )
        self.assertIn(f"torch=={DEV_TORCH}", constraints)
        self.assertIn("mcoplib==0.4.16", constraints)
        self.assertIn("numba == 0.65.0", runtime)
        self.assertIn("setuptools-rust>=1.9.0", build)
        self.assertNotIn("metax", runtime + build)

    def test_deps_refuse_the_precompiled_provider_without_mcoplib(self):
        with (
            patch.object(kernvane, "distributions", return_value=IMAGE_DISTS[:1]),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
        ):
            with self.assertRaisesRegex(ValueError, "mcoplib"):
                kernvane.deps("precompiled", dry_run=True)

    def test_dev_build_strips_private_pins_from_the_exported_copy(self):
        files = {
            "requirements/maca.txt": "-r maca_private.txt\n-r common.txt\nnumba == 0.65.0\n",
            "requirements/maca_private.txt": (
                "--extra-index-url https://example.invalid/simple\n"
                "mcoplib==0.4.16\ntorch==2.13.0+metax3.10.1.3\n"
            ),
            "requirements/common.txt": "regex\n",
            "pyproject.toml": (
                "[build-system]\nrequires = [\n"
                '    "torch==2.13.0+metax3.10.1.3",\n'
                '    "wheel",\n'
                "]\n"
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, text in files.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text, encoding="utf-8")
            kernvane.strip_private_requirements(root)
            kept = {name: (root / name).read_text(encoding="utf-8") for name in files}
        self.assertEqual(
            kept["requirements/maca.txt"], "-r common.txt\nnumba == 0.65.0\n"
        )
        self.assertEqual(kept["requirements/common.txt"], "regex\n")
        self.assertEqual(
            kept["requirements/maca_private.txt"],
            "--extra-index-url https://example.invalid/simple\nmcoplib==0.4.16\n",
        )
        self.assertEqual(
            kept["pyproject.toml"], '[build-system]\nrequires = [\n    "wheel",\n]\n'
        )

    def test_env_reuses_and_freezes_the_image_wheels(self):
        commands = []

        def create_venv(command):
            commands.append(command)
            Path(command[-1]).mkdir(parents=True)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(kernvane, "distributions", return_value=IMAGE_DISTS),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
            patch.object(kernvane.subprocess, "check_call", side_effect=create_venv),
        ):
            target = Path(tmp) / "env"
            kernvane.create_env(target)
            constraints = (target / kernvane.CONSTRAINTS).read_text()
            resolved = target.resolve()
        self.assertEqual(
            commands,
            [[sys.executable, "-m", "venv", "--system-site-packages", str(resolved)]],
        )
        self.assertEqual(constraints, f"mcoplib==0.4.16\ntorch=={DEV_TORCH}\n")

    def test_env_refuses_a_python_without_the_image_runtime(self):
        with patch.object(kernvane, "version", return_value="2.10.0"):
            with self.assertRaisesRegex(ValueError, "image Python"):
                kernvane.create_env(Path("unused-env"))


if __name__ == "__main__":
    unittest.main()
