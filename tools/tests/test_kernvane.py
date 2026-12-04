# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parent.parent / "kernvane.py"
spec = importlib.util.spec_from_file_location("kernvane_cli", SCRIPT)
kernvane = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernvane)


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


if __name__ == "__main__":
    unittest.main()
