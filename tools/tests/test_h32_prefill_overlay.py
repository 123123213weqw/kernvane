# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOL = Path(__file__).resolve().parent.parent / "prepare_h32_prefill_overlay.py"
spec = importlib.util.spec_from_file_location("h32_overlay_tool", TOOL)
assert spec is not None and spec.loader is not None
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)


class OverlayTest(unittest.TestCase):
    def test_source_binding_rejects_unknown_bytes(self):
        with self.assertRaisesRegex(ValueError, "source hash"):
            overlay.repair(b"an unrecognized provider source")

    def test_output_binding_rejects_unverified_bytes(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "unverified overlay bytes"),
        ):
            p = Path(folder)
            overlay.install_overlay(p, p, b"", p / "LICENSE")

    def test_install_does_not_overwrite_existing_package_or_symlink(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "deep_gemm"
            target.symlink_to(root / "missing")
            data = b"exact repaired bytes"
            with (
                patch.object(overlay, "OVERLAY_SHA256", overlay.digest(data)),
                self.assertRaisesRegex(ValueError, "already has deep_gemm"),
            ):
                overlay.install_overlay(root, root, data, root / "LICENSE")
            self.assertTrue(target.is_symlink())

    def test_install_preserves_source_and_license(self):
        raw, patched = b"provider bytes", b"repaired bytes"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            site = root / "isolated"
            site.mkdir()
            source = root / "source"
            module = source / overlay.MODULE
            module.parent.mkdir(parents=True)
            module.write_bytes(raw)
            (module.parent / "unwanted.pyc").write_bytes(b"omit bytecode")
            license_file = root / "LICENSE"
            license_file.write_bytes(b"provider license")
            with (
                patch.object(overlay, "BASE_SHA256", overlay.digest(raw)),
                patch.object(overlay, "OVERLAY_SHA256", overlay.digest(patched)),
            ):
                dest = overlay.install_overlay(source, site, patched, license_file)
            self.assertEqual(module.read_bytes(), raw)
            self.assertEqual((dest / overlay.MODULE).read_bytes(), patched)
            self.assertFalse((dest / overlay.MODULE.parent / "unwanted.pyc").exists())
            self.assertEqual(
                (dest / "LICENSE.kernvane-provider").read_bytes(),
                license_file.read_bytes(),
            )
            self.assertEqual(list(site.iterdir()), [dest])

    def test_rejects_system_and_outside_sites(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch.object(overlay.sys, "prefix", str(root)),
                patch.object(overlay.sys, "base_prefix", str(root)),
                self.assertRaisesRegex(ValueError, "isolated Prefill virtualenv"),
            ):
                overlay.isolated_purelib()
            with (
                patch.object(overlay.sys, "prefix", str(root / "venv")),
                patch.object(overlay.sys, "base_prefix", str(root)),
                patch.object(overlay.sysconfig, "get_path", return_value=str(root)),
                self.assertRaisesRegex(ValueError, "isolated Prefill virtualenv"),
            ):
                overlay.isolated_purelib()


if __name__ == "__main__":
    unittest.main()
