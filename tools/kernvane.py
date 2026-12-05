# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

"""Plan, build, or start the bundled Kernvane serving stack."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "kernvane.lock.json"
PROVIDERS = {"precompiled": "1", "source": "0"}


def git(*args):
    return subprocess.check_output(("git", "-C", str(ROOT), *args), text=True).strip()


def plan(provider=None):
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    provider = provider or lock["build"]["default_provider"]
    commit = git("rev-parse", "HEAD")
    suffix = f"kernvane.g{commit[:12]}"
    release = lock["build"]["version"]
    engine_tree = git("rev-parse", "HEAD:engine")
    return {
        "checkout": commit,
        "engine_tree": engine_tree,
        "engine_pristine": engine_tree == lock["engine"]["tree"],
        "engine_version": f"{release}+empty.{suffix}",
        "backend_version_base": f"{release}+{suffix}.{provider}",
        "provider": provider,
        "lock": lock,
    }


def require_build_environment(info):
    config = info["lock"]["build"]
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if sys.platform != "linux" or python_version not in config["python"]:
        raise ValueError("Build on a Linux build host using Python 3.11 or 3.12.")
    expected_torch = config["torch"]
    if version("torch") != expected_torch:
        raise ValueError(f"Prepare the pinned MetaX runtime: torch=={expected_torch}.")
    if not os.environ.get("MACA_PATH") or not Path(os.environ["MACA_PATH"]).is_dir():
        raise ValueError("Set MACA_PATH to the SDK installed on the build host.")
    if not shutil.which("cmake_maca"):
        raise ValueError("Add the SDK's cmake_maca to PATH.")


def wheel_command(source, output):
    return [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-build-isolation",
        "--no-deps",
        "--no-index",
        "--wheel-dir",
        str(output),
        str(source),
    ]


def export_source(destination, archive):
    with archive.open("wb") as stream:
        subprocess.run(
            ("git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"),
            stdout=stream,
            check=True,
        )
    with tarfile.open(archive) as bundle:
        bundle.extractall(destination, filter="data")


def build_environment(jobs, provider):
    env = os.environ.copy()
    for name in list(env):
        if name.startswith("SETUPTOOLS_SCM_PRETEND_") or name in {
            "VLLM_VERSION_OVERRIDE",
            "VLLM_PRECOMPILED_WHEEL_LOCATION",
            "VLLM_PRECOMPILED_WHEEL_COMMIT",
            "VLLM_RS_BUILD_VERSION",
            "PYTHONPATH",
        }:
            env.pop(name)
    env.update(
        PYTHONNOUSERSITE="1",
        CUDA_VISIBLE_DEVICES="",
        MACA_VISIBLE_DEVICES="",
        MAX_JOBS=str(jobs),
        CMAKE_BUILD_PARALLEL_LEVEL=str(jobs),
        USE_PRECOMPILED_KERNEL=PROVIDERS[provider],
        VLLM_USE_PRECOMPILED="0",
        VLLM_USE_PRECOMPILED_RUST="0",
        VLLM_DOCKER_BUILD_CONTEXT="0",
        VLLM_REQUIRE_RUST_FRONTEND="0",
    )
    return env


def build(output, jobs, provider=None):
    info = plan(provider)
    require_build_environment(info)
    if git("status", "--porcelain"):
        raise ValueError("Commit changes before building from the checkout.")
    output = output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("Choose a wheel output directory outside the checkout.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("The wheel output directory must be new or empty.")
    output.mkdir(parents=True, exist_ok=True)
    env = build_environment(jobs, info["provider"])
    with tempfile.TemporaryDirectory(prefix=".kernvane-", dir=output) as temp:
        paths = Path(temp)
        source, staged = paths / "source", paths / "wheels"
        staged.mkdir()
        export_source(source, paths / "source.tar")
        subprocess.run(
            wheel_command(source / "engine", staged),
            env=env
            | {
                "VLLM_TARGET_DEVICE": "empty",
                "VLLM_VERSION_OVERRIDE": info["engine_version"],
            },
            check=True,
        )
        subprocess.run(
            wheel_command(source, staged),
            env=env
            | {
                "VLLM_TARGET_DEVICE": "cuda",
                "SETUPTOOLS_SCM_PRETEND_VERSION": info["backend_version_base"],
            },
            check=True,
        )
        wheels = sorted(staged.glob("*.whl"))
        for prefix in ("vllm-", "vllm_metax-"):
            if sum(p.name.startswith(prefix) for p in wheels) != 1:
                raise ValueError(f"Expected exactly one wheel starting with {prefix}")
        if len(wheels) != 2:
            raise ValueError("Unexpected extra wheels.")
        for wheel in wheels:
            with wheel.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            info.setdefault("wheels", {})[wheel.name] = digest
        for wheel in wheels:
            wheel.rename(output / wheel.name)
    (output / "build.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


def serve(args):
    info = plan(args.provider)
    if version("vllm") != info["engine_version"] or not version(
        "vllm-metax"
    ).startswith(info["backend_version_base"] + "."):
        raise ValueError("Install both Kernvane wheels built from this checkout.")
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    env = os.environ | {"USE_PRECOMPILED_KERNEL": PROVIDERS[info["provider"]]}
    env.pop("VLLM_PLUGINS", None)
    os.execve(
        sys.executable,
        [
            sys.executable,
            "-I",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            args.model,
            "--host",
            args.host,
            "--port",
            str(args.port),
            *extra,
        ],
        env,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser(
        "plan", help="Show checked-out sources and wheel versions."
    )
    build_parser = sub.add_parser(
        "build", help="Build both wheels from tracked sources."
    )
    build_parser.add_argument("--output", type=Path, required=True)
    build_parser.add_argument("--jobs", type=int, default=2)
    serve_parser = sub.add_parser(
        "serve", help="Serve using wheels from this checkout."
    )
    serve_parser.add_argument("--model", required=True)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("extra", nargs=argparse.REMAINDER)
    for parser in (plan_parser, build_parser, serve_parser):
        parser.add_argument("--provider", choices=PROVIDERS)
    args = cli.parse_args()
    try:
        if args.command == "plan":
            print(json.dumps(plan(args.provider), indent=2))
        elif args.command == "build":
            if args.jobs < 1:
                raise ValueError("--jobs must be positive.")
            build(args.output, args.jobs, args.provider)
        else:
            serve(args)
    except (
        OSError,
        PackageNotFoundError,
        ValueError,
        subprocess.CalledProcessError,
    ) as exc:
        cli.exit(2, f"kernvane: {exc}\n")


if __name__ == "__main__":
    main()
