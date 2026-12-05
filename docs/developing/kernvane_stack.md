# Build the bundled Kernvane stack

Kernvane carries the complete engine source in `engine/` and the MetaX
backend in the repository root. There is no Git submodule or separately
installed upstream engine wheel. Both wheels are built from the same
Kernvane commit. The provided service launcher uses the Python frontend;
it does not require the optional Rust frontend at runtime.

[kernvane.lock.json](../../kernvane.lock.json) records the upstream source
commits and the expected build runtime. The engine was imported from v0.33.0
at `4ba787e`; the backend starts at `e99d9b5`. Their upstream licenses and
source identities are kept. The root repository hooks exclude `engine/` so
they do not rewrite the imported source; the engine retains its own checks.

## Build on Linux

Prepare a dedicated Linux virtual environment with Python 3.11 or 3.12,
the exact MetaX Torch build from the lock, the MetaX SDK, `cmake_maca` on
`PATH`, and the trusted build dependencies in
[requirements/build.txt](../../requirements/build.txt). The default build uses
the precompiled provider. Install the matching provider, runtime dependencies,
and driver separately according to the MetaX environment setup. Do not install the upstream GPU wheel or
use the engine's standalone CUDA build requirements in this environment.

From a clean checkout, using the selected virtual environment:

```sh
python tools/kernvane.py plan
python tools/kernvane.py build --output ../kernvane-wheels --jobs 2
python -m pip install --no-index --no-deps ../kernvane-wheels/*.whl
python -m pip check
```

The build command exports tracked source into a temporary directory, reuses
the selected runtime, and does not resolve or download a release engine
wheel. The wheel directory must be outside the checkout and empty. It
contains both wheels and a manifest with their SHA-256 digests. Both
package versions carry the Kernvane commit identifier. The application
launches with both matching packages installed, rather than falling back
to another engine installed in the environment.

For native backend changes, add `--provider source` to both the build and
serve commands. This makes the backend build its own source kernels instead
of using the precompiled provider. The two profiles are versioned separately
and cannot be accidentally mixed by the launcher.

## Smoke test on an allocated C500

Use an isolated environment and a read-only checkpoint already present on
the machine. Defaults bind the service to loopback.

```sh
python tools/kernvane.py serve --model "$QWEN_DIR" --port 18000 -- \
  --served-model-name qwen27b --dtype bfloat16 --language-model-only \
  --max-model-len 2048 --max-num-seqs 1 --block-size 1024
```

Check `/health`, then one small completion. Confirm the MetaX platform
is selected and the device is released on exit. The source import does
not imply the paired wheels have passed runtime validation. Keep the
unmodified baseline separate from later Wave64, quantization, and draft
decoding changes; do not carry over benchmark numbers from the older
Lab runtime as results for this stack.
