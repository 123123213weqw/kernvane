# Kernvane

Kernvane is a community project for inference performance engineering,
starting with C500 on the upstream 0.33 development baseline. It builds on the
[MetaX plugin](https://github.com/MetaX-MACA/vLLM-metax), not an official MetaX
release or a fork of the vLLM core repository. The upstream license and source
identities are retained; the baseline is imported as a single commit and
`kernvane.lock.json` pins the upstream commits.

## Baseline and branches

- `baseline-v0.33.0-dev-20261204` pins the unmodified upstream
  [v0.33.0-dev baseline](https://github.com/MetaX-MACA/vLLM-metax/commit/e99d9b5721ef9439a7ea76172a09ea8e6b9f8bd8).
  Do not move this tag when testing another build or upgrading the baseline.
- `main` is the C500 integration branch. Open optimization PRs against this
  branch instead of committing directly to it.
- `perf/gemma-rmsnorm-wave64` tracks the first opt-in candidate,
  [upstream PR #385](https://github.com/MetaX-MACA/vLLM-metax/pull/385).
  It is not merged into `main` or enabled by default. The target-stack wheel
  and end-to-end serving A/B remain to be validated.

To start a change locally, use `main` as the base:

```sh
git clone https://github.com/123123213weqw/kernvane.git
cd kernvane
git remote add upstream https://github.com/MetaX-MACA/vLLM-metax.git
git switch -c perf/my-change
```

Use a pull request into this repository's `main`. Contributors without write
access can open the PR from their own fork. Changes sent back to MetaX should
be reviewed separately and target the appropriate upstream branch.

## What to include in performance PRs

- Pin the plugin and vLLM commits, build mode, runtime, and model revision.
- Compare one change at a time where possible. Report fixed input/output
  latency and throughput separately from mixed agentic traffic. State
  concurrency and prefix-cache hits; count only delivered output tokens.
- Show that the optimized path was selected and that correctness and fallback
  were checked. Keep private fixtures, model weights, logs with environment
  details, and credentials out of this repository.

The copied GitHub Actions workflows are not enabled on this fork. Configure
fork-specific runners and checks before enabling them. A baseline source tag
does not imply a tested or published wheel.

The full engine/backend integration has a separate
[build and smoke-test guide](docs/developing/kernvane_stack.md).
