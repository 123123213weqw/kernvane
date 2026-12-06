# Experimental H32 long-context Prefill

This opt-in overlay restores the long-context H32/D128 INT8 index scorer
for the pinned provider. The original epilogue indexes a thread-local
array with a parallel row index, which does not pass the compiler's
semantic check. The repair reads the same bounds from the input after
checking that the query row exists. It does not disable compiler checks
or change the Top-K selector, cache layout, quantization, or Decode path.

## Setup

**Experimental only.** The 768K synthetic retrieval probe found its key
in the control but not with the fixed scorer. Do not enable this as a
production preset.

Use an **isolated, stopped Prefill virtualenv** with the pinned serving
stack installed and the provider visible from its system site-packages.
The overlay tool does not fetch or distribute provider code. Its SHA-256
checks bind the original module, the GPU-tested repair, and the published
overlay, which changes only the dispatch guard relative to that repair.
If the provider was upgraded or the target already has its own provider
directory, the tool exits without replacing any files.

```bash
"$PREFILL_VENV/bin/python" -I tools/prepare_h32_prefill_overlay.py
"$PREFILL_VENV/bin/python" -I tools/prepare_h32_prefill_overlay.py --install
```

Start only the isolated Prefill worker with the following environment
in addition to the existing serving flags:

```bash
export DG_KERNVANE_H32_VERIFIED=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512
```

On the qualified xcore1000 architecture family, the overlay selects the fixed
specialization only for H32/D128, 127–1,280 query rows, and 32,768–196,608
pooled rows. Other architectures and shapes, or setting the flag to
`0` or leaving it unset, bypass the fixed scorer. An activated Prefill
worker logs `KERNVANE_H32_FIXED_ACTIVE`. Decode stays on the experiment
base provider without this overlay.

The overlay shadows the provider without registering a new pip package.
For rollback, restart Prefill in the original environment without the
overlay. Build a fresh virtualenv when updating the provider or Torch;
do not upgrade in an environment that still contains the overlay.

## Fastest measured profile

The [profile and timings](glm5next-h32-long-prefill.json) describe the
recorded C550 run: TP4 Prefill + TP4 Decode, 512 MiB indexer workspace,
and a 768K launch window. Reproducing the model-serving result requires
the Sage R2+B1 baseline and its existing optimizations; this tool alone
does not recreate those earlier deployment patches.

| Cold input | Generic scorer | Fixed scorer | Scope |
| --- | ---: | ---: | --- |
| 768K | 239.64 s | 219.65 s | Same input and launch limit |
| 256K | 63.34 s | 55.76 s | Same input, earlier 512K-limit control |

The 768K request processed 786,304 input tokens and generated 128 in
both runs. The six operator fixtures passed sampled score and Top-K
parity, including Graph replay after updating inputs. The 768K
synthetic retrieval probe found the expected key with the generic
scorer but not with the fixed scorer. This is **not a production
preset**: leave the switch off until long-context quality is accepted.
The speed numbers come from one cold request per arm and do not
describe mixed traffic.
