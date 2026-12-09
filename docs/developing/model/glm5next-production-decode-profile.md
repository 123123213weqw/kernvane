# Sage21 64K Decode deployment profile

The [configuration and smoke record](glm5next-production-decode-profile.json)
capture an observed Sage21 W4A8 deployment on eight C550 devices. This is a
**reference snapshot**, not a launcher, a preset, or a claim that a clean
checkout can reproduce the deployment or its timings.

## Observed split

| Setting | Prefill | Decode |
| --- | --- | --- |
| Tensor parallelism | 4 | 4 |
| Context limit | 65,536 | 65,536 |
| Maximum sequences | 8 | 8 |
| Explicit scheduled token budget | 16,384 | Not overridden |
| MTP draft tokens | 2 | 2 |
| Wave64 native router and SwiGLU quantization | Off | On |
| Gated RMSNorm and W4A8 A2 | On | On |
| CTK64 and high-throughput Prefill kernels | On | Off |
| Paged KPool | Off | On, at most eight one-token rows |

The two workers use Mooncake and do not force eager execution. The Decode
worker loads the native extension without a per-shape autotune table. The
Gated RMSNorm path is distinct from the standalone RMSNorm-plus-INT8
operator; this profile does not claim the standalone operator is active.
The P-side H32 switch was set, but a kernel hit was not confirmed and this
snapshot carries no 768K validation claim.

## Mainline versus deployment

The [Prefill kernels](glm5next-prefill-kernels.md) and
[batch-one paged KPool](kpool-paged-decode-b1.md) have mainline documentation.
The deployment additionally has role-specific provider/indexer changes
and different native Decode call sites. In particular, the stock KPool
path is batch one; setting the deployment-only max-rows key on stock
main does not widen it. Even in the recorded deployment, the paged path
still requires one query token per request and does not cover multi-token
MTP verification. Environment values in the JSON record what was set,
not proof that every optional branch ran.

## Decode smoke measurements

TPOT is elapsed time after the first token divided by the remaining output
tokens for each request. The reported run value is the median of the three
per-request averages.

| Three-case startup smoke | Median TPOT |
| --- | ---: |
| Recorded live deployment | 8.288 ms/token |
| Best archived run under the same deployment label | 8.179 ms/token |
| Best among all matching live and archived runs | 8.131 ms/token |

The comparison includes 18 runs with the same input and output token
hashes for all three cases; the live deployment also matched all three
reference outputs. These are archived startup checks, not a controlled
A/B or evidence of the best configuration on mixed traffic.

For host-memory prefix retention with long contexts, see the
[Mooncake Store profile](glm5next-mooncake-prefix-store.md).
