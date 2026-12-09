# Opt-in Chunked Prefill profiles at 512K

These profiles change the Chunked Prefill scheduling budget for an
existing Sage21 W4A8 Prefill worker. This is the total number of tokens
scheduled in an iteration, not a guaranteed chunk size for every request.
They do not change scheduler defaults. The benchmark used BF16 KV; the
results do not establish a gain for INT8 KV or compatibility with an
existing Decode worker.

## Settings

Keep the existing model and Prefill dispatch settings. For the recorded BF16 KV sweep,
the shared arguments are:

```text
--tensor-parallel-size 4
--max-model-len 524288
--kv-cache-dtype bfloat16
--gpu-memory-utilization 0.89
--max-num-seqs 8
--block-size 64
--enable-prefix-caching
--enable-chunked-prefill
--attention-config '{"indexer_tp_shard_min_rows":4096}'
--speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

For this BF16 replay, set `KERNVANE_SAGE21_INT8_KV_656=0`. Use the
tested KV type only when reproducing this result; do not change the
deployed KV type just to tune the scheduler. Select exactly one
`--max-num-batched-tokens` value:

| Profile | Batched tokens | Choose when |
| --- | ---: | --- |
| Capacity | 8,192 | A larger KV pool and lower TTFT for long requests in the mixed test matter more than aggregate throughput. |
| Throughput | 16,384 | Aggregate Prefill throughput matters more than KV headroom and individual long-request TTFT. |

Keep the known-good launch configuration for rollback. The profiles are
not loaded automatically. The earlier
[Prefill kernel profile](glm5next-prefill-kernels.md) also used 16,384,
but on a different deployment and workload.

## Matched isolated results

The sweep used a pinned Kernvane 0.33 provider, a Prefill-only TP4 worker
and synthetic requests. Only the batched token budget changed within
the sweep. Cold short rows have two samples per arm; near 512K has one.
The mixed workload has six bursts, each with one cold 32K or 128K request
and eight short requests, including appends to primed prefixes. The
mixed workload used one output token and had 48 scored short requests per
arm. It does not exercise P/D transport or measure Decode throughput.

| Measurement | Capacity (8,192) | Throughput (16,384) |
| --- | ---: | ---: |
| Allocated Prefill KV tokens | 793,248 | 556,513 |
| Cold 8,192 tokens, Prefill tok/s | 8,336.57 | 8,359.09 |
| Cold 15,360 tokens, Prefill tok/s | 8,572.24 | 9,371.24 |
| Cold 32,768 tokens, Prefill tok/s | 7,986.33 | 8,502.16 |
| Cold 523,264 tokens, Prefill tok/s | 7,067.56 | 7,455.51 |
| Cold 523,264 tokens, TTFT (s) | 74.50 | 70.63 |
| Mixed uncached Prefill tok/s | 7,957.08 | 8,508.78 |
| Mixed short TTFT P95 (s) | 19.44 | 19.04 |
| Mixed 32K long-request median TTFT (s) | 5.48 | 6.94 |

Both arms reused the same number of prefix tokens and recorded no
preemptions in the mixed test. The 16,384 arm drained the bursts faster
but delayed the 32K requests. It reduced allocated KV tokens by 29.8%.
At the same memory budget the 32,768 arm failed the startup KV capacity
check, so it has no timing score.

Cold output hashes matched in 4/7 pairs; mixed hashes matched in 33/54
pairs. These checks do not establish semantic equivalence or Agentic
quality. The small mixed sample is not a production tail-latency
estimate. Validate KV compatibility, service latency under load, and
task quality before changing an existing deployment.

See the [machine-readable benchmark record](glm5next-chunked-prefill-profiles.json)
for configuration and unrounded aggregates.
