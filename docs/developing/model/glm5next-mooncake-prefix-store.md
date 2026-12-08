# Sage21 long-context prefix Store

A P-side Mooncake Store extends prefix retention into host memory without
changing the number of full-length sequences that can be resident on a GPU.
Keep the existing Mooncake producer-to-consumer connector and add the Store
only on the prefiller. The decoder remains a plain Mooncake consumer.

## Configuration

Use [the configuration helper](../../../tools/mooncake_pd_store.py) to wrap
the existing producer configuration and build the embedded Store JSON. The
parent `MultiConnector` owns the engine ID; do not repeat it in a child.

- Start a compatible `mooncake_master` on loopback, separately from the
  existing P-to-D bootstrap port.
- Use `prefill_connector(existing_producer)` for the prefiller's
  `--kv-transfer-config`. Keep its original transport and the decoder's
  configuration unchanged.
- Write the result of `local_dram_store(master_port, per_worker_gb)` as JSON
  and set `MOONCAKE_CONFIG_PATH` on the prefiller. The size is **per P worker**;
  for four workers at 16 GB each, budget about 64 GB plus staging overhead.
- Keep GPU prefix caching enabled. This setup uses a host-local TCP Store,
  without a disk tier. Revert by restoring the plain producer connector.

The configured memory pool is not a prediction of the maximum user count:
cache groups, alignment, the eviction policy, and the active GPU pool affect
how many prefixes can be reused.

## Capacity check

Use a dedicated test deployment with a matching tokenizer and no unrelated
traffic. The benchmark does not reset a server cache. It warms disjoint
prefixes and observes natural residency and reuse; it filters streaming
decode overlap separately from request queueing.

```bash
python tools/batched_test/mooncake_512k_capacity.py \
  --tokenizer /path/to/local/model \
  --out /path/to/new/evidence \
  --model sage21-w4a8 --proxy-port 18000 --p-port 18100 --d-port 18200
```

The default tests up to six sessions. It sends 523,264 input tokens and, in
the active-request stages, asks for 1,024 output tokens. A retention pass means
at least 90% of the prefix was served from L1 or L2, not that the full output
was cached.

## Reference observation

One TP4 prefill and TP4 decode run with a 512K context limit and an 8,192
prefill token budget produced the following:

| Test | Observed result |
| --- | --- |
| Two warm clients | 2/2 completed; two simultaneous decode streams; 7.81 s and 14.86 s TTFT |
| Three warm clients | 3/3 completed; peak two simultaneous decode streams; 2.16–16.71 s TTFT |
| Six sessions returning in rotation | One GPU hit at 1.88 s; five Store hits at 7.35–9.17 s |
| Cold controls | 112.53–130.19 s TTFT |

Each returning session in the six-session check reused 520,704 tokens
(99.51%). All 26 synthetic requests returned their own target key; no
preemptions were observed. Six is a verified lower bound, not a measured Store
ceiling. The result is not an aggregate throughput or production P95 claim.
