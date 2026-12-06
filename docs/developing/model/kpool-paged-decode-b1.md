# KPool paged decode, batch size one

## Configuration

`VLLM_METAX_KPOOL_PAGED_DECODE=1` opts the Decode worker into the fused path.
Unset the variable or set it to `0` to use the original path for every batch.
In a disaggregated deployment, the Prefill worker does not need this option.

The gate checks the number of active query rows in the Decode batch, not
the number of connected clients. Eligible batches have exactly one row, one
token per request, the NoPE INT8 KPool4 indexer, and the BF16 paged cache.
Batches with two or more rows keep the original implementation, as do
prefill, mixed, speculative, context-parallel, and piecewise-graph paths.

## Validation

The [recorded metrics](kpool-paged-decode-b1.json) compare the option off and on
in the same disaggregated TP4 Prefill + TP4 Decode configuration. The
maximum number of scheduled sequences per worker was eight. The two cases
used the following fixed synthetic replays:

- **C1:** Eight serial requests with 8,192 input and 128 generated tokens
  each, starting with a cold prefix cache. Decode service throughput
  excludes the first generated token; end-to-end throughput includes the
  entire request.
- **C32:** Eighty fixed mixed-length requests offered at client concurrency
  32, with prefix caching and the same pre-seeded prefixes in both arms.
  The throughput denominator is the full replay duration.

| Metric | Option off | B1 fusion | Change |
| --- | ---: | ---: | ---: |
| C1 service Decode (tok/s) | 55.79 | 58.31 | +4.50% |
| C1 end-to-end output (tok/s) | 31.70 | 31.67 | -0.09% |
| C32 end-to-end output (tok/s) | 294.11 | 288.91 | -1.77% |
| C32 P95 time to first token (s) | 25.95 | 26.62 | +2.61% |

This was one valid ordered comparison (on, then off); it does not estimate
run-to-run variance or establish a speedup for the mixed workload. All
8 serial and all 80 mixed requests returned matching output token hashes.
The feature remains opt-in.

Run the operator and dispatch regression tests with:

```bash
python -m pytest -q tests/attention/test_kpool_paged_decode.py
```

Ten cases passed: six graph replay cases with 256- and 1,280-token block
sizes, and four rejection cases including batch sizes 2, 3, and 8. The
graph cases change the request map, page table and effective row boundary
after capture. They check the order and holes of the token indices, tail
tokens, and invalid page masking against the existing implementation.
