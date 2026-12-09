# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Measure distinct 512K sessions against an isolated PD deployment with a local Store."""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import regex as re
import time

import httpx
from tokenizers import Tokenizer

MODEL = "sage21-w4a8"
LIMIT = 524288
PROMPT = LIMIT - 1024
ROLES = {"p": 18100, "d": 18200}
URL = "http://127.0.0.1:18000/v1/completions"
GAUGE = {"num_requests_running", "num_requests_waiting", "kv_cache_usage_perc"}
COUNTER = {
    "prefix_cache_hits_total",
    "external_prefix_cache_hits_total",
    "prefix_cache_queries_total",
    "external_prefix_cache_queries_total",
    "num_preemptions_total",
    "request_success_total",
    "request_prefill_time_seconds_sum",
    "request_queue_time_seconds_sum",
    "prompt_tokens_total",
    "generation_tokens_total",
    "mooncake_xfer_time_seconds_sum",
    "mooncake_xfer_time_seconds_count",
    "mooncake_xfer_bytes_sum",
}
USERS = ("A", "B", "C", "D", "E", "F")


def write(file, o):
    with (HERE / file).open("a") as f:
        print(json.dumps(o), file=f, flush=True)


def event(name, **args):
    value = dict(event=name, at=time.strftime("%FT%T%z"), **args)
    write("events.jsonl", value)
    print(json.dumps(value), flush=True)


def make_base(t, user):
    n = USERS.index(user) + 1
    intro = (
        f"You are a coding agent reviewing workspace CAPACITY-{user}-{118001 * n}. "
        f"Use only records from workspace {user}. Do not confuse other workspaces.\n"
    )
    ids = t.encode(intro, add_special_tokens=False).ids
    mark = f"BUILD-{user}-{91357 + 7891 * n}"
    for j in range(8):
        target = (PROMPT - 384) * (j + 1) // 8
        if j == 2:
            ids += t.encode(
                f"\nBuild audit: validated deployment key {mark}. Preserve this ID.\n",
                add_special_tokens=False,
            ).ids
        filler = t.encode(
            "".join(
                f"Repo {user} shard {j} tool scan {i:05}: src/{user.lower()}_{(i + n * 31) % 373:03}.py; "
                f"validation step ok; artifact {i * (131 + 17 * n) % 782803:06}; check {i * 19 % 313:03}.\n"
                for i in range(max(32, (target - len(ids)) // 10 + 128))
            ),
            add_special_tokens=False,
        ).ids
        assert len(filler) >= target - len(ids)
        ids += filler[: target - len(ids)]
    assert len(ids) == PROMPT - 384
    return ids, mark


def frame(t, base, user, turn, budget):
    ids, mark = base
    question = t.encode(
        f"\nEnd of workspace {user}. Request turn {turn}. What is the validated deployment key? "
        "Output that key exactly and do not include any other workspace ID.\nAnswer:",
        add_special_tokens=False,
    ).ids
    pad = t.encode(
        "Note: these are validated build logs. No new records follow.\n" * 64,
        add_special_tokens=False,
    ).ids
    full = ids + pad[: 384 - len(question)] + question
    assert len(full) == PROMPT and len(full) + budget <= LIMIT
    return (
        dict(
            model=MODEL,
            prompt=full,
            temperature=0,
            max_tokens=budget,
            ignore_eos=budget == 1024,
            stream=True,
            cache_salt=f"c550-capacity-{user}",
            stream_options={"include_usage": True},
        ),
        mark,
        sha256(json.dumps(full, separators=(",", ":")).encode()).hexdigest(),
    )


async def metrics(h):
    async def fetch(p):
        d = {}
        resp = (
            await h.get(f"http://127.0.0.1:{p}/metrics", timeout=3)
        ).raise_for_status()
        for ln in resp.text.splitlines():
            m = re.match(r"^vllm:(\w+)(?:\{.*?\})? (\S+)", ln)
            if m and m[1] in GAUGE | COUNTER:
                d[m[1]] = d.get(m[1], 0) + float(m[2])
        if not GAUGE - {"kv_cache_usage_perc"} <= d.keys():
            raise ValueError("missing scheduler metrics")
        return d

    return dict(zip(ROLES, await asyncio.gather(*(fetch(v) for v in ROLES.values()))))


async def sample(h, phase, done, t0):
    with (HERE / "samples.jsonl").open("a") as f:
        while not done.is_set():
            try:
                row = {
                    "phase": phase,
                    "t": time.perf_counter() - t0,
                    "values": await metrics(h),
                }
                print(json.dumps(row), file=f, flush=True)
            except (httpx.HTTPError, ValueError):
                pass
            try:
                await asyncio.wait_for(done.wait(), 0.35)
            except TimeoutError:
                pass


async def call(h, phase, user, payload, key, hashval, common_t0, gate):
    await gate.wait()
    t0 = time.perf_counter()
    content = []
    first = last = None
    chunks = 0
    usage = None
    finish = None
    closed = False
    reason = None
    code = None
    try:
        async with h.stream("POST", URL, json=payload) as resp:
            code = resp.status_code
            if code != 200:
                reason = (await resp.aread()).decode(errors="replace")[:600]
            else:
                async for ln in resp.aiter_lines():
                    if not ln.startswith("data: "):
                        continue
                    ln = ln[6:]
                    if ln == "[DONE]":
                        closed = True
                        break
                    x = json.loads(ln)
                    usage = x.get("usage") or usage
                    for c in x.get("choices", []):
                        value = c.get("text")
                        if value:
                            last = time.perf_counter()
                            if first is None:
                                first = last
                            content.append(value)
                            chunks += 1
                        finish = c.get("finish_reason") or finish
    except (httpx.HTTPError, ValueError) as e:
        reason = f"{type(e).__name__}: {e}"
    answer = "".join(content)
    row = dict(
        phase=phase,
        user=user,
        http_code=code,
        error=reason,
        valid=closed
        and reason is None
        and first is not None
        and (usage or {}).get("prompt_tokens") == PROMPT,
        prompt_sha256=hashval,
        usage=usage,
        expected_key=key,
        found_key=key in answer,
        output_sha256=sha256(answer.encode()).hexdigest(),
        finish_reason=finish,
        wall_s=time.perf_counter() - t0,
        ttft_s=first - t0 if first else None,
        start_s=t0 - common_t0,
        first_s=first - common_t0 if first else None,
        last_s=last - common_t0 if last else None,
        output_events=chunks,
        decode_tokens_per_s=(
            (usage["completion_tokens"] - 1) / (last - first)
            if usage and chunks >= 5 and last - first >= 0.2
            else None
        ),
    )
    write("requests.jsonl", row)
    print(json.dumps(row), flush=True)
    return row


def max_overlap(rows):
    deltas = [
        (r[k], d)
        for r in rows
        if r["valid"] and r["output_events"] >= 5 and r["last_s"] - r["first_s"] >= 1.0
        for k, d in [("first_s", 1), ("last_s", -1)]
    ]
    count = peak = 0
    for _, d in sorted(deltas):
        count += d
        peak = max(peak, count)
    return peak


async def arm(h, t, bases, label, users, budget):
    packed = [frame(t, bases[u], u, label, budget) for u in users]
    pre = await metrics(h)
    ts = time.perf_counter()
    done = asyncio.Event()
    sampler = asyncio.create_task(sample(h, label, done, ts))
    gate = asyncio.Event()
    qs = [
        asyncio.create_task(call(h, label, u, *p, ts, gate))
        for u, p in zip(users, packed)
    ]
    event("phase_start", phase=label, users=list(users), prompt=PROMPT, budget=budget)
    gate.set()
    try:
        rows = list(await asyncio.gather(*qs))
    finally:
        done.set()
        await sampler
    await asyncio.sleep(0.5)
    post = await metrics(h)
    delta = {
        s: {
            k: post[s][k] - v
            for k, v in pre[s].items()
            if k in COUNTER and k in post[s]
        }
        for s in pre
    }
    phase = dict(
        phase=label,
        users=list(users),
        budget=budget,
        results=rows,
        delta=delta,
        stream_peak_overlap=max_overlap(rows),
    )
    write("phases.jsonl", phase)
    event(
        "phase_complete",
        phase=label,
        valid=sum(r["valid"] for r in rows),
        found=sum(r["found_key"] for r in rows),
        gpu_hits_p=delta["p"].get("prefix_cache_hits_total", 0),
        l2_hits_p=delta["p"].get("external_prefix_cache_hits_total", 0),
        preemptions=[delta[s].get("num_preemptions_total") for s in ("p", "d")],
        decode_overlap=phase["stream_peak_overlap"],
    )
    return phase


async def main(model):
    t = Tokenizer.from_file(str(model / "tokenizer.json"))
    bases = {u: make_base(t, u) for u in USERS}
    assert len({tuple(prefix[:64]) for prefix, _ in bases.values()}) == len(USERS)
    opts = dict(
        timeout=httpx.Timeout(420, connect=8),
        trust_env=False,
        limits=httpx.Limits(max_connections=18, max_keepalive_connections=12),
    )
    async with httpx.AsyncClient(**opts) as h:
        for u in ("A", "B", "C"):
            a = await arm(h, t, bases, f"cold-{u}", (u,), 128)
            if not all(r["valid"] for r in a["results"]):
                raise RuntimeError("cold seed failed")
        for users in (("A", "B"), ("A", "B", "C")):
            await arm(h, t, bases, f"warm-C{len(users)}", users, 1024)
        # Add users until the first rotation with a miss or six verified.
        for n, u in enumerate(USERS[3:], start=4):
            a = await arm(h, t, bases, f"cold-{u}", (u,), 128)
            if not a["results"][0]["valid"]:
                raise RuntimeError("additional cold seed failed")
            hits = {}
            for v in reversed(USERS[:n]):
                a = await arm(h, t, bases, f"retention{n}-{v}", (v,), 128)
                pp = a["delta"]["p"]
                a_hit = pp.get("prefix_cache_hits_total", 0) + pp.get(
                    "external_prefix_cache_hits_total", 0
                )
                hits[v] = a["results"][0]["valid"] and a_hit >= 0.90 * PROMPT
            event(
                "retention_decision",
                sessions=n,
                all_at_least_90pct_cached=all(hits.values()),
                hits=hits,
            )
            if not all(hits.values()):
                break
    event("benchmark_complete")


def cli():
    global HERE, MODEL, ROLES, URL, USERS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Directory containing the already available tokenizer.json",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New evidence directory"
    )
    parser.add_argument("--model", default=MODEL, help="Served model name")
    parser.add_argument("--proxy-port", type=int, default=18000)
    parser.add_argument("--p-port", type=int, default=18100)
    parser.add_argument("--d-port", type=int, default=18200)
    parser.add_argument("--max-sessions", type=int, default=6, choices=range(4, 13))
    args = parser.parse_args()
    MODEL = args.model
    ROLES = {"p": args.p_port, "d": args.d_port}
    URL = f"http://127.0.0.1:{args.proxy_port}/v1/completions"
    USERS = tuple(chr(ord("A") + i) for i in range(args.max_sessions))
    HERE = args.out.resolve()
    HERE.mkdir(parents=True, exist_ok=False)
    asyncio.run(main(args.tokenizer))


if __name__ == "__main__":
    cli()
