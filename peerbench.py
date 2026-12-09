#!/usr/bin/env python3
"""peerbench.py — client-side decode rates for the peer-protocol engine comparison.

One wire protocol for every engine on one box, measured the way the peer
harnesses measure (client-side, streaming): greedy temp-0, thinking off,
fresh code prompts at 1K/4K depth, 768-token answers, median over reps.
Rate = completion_tokens / (t_last_content_chunk - t_first_content_chunk);
exact token counts come from stream_options.include_usage. TTFT is reported
beside it. The same seed feeds every engine, so the prompts are identical
text across arms and the ratios are internally consistent; engine ratios on
one machine port to another chip via the characterized Ultra/Max wall
(+22-33% decode, 2026-12-08 cross-chip matrix).

Thinking-off is per-engine and MUST be probed before the run, never assumed:
mlx-serve 26.12.2 accepts enable_thinking:false and ignores reasoning_effort
"off" and a bare thinking field (five-variant probe, 2026-12-08, bigmac).
oMLX documents both enable_thinking=false and reasoning_effort="off" for
qwen4_moe. Use --thinking-field/--thinking-value to override after probing;
the probe witness is the response shape (reasoning_content absent, content
starts as the answer) plus finish_reason=length on the window fill.

Window fill is checked per rep: an answer that ends early (usage tokens well
under max_tokens) makes the row a planner-warm-up artefact, not a decode
rate — the LONG_TAIL lesson from server-metrics-bench.py, now a printed flag.

    python3 benchmarks/peerbench.py --port 30089 --engine mlxserve \
        --depths "1024 4096" --reps 3 --out benchmarks/peer-lilmac-mlxserve.json
"""

import argparse
import importlib.util
import json
import statistics
import time
import urllib.request

# The prompt builders live in server-metrics-bench.py (hyphenated name — importlib).
_spec = importlib.util.spec_from_file_location(
    "smb", __file__.rsplit("/", 1)[0] + "/server-metrics-bench.py")
smb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smb)

import random  # noqa: E402  (after importlib, kept explicit)
import urllib.error  # noqa: E402


def _count_tokens_compat(base: str, text: str) -> int:
    """mlx-serve's /tokenize wants {content, add_bos}; oMLX and the vLLM-compatible
    servers want {prompt} (oMLX's 422 names both schemas). Try both — probe the
    schema, don't assume it (the instrument-before-number law)."""
    try:
        return len(smb.http_json(f"{base}/tokenize",
                                 {"content": text, "add_bos": False})["tokens"])
    except urllib.error.HTTPError as exc:
        if exc.code == 422:
            return len(smb.http_json(f"{base}/tokenize", {"prompt": text})["tokens"])
        raise


smb.count_tokens = _count_tokens_compat


def http_json(url: str, body: dict | None = None, timeout: float = 120) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def stream_one(base: str, model: str, prompt: str, max_tokens: int,
               temp: float, think_off: dict, timeout: float) -> dict:
    """One streaming request; return client-side timing + usage."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temp,
            "stream": True, "stream_options": {"include_usage": True}}
    body.update(think_off)
    req = urllib.request.Request(f"{base}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t_send = time.perf_counter()
    t_first = t_last = None
    usage = None
    reasoning_seen = False
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning_seen = True
                if delta.get("content"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
    return {"t_send": t_send, "t_first": t_first, "t_last": t_last,
            "ttft": (t_first - t_send) if t_first else None,
            "usage": usage, "reasoning_seen": reasoning_seen}


def run_depth(base: str, model: str, depths: list, gen: int, reps: int,
              think_off: dict, seed: int, timeout: float) -> list:
    rng = random.Random(seed)
    rows = []
    for depth in depths:
        rates, ttfts, fills = [], [], []
        for i in range(reps):
            prompt, exact = smb.fresh_code_prompt(base, depth, rng)
            r = stream_one(base, model, prompt, gen, 0.0, think_off, timeout)
            n = (r["usage"] or {}).get("completion_tokens")
            if not (r["t_first"] and r["t_last"] and n):
                rows.append({"depth": depth, "rep": i, "error": "no usage/timing",
                             "reasoning_seen": r["reasoning_seen"]})
                continue
            span = r["t_last"] - r["t_first"]
            rate = n / span if span > 0 else 0.0
            rates.append(rate)
            ttfts.append(r["ttft"])
            fills.append(n)
            rows.append({"depth": depth, "rep": i, "rate": round(rate, 1),
                         "ttft": round(r["ttft"], 3), "tokens": n,
                         "prompt_tokens": exact, "fill": round(n / gen, 3),
                         "reasoning_seen": r["reasoning_seen"],
                         "usage": r["usage"]})
        if rates:
            print(f"{depth:>8} {statistics.median(rates):>8.1f} t/s "
                  f"(range {min(rates):.1f}-{max(rates):.1f}) "
                  f"TTFT {statistics.median(ttfts):.2f}s "
                  f"fill {statistics.median(fills)}/{gen} "
                  f"reasoning={'YES' if any(x['reasoning_seen'] for x in rows if x.get('depth')==depth) else 'no'}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--model", default="", help="model id; default = first of /v1/models")
    ap.add_argument("--engine", default="generic",
                    help="label for the row (mlxserve/omlx/kapitsa/...)")
    ap.add_argument("--depths", default="1024 4096")
    ap.add_argument("--gen-tokens", type=int, default=768)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1, help="same seed for every engine = same prompts")
    ap.add_argument("--warmup", type=int, default=2, help="throwaway generations before measuring")
    ap.add_argument("--thinking-field", default="enable_thinking")
    ap.add_argument("--thinking-value", default="false",
                    help='JSON scalar for the thinking-off field (false or "off")')
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base = args.base or f"http://127.0.0.1:{args.port}"

    model = args.model
    if not model:
        ids = [m["id"] for m in http_json(f"{base}/v1/models")["data"]]
        if len(ids) != 1:
            raise SystemExit(f"--model required; the server lists {len(ids)}: {ids}")
        model = ids[0]
    print(f"# {base} engine={args.engine} model={model} seed={args.seed} "
          f"think_off={args.thinking_field}={args.thinking_value} gen={args.gen_tokens}")

    think_off = {args.thinking_field: (False if args.thinking_value == "false" else args.thinking_value)}

    # warm-up: kernel/clock warm-up is a multi-request curve (the fresh-process law),
    # and it must run the MEASURED path — a thinking-on warm-up warms a different
    # code path and leaves the measured rows cold (the 2026-12-09 first oMLX run).
    for i in range(args.warmup):
        r = stream_one(base, model, "Count 1 to 10 as a Python list. Code only.",
                       32, 0.0, think_off, args.timeout)
        print(f"warm {i}: tokens={(r['usage'] or {}).get('completion_tokens')} "
              f"reasoning={'YES' if r['reasoning_seen'] else 'no'}")

    rows = run_depth(base, model, [int(d) for d in args.depths.split()],
                     args.gen_tokens, args.reps, think_off, args.seed, args.timeout)
    if args.out:
        json.dump({"base": base, "engine": args.engine, "model": model,
                   "seed": args.seed, "gen_tokens": args.gen_tokens,
                   "think_off": think_off, "rows": rows}, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
