#!/usr/bin/env python3
"""bench-staggered.py — decode survival under staggered fleet loading.

The realistic 4-agent load is NOT "N cold prompts at once." Cold prefills at depth
serialize (measured 2026-12-08: 4 cold 524K prefills staggered to TTFT 154-618 s,
so the decodes never overlapped and the aggregate was a meaningless 2.2 t/s). The
real case is one agent booting a fresh session while the others are already deep in
decode, and the worst case is all four decoding at high context.

To measure batched decode the deep agents must already be in the decode phase, so
this harness WARMS each incumbent's context first (a one-time prefill that caches
it), simulating sessions whose KV is already loaded. The measurement then fires the
incumbents (they restore from cache and decode) and, after a delay, the fresh agent's
cold boot, and bins each incumbent's per-token arrival times into three windows:

  baseline    [incumbent first token .. fresh sent)   N-way batched decode, no boot
  contention  [fresh sent .. fresh first token)       N decoding + 1 cold prefill
  post        [fresh first token .. end]              all N+1 decoding (worst case)

The contention-vs-baseline ratio is the decode survival number: how much the booting
agent's prefill steals from the already-decoding agents.

    python3 bench-staggered.py --port 30089 --model <id> \
        --incumbent-depth 131072 --fresh-depth 32768 \
        --incumbents 3 --incumbent-gen 2048 --fresh-gen 256 --delay 2 \
        --out benchmarks/bench-staggered.json
"""
import argparse
import importlib.util
import json
import os
import random
import sys
import threading
import time
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "smb", os.path.join(_HERE, "server-metrics-bench.py"))
smb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smb)


def stream_timed(base, model, prompt, max_tokens, timeout, out, idx):
    """Streaming request; record per-token arrival timestamps into out[idx]."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "thinking": False,
        "enable_mtp": True,
        "enable_pld": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"})
    t_send = time.perf_counter()
    token_times = []
    completion = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    completion = chunk["usage"].get("completion_tokens")
                ch = chunk.get("choices") or []
                if not ch:
                    continue
                delta = ch[0].get("delta") or {}
                tok = delta.get("content") or delta.get("reasoning_content")
                if tok:
                    token_times.append(time.perf_counter())
    except Exception as exc:  # noqa: BLE001
        err = str(exc)
    out[idx] = {
        "idx": idx,
        "error": err,
        "t_send": t_send,
        "token_times": token_times,
        "t_first": token_times[0] if token_times else None,
        "t_last": token_times[-1] if token_times else None,
        "tokens": completion if completion is not None else len(token_times),
        "n_delta": len(token_times),
    }


def window_rate(token_times, a, b):
    """Tokens/s arriving in [a, b). Returns (rate, count)."""
    if a is None or b is None or b <= a:
        return None, 0
    n = sum(1 for t in token_times if a <= t < b)
    return round(n / (b - a), 1), n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--incumbent-depth", type=int, default=131072)
    ap.add_argument("--fresh-depth", type=int, default=32768)
    ap.add_argument("--incumbents", type=int, default=3)
    ap.add_argument("--incumbent-gen", type=int, default=2048)
    ap.add_argument("--fresh-gen", type=int, default=256)
    ap.add_argument("--delay", type=float, default=2.0,
                    help="seconds after incumbents start before firing the fresh boot")
    ap.add_argument("--no-fresh", action="store_true",
                    help="skip the fresh boot; measure the N-way steady-state decode "
                         "(the all-N-decode worst case)")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    rng = random.Random()

    inc_prompts = [smb.fresh_prompt(base, args.incumbent_depth, rng)[0]
                   for _ in range(args.incumbents)]
    fresh_prompt_text = smb.fresh_prompt(base, args.fresh_depth, rng)[0]

    # --- warm phase: prefill each incumbent context once so it caches ---
    print(f"warming {args.incumbents} incumbent contexts @ {args.incumbent_depth} tokens ...")
    warm = {}
    for i, p in enumerate(inc_prompts):
        stream_timed(base, args.model, p, 1, args.timeout, warm, i)
        tt = warm[i].get("t_first")
        ttft = round(tt - warm[i]["t_send"], 2) if tt and warm[i]["t_send"] else None
        print(f"  warm incumbent {i}: ttft {ttft} s, err {warm[i]['error']}")
        sys.stdout.flush()

    # --- measure phase ---
    results = {}
    inc_threads = [threading.Thread(
        target=stream_timed,
        args=(base, args.model, p, args.incumbent_gen, args.timeout, results, i))
        for i, p in enumerate(inc_prompts)]
    for t in inc_threads:
        t.start()
    fresh_send = None
    fresh_thread = None
    if not args.no_fresh:
        time.sleep(args.delay)
        fresh_send = time.perf_counter()
        fresh_thread = threading.Thread(
            target=stream_timed,
            args=(base, args.model, fresh_prompt_text, args.fresh_gen, args.timeout, results, 99))
        fresh_thread.start()
    for t in inc_threads + ([fresh_thread] if fresh_thread else []):
        t.join()

    fresh = results.get(99)
    fresh_first = fresh.get("t_first") if fresh else None
    fresh_ttft = round(fresh_first - fresh["t_send"], 2) if fresh_first and fresh else None

    rows = []
    for i in range(args.incumbents):
        r = results.get(i)
        if not r or r["error"] or not r["token_times"]:
            rows.append({"idx": i, "error": r["error"] if r else "missing"})
            continue
        ttft = round(r["t_first"] - r["t_send"], 2)
        if args.no_fresh:
            overall, overall_n = window_rate(r["token_times"], r["t_first"], r["t_last"])
            rows.append({"idx": i, "ttft_s": ttft, "tokens": r["tokens"],
                         "overall_tps": overall, "overall_n": overall_n})
            continue
        base_rate, base_n = window_rate(r["token_times"], r["t_first"], fresh_send)
        cont_rate, cont_n = window_rate(r["token_times"], fresh_send, fresh_first)
        post_rate, post_n = window_rate(r["token_times"], fresh_first, r["t_last"])
        rows.append({
            "idx": i,
            "ttft_s": ttft,
            "tokens": r["tokens"],
            "baseline_tps": base_rate, "baseline_n": base_n,
            "contention_tps": cont_rate, "contention_n": cont_n,
            "post_tps": post_rate, "post_n": post_n,
        })

    out = {"base": base, "model": args.model,
           "incumbent_depth": args.incumbent_depth,
           "incumbents": args.incumbents,
           "no_fresh": args.no_fresh,
           "rows": rows}

    if args.no_fresh:
        print(f"\n{args.incumbents}-way steady-state decode @ {args.incumbent_depth} "
              f"(all {args.incumbents} deep streams decoding together):")
        print(f"{'inc':>3} {'ttft':>7} {'overall tps':>12}")
        rates = []
        for row in rows:
            if "error" in row:
                print(f"{row['idx']:>3}  ERROR {row['error']}")
            else:
                if row.get("overall_tps"):
                    rates.append(row["overall_tps"])
                print(f"{row['idx']:>3} {row['ttft_s']:>7} {row.get('overall_tps'):>12}")
        if rates:
            mean = round(sum(rates) / len(rates), 1)
            print(f"\nmean {args.incumbents}-way decode: {mean} t/s per stream "
                  f"(aggregate {round(mean * args.incumbents, 1)} t/s)")
            out["mean_overall_tps"] = mean
    else:
        print(f"\nfresh boot @ {args.fresh_depth}: ttft {fresh_ttft} s, "
              f"err {fresh['error'] if fresh else '?'}")
        print(f"{'inc':>3} {'ttft':>7} {'baseline':>10} {'contention':>11} {'post':>9}  survival")
        survivals = []
        for row in rows:
            if "error" in row:
                print(f"{row['idx']:>3}  ERROR {row['error']}")
                continue
            surv = (round(100 * row["contention_tps"] / row["baseline_tps"], 1)
                    if row["contention_tps"] and row["baseline_tps"] else None)
            if surv:
                survivals.append(surv)
            print(f"{row['idx']:>3} {row['ttft_s']:>7} {row['baseline_tps']:>10} "
                  f"{row['contention_tps']:>11} {row['post_tps']:>9}  "
                  f"{str(surv) + '%' if surv else 'n/a'}")
        if survivals:
            mean_surv = round(sum(survivals) / len(survivals), 1)
            print(f"\nmean decode survival during fresh boot: {mean_surv}%")
            out["mean_survival_pct"] = mean_surv
        out["fresh_depth"] = args.fresh_depth
        out["fresh_ttft_s"] = fresh_ttft

    if args.out:
        json.dump(out, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())