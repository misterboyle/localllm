#!/usr/bin/env python3
"""bench-4way.py — N-way concurrent decode-slot measurement (the batched case).

server-metrics-bench.py measures solo (sequential, peak n=1). This measures the
concurrent case the daily arm actually runs under (--max-concurrent 4): N requests
fired together at a context depth, reporting per-stream decode t/s (client-side,
first->last token), aggregate throughput, and TTFT, cross-checked against the
server's own counters.

Under concurrency the server histogram's sum(output)/sum(decode_time) collapses to
the PER-STREAM rate (each request's decode phase spans the shared batch window), so
the client-side per-stream number is the primary instrument and the server counter
is the cross-check.

Fresh random prompts per stream (unseeded, so no cross-run prefix-cache collision
and no cross-stream reuse). Agents share only the system/tools/skills front matter,
not conversation content, so fully-unique prompts are the realistic shape; the
decode rate keys on total context depth regardless of how the prefix splits.

    python3 bench-4way.py --port 30089 --model <id> \
        --depths "32768 131072 524288" --concurrency 4 --gen-tokens 256 \
        --out benchmarks/bench-4way.json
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

# Load the solo harness (hyphenated filename) to reuse its tested helpers.
_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "smb", os.path.join(_HERE, "server-metrics-bench.py"))
smb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smb)


def stream_one(base, model, prompt, max_tokens, timeout, out, idx, temp=0.0, top_p=None):
    """Fire one streaming request; record per-stream timing into out[idx]."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "thinking": False,
        "enable_mtp": True,
        "enable_pld": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p is not None:
        body["top_p"] = top_p
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"})
    t_send = time.perf_counter()
    t_first = None
    t_last = None
    n_delta = 0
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
                # qwen4 always streams thinking as reasoning_content (thinking:false
                # is ignored); count either field so all generated tokens register.
                tok = delta.get("content") or delta.get("reasoning_content")
                if tok:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    n_delta += 1
    except Exception as exc:  # noqa: BLE001
        err = str(exc)
    tokens = completion if completion is not None else n_delta
    res = {
        "idx": idx,
        "error": err,
        "ttft": round(t_first - t_send, 3) if t_first else None,
        "t_first_abs": t_first,
        "t_last_abs": t_last,
        "tokens": tokens,
        "n_delta": n_delta,
        "total_s": round(time.perf_counter() - t_send, 3),
    }
    if t_first and t_last and t_last > t_first and tokens > 1:
        res["decode_s"] = round(t_last - t_first, 3)
        res["decode_tps"] = round((tokens - 1) / (t_last - t_first), 1)
    out[idx] = res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--depths", default="32768 131072 524288")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--temp", type=float, default=0.0,
                    help="sampling temperature per stream (default 0, greedy)")
    ap.add_argument("--top-p", dest="top_p", type=float, default=None,
                    help="nucleus top_p per stream (default: omitted, server default)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    rng = random.Random()  # unseeded: fresh prompts, no cache collision
    rows = []
    for depth in (int(d) for d in args.depths.split()):
        prompts = [smb.fresh_prompt(base, depth, rng)[0]
                   for _ in range(args.concurrency)]
        pre = smb.snapshot(base)
        sampler = smb.Sampler(base)
        sampler.start()
        results = [None] * args.concurrency
        threads = [threading.Thread(
            target=stream_one,
            args=(base, args.model, p, args.gen_tokens, args.timeout, results, i,
                  args.temp, args.top_p))
            for i, p in enumerate(prompts)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        sampler.stop.set()
        sampler.join(timeout=3)
        d = smb.delta(pre, smb.snapshot(base))

        ok = [r for r in results if r and not r["error"]]
        errs = [r["error"] for r in results if r and r["error"]]
        per_tps = [r["decode_tps"] for r in ok if r.get("decode_tps")]
        ttfts = [r["ttft"] for r in ok if r.get("ttft") is not None]
        total_tokens = sum(r["tokens"] for r in ok)
        firsts = [r["t_first_abs"] for r in ok if r.get("t_first_abs")]
        lasts = [r["t_last_abs"] for r in ok if r.get("t_last_abs")]
        window = (max(lasts) - min(firsts)) if (firsts and lasts) else 0
        agg_tps = round(total_tokens / window, 1) if window else 0
        # server-counter cross-check: sum_out/sum_dec = per-stream under concurrency
        srv_dec = round((d["out_tok"] - d["success"]) / d["dec_s"], 1) if d["dec_s"] else 0

        row = {
            "depth": depth,
            "concurrency": args.concurrency,
            "wall_s": round(wall, 2),
            "n_ok": len(ok),
            "n_err": len(errs),
            "per_stream_decode_tps": per_tps,
            "per_stream_detail": [
                {k: r.get(k) for k in ("tokens", "n_delta", "decode_s", "decode_tps", "ttft")}
                for r in ok],
            "per_stream_mean": round(sum(per_tps) / len(per_tps), 1) if per_tps else 0,
            "per_stream_min": min(per_tps) if per_tps else 0,
            "per_stream_max": max(per_tps) if per_tps else 0,
            "aggregate_decode_tps": agg_tps,
            "mean_ttft_s": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0,
            "min_ttft_s": round(min(ttfts), 2) if ttfts else 0,
            "max_ttft_s": round(max(ttfts), 2) if ttfts else 0,
            "server_peak_running": sampler.peak,
            "server_success_delta": d["success"],
            "server_output_delta": d["out_tok"],
            "server_decode_tps": srv_dec,
            "errors": errs,
        }
        rows.append(row)
        print(f"depth {depth:>7}: per-stream mean {row['per_stream_mean']} t/s "
              f"(min {row['per_stream_min']}, max {row['per_stream_max']}), "
              f"aggregate {agg_tps} t/s, mean TTFT {row['mean_ttft_s']} s "
              f"(min {row['min_ttft_s']}, max {row['max_ttft_s']}), "
              f"peak_running {sampler.peak}, server_decode {srv_dec} t/s, "
              f"ok {len(ok)}/{args.concurrency}")
        if errs:
            print(f"  errors: {errs}")
        sys.stdout.flush()

    if args.out:
        json.dump({"base": base, "model": args.model, "rows": rows},
                  open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")
    return 0 if rows and all(r["n_ok"] == args.concurrency for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())