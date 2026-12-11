#!/usr/bin/env python3
"""ds4-quick-probe.py — client-side decode timing against ds4-server.

Same request shape as the head-to-head ladder (fresh soup prompts, LONG_TAIL,
temp 1.0, top_p 0.95, enable_thinking true, gen 512), measured client-side:
decode t/s = (tokens - 1) / (last - first token). The machine is exclusive
(qwen4-big idle), so client-side timing is sound for a quick competitiveness
check; the formal ladder uses server histograms (server-metrics-bench.py).

ds4-server has no /tokenize, so prompts are sized by the soup's ~1.4 words per
token heuristic instead of exact counts — a few percent off nominal depth,
which does not move decode rates materially.

    python3 ds4-quick-probe.py --port 30094 --model <id> \
        --depths "4096 131072" --reps 2 --gen-tokens 512
"""
import argparse
import importlib.util
import json
import os
import random
import time
import urllib.request

_HERE = os.path.expanduser("~/localllm")
_spec = importlib.util.spec_from_file_location(
    "smb", os.path.join(_HERE, "server-metrics-bench.py"))
smb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smb)


def soup_prompt(target, rng):
    words = [rng.choice(smb.SOUP) for _ in range(int(target * 0.72))]
    return " ".join(words) + smb.LONG_TAIL


def stream_one(base, model, prompt, max_tokens, temp, top_p, thinking, timeout):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "enable_thinking": thinking,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"})
    t_send = time.perf_counter()
    t_first = None
    t_last = None
    chunks = 0
    reasoning_chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    chunks += 1
                    if delta.get("reasoning_content"):
                        reasoning_chunks += 1
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
    if t_first is None or t_last is None:
        return {"error": "no tokens streamed"}
    tokens = usage["completion_tokens"] if usage and usage.get("completion_tokens") else chunks
    return {
        "tokens": tokens,
        "chunk_count": chunks,
        "reasoning_chunks": reasoning_chunks,
        "ttft_s": round(t_first - t_send, 2),
        "decode_tps": round((tokens - 1) / (t_last - t_first), 1) if tokens > 1 else 0,
        "finish": "length" if tokens >= max_tokens else "other",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--depths", default="4096 131072")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--gen-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", dest="top_p", type=float, default=0.95)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    model = args.model
    if not model:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
            model = json.loads(r.read())["data"][0]["id"]
    rng = random.Random(7)
    rows = []
    print(f"# {base} model={model} temp={args.temp} top_p={args.top_p} "
          f"thinking={not args.no_thinking} gen={args.gen_tokens} reps={args.reps}")
    for depth in (int(d) for d in args.depths.split()):
        prompt = soup_prompt(depth, rng)
        try:
            stream_one(base, model, prompt, 16, args.temp, args.top_p,
                       not args.no_thinking, args.timeout)   # warm-up, discarded
        except Exception as exc:
            print(f"{depth:>8} warm-up failed: {exc}")
            continue
        rates = []
        for _ in range(args.reps):
            res = stream_one(base, model, prompt, args.gen_tokens, args.temp,
                             args.top_p, not args.no_thinking, args.timeout)
            if res.get("error"):
                print(f"{depth:>8} rep failed: {res['error']}")
                continue
            rates.append(res)
            print(f"{depth:>8} rep: {res['decode_tps']:>7} t/s  ttft {res['ttft_s']:>7} s  "
                  f"tokens {res['tokens']} (reasoning chunks {res['reasoning_chunks']})  "
                  f"finish {res['finish']}", flush=True)
        if rates:
            mean = round(sum(r["decode_tps"] for r in rates) / len(rates), 1)
            rows.append({"depth": depth, "decode_tps_mean": mean,
                         "reps": rates, "ttft_s": round(sum(r["ttft_s"] for r in rates)/len(rates), 2)})
            print(f"{depth:>8} MEAN {mean} t/s over {len(rates)} reps", flush=True)
    if args.out:
        json.dump({"base": base, "model": model, "rows": rows},
                  open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()