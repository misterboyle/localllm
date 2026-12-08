#!/usr/bin/env python3
"""kv-term-probe — what is the fixed per-entry term in kv_cache_bytes growth?

Sequence on a fresh server (per arm), all prompts nonce-unique (prefix-miss
guaranteed; the first token differs):

  A, B : unique ~32K prompts, max_tokens=1  -> per-entry vs one-time:
         d_A == d_B means the term recurs per entry; d_B = d_A - term means
         it was a one-time pool init absorbed by the ladder's intercept fit.
  C, D, E : unique ~2K / ~8K / ~98K, max_tokens=1 -> 4-size ladder fit
         (A, B share a size; distinct sizes 2K/8K/32K/98K give the lever arm),
         tightening the intercept and testing the small-P shape.
  F : unique ~32K, max_tokens=4096 -> residual = d_F - rho*(P+gen);
         residual == term means the term is independent of generation;
         a gap means it tracks generated tokens / output budget.

Memory budget: ~208K tokens of entries + terms ~= 7.4 GiB on the off arm,
under the ~10.9 GiB hot-cache cap. Usage: kv-term-probe.py [port] [tag]
"""

import json
import secrets
import sys
import time
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "30088"
TAG = sys.argv[2] if len(sys.argv) > 2 else "probe"
BASE = f"http://localhost:{PORT}"
MODEL = "Qwen4-35B-A3B-oQ4e-mtp"

UNIT = (
    "func handle(req Request) (Response, error) {\n"
    "\tif req.ID == 0 {\n\t\treturn Response{}, ErrInvalidID\n\t}\n"
    "\treturn store.Load(ctx, req.ID)\n}\n\n"
    "// Review the failure path: the caller retries three times with backoff and logs\n"
    "// only the last error. 用一句话说明这段代码做什么。\n"
)


def http(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def count_tokens(text):
    return len(http("/tokenize", {"content": text, "add_bos": False})["tokens"])


def kv_bytes():
    return http("/props", timeout=10)["memory"]["kv_cache_bytes"]


def build_prompt(target):
    nonce = f"PROBE-{secrets.token_hex(8)} "
    head = nonce + "Calibration paragraph. " * 4 + "\n"
    blocks = max(1, (target * 3) // 40)
    text = head + UNIT * blocks
    for _ in range(8):
        n = count_tokens(text)
        if abs(n - target) <= 0.01 * target:
            return text
        blocks = max(1, round(blocks * target / n))
        text = head + UNIT * blocks
    return text


def fire(label, target, max_tokens):
    text = build_prompt(target)
    before = kv_bytes()
    t0 = time.time()
    r = http("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens, "temperature": 0.0,
    })
    time.sleep(2)
    after = kv_bytes()
    p = r["usage"]["prompt_tokens"]
    g = r["usage"]["completion_tokens"]
    d = after - before
    row = {"label": label, "target": target, "max_tokens": max_tokens,
           "p_engine": p, "gen": g, "delta_bytes": d,
           "elapsed_s": round(time.time() - t0, 1)}
    print(f"  {label}: P={p:>7} gen={g:>5} delta={d/2**20:8.1f} MiB"
          f"  ({row['elapsed_s']}s)")
    return row


def main():
    for _ in range(45):
        try:
            if http("/v1/models", timeout=3)["data"][0].get("loaded"):
                break
        except Exception:
            pass
        time.sleep(4)
    else:
        sys.exit("server not ready")

    print(f"baseline: {kv_bytes()} bytes")
    rows = [
        fire("A", 32768, 1),
        fire("B", 32768, 1),
        fire("C", 2048, 1),
        fire("D", 8192, 1),
        fire("E", 98304, 1),
        fire("F", 32768, 4096),
    ]

    # Q1: per-entry vs one-time
    dA, dB = rows[0]["delta_bytes"], rows[1]["delta_bytes"]
    gap = dA - dB
    print(f"\nQ1 per-entry vs one-time: d_A={dA/2**20:.1f} MiB d_B={dB/2**20:.1f} MiB"
          f" gap={gap/2**20:.1f} MiB ({gap/dA*100:.1f}%)")

    # ladder fit on the max_tokens=1 rows (A,B,C,D,E)
    xs = [r["p_engine"] for r in rows[:5]]
    ys = [r["delta_bytes"] for r in rows[:5]]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    rho = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    c = my - rho * mx
    resid = [y - (rho * x + c) for x, y in zip(xs, ys)]
    print(f"fit: rho={rho/1024:.3f} KiB/token  term={c/2**20:.1f} MiB"
          f"  B=term/rho={c/rho:,.0f} tok  resid={[round(r/2**20,1) for r in resid]} MiB")

    # Q2: term dependence on generation (row F)
    f = rows[5]
    pred = rho * (f["p_engine"] + f["gen"]) + c
    print(f"Q2 gen-dependence: d_F={f['delta_bytes']/2**20:.1f} MiB vs"
          f" rho*(P+gen)+term={pred/2**20:.1f} MiB  gap={(f['delta_bytes']-pred)/2**20:.1f} MiB")

    out = {"base": BASE, "tag": TAG, "rows": rows,
           "fit": {"rho_kib": round(rho / 1024, 3), "term_mib": round(c / 2**20, 1),
                   "B_tokens": round(c / rho), "q1_gap_mib": round(gap / 2**20, 1),
                   "q2_gap_mib": round((f["delta_bytes"] - pred) / 2**20, 1)}}
    path = f"/Users/michael/localllm/benchmarks/kv-term-probe-{TAG}-20261207.json"
    json.dump(out, open(path, "w"), indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
