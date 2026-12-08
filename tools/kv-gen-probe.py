#!/usr/bin/env python3
"""kv-gen-probe — shape of the generated-token cost: linearity, transience, persistence.

The term-probe left gen cost measured at one level per arm (marginal slope between
gen=1 and gen~234). A fixed component is unidentifiable from within-arm deltas
(the gen=1 anchor absorbs it), so what settles the question:

  R1: unique ~32K prompt, max_tokens=1    -> base anchor (gen=1)
  R2: unique ~32K prompt, max_tokens=64   -> mid gen level
  R3: unique ~32K prompt, max_tokens=4096 -> high level (EOS-limited, ~200-234)
  delayed reads at +10s/+30s after R3     -> transience (decay = working memory)
  R4: unique ~32K prompt, max_tokens=1    -> does accounting return to clean base?

Analysis: rho-corrected marginal KiB/gen-token on each segment; counter decay
between immediate and delayed reads; R4-vs-R1 delta.

Usage: kv-gen-probe.py [port] [tag]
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

# rho (KiB/token) from the term-probe 10K+ law (benchmarks/kv-term-probe-*-20261207.json)
RHO = {"off": 30.644, "kv8": 21.264, "kv4": 16.259}
rho = RHO.get(TAG, 30.644)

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
    nonce = f"GENPROBE-{secrets.token_hex(8)} "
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


def fire(label, target, max_tokens, settle=2):
    text = build_prompt(target)
    before = kv_bytes()
    t0 = time.time()
    r = http("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens, "temperature": 0.0,
    })
    time.sleep(settle)
    after = kv_bytes()
    p, g = r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]
    row = {"label": label, "max_tokens": max_tokens, "p_engine": p, "gen": g,
           "delta_bytes": after - before, "before": before, "after": after,
           "elapsed_s": round(time.time() - t0, 1)}
    print(f"  {label}: P={p:>7} gen={g:>5} delta={(after-before)/2**20:8.1f} MiB"
          f"  counter={after/2**30:7.3f} GiB ({row['elapsed_s']}s)")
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

    print(f"tag={TAG} rho={rho} KiB/tok  baseline={kv_bytes()}")
    rows = [
        fire("R1", 32768, 1),
        fire("R2", 32768, 64),
        fire("R3", 32768, 4096),
    ]
    imm = rows[2]["after"]
    time.sleep(10)
    t10 = kv_bytes()
    time.sleep(20)
    t30 = kv_bytes()
    rows.append(fire("R4", 32768, 1))

    def marg(a, b):
        dp = (b["p_engine"] - a["p_engine"]) * rho * 1024
        dg = b["gen"] - a["gen"]
        return (b["delta_bytes"] - dp) / dg / 1024 if dg else float("nan"), dg

    g1, n1 = marg(rows[0], rows[1])
    g2, n2 = marg(rows[1], rows[2])
    dp41 = (rows[3]["p_engine"] - rows[0]["p_engine"]) * rho * 1024
    d41 = (rows[3]["delta_bytes"] - dp41 - rows[0]["delta_bytes"]) / 1024
    print(f"\nmarginal gen cost: seg1(1->{rows[1]['gen']}) {g1:7.1f} KiB/tok ({n1} tok)"
          f"   seg2(->{rows[2]['gen']}) {g2:7.1f} KiB/tok ({n2} tok)")
    print(f"transience: immediate={imm/2**20:.1f} +10s={t10/2**20:.1f} +30s={t30/2**20:.1f} MiB"
          f"   decay(30s)={(imm-t30)/2**20:+.2f} MiB")
    print(f"persistence: R4-R1 (rho-corrected) = {d41:+.1f} KiB")

    out = {"base": BASE, "tag": TAG, "rho": rho, "rows": rows,
           "delayed": {"immediate": imm, "t10": t10, "t30": t30},
           "analysis": {"seg1_kib_per_gen": round(g1, 1), "seg2_kib_per_gen": round(g2, 1),
                        "decay30_kib": round((imm - t30) / 1024, 1),
                        "r4_minus_r1_kib": round(d41, 1)}}
    path = f"/Users/michael/localllm/benchmarks/kv-gen-probe-{TAG}-20261207.json"
    json.dump(out, open(path, "w"), indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
