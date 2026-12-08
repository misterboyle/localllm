#!/usr/bin/env python3
"""kv-gen-shape — what triggers the gen excess: max_tokens reservation or gen threshold?

Facts so far (off arm, kv-gen-probe): gen=64/mt=64 -> excess ~0; gen=204 and gen=234
both at mt=4096 -> +96.1 MiB, FLAT in gen; no decay; accounting returns to base.
Linear-in-max_tokens reservation is dead (mt=64 would reserve ~1.5 MiB, shows ~0).

Decisive cells, this probe:
  1. short-EOS: mt=4096, prompt engineered to stop gen well below 64.
     excess ~96 MiB -> max_tokens-driven; excess ~0 -> gen-threshold-driven.
  2. levels mt=1024/2048 (gen EOS-limited ~204): if the excess scales with mt the
     reservation story returns in (mt - T) x rate form; if flat ~96 at all levels
     with gen>64, the gen-threshold story wins.

Usage: kv-gen-shape.py [port] [tag]
"""

import json
import secrets
import sys
import time
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "30088"
TAG = sys.argv[2] if len(sys.argv) > 2 else "off"
BASE = f"http://localhost:{PORT}"
MODEL = "Qwen4-35B-A3B-oQ4e-mtp"

# rho (KiB/tok) and term (MiB) from the term-probe 10K+ law
LAW = {"off": (30.644, 216.7), "kv8": (21.264, 140.1), "kv4": (16.259, 99.3)}
rho, term_mib = LAW[TAG]
term = term_mib * 2**20

UNIT = (
    "func handle(req Request) (Response, error) {\n"
    "\tif req.ID == 0 {\n\t\treturn Response{}, ErrInvalidID\n\t}\n"
    "\treturn store.Load(ctx, req.ID)\n}\n\n"
    "// Review the failure path: the caller retries three times with backoff and logs\n"
    "// only the last error. 用一句话说明这段代码做什么。\n"
)
SHORT = ("\n\nSTOP. Do not explain. Reply with exactly one word and nothing else: DONE.")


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


def build_prompt(target, suffix=""):
    nonce = f"SHAPPROBE-{secrets.token_hex(8)} "
    head = nonce + "Calibration paragraph. " * 4 + "\n"
    blocks = max(1, (target * 3) // 40)
    text = head + UNIT * blocks + suffix
    for _ in range(8):
        n = count_tokens(text)
        if abs(n - target) <= 0.015 * target:
            return text
        blocks = max(1, round(blocks * target / n))
        text = head + UNIT * blocks + suffix
    return text


def fire(label, max_tokens, suffix=""):
    text = build_prompt(32768, suffix)
    before = kv_bytes()
    r = http("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens, "temperature": 0.0,
    })
    time.sleep(2)
    after = kv_bytes()
    p, g = r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]
    excess = (after - before) - rho * 1024 * p - term
    row = {"label": label, "max_tokens": max_tokens, "p_engine": p, "gen": g,
           "delta_bytes": after - before, "excess_bytes": excess}
    print(f"  {label:>10}: mt={max_tokens:>5} gen={g:>4} P={p} "
          f"delta={(after-before)/2**20:8.1f} MiB excess={excess/2**20:+8.3f} MiB")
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

    print(f"tag={TAG} rho={rho} term={term_mib} MiB baseline={kv_bytes()}")
    rows = [
        fire("anchor", 1),
        fire("mt64", 64),
        fire("mt1024", 1024),
        fire("mt2048", 2048),
        fire("mt4096", 4096),
        fire("shortEOS", 4096, suffix=SHORT),
    ]
    imm = kv_bytes()
    time.sleep(10)
    t10 = kv_bytes()
    time.sleep(20)
    t30 = kv_bytes()
    rows.append(fire("persist", 1))
    print(f"  decay(30s after shortEOS..persist): {(imm-t30)/2**20:+.3f} MiB")

    se = rows[5]
    verdict = ("MAX_TOKENS-driven" if se["excess_bytes"] > 40 * 2**20 else
               "GEN-threshold-driven" if abs(se["excess_bytes"]) < 5 * 2**20 else
               "INCONCLUSIVE")
    print(f"\nshort-EOS cell: gen={se['gen']} mt=4096 excess={se['excess_bytes']/2**20:+.3f} MiB"
          f" -> {verdict}")

    out = {"base": BASE, "tag": TAG, "rho": rho, "term_mib": term_mib, "rows": rows,
           "decay30_bytes": imm - t30, "verdict": verdict,
           "short_eos_gen": se["gen"]}
    path = f"/Users/michael/localllm/benchmarks/kv-gen-shape-{TAG}-20261207.json"
    json.dump(out, open(path, "w"), indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
