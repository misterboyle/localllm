#!/usr/bin/env python3
"""reservation-or-consumption: prompt-size ladder on the kv_cache_bytes counter.

Fires unique prompts of increasing size (max_tokens=1 fixed, so any output-budget
reservation cannot track the request's max_tokens) against a fresh server and fits

    delta(kv_cache_bytes) = rho * (P + B)

Reservation accounting predicts B ~= 65,536 (the server's agent output budget);
consumption accounting predicts B ~= 0. The two models differ ~10x at the 8K point.
"""

import json
import secrets
import sys
import time
import urllib.request

BASE = f"http://localhost:{sys.argv[1] if len(sys.argv) > 1 else '30088'}"
MODEL = "Qwen4-35B-A3B-oQ4e-mtp"
SIZES = [8192, 32768, 98304]

UNIT = (
    "func handle(req Request) (Response, error) {\n"
    "\tif req.ID == 0 {\n\t\treturn Response{}, ErrInvalidID\n\t}\n"
    "\treturn store.Load(ctx, req.ID)\n}\n\n"
    "// Review the failure path: the caller retries three times with backoff and logs\n"
    "// only the last error. 用一句话说明这段代码做什么。\n"
)


def http(path, body=None, timeout=300):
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
            return text, n
        blocks = max(1, round(blocks * target / n))
        text = head + UNIT * blocks
    return text, n


def main():
    # readiness witness: /v1/models loaded (NOT /health)
    for _ in range(45):
        try:
            d = http("/v1/models", timeout=3)
            if d["data"][0].get("loaded"):
                break
        except Exception:
            pass
        time.sleep(4)
    else:
        sys.exit("server not ready")

    base_kv = kv_bytes()
    print(f"baseline kv_cache_bytes: {base_kv}")
    rows = []
    for target in SIZES:
        text, approx = build_prompt(target)
        before = kv_bytes()
        t0 = time.time()
        r = http("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 1, "temperature": 0.0,
        }, timeout=600)
        elapsed = time.time() - t0
        time.sleep(2)  # let the decode-end checkpoint settle before reading
        after = kv_bytes()
        p_engine = r["usage"]["prompt_tokens"]
        delta = after - before
        rows.append({"target": target, "approx": approx, "p_engine": p_engine,
                     "delta_bytes": delta, "elapsed_s": round(elapsed, 1),
                     "gen": r["usage"]["completion_tokens"]})
        print(f"P={p_engine:>7} (target {target:>6})  delta={delta/2**30:6.3f} GiB"
              f"  = {delta/p_engine/1024:6.2f} KiB/prompt-tok  ({elapsed:.1f}s)")

    # least-squares fit delta = rho * P + intercept
    n = len(rows)
    xs = [r["p_engine"] for r in rows]
    ys = [r["delta_bytes"] for r in rows]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    rho = sxy / sxx
    intercept = my - rho * mx
    B = intercept / rho if rho else float("nan")
    resid = [y - (rho * x + intercept) for x, y in zip(xs, ys)]
    print(f"\nfit: rho = {rho/1024:.3f} KiB/token, intercept = {intercept/2**30:.3f} GiB")
    print(f"implied B = {B:,.0f} tokens   (reservation: ~65,536 | consumption: ~0)")
    print(f"residuals: {[round(r/2**30, 4) for r in resid]} GiB")
    verdict = ("RESERVATION" if B > 32768 else
               "CONSUMPTION" if abs(B) < 8192 else "INCONCLUSIVE/OTHER")
    print(f"verdict: {verdict}")
    out = {"base": BASE, "rows": rows,
           "fit": {"rho_kib_per_token": round(rho / 1024, 3),
                   "intercept_gib": round(intercept / 2**30, 3),
                   "implied_B_tokens": round(B), "verdict": verdict}}
    path = f"/Users/michael/localllm/benchmarks/kv-counter-ladder-{sys.argv[2] if len(sys.argv) > 2 else 'probe'}-20261207.json"
    json.dump(out, open(path, "w"), indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
