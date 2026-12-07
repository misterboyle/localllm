#!/usr/bin/env python3
"""KV-4 probe, TWO-BOOT edition (26.12.2's per-request kv_quant is decorative —
negative-tested 2026-12-07: kv_quant:"zzz" is accepted, so a single-boot A/B
would silently mislabel both arms).

Modes (the chain calls dump twice, then compare):
  dump    — run the fixed case matrix against the CURRENTLY BOOTED server; the
            arm label comes from --arm, and the runner must have verified the
            engine's own [args] log line (kv-quant off|4) before calling.
  compare — merge the two dumps: identical / shared-prefix at temp0+seed0,
            needle hits, junk metrics, and the two /props snapshots for OUR
            KiB/token savings.

Nonces are fixed for a probe RUN (nonce file), so boot-1 and boot-2 see byte-
identical prompts; per-run uniqueness still defeats any cross-run cache.
Stdlib only.
"""
import argparse, json, os, random, re, string, sys, time, urllib.request

CASES_FILE = "/tmp/kv4-cases.json"          # written by dump, read by compare
OUT_DIR = os.path.expanduser("~/localllm/kv4-probe-20261207")

def post(base, path, body, timeout=7200):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def get(base, path, timeout=30):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.load(r)

def load_cases(nonce_file):
    """Deterministic case set: nonce file seeds the RNG so both boots get the
    same prompts, while the file itself is unique per run."""
    seed = int(hashlib_djb2(open(nonce_file).read()))
    cases_path = OUT_DIR + "/cases.json"
    if os.path.exists(cases_path):
        return json.load(open(cases_path))
    rng = random.Random(seed)
    span_src = open(os.path.expanduser("~/wiki/wiki/index.md"), encoding="utf-8").read()
    c = {}
    c["ctrl-arith"] = "What is 17*23? Answer with just the number."
    c["ctrl-exact"] = "Reply with exactly: kv probe alpha"
    c["ctrl-code"] = ("Write a Python function `first_duplicate(nums)` returning the first "
                      "value appearing twice, plus two asserts. Code only.")
    s = "N" + str(seed % 999991)
    c["span"] = (f"{span_src[11811:13287]}\n\nSalt {s}: Restate the third bullet of the "
                 "above in one sentence, then list every model name it mentions.")
    filler = open(os.path.expanduser("~/wiki/wiki/log.md"), encoding="utf-8",
                  errors="ignore").read()
    chunks = [filler[i:i+3072] for i in range(0, len(filler), 3072)]
    for sz in (32768, 65536):
        n = int(sz * 4)
        f, nn = [], 0
        while nn < n:
            for ch in chunks:
                f.append(ch); nn += len(ch)
                if nn >= n: break
        vals = [f"ORANGE-{rng.randint(1000,9999)}",
                f"{rng.uniform(1.0,9.9):.3f} exagrams",
                rng.choice(["Kochi", "Brest", "Suwalki", "Hokitika"])]
        marks = [f"[MARK {s}-{k}] {v}" for k, v in zip(
            range(3), ["The vault code is " + vals[0] + ".",
                       "The satellite mass is " + vals[1] + ".",
                       "The treaty port is " + vals[2] + "."])]
        pos = [len(f)//5, len(f)//2, 4*len(f)//5]
        for p, line in zip(pos, marks):
            f[p] = line + "\n" + f[p]
        q = ("Answer from the text only, quoting each exactly: (1) the vault code "
             "after the first MARK, (2) the satellite mass, (3) the treaty port.")
        c[f"needle-{sz}"] = {"prompt": "\n".join(f) + "\n\n" + q,
                             "checks": vals}
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(c, open(cases_path, "w"))
    return c

def hashlib_djb2(text):
    h = 5381
    for ch in text.encode():
        h = ((h * 33) + ch) & 0xFFFFFFFF
    return h

def junk_metrics(text):
    non_ascii = sum(1 for ch in text if ord(ch) > 0x2122) / max(1, len(text))
    attractor = 0
    for i in range(0, max(1, len(text) - 96), 7):
        w = text[i:i+24]
        if w and text.count(w) >= 4:
            attractor = 1; break
    return {"len": len(text), "non_ascii_frac": round(non_ascii, 4), "attractor": attractor}

def run_case(base, case_name, case, max_tok):
    if isinstance(case, dict):
        msgs = [{"role": "user", "content": case["prompt"]}]
    else:
        msgs = [{"role": "user", "content": case}]
    body = {"model": "probe", "messages": msgs, "temperature": 0, "seed": 0,
            "max_tokens": max_tok}
    t0 = time.time()
    d = post(base, "/v1/chat/completions", body)
    ch = d["choices"][0]["message"]
    return {"text": ch.get("content") or "", "reasoning": ch.get("reasoning_content") or "",
            "usage": d.get("usage", {}), "secs": round(time.time() - t0, 1)}

def dump(base, arm, nonce_file):
    c = load_cases(nonce_file)
    props = get(base, "/props")
    out = {"arm": arm, "props": props, "results": {}}
    for name, case in c.items():
        maxt = 64 if name.startswith("ctrl-arith") else 800 if name == "ctrl-code" else 600
        r = run_case(base, name, case, maxt)
        jm = junk_metrics(r["text"])
        out["results"][name] = r
        print(f"[{arm}/{name}] pt={r['usage'].get('prompt_tokens')} gen={r['usage'].get('completion_tokens')} "
              f"{r['secs']}s junk={jm}", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(out, open(f"{OUT_DIR}/dump-{arm}.json", "w"))
    print(f"dumped {arm} -> {OUT_DIR}/dump-{arm}.json")

def compare():
    a = json.load(open(f"{OUT_DIR}/dump-off.json"))
    b = json.load(open(f"{OUT_DIR}/dump-kv4.json"))
    rep = []
    for name in a["results"]:
        ta, tb = a["results"][name]["text"], b["results"][name]["text"]
        ra, rb = a["results"][name]["reasoning"], b["results"][name]["reasoning"]
        row = {"case": name, "identical": ta == tb and ra == rb,
               "shared_prefix": sum(1 for _ in __import__("itertools").takewhile(
                   lambda p: p[0] == p[1], zip(ta, tb))),
               "len_off": len(ta), "len_kv4": len(tb),
               "junk_off": junk_metrics(ta), "junk_kv4": junk_metrics(tb)}
        case = json.load(open(f"{OUT_DIR}/cases.json"))[name]
        if isinstance(case, dict) and "checks" in case:
            row["hits_off"] = sum(1 for v in case["checks"] if v in ta + ra)
            row["hits_kv4"] = sum(1 for v in case["checks"] if v in tb + rb)
        rep.append(row)
    mem = {}
    for side, d in (("off", a), ("kv4", b)):
        m = d.get("props", {}).get("memory", {})
        mem[side] = {k: m.get(k) for k in ("active_bytes", "weights_bytes",
                                           "kv_cache_bytes", "cache_bytes", "available_bytes")}
    json.dump({"report": rep, "mem": mem}, open(f"{OUT_DIR}/report.json", "w"), indent=1)
    with open(f"{OUT_DIR}/report.md", "w") as f:
        f.write("# KV-4 two-boot probe — oQ4e on 26.12.2 (affine-4 vs off)\n\n")
        f.write("| case | identical | shared_prefix off/kv4 | prompt_tok | hits off/kv4 | junk off | junk kv4 |\n|---|---|---|---|---|---|---|\n")
        for r in rep:
            h = f"{r.get('hits_off')}/{r.get('hits_kv4')}" if "hits_off" in r else "-"
            pt = json.load(open(f"{OUT_DIR}/dump-off.json"))["results"][r["case"]]["usage"].get("prompt_tokens")
            f.write(f"| {r['case']} | {r['identical']} | {r['shared_prefix']}/{r['len_kv4']} "
                    f"| {pt} | {h} | {r['junk_off']['non_ascii_frac']}/{r['junk_off']['attractor']} "
                    f"| {r['junk_kv4']['non_ascii_frac']}/{r['junk_kv4']['attractor']} |\n")
        f.write(f"\nmem: {json.dumps(mem, indent=1)}\n")
    print(f"WROTE {OUT_DIR}/report.md")
    for r in rep:
        print(json.dumps(r))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dump", "compare"])
    ap.add_argument("--base", default="http://127.0.0.1:30089")
    ap.add_argument("--arm", choices=["off", "kv4"])
    ap.add_argument("--nonce-file", default="/tmp/kv4-nonce.txt")
    args = ap.parse_args()
    if args.mode == "dump":
        assert args.arm
        dump(args.base, args.arm, args.nonce_file)
    else:
        compare()
