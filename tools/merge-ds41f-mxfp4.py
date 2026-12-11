#!/usr/bin/env python3
"""merge-ds41f-mxfp4.py — streaming merge of the 9-shard deepseek41 GGUF into one file.

The ds4 engine reads ONE GGUF (antirez's download_model.sh merges after download;
mlx-serve refuses splits by name, #586). This merger writes the single file
incrementally and deletes each shard only after its data is copied, fsync'd and
sample-hash verified, so peak extra disk stays bounded by the largest shard.
Layout hypotheses are verified in a dry run before a single byte is written:

  H1  shard 1 carries the split.* keys as its LAST three KV pairs
      (engine_pick.zig: "Writers put it after every other key")
  H2  tensor data is packed back-to-back: offset[k+1] == offset[k] + size[k]
      for every non-last tensor of every shard
  H3  sizes come from ds4.c's gguf_types[] table (block_elems/block_bytes),
      cross-checked against H2's offset arithmetic on ~1030 of 1046 tensors

State file makes the run resumable: a crash mid-shard loses nothing (the shard
is deleted only after verification), and the merged file is truncated back to
the last checkpoint on resume.

    python3 merge-ds41f-mxfp4.py --dry     # verify, print the plan, write nothing
    python3 merge-ds41f-mxfp4.py --run     # merge, verify, delete shards
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

MODEL_DIR = os.path.expanduser(
    "~/.localllm/models/DeepSeek-V4.1-Flash-1017-MXFP4-experts")
SHARD_GLOB = "DeepSeek-V4.1-Flash-1017-MXFP4-experts-{i:05d}-of-00009.gguf"
OUT_NAME = "DeepSeek-V4.1-Flash-1017-MXFP4.gguf"
STATE = os.path.join(MODEL_DIR, "merge-state.json")
CHUNK = 64 << 20          # 64 MiB copy chunks
SAMPLE = 16 << 20         # 16 MiB sample-hash windows at each end of a shard range

# ds4.c gguf_types[]: type -> (block_elems, block_bytes); tensor_nbytes =
# ceil(elements / block_elems) * block_bytes.
DS4_TYPES = {
    0: ("f32", 1, 4), 1: ("f16", 1, 2), 2: ("q4_0", 32, 18), 3: ("q4_1", 32, 20),
    6: ("q5_0", 32, 22), 7: ("q5_1", 32, 24), 8: ("q8_0", 32, 34), 9: ("q8_1", 32, 40),
    10: ("q2_k", 256, 84), 11: ("q3_k", 256, 110), 12: ("q4_k", 256, 144),
    13: ("q5_k", 256, 176), 14: ("q6_k", 256, 210), 15: ("q8_k", 256, 292),
    16: ("iq2_xxs", 256, 66), 17: ("iq2_xs", 256, 74), 18: ("iq3_xxs", 256, 98),
    19: ("iq1_s", 256, 110), 20: ("iq4_nl", 256, 50), 21: ("iq3_s", 256, 110),
    22: ("iq2_s", 256, 82), 23: ("iq4_xs", 256, 136), 24: ("i8", 1, 1),
    25: ("i16", 1, 2), 26: ("i32", 1, 4), 27: ("i64", 1, 8), 28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56), 30: ("bf16", 1, 2), 39: ("mxfp4", 32, 17),
}

KV_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def fail(msg):
    print(f"ABORT: {msg}", file=sys.stderr)
    sys.exit(1)


def read_kv_at(f, pos):
    """Read a GGUF string at pos; return (bytes, new_pos)."""
    f.seek(pos)
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n), pos + 8 + n


def skip_kv_value(f, t):
    if t == 8:
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
        return
    if t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (cnt,) = struct.unpack("<Q", f.read(8))
        for _ in range(cnt):
            skip_kv_value(f, et)
        return
    f.read(KV_SIZE[t])


def parse_shard(path):
    """Header, KV section (with per-key start offsets), tensor info, data start."""
    with open(path, "rb") as f:
        head = f.read(24)
        if head[:4] != b"GGUF":
            fail(f"{path}: bad magic")
        ver, nten, nkv = struct.unpack("<IQQ", head[4:])
        if ver != 3:
            fail(f"{path}: gguf version {ver}, expected 3")
        # KV section: walk pairs sequentially, recording each key's start offset.
        f.seek(24)
        kv_keys = []          # (name, start_offset)
        for _ in range(nkv):
            start = f.tell()
            (n,) = struct.unpack("<Q", f.read(8))
            raw = f.read(n)
            (t,) = struct.unpack("<I", f.read(4))
            skip_kv_value(f, t)
            kv_keys.append((raw.decode("utf-8", "replace"), start))
        kv_end = f.tell()
        # Tensor info section.
        tensors = []          # dicts: name(bytes), ndim, dims, type, offset
        for _ in range(nten):
            (n,) = struct.unpack("<Q", f.read(8))
            name = f.read(n)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd)))
            (t,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            tensors.append({"name": name, "ndim": nd, "dims": dims, "type": t, "offset": off})
        info_end = f.tell()
        f.seek(0, 2)
        file_size = f.tell()
    align = 32
    # general.alignment from KV (sequential walk again).
    with open(path, "rb") as f:
        f.seek(24)
        for _ in range(nkv):
            (n,) = struct.unpack("<Q", f.read(8))
            key = f.read(n)
            (t,) = struct.unpack("<I", f.read(4))
            if key == b"general.alignment":
                (align,) = struct.unpack("<I", f.read(4))
                break
            skip_kv_value(f, t)
    data_start = (info_end + align - 1) // align * align
    return {
        "path": path, "nten": nten, "nkv": nkv, "kv_keys": kv_keys,
        "kv_start": 24, "kv_end": kv_end, "tensors": tensors,
        "info_end": info_end, "data_start": data_start,
        "file_size": file_size, "align": align,
    }


def tensor_nbytes(t):
    if t["type"] not in DS4_TYPES:
        fail(f"unknown gguf type {t['type']} in {t['name']!r}")
    _, be, bb = DS4_TYPES[t["type"]]
    elems = 1
    for d in t["dims"]:
        elems *= d
    return ((elems + be - 1) // be) * bb


def dry_run(shards):
    s1 = shards[0]
    # H1: split.* keys are the last three KV pairs of shard 1.
    split_idx = [i for i, (k, _) in enumerate(s1["kv_keys"]) if k.startswith("split.")]
    if len(split_idx) != 3 or split_idx != [s1["nkv"] - 3, s1["nkv"] - 2, s1["nkv"] - 1]:
        fail(f"H1 violated: split.* keys at {split_idx} of {s1['nkv']} (expected last 3)")
    split_names = [s1["kv_keys"][i][0] for i in split_idx]
    kv_cut = s1["kv_keys"][split_idx[0]][1]
    print(f"H1 ok: {split_names} are the last 3 KV pairs; KV cut at byte {kv_cut}")

    # H2/H3: back-to-back packing + type-table sizes reproduce every offset.
    total_bytes = 0
    types_seen = {}
    for si, sh in enumerate(shards):
        n = sh["nten"]
        if sh["align"] != 32:
            fail(f"shard {si+1}: alignment {sh['align']} != 32")
        if sh["tensors"][0]["offset"] != 0:
            fail(f"shard {si+1}: first tensor offset != 0")
        for k, t in enumerate(sh["tensors"]):
            sz = tensor_nbytes(t)
            types_seen[t["type"]] = types_seen.get(t["type"], 0) + 1
            if k + 1 < n:
                nxt = sh["tensors"][k + 1]["offset"]
                aligned_end = (t["offset"] + sz + 31) // 32 * 32
                if nxt != aligned_end:
                    fail(f"H2 violated: shard {si+1} tensor {k} ({t['name'].decode()}) "
                         f"size {sz}: offset+align32 = {aligned_end} != next offset {nxt}")
            else:
                end = sh["data_start"] + t["offset"] + sz
                trail = sh["file_size"] - end
                if not (0 <= trail < 32):
                    fail(f"shard {si+1}: last tensor ends {trail} bytes past file end")
        data_bytes = sh["data_start"] + sh["tensors"][-1]["offset"] + tensor_nbytes(sh["tensors"][-1])
        total_bytes += data_bytes
        print(f"shard {si+1}: {n} tensors, {sh['file_size']/2**30:.1f} GiB, "
              f"data to {data_bytes/2**30:.2f} GiB, trailing slack ok")
    print(f"H2+H3 ok on all {sum(s['nten'] for s in shards)} tensors; type ids: "
          + ", ".join(f"{DS4_TYPES[t][0]}x{c}" for t, c in sorted(types_seen.items())))

    # Layout plan.
    new_kv_count = s1["nkv"] - 3
    kv_bytes_len = kv_cut - 24
    # Encode the tensor-info section with placeholder offsets to fix its length.
    def encode_table(offsets):
        out = bytearray()
        for t, off in zip([t for sh in shards for t in sh["tensors"]], offsets):
            out += struct.pack("<Q", len(t["name"])) + t["name"]
            out += struct.pack("<I", t["ndim"])
            out += struct.pack("<" + "Q" * t["ndim"], *t["dims"])
            out += struct.pack("<I", t["type"])
            out += struct.pack("<Q", off)
        return bytes(out)
    all_tensors = [t for sh in shards for t in sh["tensors"]]
    table_len = len(encode_table([0] * len(all_tensors)))
    info_end_new = 24 + kv_bytes_len + table_len
    data_start_new = (info_end_new + 31) // 32 * 32
    offsets, acc = [], 0
    for t in all_tensors:
        offsets.append(acc)
        acc = (acc + tensor_nbytes(t) + 31) // 32 * 32
    print(f"plan: {len(all_tensors)} tensors, kv_count {new_kv_count}, "
          f"header+kv {24 + kv_bytes_len} B, table {table_len} B, "
          f"data starts {data_start_new}, total data {acc/2**30:.2f} GiB")
    return {"new_kv_count": new_kv_count, "kv_bytes_len": kv_bytes_len,
            "kv_cut": kv_cut, "table_len": table_len, "info_end_new": info_end_new,
            "data_start_new": data_start_new, "offsets": offsets,
            "total_data": acc, "types_seen": types_seen}


def encode_header(nTEN, nkv):
    return b"GGUF" + struct.pack("<IQQ", 3, nTEN, nkv)


def copy_range(src, src_pos, dst, dst_pos, nbytes, label):
    with open(src, "rb") as fs, open(dst, "r+b" if os.path.exists(dst) else "w+b") as fd:
        fd.seek(dst_pos)
        done = 0
        while done < nbytes:
            n = min(CHUNK, nbytes - done)
            buf = os.pread(fs.fileno(), n, src_pos + done)
            if len(buf) != n:
                fail(f"short read at {label} +{done}")
            os.pwrite(fd.fileno(), buf, dst_pos + done)
            done += n
            if done % (8 << 20) < CHUNK:
                print(f"  {label}: {done/2**30:.2f}/{nbytes/2**30:.2f} GiB", flush=True)


def sample_hash(path, pos, nbytes):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for off in (0, max(0, nbytes - SAMPLE)):
            f.seek(pos + off)
            h.update(os.pread(f.fileno(), SAMPLE, pos + off))
    return h.hexdigest()


def run(shards, plan):
    out_path = os.path.join(MODEL_DIR, OUT_NAME)
    state = {"shards_done": [], "merged_bytes": 0}
    if os.path.exists(STATE):
        state = json.load(open(STATE))
        exp = (24 + plan["kv_bytes_len"] + plan["table_len"] + 31) // 32 * 32
        exp += sum((tensor_nbytes(t) + 31) // 32 * 32
                   for sh in shards[:len(state["shards_done"])] for t in sh["tensors"])
        if os.path.exists(out_path):
            actual = os.path.getsize(out_path)
            if actual > exp:
                print(f"truncating {out_path} {actual} -> {exp} B (resume)")
                os.truncate(out_path, exp)
            elif actual < exp - 32:
                fail(f"merged file {actual} B far below checkpoint {exp} B; state inconsistent")
            # Within 32 B below exp: the trailing pad gap gets zero-filled by
            # the next pwrite, which is harmless (padding is never read).
    first_new = len(state["shards_done"])
    if not os.path.exists(out_path):
        # Write header + KV (shard 1 raw bytes, cut before the split.* keys) + table.
        with open(shards[0]["path"], "rb") as f:
            kv_raw = os.pread(f.fileno(), plan["kv_bytes_len"], 24)
        all_tensors = [t for sh in shards for t in sh["tensors"]]
        offsets = plan["offsets"]

        def encode_table():
            out = bytearray()
            for t, off in zip(all_tensors, offsets):
                out += struct.pack("<Q", len(t["name"])) + t["name"]
                out += struct.pack("<I", t["ndim"])
                out += struct.pack("<" + "Q" * t["ndim"], *t["dims"])
                out += struct.pack("<I", t["type"])
                out += struct.pack("<Q", off)
            return bytes(out)
        table = encode_table()
        assert len(table) == plan["table_len"]
        pad = plan["data_start_new"] - (24 + plan["kv_bytes_len"] + len(table))
        with open(out_path, "wb") as f:
            f.write(encode_header(len(all_tensors), plan["new_kv_count"]))
            f.write(kv_raw)
            f.write(table)
            f.write(b"\0" * pad)
            f.flush()
            os.fsync(f.fileno())
        state["merged_bytes"] = 24 + plan["kv_bytes_len"] + len(table) + pad
        json.dump(state, open(STATE, "w"))
        print(f"header+kv+table written: {state['merged_bytes']} B")

    pos = plan["data_start_new"] + sum(
        (tensor_nbytes(t) + 31) // 32 * 32
        for sh in shards[:first_new] for t in sh["tensors"])
    for si in range(first_new, len(shards)):
        sh = shards[si]
        label = f"shard {si+1}"
        print(f"{label}: copying {sh['file_size']/2**30:.1f} GiB", flush=True)
        copied = []
        for t in sh["tensors"]:
            sz = tensor_nbytes(t)
            src_p = sh["data_start"] + t["offset"]
            copy_range(sh["path"], src_p, out_path, pos, sz, label)
            copied.append((src_p, pos, sz))
            pos = (pos + sz + 31) // 32 * 32
        with open(out_path, "r+b") as f:
            os.fsync(f.fileno())
        # Per-tensor verify (first+last 16 MiB of each tensor's own bytes —
        # padding gaps differ by construction: source padding is whatever the
        # writer left, destination padding is zeros). Then delete the shard.
        with open(sh["path"], "rb") as fs, open(out_path, "rb") as fd:
            for src_p, dst_p, sz in copied:
                n = min(SAMPLE, sz)
                hs = hashlib.sha256(os.pread(fs.fileno(), n, src_p))
                hd = hashlib.sha256(os.pread(fd.fileno(), n, dst_p))
                if sz > n:
                    hs.update(os.pread(fs.fileno(), n, src_p + sz - n))
                    hd.update(os.pread(fd.fileno(), n, dst_p + sz - n))
                if hs.digest() != hd.digest():
                    fail(f"{label}: tensor hash mismatch at src {src_p} — shard kept, merge stopped")
        os.remove(sh["path"])
        state["shards_done"].append(si + 1)
        state["merged_bytes"] = pos
        json.dump(state, open(STATE, "w"))
        print(f"{label}: verified + deleted shard ({pos/2**30:.1f} GiB merged so far)", flush=True)

    # Final verification: re-parse the merged file.
    m = parse_shard(out_path)
    if m["nten"] != sum(s["nten"] for s in shards):
        fail("merged tensor count mismatch")
    split_keys = [k for k, _ in m["kv_keys"] if k.startswith("split.")]
    if split_keys:
        fail(f"merged file still carries split keys: {split_keys}")
    if not (pos - 32 <= m["file_size"] <= pos):
        fail(f"merged file size {m['file_size']} outside expected window [{pos-32}, {pos}]")
    print(f"DONE: {out_path} {pos/2**30:.2f} GiB, {m['nten']} tensors, "
          f"{m['nkv']} kv pairs, no split keys")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry", action="store_true")
    g.add_argument("--run", action="store_true")
    args = ap.parse_args()
    shards = [parse_shard(os.path.join(MODEL_DIR, SHARD_GLOB.format(i=i))) for i in range(1, 10)]
    print(f"parsed 9 shards: {[s['nten'] for s in shards]} tensors, "
          f"total {sum(s['file_size'] for s in shards)/2**30:.2f} GiB")
    plan = dry_run(shards)
    if args.dry:
        print("dry run complete — no bytes written")
        return
    run(shards, plan)


if __name__ == "__main__":
    main()