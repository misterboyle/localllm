#!/usr/bin/env python3
"""shift-engram.py — page-align the Engram tables of the merged ds41f-mxfp4 GGUF.

ds4 (ds4.c:2931-2936) requires blk.1.engram_embd.weight to start at a page
boundary (16384 on this arm64 Mac) with all resident tensors ending before it
and the two tables non-overlapping. The merge packed tensors back-to-back at
32-byte alignment, so E0 starts 14240 bytes past a page. Fix: shift the whole
Engram region [E0.abs, EOF) forward by D = 2144 bytes (descending copy, so the
overlapping region never clobbers an unread source byte), rewrite the two
relative-offset u64s in the tensor table, extend the file by D.

Runs on the .work clone; the original is opened read-only as the verification
reference. Exits 0 only if every ds4 condition re-verifies against the clone.
"""
import hashlib
import os
import struct
import sys

DIR = os.path.expanduser("~/.localllm/models/DeepSeek-V4.1-Flash-1017-MXFP4-experts")
WORK = os.path.join(DIR, "DeepSeek-V4.1-Flash-1017-MXFP4.gguf.work")
ORIG = os.path.join(DIR, "DeepSeek-V4.1-Flash-1017-MXFP4.gguf")
S0 = 298844501920          # E0 abs offset (data_start 5828512 + rel 298838673408)
D = 2144                   # shift so (S0 + D) % 16384 == 0
PAGE = 16384
E0_REL_FIELD = 5828419     # byte positions of the two rel-offset u64s in the table
E1_REL_FIELD = 5828484
E0_REL = 298838673408
E1_REL = 400216301760
CHUNK = 256 << 20
WIN = 64 << 20

DS4_TYPES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 40), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 110), 20: (256, 50), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 39: (32, 17),
}


def fail(msg):
    print(f"FAIL: {msg}", flush=True)
    sys.exit(1)


def skip_kv_value(f, t):
    S = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t == 8:
        f.read(struct.unpack("<Q", f.read(8))[0]); return
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        for _ in range(cnt):
            skip_kv_value(f, et)
        return
    f.read(S[t])


def parse_table(path):
    with open(path, "rb") as f:
        f.seek(4)
        ver, nten, nkv = struct.unpack("<IQQ", f.read(20))
        f.seek(24)
        for _ in range(nkv):
            (n,) = struct.unpack("<Q", f.read(8)); f.read(n)
            (t,) = struct.unpack("<I", f.read(4)); skip_kv_value(f, t)
        table_start = f.tell()
        entries = []
        for _ in range(nten):
            (n,) = struct.unpack("<Q", f.read(8)); name = f.read(n)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            (t,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            entries.append((name.decode(), dims, t, off))
        info_end = f.tell()
        f.seek(0, 2)
        file_size = f.tell()
    return entries, (info_end + 31) // 32 * 32, file_size, table_start


def nbytes(dims, t):
    be, bb = DS4_TYPES[t]
    elems = 1
    for d in dims:
        elems *= d
    return ((elems + be - 1) // be) * bb


def main():
    entries, data_start, file_size, table_start = parse_table(WORK)
    if file_size != 501602534320:
        fail(f"unexpected work file size {file_size}")
    e0 = [e for e in entries if e[0] == "blk.1.engram_embd.weight"]
    e1 = [e for e in entries if e[0] == "blk.14.engram_embd.weight"]
    if len(e0) != 1 or len(e1) != 1:
        fail("engram table tensors not found exactly once each")
    if data_start + e0[0][3] != S0:
        fail(f"E0 abs {data_start + e0[0][3]} != expected {S0}")

    # 1. Descending in-place shift of [S0, EOF) by D on the work file.
    #    Destination region is [S0+D, src_end+D); process it top-down so the
    #    overlapping source is never clobbered before it is read (safe because
    #    D > 0: a chunk's source ends below the previous chunk's destination).
    fd = os.open(WORK, os.O_RDWR)
    src_end = file_size
    dst = S0 + D
    end = src_end + D
    done = 0
    pos = end                      # unwritten destination span = [dst, pos)
    while pos > dst:
        cs = max(pos - CHUNK, dst)
        n = pos - cs
        buf = os.pread(fd, n, cs - D)
        os.pwrite(fd, buf, cs)
        done += n
        pos = cs
        if done % (8 << 30) < CHUNK:
            print(f"shifted {done/2**30:.1f}/{(src_end-S0)/2**30:.1f} GiB", flush=True)
    os.fsync(fd)

    # 2. Rewrite the two relative offsets.
    os.pwrite(fd, struct.pack("<Q", E0_REL + D), E0_REL_FIELD)
    os.pwrite(fd, struct.pack("<Q", E1_REL + D), E1_REL_FIELD)
    os.fsync(fd)
    os.close(fd)
    print("shift + table rewrite done", flush=True)

    # 3. Verify against the ds4 conditions, reading the original as reference.
    entries2, data_start2, file_size2, _ = parse_table(WORK)
    if file_size2 != file_size + D:
        fail(f"file size {file_size2} != {file_size + D}")
    e0abs = data_start2 + [e for e in entries2 if e[0] == "blk.1.engram_embd.weight"][0][3]
    e1abs = data_start2 + [e for e in entries2 if e[0] == "blk.14.engram_embd.weight"][0][3]
    e0bytes = nbytes([e for e in entries2 if e[0] == "blk.1.engram_embd.weight"][0][1],
                     [e for e in entries2 if e[0] == "blk.1.engram_embd.weight"][0][2])
    resident_end = max(data_start2 + e[3] + nbytes(e[1], e[2])
                       for e in entries2 if e[0] not in
                       ("blk.1.engram_embd.weight", "blk.14.engram_embd.weight"))
    if e0abs % PAGE:
        fail(f"E0 abs {e0abs} not page-aligned")
    if resident_end > e0abs:
        fail(f"resident_end {resident_end} > E0 start {e0abs}")
    if e1abs < e0abs + e0bytes:
        fail(f"E1 {e1abs} overlaps E0 end {e0abs + e0bytes}")
    print(f"ds4 conditions: E0 abs {e0abs} %16384=0, resident_end {resident_end} <= start, "
          f"E1 {e1abs} >= {e0abs + e0bytes}", flush=True)

    # 4. Sample-hash the shifted region against the original at pos-D.
    fo = os.open(ORIG, os.O_RDONLY)
    fw = os.open(WORK, os.O_RDONLY)
    regions = [
        ("E0 head", e0abs, WIN),
        ("E0 tail", e0abs + e0bytes - WIN, WIN),
        ("E1 head", e1abs, WIN),
        ("E1 tail", e1abs + nbytes([e for e in entries2 if e[0] == "blk.14.engram_embd.weight"][0][1],
                                   [e for e in entries2 if e[0] == "blk.14.engram_embd.weight"][0][2]) - WIN, WIN),
    ]
    for label, pos_w, n in regions:
        h1 = hashlib.sha256(os.pread(fw, n, pos_w)).hexdigest()
        h2 = hashlib.sha256(os.pread(fo, n, pos_w - D)).hexdigest()
        if h1 != h2:
            fail(f"{label} hash mismatch: work {h1[:16]} vs orig {h2[:16]}")
        print(f"{label}: {n>>20} MiB hash match", flush=True)
    os.close(fo); os.close(fw)
    print("ALL CHECKS PASS — work file is ds4-loadable layout", flush=True)


if __name__ == "__main__":
    main()