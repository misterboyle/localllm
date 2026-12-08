#!/usr/bin/env bash
# kv4-serve — qwen4-35B (oQ4e, 4-bit KV) on lilmac:30089, on demand.
#
#   ~/localllm/tools/kv4-serve.sh on      # evicts the QFN assistant (session drops),
#                                         # boots qwen4 + affine-4 KV, prints client lines
#   ~/localllm/tools/kv4-serve.sh off     # stops qwen4, brings the assistant back
#   ~/localllm/tools/kv4-serve.sh status
#
# RAM law on this box: QFN (59.7 GiB) + qwen4 (22.4 GiB resident) + KV cannot
# coexist on 128 GB — `on` stops mlx-flash first (50 s SSD-cache drain), and
# anything reading :30085 dies with it. Qwen4 is NATIVE 1M (no YaRN): with QFN
# evicted the full 1M bill is 22.4 weights + ~15 KV@4-bit (measured 13.8-15.1
# KiB/token) + ~12 hot-cache/pool + OS ~= 62 GiB of 128. KV is lazy — the pool
# only fills as contexts actually grow. 26.12.2 absolute path only (26.10.x
# misparses the qwen4 norm convention: "MISSING WEIGHT" red herring, 2026-12-07).
# Measured 4-bit decode on this box: 133-148 t/s long-context, ~170-190 short.
set -uo pipefail
REPO="$HOME/localllm"
BIN="$HOME/.localllm/mlx-serve-26.12.2/mlx-serve-macos-arm64/mlx-serve"
MODEL="$HOME/.localllm/models/Qwen4-35B-A3B-oQ4e-mtp"
PIDF="$REPO/pids/qwen4-kv4serve.pid"
LOG="$REPO/qwen4-kv4serve.log"
KV="${KV:-4}"    # KV=off ~/localllm/tools/kv4-serve.sh on  for the BF16-cache arm
CTX="${CTX:-1048576}"   # native 1M; CTX=262144 for a smaller lazy-pool ceiling

alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

case "${1:-status}" in
  on)
    if alive; then echo "already running (pid $(cat "$PIDF")) — see $LOG"; exit 0; fi
    echo "stopping mlx-flash (the assistant session on :30085 dies)..."
    ( cd "$REPO" && ./serve stop mlx-flash || true )
    until ! curl -sf --max-time 2 http://127.0.0.1:30085/health >/dev/null 2>&1; do sleep 1; done
    echo "booting qwen4 --kv-quant $KV on :30089 (weights ~22.4 GiB resident, n-gram streams from SSD)..."
    nohup "$BIN" --model "$MODEL" --port 30089 --host 127.0.0.1 \
         --serve --ctx-size "$CTX" --kv-quant "$KV" --mtp --metrics \
         --temp 1.0 --top-p 0.95 --top-k 20 --shutdown-persist-secs 45 \
         >> "$LOG" 2>&1 &
    echo $! > "$PIDF"
    for _ in $(seq 1 300); do
      curl -sf --max-time 3 http://127.0.0.1:30089/v1/models 2>/dev/null | grep -q model && break
      sleep 2
    done
    curl -sf --max-time 3 http://127.0.0.1:30089/v1/models | head -c 300; echo
    grep -a "kv-quant:" "$LOG" | tail -1
    cat <<EOF

try it:
  curl -s http://127.0.0.1:30089/v1/chat/completions -H 'Content-Type: application/json' \\
    -d '{"model":"$(curl -sf http://127.0.0.1:30089/v1/models | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || echo Qwen4-35B-A3B-oQ4e-mtp)","messages":[{"role":"user","content":"hello"}],"max_tokens":200}'
  base_url: http://127.0.0.1:30089/v1   (cogitor --base-url http://127.0.0.1:30089/v1 reads id+ctx itself)
  decode: 133-148 t/s long-ctx, ~170-190 short; per-request t/s: tail -f $LOG
back to the assistant:  ~/localllm/tools/kv4-serve.sh off
EOF
    ;;
  off)
    if alive; then
      echo "stopping qwen4 (pid $(cat "$PIDF")), 50s drain..."
      kill -TERM "$(cat "$PIDF")"; until ! alive; do sleep 1; done
      rm -f "$PIDF"
    fi
    echo "restoring mlx-flash..."
    ( cd "$REPO" && ./serve start mlx-flash )
    ok=0; for _ in $(seq 1 300); do
      curl -sf --max-time 3 http://127.0.0.1:30085/health >/dev/null 2>&1 && { ok=1; break; }
      sleep 2; done
    [ "$ok" = 1 ] && echo "assistant GREEN on :30085" || echo "*** mlx-flash NOT GREEN — read $REPO/mlx-flash.log"
    ;;
  status|*)
    if alive; then echo "qwen4 pid $(cat "$PIDF") on :30089 (kv=$KV ctx=$CTX)"; else echo "qwen4 not running"; fi
    curl -sf --max-time 2 http://127.0.0.1:30085/health >/dev/null 2>&1 && echo "assistant UP on :30085" || echo "assistant DOWN (or dying)"
    ;;
esac
