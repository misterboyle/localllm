#!/usr/bin/env bash
# KV-4 two-boot probe chain, v2 — lilmac.  nohup this and walk away:
#   nohup ~/localllm/tools/kv4-probe-run.sh >/dev/null 2>&1 &
#   tail -f ~/.localllm/kv4-probe-run-*.log
#
# v1 lessons baked in (2026-12-07):
#  * per-request kv_quant is NOT trusted (26.12.2 accepted kv_quant:"zzz") ->
#    two boots, each at a server-level --kv-quant, witness = the engine's own
#    boot line "[args] kv-quant: ..." grepped from its log. No env pins crossing
#    daemon boundaries: we exec the absolute-path binary under nohup directly.
#  * "start issued" is not recovery: restore polls /health to GREEN (v1's trap
#    booted a phantom-pack corpse twice while Michael revived the box by hand).
#  * /health answers before the model finishes loading (async inference
#    thread) -> readiness = /v1/models lists the model, not just health 200.
set -uo pipefail
REPO="$HOME/localllm"
BIN="$HOME/.localllm/mlx-serve-26.12.2/mlx-serve-macos-arm64/mlx-serve"
MODEL="$HOME/.localllm/models/Qwen4-35B-A3B-oQ4e-mtp"
OUT="$REPO/kv4-probe-20261207"
APPLOG="$HOME/.mlx-serve/logs/mlx-serve-30089.log"
TS="$(date +%Y%m%d-%H%M%S)"
LOG="$HOME/.localllm/kv4-probe-run-$TS.log"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[$(date '+%H:%M:%S')] $*"; }
cd "$REPO"
mkdir -p "$OUT"
touch "$APPLOG"
NONCE="$OUT/nonce.txt"
[ -f "$NONCE" ] || (umask 077; head -c 24 /dev/urandom | base64 > "$NONCE")

PROBE_PID=""
boot_probe() { # $1 = kv mode (off|4)
  local mode="$1" mark_line
  nohup "$BIN" --model "$MODEL" --port 30089 --host 127.0.0.1 \
       --serve --ctx-size 262144 --kv-quant "$mode" --mtp --metrics \
       --temp 1.0 --top-p 0.95 --top-k 20 \
       >> "$OUT/server-$mode.log" 2>&1 &
  PROBE_PID=$!
  log "probe booted (pid $PROBE_PID) --kv-quant $mode"
  # witness: the engine's own boot line (required for mode 4; absence is fine
  # for off, which may print nothing)
  local t0=$(date +%s) mark_line=""
  while :; do
    mark_line=$(head -80 "$OUT/server-$mode.log" | grep -a "kv-quant:" | head -1)
    [ -n "$mark_line" ] && break
    kill -0 $PROBE_PID 2>/dev/null || { log "FATAL: probe died at boot"; return 1; }
    [ $(( $(date +%s) - t0 )) -gt 120 ] && break
    sleep 2
  done
  if [ -n "$mark_line" ]; then log "engine witness: $mark_line"; fi
  case "$mode" in
    4)   echo "$mark_line" | grep -qa "affine 4-bit" || { log "FATAL: expected affine 4-bit, got: '${mark_line:-none}'"; return 1; } ;;
    off) [ -z "$mark_line" ] || echo "$mark_line" | grep -qaE "off|none" || log "WARN: unexpected kv witness for off boot: $mark_line" ;;
  esac
  # witness 2: the model is actually loaded and serving — /v1/models, not /health
  t0=$(date +%s)
  while :; do
    curl -sf --max-time 5 http://127.0.0.1:30089/v1/models 2>/dev/null | grep -q "model" && break
    kill -0 $PROBE_PID 2>/dev/null || { log "FATAL: probe died before model ready"; tail -5 "$OUT/server-$mode.log"; return 1; }
    [ $(( $(date +%s) - t0 )) -gt 600 ] && { log "FATAL: model not ready in 10 min"; return 1; }
    sleep 3
  done
  log "30089 serving (mode $mode)"
}

kill_probe() {
  [ -n "$PROBE_PID" ] && kill -TERM "$PROBE_PID" 2>/dev/null
  while [ -n "$PROBE_PID" ] && kill -0 "$PROBE_PID" 2>/dev/null; do sleep 1; done
  PROBE_PID=""
  curl -sf --max-time 2 http://127.0.0.1:30089/v1/models >/dev/null 2>&1 && { log "WARN: 30089 still up after SIGTERM"; sleep 20; } || true
}

restore() {
  local rc=$?
  log "trap: restoring mlx-flash (rc=$rc)"
  kill_probe
  ./serve start mlx-flash
  local ok=0
  for _ in $(seq 1 300); do
    curl -sf --max-time 3 http://127.0.0.1:30085/health >/dev/null 2>&1 && { ok=1; break; }
    sleep 2
  done
  if [ "$ok" = 1 ]; then log "trap: mlx-flash GREEN on 30085 (assistant restored)"
  else log "trap: *** mlx-flash NOT GREEN after 10 min — assistant DOWN. Manual: cd ~/localllm && ./serve start mlx-flash"; fi
  log "chain end rc=$rc; artifacts: $OUT/"
}
trap restore EXIT

log "engine: $("$BIN" --version | head -1)"
log "stopping mlx-flash (drops this session)"
./serve stop mlx-flash || true
until ! curl -sf --max-time 2 http://127.0.0.1:30085/health >/dev/null 2>&1; do sleep 1; done
log "30085 down"

boot_probe off || { log "aborting before dump-off"; exit 3; }
python3 tools/kv4-probe.py dump --arm off --nonce-file "$NONCE" || { log "dump-off failed"; exit 3; }
kill_probe

boot_probe 4 || { log "aborting before dump-kv4"; exit 4; }
python3 tools/kv4-probe.py dump --arm kv4 --nonce-file "$NONCE" || { log "dump-kv4 failed"; exit 4; }
kill_probe

python3 tools/kv4-probe.py compare
log "compare exit $?"
trap - EXIT
./serve start mlx-flash
ok=0
for _ in $(seq 1 300); do
  curl -sf --max-time 3 http://127.0.0.1:30085/health >/dev/null 2>&1 && { ok=1; break; }
  sleep 2
done
[ "$ok" = 1 ] && log "mlx-flash GREEN — assistant back" || log "*** mlx-flash NOT GREEN — manual ./serve start mlx-flash"
log "DONE — read $OUT/report.md"
