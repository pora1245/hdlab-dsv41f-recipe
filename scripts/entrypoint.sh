#!/usr/bin/env bash
# Container entrypoint for hdlab-dsv41f-recipe.
# Resolves PCIe/NVLink topology (HDLAB_PCIE_AR_IMPL=auto) and optional auto CPU KV
# cache sizing (HDLAB_KV_OFFLOADING_SIZE=auto), then execs vllm serve.
set -euo pipefail

MODEL_CONTAINER_DIR=${MODEL_CONTAINER_DIR:-/models/model}
SERVED_NAME=${SERVED_NAME:-deepseek-v4.1-flash}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}

MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-3072}
KV_CACHE_MEMORY=${KV_CACHE_MEMORY:-1200000000}
SPEC_TOKENS=${SPEC_TOKENS:-5}
ADAPTIVE_VERIFICATION=${HDLAB_ADAPTIVE_VERIFICATION:-true}

ENGRAM_MODE=${HDLAB_ENGRAM_MODE:-hybrid}
ENGRAM_CACHE_MB=${HDLAB_ENGRAM_CACHE_MB:-}
ENGRAM_INTERLEAVE=${HDLAB_ENGRAM_INTERLEAVE:-auto}
ENGRAM_RAM_HOST_GATHER=${HDLAB_ENGRAM_RAM_HOST_GATHER:-1}
ENGRAM_QD=${HDLAB_ENGRAM_QD:-256}

PCIE_AR_IMPL=${HDLAB_PCIE_AR_IMPL:-auto}
PCIE_AR_MIN_ROWS=${HDLAB_PCIE_AR_MIN_ROWS:-48}
PCIE_AR_MAX_ROWS=${HDLAB_PCIE_AR_MAX_ROWS:-}

KV_OFFLOADING_SIZE=${HDLAB_KV_OFFLOADING_SIZE:-0}
KV_OFFLOADING_BACKEND=${HDLAB_KV_OFFLOADING_BACKEND:-native}

PRIORITY_EXCLUSIVE=${HDLAB_PRIORITY_EXCLUSIVE:-1}
PRIORITY_MAX=${HDLAB_PRIORITY_MAX:--10}
PRIORITY_MAX_EXCLUSIVE_S=${HDLAB_PRIORITY_MAX_EXCLUSIVE_S:-15}
PRIORITY_KV_RESERVE_TOKENS=${HDLAB_PRIORITY_KV_RESERVE_TOKENS:-0}
PRIORITY_PROXY=${HDLAB_PRIORITY_PROXY:-1}
PRIORITY_MODEL_SUFFIX=${HDLAB_PRIORITY_MODEL_SUFFIX:--priority}
PRIORITY_UPSTREAM_PORT=${HDLAB_PRIORITY_UPSTREAM_PORT:-18000}
if [[ $PRIORITY_UPSTREAM_PORT == "$PORT" ]]; then
  PRIORITY_UPSTREAM_PORT=$(( PORT + 1 ))
fi

detect_pcie_ar_impl() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ce-int8"
    return
  fi
  python3 - <<'PY' 2>/dev/null || echo "ce-int8"
import os, re, subprocess, sys
out = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, stderr=subprocess.DEVNULL)
out = re.sub(r"\x1b\[[0-9;]*m", "", out)
rows = {}
header_cols = []
for line in out.splitlines():
    parts = line.split()
    if not parts:
        continue
    if parts[0].startswith("GPU") and not header_cols and all(p.startswith("GPU") for p in parts[:2]):
        header_cols = [p for p in parts if p.startswith("GPU")]
        continue
    m = re.match(r"^GPU(\d+)$", parts[0])
    if m and header_cols:
        idx = int(m.group(1))
        vals = parts[1 : 1 + len(header_cols)]
        rows[idx] = {int(h[3:]): v for h, v in zip(header_cols, vals)}

gpus = sorted(rows.keys())
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if vis:
    parts = [p.strip() for p in vis.split(",") if p.strip()]
    if parts and all(p.isdigit() for p in parts):
        sel = [int(p) for p in parts]
        if all(g in rows for g in sel):
            gpus = sorted(set(sel))
if len(gpus) < 2:
    print("off")
    sys.exit(0)

pairs = []
for i in range(len(gpus)):
    for j in range(i + 1, len(gpus)):
        v = rows[gpus[i]].get(gpus[j], "")
        if v:
            pairs.append((gpus[i], gpus[j], v))

if any(v.startswith("NV") for _, _, v in pairs):
    print("off")
    sys.exit(0)

if len(gpus) == 4:
    fast = [p for p in pairs if p[2] in ("PIX", "PXB")]
    slow = [p for p in pairs if p[2] in ("PHB", "NODE", "SYS")]
    if len(fast) == 2 and len(slow) == 4:
        if len({fast[0][0], fast[0][1], fast[1][0], fast[1][1]}) == 4:
            print("ce-int8-hier")
            sys.exit(0)

print("ce-int8")
PY
}

if [[ $PCIE_AR_IMPL == auto ]]; then
  PCIE_AR_IMPL=$(detect_pcie_ar_impl)
fi
if [[ -z $PCIE_AR_MAX_ROWS ]]; then
  if [[ $PCIE_AR_IMPL == ce-int8 || $PCIE_AR_IMPL == ce-fp8 ]]; then
    PCIE_AR_MAX_ROWS=3072
  else
    PCIE_AR_MAX_ROWS=256
  fi
fi

if [[ $KV_OFFLOADING_SIZE == auto ]]; then
  avail_gib=$(awk '/MemAvailable:/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 0)
  case $ENGRAM_MODE in
    ram)        engram_est=195 ;;
    hybrid)     engram_est=115 ;;
    balanced)   engram_est=95 ;;
    nvme-cache) engram_est=65 ;;
    nvme)       engram_est=58 ;;
    *)          engram_est=115 ;;
  esac
  headroom=$(( avail_gib - engram_est - 24 ))
  if (( headroom >= 64 )); then
    KV_OFFLOADING_SIZE=64
  elif (( headroom >= 16 )); then
    KV_OFFLOADING_SIZE=$(( (headroom / 8) * 8 ))
  else
    KV_OFFLOADING_SIZE=0
  fi
fi

mkdir -p /root/.cache/tmp

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-64}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export NCCL_PROTO="${NCCL_PROTO:-Simple}"
export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-4194304}"
export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-2}"
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}"
export PYTHONUNBUFFERED=1
export TMPDIR=/root/.cache/tmp

# SM80+ Sparse MLA Split-K, Fused mHC, and Long-Context VRAM headroom
export VLLM_DSV41_DECODE_SPLITK="${VLLM_DSV41_DECODE_SPLITK:-1}"
export DSV41_MHC_FUSED_MAX="${DSV41_MHC_FUSED_MAX:-256}"
export DSV41_PREFILL_CHUNK_REQS="${DSV41_PREFILL_CHUNK_REQS:-1}"
export DSV41_INDEXER_BUF_MULT="${DSV41_INDEXER_BUF_MULT:-6}"
export VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-1}"

# Module 1: 5-Mode Engram Offloading
export VLLM_DSV41_ENGRAM_MODE="$ENGRAM_MODE"
export VLLM_DSV41_ENGRAM_NVME_SCALE_RAM="${HDLAB_ENGRAM_SCALE_RAM:-1}"
export VLLM_DSV41_ENGRAM_NVME_CACHE_MB="$ENGRAM_CACHE_MB"
export VLLM_DSV41_ENGRAM_NVME_INTERLEAVE="$ENGRAM_INTERLEAVE"
export VLLM_DSV41_ENGRAM_RAM_HOST_GATHER="$ENGRAM_RAM_HOST_GATHER"
export VLLM_DSV41_ENGRAM_NVME_QD="$ENGRAM_QD"

# Module 2: PCIe Collectives (disabled cleanly on NVLink SXM or when compiled with ENABLE_PCIE_AR=0)
if [[ $PCIE_AR_IMPL != off && $PCIE_AR_IMPL != none && -n $PCIE_AR_IMPL && -f /opt/pcie-ar/libpcie_ar.so ]]; then
  export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-1}"
  export VLLM_PCIE_AR_CE="$PCIE_AR_IMPL"
  export VLLM_PCIE_AR_CE_MIN_ROWS="$PCIE_AR_MIN_ROWS"
  export VLLM_PCIE_AR_CE_MAX_ROWS="$PCIE_AR_MAX_ROWS"
else
  unset VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC VLLM_PCIE_AR_CE || true
fi

echo "[hdlab-dsv41f] engram=${ENGRAM_MODE} pcie_ar=${PCIE_AR_IMPL} adaptive_verify=${ADAPTIVE_VERIFICATION} kv_offload=${KV_OFFLOADING_SIZE}GiB host=${HOST}:${PORT}"

ARGS=(
  "$MODEL_CONTAINER_DIR"
  --host="$HOST"
  --port="$PORT"
  --sse-keep-alive-interval=15
  --served-model-name="$SERVED_NAME"
  --trust-remote-code
  --disable-custom-all-reduce
  --dtype=bfloat16
  --tensor-parallel-size=4
  --enable-expert-parallel
  --decode-context-parallel-size=1
  --pipeline-parallel-size=1
  --max-model-len="$MAX_MODEL_LEN"
  --max-num-seqs="$MAX_NUM_SEQS"
  --max-num-batched-tokens="$MAX_NUM_BATCHED_TOKENS"
  --kv-cache-dtype=auto
  --kv-cache-memory-bytes="$KV_CACHE_MEMORY"
  --compilation-config='{"max_cudagraph_capture_size":192}'
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --engram-config='{"cpu_offload":true}'
  "--speculative-config={\"method\":\"dspark\",\"num_speculative_tokens\":$SPEC_TOKENS,\"enable_adaptive_verification\":$ADAPTIVE_VERIFICATION}"
  --per-request-spec-decode-metrics=detailed
  --tokenizer-mode=deepseek_v41
  --enable-auto-tool-choice
  --structured-outputs-config='{"disable_any_whitespace":false}'
  --tool-call-parser=deepseek_v41
  --reasoning-parser=deepseek_v41
)

if [[ $KV_OFFLOADING_SIZE != 0 ]]; then
  ARGS+=(--kv-offloading-size="$KV_OFFLOADING_SIZE" --kv-offloading-backend="$KV_OFFLOADING_BACKEND")
fi

# Interactive Priority-Exclusive lane (active when built with HDLAB_EXTENSIONS_REF=feat/priority-exclusive)
PM_PATCHED=0
if [[ $PRIORITY_EXCLUSIVE == 1 ]] && grep -q "VLLM_PM_EXCLUSIVE" /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py 2>/dev/null; then
  PM_PATCHED=1
  export VLLM_PM_EXCLUSIVE=1
  export VLLM_PM_PRIORITY_MAX="$PRIORITY_MAX"
  export VLLM_PM_MAX_EXCLUSIVE_S="$PRIORITY_MAX_EXCLUSIVE_S"
  export VLLM_PM_KV_RESERVE_TOKENS="$PRIORITY_KV_RESERVE_TOKENS"
  ARGS+=(--scheduling-policy=priority)
fi

if [[ $PM_PATCHED == 1 && $PRIORITY_PROXY == 1 && -f /opt/hdlab/tools/pm_proxy.py ]]; then
  # Rewrite --host / --port for internal vLLM upstream and put pm_proxy in front on $HOST:$PORT
  UPSTREAM_ARGS=()
  for a in "${ARGS[@]}"; do
    case "$a" in
      --host=*) UPSTREAM_ARGS+=(--host=127.0.0.1) ;;
      --port=*) UPSTREAM_ARGS+=(--port="$PRIORITY_UPSTREAM_PORT") ;;
      *) UPSTREAM_ARGS+=("$a") ;;
    esac
  done
  echo "[hdlab-dsv41f] pm_proxy enabled: http://${HOST}:${PORT} -> http://127.0.0.1:${PRIORITY_UPSTREAM_PORT} (suffix=${PRIORITY_MODEL_SUFFIX}, priority=${PRIORITY_MAX})"
  vllm serve "${UPSTREAM_ARGS[@]}" "$@" &
  VLLM_PID=$!
  PM_PROXY_HOST="$HOST" \
  PM_PROXY_PORT="$PORT" \
  PM_UPSTREAM_HOST=127.0.0.1 \
  PM_UPSTREAM_PORT="$PRIORITY_UPSTREAM_PORT" \
  PM_PROXY_MODE=model \
  PM_PRIORITY_MODEL_SUFFIX="$PRIORITY_MODEL_SUFFIX" \
  PM_PRIORITY="$PRIORITY_MAX" \
  python3 /opt/hdlab/tools/pm_proxy.py &
  PROXY_PID=$!

  cleanup() {
    kill -TERM "$PROXY_PID" "$VLLM_PID" 2>/dev/null || true
    wait "$PROXY_PID" "$VLLM_PID" 2>/dev/null || true
  }
  trap cleanup SIGTERM SIGINT

  wait -n "$VLLM_PID" "$PROXY_PID"
  RC=$?
  cleanup
  exit "$RC"
fi

exec vllm serve "${ARGS[@]}" "$@"
