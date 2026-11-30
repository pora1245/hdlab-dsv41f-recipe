#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Container entrypoint for hdlab-dsv41f-recipe.
# Resolves PCIe/NVLink topology (HDLAB_PCIE_AR_IMPL=auto) and optional auto CPU KV
# cache sizing (HDLAB_KV_OFFLOADING_SIZE=auto), then execs vllm serve.
set -euo pipefail

# Load build-time compiled capabilities if present (written by Dockerfile)
HDLAB_CAP_ENGRAM=1
HDLAB_CAP_PCIE_AR=1
HDLAB_CAP_ADAPTIVE_VERIFY=1
HDLAB_CAP_SM80_KERNELS=1
HDLAB_CAP_KV_OFFLOAD=1
HDLAB_CAP_PM_EXCLUSIVE=0
if [[ -f /opt/hdlab-capabilities.env ]]; then
  # shellcheck disable=SC1091
  source /opt/hdlab-capabilities.env
fi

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
PCIE_AR_MIN_ROWS=${HDLAB_PCIE_AR_MIN_ROWS:-24}
PCIE_AR_MAX_ROWS=${HDLAB_PCIE_AR_MAX_ROWS:-}

KV_OFFLOADING_SIZE=${HDLAB_KV_OFFLOADING_SIZE:-auto}
KV_OFFLOADING_BACKEND=${HDLAB_KV_OFFLOADING_BACKEND:-native}
SM_EPLB=${HDLAB_SM_EPLB:-off}
case $SM_EPLB in
  auto|on|off) ;;
  *) echo "[hdlab-dsv41f] ERROR: HDLAB_SM_EPLB must be auto, on, or off, got '$SM_EPLB'" >&2; exit 1 ;;
esac

# Asymmetric-SM EPLB is only applicable to heterogeneous-SM GPUs (e.g., CMP 170HX 128/126/110/108 SMs).
if [[ $SM_EPLB != off ]]; then
  _SM_UNIQUE=$(python3 -c '
import torch
if not torch.cuda.is_available():
    print(0)
else:
    print(len({torch.cuda.get_device_properties(i).multi_processor_count for i in range(torch.cuda.device_count())}))
' 2>/dev/null || echo 0)
  if [[ $_SM_UNIQUE -le 1 ]]; then
    echo "[hdlab-dsv41f] Uniform SM count detected across visible GPUs; forcing HDLAB_SM_EPLB=off (asymmetric-SM GPUs only)"
    SM_EPLB=off
  fi
fi

# Reject values that would otherwise fail minutes into the boot, or silently do something else
die() { echo "[hdlab-dsv41f] ERROR: $*" >&2; exit 1; }
case $ENGRAM_MODE in
  ram|hybrid|balanced|nvme-cache|nvme) ;;
  *) die "HDLAB_ENGRAM_MODE must be one of ram, hybrid, balanced, nvme-cache, nvme, got '$ENGRAM_MODE'" ;;
esac
case $ADAPTIVE_VERIFICATION in
  true|false) ;;
  *) die "HDLAB_ADAPTIVE_VERIFICATION must be true or false, got '$ADAPTIVE_VERIFICATION'" ;;
esac
case $PCIE_AR_IMPL in
  auto|off|none|ce|ce-int8|ce-fp8|ce-int8-hier|v2-push|v2-push-warp|v2-push-pairs) ;;
  *) die "unsupported HDLAB_PCIE_AR_IMPL '$PCIE_AR_IMPL'" ;;
esac
[[ $SPEC_TOKENS =~ ^[1-9][0-9]*$ ]] || die "SPEC_TOKENS must be a positive integer, got '$SPEC_TOKENS'"
[[ $PCIE_AR_MIN_ROWS =~ ^[1-9][0-9]{0,17}$ ]] || die "HDLAB_PCIE_AR_MIN_ROWS must be a positive integer, got '$PCIE_AR_MIN_ROWS'"
case $(printf '%s' "${HDLAB_PREFILL_CED_MODE:-exact}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]') in
  exact|fast|off|0|false|none) ;;
  *) die "HDLAB_PREFILL_CED_MODE must be exact, fast or off, got '${HDLAB_PREFILL_CED_MODE}'" ;;
esac

PRIORITY_EXCLUSIVE=${HDLAB_PRIORITY_EXCLUSIVE:-1}
PRIORITY_MAX=${HDLAB_PRIORITY_MAX:--10}
PRIORITY_MAX_EXCLUSIVE_S=${HDLAB_PRIORITY_MAX_EXCLUSIVE_S:-15}
PRIORITY_KV_RESERVE_TOKENS=${HDLAB_PRIORITY_KV_RESERVE_TOKENS:-0}
PRIORITY_PROXY=${HDLAB_PRIORITY_PROXY:-1}
PRIORITY_MODEL_SUFFIX=${HDLAB_PRIORITY_MODEL_SUFFIX:--priority}
PRIORITY_UPSTREAM_PORT=${HDLAB_PRIORITY_UPSTREAM_PORT:-18000}
PM_ENABLED=0
if [[ $PRIORITY_EXCLUSIVE == 1 && $HDLAB_CAP_PM_EXCLUSIVE == 1 ]]; then
  [[ $PRIORITY_KV_RESERVE_TOKENS == 0 ]] || die "HDLAB_PRIORITY_KV_RESERVE_TOKENS must be 0 with priority-exclusive scheduling"
  PM_ENABLED=1
  if [[ $PRIORITY_PROXY == 1 && ! -f /opt/hdlab/tools/pm_proxy.py ]]; then
    die "priority proxy is enabled but /opt/hdlab/tools/pm_proxy.py is missing"
  fi
fi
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
    if parts[0].startswith("GPU") and not header_cols and all(re.fullmatch(r"GPU\d+", p) for p in parts[:2]):
        header_cols = [p for p in parts if re.fullmatch(r"GPU\d+", p)]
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
        fast_pairs = {(min(p[0], p[1]), max(p[0], p[1])) for p in fast}
        expected = {
            (min(gpus[0], gpus[1]), max(gpus[0], gpus[1])),
            (min(gpus[2], gpus[3]), max(gpus[2], gpus[3])),
        }
        if fast_pairs == expected:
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
# Same bounds as pcie_ar.ce_row_bounds(); outside them the runtime silently falls back to NCCL
if [[ $PCIE_AR_IMPL != off && $PCIE_AR_IMPL != none ]]; then
  case $PCIE_AR_IMPL in ce-int8|ce-fp8) ar_limit=4096 ;; *) ar_limit=256 ;; esac
  if ! [[ $PCIE_AR_MAX_ROWS =~ ^[0-9]{1,18}$ ]] || (( 10#$PCIE_AR_MAX_ROWS < 10#$PCIE_AR_MIN_ROWS || 10#$PCIE_AR_MAX_ROWS > ar_limit )); then
    die "HDLAB_PCIE_AR_MAX_ROWS must be within HDLAB_PCIE_AR_MIN_ROWS..$ar_limit for $PCIE_AR_IMPL, got '$PCIE_AR_MAX_ROWS'"
  fi
fi

if [[ $HDLAB_CAP_KV_OFFLOAD == 0 ]]; then
  if [[ $KV_OFFLOADING_SIZE != 0 && $KV_OFFLOADING_SIZE != auto ]]; then
    echo "[hdlab-dsv41f] WARN: image built with ENABLE_KV_OFFLOAD_DSV41=0; forcing KV_OFFLOADING_SIZE=0" >&2
  fi
  KV_OFFLOADING_SIZE=0
elif [[ $KV_OFFLOADING_SIZE == auto ]]; then
  avail_gib=$(awk '/MemAvailable:/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 0)
  if [[ -r /sys/fs/cgroup/memory.max ]]; then
    cg_max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
    if [[ $cg_max =~ ^[0-9]+$ ]]; then
      cg_gib=$(( cg_max / 1073741824 ))
      (( cg_gib < avail_gib )) && avail_gib=$cg_gib
    fi
  fi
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
elif ! [[ $KV_OFFLOADING_SIZE =~ ^(0|[0-9]+([.][0-9]+)?)$ ]]; then
  echo "[hdlab-dsv41f] ERROR: HDLAB_KV_OFFLOADING_SIZE must be 0, auto, or a non-negative number (GiB), got '$KV_OFFLOADING_SIZE'" >&2
  exit 1
fi

mkdir -p /root/.cache/tmp /root/.cache/triton /root/.cache/torchinductor

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/root/.cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/root/.cache/torchinductor}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-128}"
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

# SM80+ Sparse MLA Split-K, Fused mHC, v8 SM80 Kernels, and Long-Context VRAM headroom
export VLLM_DSV41_DECODE_SPLITK="${VLLM_DSV41_DECODE_SPLITK:-1}"
export DSV41_PREFILL_CHUNK_REQS="${DSV41_PREFILL_CHUNK_REQS:-1}"
export DSV41_INDEXER_BUF_MULT="${DSV41_INDEXER_BUF_MULT:-6}"
export HDLAB_PREFILL_CED_MODE="${HDLAB_PREFILL_CED_MODE:-exact}"
export HDLAB_ADAPTIVE_FASTPATH="${HDLAB_ADAPTIVE_FASTPATH:-1}"
if [[ $HDLAB_CAP_SM80_KERNELS != 0 ]]; then
  export DSV41_MHC_FUSED_MAX="${DSV41_MHC_FUSED_MAX:-8192}"
  export VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-1}"
  export HDLAB_MHC_FN_BF16_CACHE="${HDLAB_MHC_FN_BF16_CACHE:-1}"
  export HDLAB_MOE_Q8_EPILOGUE_FUSE="${HDLAB_MOE_Q8_EPILOGUE_FUSE:-1}"
  export HDLAB_PCIE_CE_FANOUT="${HDLAB_PCIE_CE_FANOUT:-0}"
  export HDLAB_SM80_MID_M_MOE="${HDLAB_SM80_MID_M_MOE:-1}"
  export HDLAB_SM80_MID_M_MIN="${HDLAB_SM80_MID_M_MIN:-48}"
  export HDLAB_SM80_MID_M_MAX="${HDLAB_SM80_MID_M_MAX:-192}"
  export HDLAB_SM80_MID_M_BUCKETS="${HDLAB_SM80_MID_M_BUCKETS:-}"
  export HDLAB_SM80_MID_M_BM32="${HDLAB_SM80_MID_M_BM32:-0}"
  export HDLAB_PAGED_MQA_CUDA="${HDLAB_PAGED_MQA_CUDA:-1}"
  export HDLAB_PAGED_MQA_MIN_WIDTH="${HDLAB_PAGED_MQA_MIN_WIDTH:-1024}"
  export HDLAB_MLA_DECODE_FUSE_INV_ROPE="${HDLAB_MLA_DECODE_FUSE_INV_ROPE:-1}"
  export HDLAB_MLA_DECODE_INV_ROPE_EXACT="${HDLAB_MLA_DECODE_INV_ROPE_EXACT:-1}"
  export HDLAB_WOA_SPLITK="${HDLAB_WOA_SPLITK:-}"
  export HDLAB_MHC_MIX_SK_FUSED="${HDLAB_MHC_MIX_SK_FUSED:-1}"
  export HDLAB_MHC_SMALL_M="${HDLAB_MHC_SMALL_M:-1}"
  export HDLAB_ROUTER_TOPK_ONLY="${HDLAB_ROUTER_TOPK_ONLY:-1}"
  export HDLAB_MXFP8_ASYM_WAVE="${HDLAB_MXFP8_ASYM_WAVE:-0}"
  export HDLAB_MXFP8_SMALL_SM_M128="${HDLAB_MXFP8_SMALL_SM_M128:-1}"
  export HDLAB_MXFP8_SMALL_SM_TUNE="${HDLAB_MXFP8_SMALL_SM_TUNE:-1}"
  export HDLAB_EPLB_MAX_LAYERS_PER_STEP="${HDLAB_EPLB_MAX_LAYERS_PER_STEP:-4}"
  export HDLAB_EPLB_MAX_SWAPS_PER_LAYER="${HDLAB_EPLB_MAX_SWAPS_PER_LAYER:-2}"
  export HDLAB_EPLB_MIN_IMBALANCE_GAIN="${HDLAB_EPLB_MIN_IMBALANCE_GAIN:-0.05}"
  export HDLAB_EPLB_KEEP_FUSED_ROUTER="${HDLAB_EPLB_KEEP_FUSED_ROUTER:-1}"
  if [[ $SM_EPLB == off ]]; then
    export HDLAB_SM_WEIGHTED_EPLB="${HDLAB_SM_WEIGHTED_EPLB:-0}"
  else
    export HDLAB_SM_WEIGHTED_EPLB="${HDLAB_SM_WEIGHTED_EPLB:-1}"
  fi
fi

if [[ $HDLAB_CAP_ADAPTIVE_VERIFY == 0 ]]; then
  ADAPTIVE_VERIFICATION=false
fi

# Module 1: 5-Mode Engram Offloading (skip cleanly when compiled with ENABLE_ENGRAM_NVME=0)
if [[ $HDLAB_CAP_ENGRAM != 0 ]]; then
  export VLLM_DSV41_ENGRAM_MODE="$ENGRAM_MODE"
  export VLLM_DSV41_ENGRAM_NVME_SCALE_RAM="${HDLAB_ENGRAM_SCALE_RAM:-1}"
  export VLLM_DSV41_ENGRAM_NVME_CACHE_MB="$ENGRAM_CACHE_MB"
  export VLLM_DSV41_ENGRAM_NVME_INTERLEAVE="$ENGRAM_INTERLEAVE"
  export VLLM_DSV41_ENGRAM_RAM_HOST_GATHER="$ENGRAM_RAM_HOST_GATHER"
  export VLLM_DSV41_ENGRAM_NVME_QD="$ENGRAM_QD"
else
  ENGRAM_MODE=stock
fi

# Module 2: PCIe Collectives (disabled cleanly on NVLink SXM or when compiled with ENABLE_PCIE_AR=0)
if [[ $HDLAB_CAP_PCIE_AR != 0 && $PCIE_AR_IMPL != off && $PCIE_AR_IMPL != none && -n $PCIE_AR_IMPL && -f /opt/pcie-ar/libpcie_ar.so ]]; then
  export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-1}"
  export VLLM_PCIE_AR_CE="$PCIE_AR_IMPL"
  export VLLM_PCIE_AR_CE_MIN_ROWS="$PCIE_AR_MIN_ROWS"
  export VLLM_PCIE_AR_CE_MAX_ROWS="$PCIE_AR_MAX_ROWS"
  export HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS="${HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS:-0}"
  export HDLAB_PCIE_AR_BUTTERFLY_GRID="${HDLAB_PCIE_AR_BUTTERFLY_GRID:-16x64}"
else
  PCIE_AR_IMPL=off
  unset VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC VLLM_PCIE_AR_CE || true
fi

echo "[hdlab-dsv41f] engram=${ENGRAM_MODE} pcie_ar=${PCIE_AR_IMPL} adaptive_verify=${ADAPTIVE_VERIFICATION} kv_offload=${KV_OFFLOADING_SIZE}GiB sm_eplb=${SM_EPLB} host=${HOST}:${PORT}"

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
  --compilation-config='{"max_cudagraph_capture_size":192,"cudagraph_capture_sizes":[1,2,4,6,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192]}'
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

# Explicit SM-weighted EPLB opt-in (uses torch_gloo communicator to avoid NIXL/UCX hang on PCIe;
# requires a model implementing vLLM's SupportsEplb / expert_load_view).
if [[ $SM_EPLB == on ]]; then
  ARGS+=(--enable-eplb '--eplb-config={"num_redundant_experts":0,"window_size":1000,"step_interval":4000,"use_async":false,"communicator":"torch_gloo"}')
fi

# Interactive Priority-Exclusive lane, when compiled into the image and enabled at runtime.
if [[ $PM_ENABLED == 1 ]]; then
  export VLLM_PM_EXCLUSIVE=1
  export VLLM_PM_PRIORITY_MAX="$PRIORITY_MAX"
  export VLLM_PM_MAX_EXCLUSIVE_S="$PRIORITY_MAX_EXCLUSIVE_S"
  export VLLM_PM_KV_RESERVE_TOKENS="$PRIORITY_KV_RESERVE_TOKENS"
  ARGS+=(--scheduling-policy=priority)
fi

if [[ $PM_ENABLED == 1 && $PRIORITY_PROXY == 1 ]]; then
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
  # Trap before starting anything, so a stop that arrives during startup still stops both
  VLLM_PID=""
  PROXY_PID=""
  cleanup() {
    local pids=()
    [[ -z $PROXY_PID ]] || pids+=("$PROXY_PID")
    [[ -z $VLLM_PID ]] || pids+=("$VLLM_PID")
    ((${#pids[@]})) || return 0
    kill -TERM "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  }
  trap 'cleanup; exit 143' SIGTERM
  trap 'cleanup; exit 130' SIGINT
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

  # set -e would end the script on a non-zero status before cleanup could stop the other process
  RC=0
  wait -n "$VLLM_PID" "$PROXY_PID" || RC=$?
  cleanup
  exit "$RC"
fi

exec vllm serve "${ARGS[@]}" "$@"
