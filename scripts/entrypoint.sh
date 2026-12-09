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
HDLAB_CAP_KV_BURGER=1
HDLAB_CAP_GLOBAL_FP4_KV=1
HDLAB_CAP_INDEXER_K_FP4=1
HDLAB_CAP_KV_CONTROLS=1
if [[ -f /opt/hdlab-capabilities.env ]]; then
  # shellcheck disable=SC1091
  source /opt/hdlab-capabilities.env
fi

# Fail closed if legacy v1/NVMe-KV knobs are set on v10
if [[ -n ${HDLAB_NVME_KV_DIR:-} ]]; then
  echo "[hdlab-dsv41f] ERROR: HDLAB_NVME_KV_DIR is disabled in hdlab-v10 (0 B real-time NVMe KV write policy)." >&2
  exit 1
fi

MODEL_CONTAINER_DIR=${MODEL_CONTAINER_DIR:-/models/model}
SERVED_NAME=${SERVED_NAME:-deepseek-v4.1-flash}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}

PRIORITY_EXCLUSIVE=${HDLAB_PRIORITY_EXCLUSIVE:-1}
PRIORITY_MAX=${HDLAB_PRIORITY_MAX:--10}
PRIORITY_MAX_EXCLUSIVE_S=${HDLAB_PRIORITY_MAX_EXCLUSIVE_S:-15}
PRIORITY_KV_RESERVE_TOKENS=${HDLAB_PRIORITY_KV_RESERVE_TOKENS:-0}
PRIORITY_PROXY=${HDLAB_PRIORITY_PROXY:-1}
PRIORITY_MODEL_SUFFIX=${HDLAB_PRIORITY_MODEL_SUFFIX:--priority}
PRIORITY_UPSTREAM_PORT=${HDLAB_PRIORITY_UPSTREAM_PORT:-18000}

PM_ENABLED=0
if [[ $PRIORITY_EXCLUSIVE == 1 ]]; then
  if [[ $HDLAB_CAP_PM_EXCLUSIVE == 1 ]]; then
    PM_ENABLED=1
  else
    echo "[hdlab-dsv41f] WARN: HDLAB_PRIORITY_EXCLUSIVE=1 requested, but image built with ENABLE_PM_EXCLUSIVE=0; disabling priority lane" >&2
  fi
fi
if [[ $PRIORITY_PROXY == 1 && ! -f /opt/hdlab/tools/pm_proxy.py ]]; then
  echo "[hdlab-dsv41f] WARN: /opt/hdlab/tools/pm_proxy.py not found; disabling priority proxy" >&2
  PRIORITY_PROXY=0
fi
if [[ $PM_ENABLED == 1 && ! $PRIORITY_KV_RESERVE_TOKENS =~ ^0*$ ]]; then
  echo "[hdlab-dsv41f] ERROR: HDLAB_PRIORITY_KV_RESERVE_TOKENS must be 0 when priority-exclusive lane is enabled, got '$PRIORITY_KV_RESERVE_TOKENS'" >&2
  exit 1
fi

WORKER_SLOTS=${PM_PROXY_WORKER_SLOTS:-${WORKER_SLOTS:-32}}
PRIORITY_SLOTS=${PM_PROXY_PRIORITY_SLOTS:-${PM_PROXY_PM_SLOTS:-${PRIORITY_SLOTS:-1}}}
if [[ -z ${MAX_NUM_SEQS:-} ]]; then
  if [[ $PM_ENABLED == 1 ]]; then
    MAX_NUM_SEQS=$(( WORKER_SLOTS + PRIORITY_SLOTS ))
  else
    MAX_NUM_SEQS=$WORKER_SLOTS
  fi
fi

MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-4096}
KV_CACHE_MEMORY=${KV_CACHE_MEMORY:-1150000000}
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
export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"
export TMPDIR=/root/.cache/tmp

# SM80+ Sparse MLA Split-K, Fused mHC, v10 262K Memory Tiering, Bounce-DMA & P/D Separation
export VLLM_DSV41_DECODE_SPLITK="${VLLM_DSV41_DECODE_SPLITK:-1}"
export DSV41_PREFILL_CHUNK_REQS="${DSV41_PREFILL_CHUNK_REQS:-1}"
export DSV41_INDEXER_BUF_MULT="${DSV41_INDEXER_BUF_MULT:-6}"
export HDLAB_DECODE_LOGITS_CAP_MB="${HDLAB_DECODE_LOGITS_CAP_MB:-64}"
export HDLAB_PREFILL_CED_MODE="${HDLAB_PREFILL_CED_MODE:-exact}"
export HDLAB_ADAPTIVE_FASTPATH="${HDLAB_ADAPTIVE_FASTPATH:-1}"
export HDLAB_ROPE_CACHE_MAX_LEN="${HDLAB_ROPE_CACHE_MAX_LEN:-$MAX_MODEL_LEN}"
export HDLAB_GLOBAL_FP4_KV="${HDLAB_GLOBAL_FP4_KV:-1}"
export HDLAB_INDEXER_K_FP4="${HDLAB_INDEXER_K_FP4:-1}"
export HDLAB_INDEXER_K_FP4_LAYERS="${HDLAB_INDEXER_K_FP4_LAYERS:-all}"
export HDLAB_KV_BURGER="${HDLAB_KV_BURGER:-1}"
export HDLAB_KV_BURGER_BYPASS_GATHER="${HDLAB_KV_BURGER_BYPASS_GATHER:-1}"
export HDLAB_KV_BURGER_MIN_ANCHOR_BYTES="${HDLAB_KV_BURGER_MIN_ANCHOR_BYTES:-38016}"
export HDLAB_KV_BURGER_HOT_BLOCKS="${HDLAB_KV_BURGER_HOT_BLOCKS:-3072}"
export HDLAB_KV_BURGER_ROOT_PROTECT_BLOCKS="${HDLAB_KV_BURGER_ROOT_PROTECT_BLOCKS:-64}"
export HDLAB_KV_BURGER_PROMOTE_PER_STEP="${HDLAB_KV_BURGER_PROMOTE_PER_STEP:-256}"
export HDLAB_OFFLOAD_UNPINNED_SHM="${HDLAB_OFFLOAD_UNPINNED_SHM:-1}"
export HDLAB_OFFLOAD_BOUNCE_MB="${HDLAB_OFFLOAD_BOUNCE_MB:-64}"
export HDLAB_BOUNCE_DMA_DOUBLE_BUF="${HDLAB_BOUNCE_DMA_DOUBLE_BUF:-1}"
export HDLAB_BOUNCE_DMA_THREADS="${HDLAB_BOUNCE_DMA_THREADS:-4}"
export HDLAB_PERSISTENT_SHM_KV="${HDLAB_PERSISTENT_SHM_KV:-1}"
export HDLAB_WAREHOUSE_SHM_PREFIX="${HDLAB_WAREHOUSE_SHM_PREFIX:-/dev/shm/hdlab_kv_warehouse_v10}"
export HDLAB_WAREHOUSE_BOOT_ID="${HDLAB_WAREHOUSE_BOOT_ID:-v10-$(date +%s)-$$}"
export HDLAB_KV_EPOCHS_PATH="${HDLAB_KV_EPOCHS_PATH:-/dev/shm/hdlab_kv_epochs_v10.json}"
export HDLAB_KV_PIN_MAX_FRAC="${HDLAB_KV_PIN_MAX_FRAC:-0.15}"
export HDLAB_AFFINITY_MAX_BYPASS="${HDLAB_AFFINITY_MAX_BYPASS:-8}"
export VLLM_DYNAMIC_CONCURRENCY_THROTTLE="${VLLM_DYNAMIC_CONCURRENCY_THROTTLE:-1}"
export VLLM_TARGET_MAX_DECODE_STEP_MS="${VLLM_TARGET_MAX_DECODE_STEP_MS:-90}"
export VLLM_MIN_DYNAMIC_RUNNING="${VLLM_MIN_DYNAMIC_RUNNING:-8}"
export HDLAB_PD_STEP_SEPARATION="${HDLAB_PD_STEP_SEPARATION:-1}"
export HDLAB_ACTIVE_DECODE_PREFILL_CHUNK="${HDLAB_ACTIVE_DECODE_PREFILL_CHUNK:-1024}"
export HDLAB_DECODE_STEPS_PER_PREFILL="${HDLAB_DECODE_STEPS_PER_PREFILL:-2}"
export HDLAB_V2_GREEDY_ARGMAX="${HDLAB_V2_GREEDY_ARGMAX:-1}"
export HDLAB_XGRAMMAR_PREWARM="${HDLAB_XGRAMMAR_PREWARM:-1}"
export HDLAB_ADAPTIVE_SM80_KERNEL="${HDLAB_ADAPTIVE_SM80_KERNEL:-1}"
export HDLAB_DSPARK_FAST_CTX_KV="${HDLAB_DSPARK_FAST_CTX_KV:-1}"
export HDLAB_TP_LOCAL_PROB_SPEC="${HDLAB_TP_LOCAL_PROB_SPEC:-1}"
export HDLAB_PLD_SUFFIX_HYBRID="${HDLAB_PLD_SUFFIX_HYBRID:-0}"
export HDLAB_DSPARK_SMALL_M="${HDLAB_DSPARK_SMALL_M:-1}"
export HDLAB_PREFILL_TBO_MIN_M="${HDLAB_PREFILL_TBO_MIN_M:-512}"
export HDLAB_TBO_KV_WS_PERSIST="${HDLAB_TBO_KV_WS_PERSIST:-0}"
export HDLAB_KV_DEQ_CACHE_MAX_ROWS="${HDLAB_KV_DEQ_CACHE_MAX_ROWS:-0}"
export HDLAB_MXFP8_SCRATCH_MAX_ELEMS="${HDLAB_MXFP8_SCRATCH_MAX_ELEMS:-38000000}"
if [[ $HDLAB_CAP_SM80_KERNELS != 0 ]]; then
  export DSV41_MHC_FUSED_MAX="${DSV41_MHC_FUSED_MAX:-8192}"
  export VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-1}"
  export HDLAB_MHC_FN_BF16_CACHE="${HDLAB_MHC_FN_BF16_CACHE:-0}"
  export HDLAB_MOE_Q8_EPILOGUE_FUSE="${HDLAB_MOE_Q8_EPILOGUE_FUSE:-1}"
  export HDLAB_PCIE_CE_FANOUT="${HDLAB_PCIE_CE_FANOUT:-0}"
  export HDLAB_SM80_MID_M_MOE="${HDLAB_SM80_MID_M_MOE:-1}"
  export HDLAB_SM80_MID_M_MIN="${HDLAB_SM80_MID_M_MIN:-48}"
  export HDLAB_SM80_MID_M_MAX="${HDLAB_SM80_MID_M_MAX:-224}"
  export HDLAB_MXFP8_DECODE_MAX_M="${HDLAB_MXFP8_DECODE_MAX_M:-224}"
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
  export HDLAB_ROUTER_SMALL_M_MAX="${HDLAB_ROUTER_SMALL_M_MAX:-8}"
  export HDLAB_ROUTER_LEGACY_ORDERED="${HDLAB_ROUTER_LEGACY_ORDERED:-0}"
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

echo "[hdlab-dsv41f] v10 engram=${ENGRAM_MODE} pcie_ar=${PCIE_AR_IMPL} fp4_kv=${HDLAB_GLOBAL_FP4_KV} kv_burger=${HDLAB_KV_BURGER} shm_persist=${HDLAB_PERSISTENT_SHM_KV} kv_offload=${KV_OFFLOADING_SIZE}GiB seqs=${MAX_NUM_SEQS} (${WORKER_SLOTS}+${PRIORITY_SLOTS}) host=${HOST}:${PORT}"

# HDLAB_AUTO_CG_BUCKETS: FULL_DECODE_ONLY + 15 curated buckets + auto top bucket
_HDLAB_MAX_CG_RAW=$(( MAX_NUM_SEQS * (SPEC_TOKENS + 1) ))
_HDLAB_MAX_CG_ALIGNED=$(( ((_HDLAB_MAX_CG_RAW + 7) / 8) * 8 ))
if (( _HDLAB_MAX_CG_ALIGNED < 192 )); then _HDLAB_MAX_CG_ALIGNED=192; fi
HDLAB_MAX_CUDAGRAPH_SIZE="${HDLAB_MAX_CUDAGRAPH_SIZE:-$_HDLAB_MAX_CG_ALIGNED}"
if [[ -z ${HDLAB_CUDAGRAPH_CAPTURE_SIZES:-} ]]; then
  if (( HDLAB_MAX_CUDAGRAPH_SIZE > 192 )); then
    HDLAB_CUDAGRAPH_CAPTURE_SIZES="[1,2,4,6,8,16,24,32,40,48,64,80,96,120,160,192,${HDLAB_MAX_CUDAGRAPH_SIZE}]"
  else
    HDLAB_CUDAGRAPH_CAPTURE_SIZES="[1,2,4,6,8,16,24,32,40,48,64,80,96,120,160,192]"
  fi
fi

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
  "--compilation-config={\"cudagraph_mode\":\"${HDLAB_CUDAGRAPH_MODE:-FULL_DECODE_ONLY}\",\"max_cudagraph_capture_size\":${HDLAB_MAX_CUDAGRAPH_SIZE},\"cudagraph_capture_sizes\":${HDLAB_CUDAGRAPH_CAPTURE_SIZES}}"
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

# Interactive Priority-Exclusive lane (32+1 default), when compiled into the image and enabled at runtime.
if [[ $PM_ENABLED == 1 ]]; then
  export VLLM_PM_EXCLUSIVE=1
  export VLLM_PM_EXCLUSIVE_SLOTS="${VLLM_PM_EXCLUSIVE_SLOTS:-$PRIORITY_SLOTS}"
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
  echo "[hdlab-dsv41f] pm_proxy enabled: http://${HOST}:${PORT} -> http://127.0.0.1:${PRIORITY_UPSTREAM_PORT} (suffix=${PRIORITY_MODEL_SUFFIX}, slots=${WORKER_SLOTS}+${PRIORITY_SLOTS}, priority=${PRIORITY_MAX})"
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
  PM_PROXY_WORKER_SLOTS="$WORKER_SLOTS" \
  PM_PROXY_PRIORITY_SLOTS="$PRIORITY_SLOTS" \
  PM_PROXY_ENABLE_TIERS="${PM_PROXY_ENABLE_TIERS:-0}" \
  PM_PROXY_ALLOW_REMOTE_PRIORITY="${PM_PROXY_ALLOW_REMOTE_PRIORITY:-0}" \
  PM_PROXY_BG_PREFILL_SLOTS="${PM_PROXY_BG_PREFILL_SLOTS:-1}" \
  PM_PROXY_POOL_IDLE_S="${PM_PROXY_POOL_IDLE_S:-2.0}" \
  PM_PROXY_MAX_IDLE_KA="${PM_PROXY_MAX_IDLE_KA:-128}" \
  PM_PROXY_MAX_WORKERS="${PM_PROXY_MAX_WORKERS:-256}" \
  PM_PROXY_KEEPALIVE_TIMEOUT="${PM_PROXY_KEEPALIVE_TIMEOUT:-15}" \
  python3 /opt/hdlab/tools/pm_proxy.py &
  PROXY_PID=$!

  # set -e would end the script on a non-zero status before cleanup could stop the other process
  RC=0
  wait -n "$VLLM_PID" "$PROXY_PID" || RC=$?
  cleanup
  exit "$RC"
fi

exec vllm serve "${ARGS[@]}" "$@"
