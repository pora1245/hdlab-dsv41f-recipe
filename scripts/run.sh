#!/usr/bin/env bash
# Plain Docker launcher for hdlab-dsv41f-recipe (alternative to docker compose).
# Loads ./.env if present; environment variables override .env values.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

if [[ -f "$REPO_DIR/.env" ]]; then
  while IFS= read -r line || [[ -n $line ]]; do
    line="${line%$'\r'}"
    [[ -z $line || $line =~ ^[[:space:]]*# ]] && continue
    line="${line#export }"
    if [[ $line =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
      key="${BASH_REMATCH[1]}"
      val="${BASH_REMATCH[2]}"
      # Preserve caller-supplied environment variables over .env defaults
      if [[ -z ${!key+x} ]]; then
        if [[ $val =~ ^\"(.*)\"$ ]]; then
          val="${BASH_REMATCH[1]}"
        elif [[ $val =~ ^\'(.*)\'$ ]]; then
          val="${BASH_REMATCH[1]}"
        else
          val="${val%%[[:space:]]#*}"
          val="${val%"${val##*[![:space:]]}"}"
        fi
        export "$key=$val"
      fi
    fi
  done < "$REPO_DIR/.env"
fi

IMAGE=${IMAGE:-hdlab-dsv41f:latest}
CONTAINER_NAME=${CONTAINER_NAME:-hdlab-dsv41f}
MODEL_DIR=${MODEL_DIR:-}
CACHE_DIR=${CACHE_DIR:-$REPO_DIR/.cache}
GPU_DEVICES=${GPU_DEVICES:-0,1,2,3}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
SERVED_NAME=${SERVED_NAME:-deepseek-v4.1-flash}

HDLAB_ENGRAM_MODE=${HDLAB_ENGRAM_MODE:-hybrid}
HDLAB_PCIE_AR_IMPL=${HDLAB_PCIE_AR_IMPL:-auto}
HDLAB_ADAPTIVE_VERIFICATION=${HDLAB_ADAPTIVE_VERIFICATION:-true}
HDLAB_KV_OFFLOADING_SIZE=${HDLAB_KV_OFFLOADING_SIZE:-auto}
HDLAB_KV_OFFLOADING_BACKEND=${HDLAB_KV_OFFLOADING_BACKEND:-native}

CPUSET_CPUS=${CPUSET_CPUS:-}
CPUSET_MEMS=${CPUSET_MEMS:-}
MEM_LIMIT=${MEM_LIMIT:-}

die() { echo "run.sh: $*" >&2; exit 1; }
[[ -n $MODEL_DIR && -d $MODEL_DIR ]] || die "Set MODEL_DIR to a valid DeepSeek-V4.1-Flash checkpoint directory"

EXTRA_DOCKER=()
if [[ $HDLAB_ENGRAM_MODE != ram ]]; then
  EXTRA_DOCKER+=(--security-opt seccomp=unconfined)
fi
[[ -n $CPUSET_CPUS ]] && EXTRA_DOCKER+=(--cpuset-cpus "$CPUSET_CPUS")
[[ -n $CPUSET_MEMS ]] && EXTRA_DOCKER+=(--cpuset-mems "$CPUSET_MEMS")
[[ -n $MEM_LIMIT ]] && EXTRA_DOCKER+=(--memory "$MEM_LIMIT" --memory-swap "$MEM_LIMIT")

RUN=(
  docker run -d --init --name "$CONTAINER_NAME"
  ${EXTRA_DOCKER[@]+"${EXTRA_DOCKER[@]}"}
  --gpus "\"device=$GPU_DEVICES\""
  --network host --ipc host
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576
  --log-opt max-size=200m --log-opt max-file=3
  -v "$MODEL_DIR:/models/model:ro"
  -v "$CACHE_DIR:/root/.cache"
  -e HOST="$HOST"
  -e PORT="$PORT"
  -e SERVED_NAME="$SERVED_NAME"
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
  -e MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
  -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-3072}"
  -e KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-1200000000}"
  -e SPEC_TOKENS="${SPEC_TOKENS:-5}"
  -e HDLAB_ENGRAM_MODE="$HDLAB_ENGRAM_MODE"
  -e HDLAB_ENGRAM_CACHE_MB="${HDLAB_ENGRAM_CACHE_MB:-}"
  -e HDLAB_ENGRAM_INTERLEAVE="${HDLAB_ENGRAM_INTERLEAVE:-auto}"
  -e HDLAB_ENGRAM_RAM_HOST_GATHER="${HDLAB_ENGRAM_RAM_HOST_GATHER:-1}"
  -e HDLAB_ENGRAM_QD="${HDLAB_ENGRAM_QD:-256}"
  -e HDLAB_PCIE_AR_IMPL="$HDLAB_PCIE_AR_IMPL"
  -e HDLAB_PCIE_AR_MIN_ROWS="${HDLAB_PCIE_AR_MIN_ROWS:-24}"
  -e HDLAB_PCIE_AR_MAX_ROWS="${HDLAB_PCIE_AR_MAX_ROWS:-}"
  -e HDLAB_ADAPTIVE_VERIFICATION="$HDLAB_ADAPTIVE_VERIFICATION"
  -e HDLAB_KV_OFFLOADING_SIZE="$HDLAB_KV_OFFLOADING_SIZE"
  -e HDLAB_KV_OFFLOADING_BACKEND="$HDLAB_KV_OFFLOADING_BACKEND"
  -e HDLAB_SM_EPLB="${HDLAB_SM_EPLB:-auto}"
  -e HDLAB_PREFILL_CED_MODE="${HDLAB_PREFILL_CED_MODE:-exact}"
  -e VLLM_DSV41_DECODE_SPLITK="${VLLM_DSV41_DECODE_SPLITK:-1}"
  -e VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-1}"
  -e HDLAB_MOE_Q8_EPILOGUE_FUSE="${HDLAB_MOE_Q8_EPILOGUE_FUSE:-1}"
  -e HDLAB_PCIE_CE_FANOUT="${HDLAB_PCIE_CE_FANOUT:-0}"
  -e HDLAB_SM80_MID_M_MOE="${HDLAB_SM80_MID_M_MOE:-1}"
  -e HDLAB_SM80_MID_M_MIN="${HDLAB_SM80_MID_M_MIN:-48}"
  -e HDLAB_SM80_MID_M_MAX="${HDLAB_SM80_MID_M_MAX:-192}"
  -e HDLAB_PAGED_MQA_CUDA="${HDLAB_PAGED_MQA_CUDA:-1}"
  -e HDLAB_MLA_DECODE_FUSE_INV_ROPE="${HDLAB_MLA_DECODE_FUSE_INV_ROPE:-1}"
  -e HDLAB_MHC_MIX_SK_FUSED="${HDLAB_MHC_MIX_SK_FUSED:-1}"
  -e HDLAB_MHC_SMALL_M="${HDLAB_MHC_SMALL_M:-1}"
  -e HDLAB_ROUTER_TOPK_ONLY="${HDLAB_ROUTER_TOPK_ONLY:-1}"
  -e HDLAB_MXFP8_ASYM_WAVE="${HDLAB_MXFP8_ASYM_WAVE:-0}"
  -e DSV41_MHC_FUSED_MAX="${DSV41_MHC_FUSED_MAX:-8192}"
  -e HDLAB_PRIORITY_EXCLUSIVE="${HDLAB_PRIORITY_EXCLUSIVE:-1}"
  -e HDLAB_PRIORITY_MAX="${HDLAB_PRIORITY_MAX:--10}"
  -e HDLAB_PRIORITY_MAX_EXCLUSIVE_S="${HDLAB_PRIORITY_MAX_EXCLUSIVE_S:-15}"
  -e HDLAB_PRIORITY_KV_RESERVE_TOKENS="${HDLAB_PRIORITY_KV_RESERVE_TOKENS:-0}"
  -e HDLAB_PRIORITY_PROXY="${HDLAB_PRIORITY_PROXY:-1}"
  -e HDLAB_PRIORITY_MODEL_SUFFIX="${HDLAB_PRIORITY_MODEL_SUFFIX:--priority}"
  -e HDLAB_PRIORITY_UPSTREAM_PORT="${HDLAB_PRIORITY_UPSTREAM_PORT:-18000}"
  -e DSV41_PREFILL_CHUNK_REQS="${DSV41_PREFILL_CHUNK_REQS:-1}"
  -e DSV41_INDEXER_BUF_MULT="${DSV41_INDEXER_BUF_MULT:-6}"
  "$IMAGE"
)

if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${RUN[@]}"; echo
  exit 0
fi

mkdir -p "$CACHE_DIR/tmp"
docker inspect "$CONTAINER_NAME" >/dev/null 2>&1 && die "container $CONTAINER_NAME already exists"
"${RUN[@]}" >/dev/null
echo "Started $CONTAINER_NAME (http://$HOST:$PORT) engram=$HDLAB_ENGRAM_MODE pcie_ar=$HDLAB_PCIE_AR_IMPL adaptive=$HDLAB_ADAPTIVE_VERIFICATION kv_offload=${HDLAB_KV_OFFLOADING_SIZE}GiB"
