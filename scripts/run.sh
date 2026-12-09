#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Plain Docker launcher for hdlab-dsv41f-recipe (alternative to docker compose).
# Loads ./.env if present; environment variables override .env values.
#   ./scripts/run.sh [start] [--clear-warehouse] [vLLM args...]   start the server; extra args go to `vllm serve`
#   ./scripts/run.sh stop                      stop gracefully, remove the container, wait for the GPUs
#   ./scripts/run.sh restart [--clear-warehouse] [vLLM args...]    stop, then start
# Shutdown: docker gives vLLM STOP_TIMEOUT (120) s after SIGTERM, the container is removed once it
# has exited, then up to STOP_WAIT (150) s are spent waiting until the retiring container's GPUs are at
# or below GPU_IDLE_MIB (100) MiB (warehouse index flush + pinned Engram host memory release).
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
STOP_TIMEOUT=${STOP_TIMEOUT:-120}
STOP_WAIT=${STOP_WAIT:-150}
GPU_IDLE_MIB=${GPU_IDLE_MIB:-100}
CLEAR_WAREHOUSE=${CLEAR_WAREHOUSE:-0}

die() { echo "run.sh: $*" >&2; exit 1; }

warn() { echo "run.sh: $*" >&2; }

# Prints the largest memory.used (MiB) among the GPUs in the given device set. Fails when nvidia-smi is
# missing or does not answer with numbers. Read-only query.
gpu_mem_used() {
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  local args=(--query-gpu=memory.used "--format=csv,noheader,nounits") out v max=0
  if [[ $1 != all ]]; then args+=(-i "$1"); fi
  out=$(nvidia-smi "${args[@]}" 2>/dev/null) || return 1
  [[ -n $out ]] || return 1
  while read -r v; do
    v=${v//[[:space:]]/}
    [[ $v =~ ^[0-9]+$ ]] || return 1
    if (( 10#$v > max )); then max=$((10#$v)); fi
  done <<< "$out"
  echo "$max"
}

# Waits (up to STOP_WAIT s) until every selected GPU is at or below GPU_IDLE_MIB MiB. Only
# warns on timeout: another process may legitimately be using one of the GPUs.
wait_gpu_release() {
  local devices=$1 used remaining deadline=$((SECONDS + STOP_WAIT))
  while used=$(gpu_mem_used "$devices"); do
    if (( used <= GPU_IDLE_MIB )); then
      echo "run.sh: GPUs $devices released (at most ${used} MiB in use)"
      return 0
    fi
    remaining=$((deadline - SECONDS))
    if (( remaining <= 0 )); then
      warn "GPUs $devices still have up to ${used} MiB in use after ${STOP_WAIT}s"
      return 0
    fi
    sleep "$((remaining < 2 ? remaining : 2))"
  done
  warn "could not query GPU memory for $devices"
  return 0
}

# Stops $CONTAINER_NAME without cutting vLLM's shutdown short, removes it, then waits for its GPUs to drain.
# docker stop sends SIGTERM and kills the server only after STOP_TIMEOUT seconds. The container is
# removed by ID only after Docker confirms it has stopped.
stop_container() {
  command -v docker >/dev/null 2>&1 || die "docker is not installed"
  local state id running deadline remaining containers devices
  if ! state=$(docker container inspect -f '{{.Id}} {{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null); then
    containers=$(docker container ls -a --format '{{.Names}}') ||
      die "cannot determine whether container $CONTAINER_NAME exists"
    if grep -Fxq -- "$CONTAINER_NAME" <<< "$containers"; then
      die "cannot inspect existing container $CONTAINER_NAME"
    fi
    echo "run.sh: no container named $CONTAINER_NAME"
    return 0
  fi
  read -r id running <<< "$state"
  [[ -n $id && ( $running == true || $running == false ) ]] ||
    die "unexpected running state from Docker for $CONTAINER_NAME"
  devices=$(docker container inspect -f '{{range .HostConfig.DeviceRequests}}{{join .DeviceIDs ","}}{{end}}' "$id" 2>/dev/null) ||
    die "cannot inspect GPUs assigned to $CONTAINER_NAME"
  if [[ $running == true ]]; then
    echo "run.sh: stopping $CONTAINER_NAME (SIGTERM, SIGKILL after ${STOP_TIMEOUT}s)"
    docker stop -t "$STOP_TIMEOUT" "$id" >/dev/null || warn "docker stop $CONTAINER_NAME failed"
  fi
  deadline=$((SECONDS + STOP_WAIT))
  while :; do
    running=$(docker container inspect -f '{{.State.Running}}' "$id" 2>/dev/null) ||
      die "cannot confirm $CONTAINER_NAME has stopped"
    [[ $running == false ]] && break
    [[ $running == true ]] || die "unexpected running state from Docker for $CONTAINER_NAME"
    remaining=$((deadline - SECONDS))
    (( remaining > 0 )) || die "$CONTAINER_NAME is still running after ${STOP_WAIT}s"
    sleep "$((remaining < 2 ? remaining : 2))"
  done
  docker rm "$id" >/dev/null || die "could not remove container $CONTAINER_NAME"
  echo "run.sh: removed $CONTAINER_NAME"
  wait_gpu_release "${devices:-all}"
}

ACTION=start
if (( $# )); then
  case $1 in
    start|stop|restart) ACTION=$1; shift ;;
    -*) ;;
    *) die "unknown action '$1' (expected start, stop or restart)" ;;
  esac
fi
if [[ ${1:-} == -- ]]; then shift; fi
EXTRA_ARGS=()
while (( $# )); do
  case $1 in
    --clear-warehouse) CLEAR_WAREHOUSE=1; shift ;;
    --) shift; while (( $# )); do EXTRA_ARGS+=("$1"); shift; done ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done
for v in STOP_TIMEOUT STOP_WAIT GPU_IDLE_MIB; do
  [[ ${!v} =~ ^[0-9]{1,18}$ ]] || die "$v must be a whole number, got '${!v}'"
  printf -v "$v" "%d" "$((10#${!v}))"
done
if [[ $ACTION == stop ]]; then
  (( ${#EXTRA_ARGS[@]} == 0 )) || die "stop takes no further arguments"
  if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf 'run.sh: would stop and remove %q, then wait for its GPUs\n' "$CONTAINER_NAME"
    exit 0
  fi
  stop_container
  exit 0
fi

[[ -n $MODEL_DIR && -d $MODEL_DIR ]] || die "Set MODEL_DIR to a valid DeepSeek-V4.1-Flash checkpoint directory"

EXTRA_DOCKER=()
if [[ $HDLAB_ENGRAM_MODE != ram ]]; then
  EXTRA_DOCKER+=(--security-opt seccomp=unconfined)
fi
[[ -n $CPUSET_CPUS ]] && EXTRA_DOCKER+=(--cpuset-cpus "$CPUSET_CPUS")
[[ -n $CPUSET_MEMS ]] && EXTRA_DOCKER+=(--cpuset-mems "$CPUSET_MEMS")
[[ -n $MEM_LIMIT ]] && EXTRA_DOCKER+=(--memory "$MEM_LIMIT" --memory-swap "$MEM_LIMIT")

# Every other HDLAB_* / VLLM_* / DSV41_* / NCCL_* / PM_PROXY_* variable from .env or the environment reaches the
# container as well, so a knob set in .env is never silently dropped by this launcher.
PASS_ENV=()
for name in $(compgen -e); do
  case $name in
    HDLAB_*|VLLM_*|DSV41_*|NCCL_*|PM_PROXY_*) PASS_ENV+=(-e "$name=${!name}") ;;
  esac
done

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
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
  -e WORKER_SLOTS="${WORKER_SLOTS:-32}"
  -e PRIORITY_SLOTS="${PRIORITY_SLOTS:-1}"
  -e MAX_NUM_SEQS="${MAX_NUM_SEQS:-33}"
  -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-128}"
  -e KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-1150000000}"
  -e SPEC_TOKENS="${SPEC_TOKENS:-5}"
  -e PYTHONHASHSEED="${PYTHONHASHSEED:-42}"
  -e HDLAB_ENGRAM_MODE="$HDLAB_ENGRAM_MODE"
  -e HDLAB_ENGRAM_CACHE_MB="${HDLAB_ENGRAM_CACHE_MB:-}"
  -e HDLAB_ENGRAM_INTERLEAVE="${HDLAB_ENGRAM_INTERLEAVE:-auto}"
  -e HDLAB_ENGRAM_RAM_HOST_GATHER="${HDLAB_ENGRAM_RAM_HOST_GATHER:-1}"
  -e HDLAB_ENGRAM_QD="${HDLAB_ENGRAM_QD:-256}"
  -e HDLAB_PCIE_AR_IMPL="$HDLAB_PCIE_AR_IMPL"
  -e HDLAB_PCIE_AR_MIN_ROWS="${HDLAB_PCIE_AR_MIN_ROWS:-48}"
  -e HDLAB_PCIE_AR_MAX_ROWS="${HDLAB_PCIE_AR_MAX_ROWS:-}"
  -e HDLAB_ADAPTIVE_VERIFICATION="$HDLAB_ADAPTIVE_VERIFICATION"
  -e HDLAB_KV_OFFLOADING_SIZE="$HDLAB_KV_OFFLOADING_SIZE"
  -e HDLAB_KV_OFFLOADING_BACKEND="$HDLAB_KV_OFFLOADING_BACKEND"
  -e HDLAB_GLOBAL_FP4_KV="${HDLAB_GLOBAL_FP4_KV:-1}"
  -e HDLAB_INDEXER_K_FP4="${HDLAB_INDEXER_K_FP4:-1}"
  -e HDLAB_INDEXER_K_FP4_LAYERS="${HDLAB_INDEXER_K_FP4_LAYERS:-all}"
  -e HDLAB_KV_BURGER="${HDLAB_KV_BURGER:-1}"
  -e HDLAB_KV_BURGER_BYPASS_GATHER="${HDLAB_KV_BURGER_BYPASS_GATHER:-1}"
  -e HDLAB_KV_BURGER_MIN_ANCHOR_BYTES="${HDLAB_KV_BURGER_MIN_ANCHOR_BYTES:-38016}"
  -e HDLAB_KV_BURGER_HOT_BLOCKS="${HDLAB_KV_BURGER_HOT_BLOCKS:-3072}"
  -e HDLAB_KV_BURGER_ROOT_PROTECT_BLOCKS="${HDLAB_KV_BURGER_ROOT_PROTECT_BLOCKS:-64}"
  -e HDLAB_KV_BURGER_PROMOTE_PER_STEP="${HDLAB_KV_BURGER_PROMOTE_PER_STEP:-256}"
  -e HDLAB_CUDAGRAPH_MODE="${HDLAB_CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
  -e HDLAB_DECODE_LOGITS_CAP_MB="${HDLAB_DECODE_LOGITS_CAP_MB:-64}"
  -e HDLAB_MXFP8_SCRATCH_MAX_ELEMS="${HDLAB_MXFP8_SCRATCH_MAX_ELEMS:-38000000}"
  -e HDLAB_OFFLOAD_UNPINNED_SHM="${HDLAB_OFFLOAD_UNPINNED_SHM:-1}"
  -e HDLAB_OFFLOAD_BOUNCE_MB="${HDLAB_OFFLOAD_BOUNCE_MB:-64}"
  -e HDLAB_BOUNCE_DMA_DOUBLE_BUF="${HDLAB_BOUNCE_DMA_DOUBLE_BUF:-1}"
  -e HDLAB_BOUNCE_DMA_THREADS="${HDLAB_BOUNCE_DMA_THREADS:-4}"
  -e HDLAB_KV_PIN_MAX_FRAC="${HDLAB_KV_PIN_MAX_FRAC:-0.15}"
  -e HDLAB_PERSISTENT_SHM_KV="${HDLAB_PERSISTENT_SHM_KV:-1}"
  -e HDLAB_WAREHOUSE_SHM_PREFIX="${HDLAB_WAREHOUSE_SHM_PREFIX:-/dev/shm/hdlab_kv_warehouse_v10}"
  -e HDLAB_KV_EPOCHS_PATH="${HDLAB_KV_EPOCHS_PATH:-/dev/shm/hdlab_kv_epochs_v10.json}"
  -e HDLAB_PD_STEP_SEPARATION="${HDLAB_PD_STEP_SEPARATION:-1}"
  -e HDLAB_ACTIVE_DECODE_PREFILL_CHUNK="${HDLAB_ACTIVE_DECODE_PREFILL_CHUNK:-1024}"
  -e HDLAB_DECODE_STEPS_PER_PREFILL="${HDLAB_DECODE_STEPS_PER_PREFILL:-2}"
  -e VLLM_DYNAMIC_CONCURRENCY_THROTTLE="${VLLM_DYNAMIC_CONCURRENCY_THROTTLE:-1}"
  -e VLLM_TARGET_MAX_DECODE_STEP_MS="${VLLM_TARGET_MAX_DECODE_STEP_MS:-90}"
  -e VLLM_MIN_DYNAMIC_RUNNING="${VLLM_MIN_DYNAMIC_RUNNING:-8}"
  -e HDLAB_DSPARK_FAST_CTX_KV="${HDLAB_DSPARK_FAST_CTX_KV:-1}"
  -e HDLAB_V2_GREEDY_ARGMAX="${HDLAB_V2_GREEDY_ARGMAX:-1}"
  -e HDLAB_XGRAMMAR_PREWARM="${HDLAB_XGRAMMAR_PREWARM:-1}"
  -e HDLAB_ADAPTIVE_SM80_KERNEL="${HDLAB_ADAPTIVE_SM80_KERNEL:-1}"
  -e HDLAB_SM_EPLB="${HDLAB_SM_EPLB:-off}"
  -e HDLAB_PREFILL_CED_MODE="${HDLAB_PREFILL_CED_MODE:-exact}"
  -e VLLM_DSV41_DECODE_SPLITK="${VLLM_DSV41_DECODE_SPLITK:-1}"
  -e VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-1}"
  -e HDLAB_MOE_Q8_EPILOGUE_FUSE="${HDLAB_MOE_Q8_EPILOGUE_FUSE:-1}"
  -e HDLAB_PCIE_CE_FANOUT="${HDLAB_PCIE_CE_FANOUT:-0}"
  -e HDLAB_SM80_MID_M_MOE="${HDLAB_SM80_MID_M_MOE:-1}"
  -e HDLAB_SM80_MID_M_MIN="${HDLAB_SM80_MID_M_MIN:-48}"
  -e HDLAB_SM80_MID_M_MAX="${HDLAB_SM80_MID_M_MAX:-224}"
  -e HDLAB_PAGED_MQA_CUDA="${HDLAB_PAGED_MQA_CUDA:-1}"
  -e HDLAB_MLA_DECODE_FUSE_INV_ROPE="${HDLAB_MLA_DECODE_FUSE_INV_ROPE:-1}"
  -e HDLAB_MHC_MIX_SK_FUSED="${HDLAB_MHC_MIX_SK_FUSED:-1}"
  -e HDLAB_MHC_SMALL_M="${HDLAB_MHC_SMALL_M:-1}"
  -e HDLAB_ROUTER_TOPK_ONLY="${HDLAB_ROUTER_TOPK_ONLY:-1}"
  -e HDLAB_MXFP8_ASYM_WAVE="${HDLAB_MXFP8_ASYM_WAVE:-0}"
  -e HDLAB_SM80_MID_M_BM32="${HDLAB_SM80_MID_M_BM32:-0}"
  -e HDLAB_MXFP8_SMALL_SM_M128="${HDLAB_MXFP8_SMALL_SM_M128:-1}"
  -e HDLAB_MXFP8_SMALL_SM_TUNE="${HDLAB_MXFP8_SMALL_SM_TUNE:-1}"
  -e HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS="${HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS:-0}"
  -e HDLAB_PCIE_AR_BUTTERFLY_GRID="${HDLAB_PCIE_AR_BUTTERFLY_GRID:-16x64}"
  -e HDLAB_ADAPTIVE_FASTPATH="${HDLAB_ADAPTIVE_FASTPATH:-1}"
  -e HDLAB_EPLB_KEEP_FUSED_ROUTER="${HDLAB_EPLB_KEEP_FUSED_ROUTER:-1}"
  -e HDLAB_MHC_FN_BF16_CACHE="${HDLAB_MHC_FN_BF16_CACHE:-0}"
  -e HDLAB_PLD_SUFFIX_HYBRID="${HDLAB_PLD_SUFFIX_HYBRID:-0}"
  -e DSV41_MHC_FUSED_MAX="${DSV41_MHC_FUSED_MAX:-8192}"
  -e HDLAB_PRIORITY_EXCLUSIVE="${HDLAB_PRIORITY_EXCLUSIVE:-1}"
  -e HDLAB_PRIORITY_MAX="${HDLAB_PRIORITY_MAX:--10}"
  -e HDLAB_PRIORITY_MAX_EXCLUSIVE_S="${HDLAB_PRIORITY_MAX_EXCLUSIVE_S:-15}"
  -e HDLAB_PRIORITY_KV_RESERVE_TOKENS="${HDLAB_PRIORITY_KV_RESERVE_TOKENS:-0}"
  -e HDLAB_PRIORITY_PROXY="${HDLAB_PRIORITY_PROXY:-1}"
  -e HDLAB_PRIORITY_MODEL_SUFFIX="${HDLAB_PRIORITY_MODEL_SUFFIX:--priority}"
  -e HDLAB_PRIORITY_UPSTREAM_PORT="${HDLAB_PRIORITY_UPSTREAM_PORT:-18000}"
  -e PM_PROXY_WORKER_SLOTS="${PM_PROXY_WORKER_SLOTS:-32}"
  -e PM_PROXY_PRIORITY_SLOTS="${PM_PROXY_PRIORITY_SLOTS:-1}"
  -e PM_PROXY_ENABLE_TIERS="${PM_PROXY_ENABLE_TIERS:-0}"
  -e PM_PROXY_MAX_IDLE_KA="${PM_PROXY_MAX_IDLE_KA:-128}"
  -e HDLAB_AFFINITY_MAX_BYPASS="${HDLAB_AFFINITY_MAX_BYPASS:-8}"
  -e DSV41_PREFILL_CHUNK_REQS="${DSV41_PREFILL_CHUNK_REQS:-1}"
  -e DSV41_INDEXER_BUF_MULT="${DSV41_INDEXER_BUF_MULT:-6}"
  ${PASS_ENV[@]+"${PASS_ENV[@]}"}
  "$IMAGE"
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
)

if [[ ${DRY_RUN:-0} == 1 ]]; then
  if [[ $ACTION == restart ]]; then
    printf 'run.sh: would stop and remove %q, then wait for its GPUs\n' "$CONTAINER_NAME" >&2
  fi
  if [[ $CLEAR_WAREHOUSE == 1 ]]; then
    _wh_prefix=${HDLAB_WAREHOUSE_SHM_PREFIX:-/dev/shm/hdlab_kv_warehouse_v10}
    _ep_path=${HDLAB_KV_EPOCHS_PATH:-/dev/shm/hdlab_kv_epochs_v10.json}
    printf 'run.sh: would remove persistent SHM warehouse %q.mmap / %q.meta and %q\n' "$_wh_prefix" "$_wh_prefix" "$_ep_path" >&2
  fi
  printf '%q ' "${RUN[@]}"; echo
  exit 0
fi

mkdir -p -- "$CACHE_DIR/tmp" || die "cannot create cache directory $CACHE_DIR/tmp"
[[ -w $CACHE_DIR && -w $CACHE_DIR/tmp ]] || die "cache directory $CACHE_DIR and its tmp directory must be writable"
if [[ $ACTION == restart ]]; then
  docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE" || die "cannot obtain image $IMAGE"
  stop_container
fi
# `docker container inspect`: a plain `docker inspect` also matches an image with this name
if state=$(docker container inspect -f '{{.State.Status}}' "$CONTAINER_NAME" 2>/dev/null); then
  die "container $CONTAINER_NAME already exists ($state); remove it with: $0 stop"
fi
if [[ $CLEAR_WAREHOUSE == 1 ]]; then
  _wh_prefix="${HDLAB_WAREHOUSE_SHM_PREFIX:-/dev/shm/hdlab_kv_warehouse_v10}"
  _ep_path="${HDLAB_KV_EPOCHS_PATH:-/dev/shm/hdlab_kv_epochs_v10.json}"
  docker run --rm --ipc host --entrypoint sh "$IMAGE" -c \
    "flock -n '${_wh_prefix}.lock' sh -c \"rm -f '${_wh_prefix}.mmap' '${_wh_prefix}.meta' '${_ep_path}'\" || { echo 'ERROR: warehouse locked by active writer' >&2; exit 1; }"
  echo "run.sh: cleared persistent SHM warehouse at ${_wh_prefix}.{mmap,meta}"
fi
"${RUN[@]}" >/dev/null
echo "Started $CONTAINER_NAME (http://$HOST:$PORT) engram=$HDLAB_ENGRAM_MODE pcie_ar=$HDLAB_PCIE_AR_IMPL adaptive=$HDLAB_ADAPTIVE_VERIFICATION kv_offload=${HDLAB_KV_OFFLOADING_SIZE}GiB"
