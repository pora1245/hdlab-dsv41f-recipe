# hdlab-dsv41f-recipe

From-source Docker recipe for serving **DeepSeek-V4.1-Flash** (`MXFP8` linear + `MXFP4` MoE + `Engram`) on 4x PCIe SM80+ GPUs using [HDLAB vLLM extensions](https://github.com/pora1245/hdlab-vllm-sm80).

The recipe compiles the HDLAB extensions from source against a compatible, prepatched DeepSeek-V4.1 vLLM base. It pins the v8.2 extensions to `183cc5fe949652af796d8eb83a95c3fd9fc1343e` (including CED async/offload prefix-cache and EAGLE+SWA sparse-retention alignment fixes) and builds the priority-exclusive scheduler and proxy by default.

---

## Why This Recipe — Verified Benchmarks

Measured end-to-end on **4x SM80 80 GiB PCIe Gen4 x16 GPUs** (CMP 170HX, `NODE` topology, `TP4+EP4`, DSpark 5-token adaptive verification, `exact` CED prefill, `hybrid` Engram, `16 GiB` CPU RAM KV offload):

- **High-throughput batch decode**: **`1,627.8 tok/s`** at `c=32` (`CODING 1,757.5`, `MATH_JSON 1,723.7`)
- **Fast interactive single-stream decode**: **`271.2 tok/s`** at `c=1` (`MATH_JSON 350.3`, `CODING 261.2`, steady `13.16 ms/step` with `M=6` CUDA Graph bucket)
- **Fast long-context prefill**: **`16,265 tok/s`** (`SYN_32K`) / **`14,661 tok/s`** (`NAT_32K`) — **~1.7–1.8x** faster than full 40-layer prefill (`~9,009–9,160 tok/s`) with **0% prefix-cache pollution**
- **Instant CPU RAM KV reload**: **`0.365 s` TTFT** for a 66K VRAM-evicted prompt vs `15.43 s` cold (**42.3x faster**, `20.4 GB/s` H2D, `exact=True`)
- **Interactive priority lane**: serves `-priority` chat turns at near-`c=1` speed (**~210–400+ tok/s**) even while `c=16..32` background batch jobs are running
- **Flexible Host RAM footprint**: runs on **64 GiB RAM** (`nvme` mode, `91%` decode / `99%` 32K prefill) up to **256+ GiB RAM** (`hybrid`/`ram` modes) with `0 ULP` bit-exact parity

### Decode Throughput (`c=1` to `c=32`)

| Concurrency | Average | `CODING` | `MATH_JSON` | `EN_PROSE` | `KR_MIXED` | Per-User Avg |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`c=32`** | **1,627.8 tok/s** | 1,757.5 | 1,723.7 | 1,402.2 | 1,467.4 | 50.9 tok/s |
| **`c=16`** | **1,134.0 tok/s** | 1,241.9 | 1,204.6 | 955.5 | 1,012.2 | 70.9 tok/s |
| **`c=8`** | **739.6 tok/s** | 809.3 | 793.4 | 616.1 | 650.7 | 92.5 tok/s |
| **`c=1`** | **271.2 tok/s** | 261.2 | 350.3 | 201.9 | 179.3 | 271.2 tok/s (`13.16 ms/step`) |

### Prefill & CPU KV Offload

| Workload | Throughput / Latency | Comparison / Notes |
| :--- | ---: | :--- |
| `SYN_8K` Prefill (`exact` CED) | **13,215.4 tok/s** | Exact 40-layer receptive field preserved |
| `SYN_32K` Prefill (`exact` CED) | **16,264.5 tok/s** | ~1.8x vs full 40-layer prefill (`~9.1K tok/s`) |
| `NAT_32K` Prefill (`exact` CED) | **14,660.8 tok/s** | Natural long-context workload |
| `66K` CPU RAM KV Reload (`16 GiB`) | **0.365 s TTFT** | **42.3x faster** than `15.43 s` cold (`20.4 GB/s` H2D) |

### Quality & Stability Verification

| Check | Result |
| :--- | :--- |
| GSM8K Accuracy | **12/12** (`c=1`) & **24/24** (`c=24`) |
| 32K Needle-in-a-Haystack | **PASS** (`13,054.9 tok/s`) |
| 32K Long-Context Quality | **8/8 PASS** |
| CED Prefix-Cache Pollution | **0%** across all 5 branches (`ALL_PASS=True`) |
| CPU KV Offload Parity | `exact=True`, `exact_match=True` |
| GPU & Memory Stability | **`Xid=0`**, **`OOM=0`** |

*(For kernel-level microbenchmarks and extension architecture details, see [pora1245/hdlab-vllm-sm80](https://github.com/pora1245/hdlab-vllm-sm80#readme).)*

---

## Requirements

- **GPUs**: 4x NVIDIA GPUs with `SM >= 8.0` and ~80 GiB VRAM each (~320 GiB total VRAM; e.g., 4x CMP 170HX 80 GiB, 4x A100 80 GiB PCIe, 4x H100/H200 PCIe/SXM).
- **Host RAM**: 64 GiB minimum (`nvme` mode), 128 GiB recommended (`hybrid` / `nvme-cache`), 256+ GiB for full in-RAM Engram (`ram` mode).
- **Storage**: >= 500 GiB free on an **NVMe SSD** for the 476 GiB checkpoint. Non-`ram` Engram modes read directly from the checkpoint shards via `O_DIRECT` and direct Linux `io_uring` syscalls. The Engram extension builds without `liburing-dev`.
- **Software**: Linux host with NVIDIA driver (`>= 570`), `nvidia-container-toolkit`, Docker Engine + Docker Compose v2.

---

## Checkpoint Setup

This recipe does not distribute model weights. Download the official **DeepSeek-V4.1-Flash-1017** checkpoint ([`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), `MXFP8` linear with `ue8m0` 32x32 block scales + `MXFP4` experts) to an NVMe directory of your choice:

```bash
MODEL_DIR="$(pwd)/DeepSeek-V4.1-Flash-1017"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --local-dir "$MODEL_DIR"
```

*(Also compatible with [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).)*

Verify the checkpoint directory before starting the container:

```text
DeepSeek-V4.1-Flash-1017/
├── config.json                         # architectures: ["DeepseekV41ForCausalLM"], expert_dtype: "fp4"
├── model.safetensors.index.json
├── encoding/                           # tokenizer files
├── model-00001-of-00048.safetensors    # ~286 GiB across shards 00001..00046 (GPU weights)
├── ...
├── model-00047-of-00048.safetensors    # 95 GiB (Layer 1 Engram table)
└── model-00048-of-00048.safetensors    # 95 GiB (Layer 14 Engram table)
```

Total size on disk is **~476 GiB** across 48 safetensors files. Keep the directory mounted read-only (`:ro`) inside the container.

---

## Choosing a Preset (Engram Mode, PCIe Topology, Priority Lane)

### 1. Engram Mode (`HDLAB_ENGRAM_MODE`) — RAM, Boot Time & Throughput Tradeoffs

All five modes are bit-exact (`0 ULP` parity, GSM8K `12/12` + `24/24`). The v7 decode and prefill comparisons below were measured across all five modes on the same 4x CMP 170HX server:

| Mode | Host RAM Required | Layer 1 / Layer 14 Placement | Engram RAM (Container RSS, `kv=0`) | Warm Boot | Relative Throughput vs `ram` | Best For |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| `ram` | 256+ GiB | L1 RAM / L14 RAM (`RAM_HOST_GATHER=1`) | ~190 GiB (**204.2 GiB**) | ~563 s | Baseline (`100%`) | Dedicated 256+ GiB servers |
| `hybrid` *(default)* | 128–256 GiB | L1 RAM / L14 NVMe + 1 GiB/rank cache | ~98 GiB (~113 GiB; **128.5–131.2 GiB** w/ 16 GiB KV) | ~467 s (-96 s) | **`c=32` 1,488.2 tok/s** (matches/exceeds `ram`) | Best default: saves **~73–90 GiB RAM** with zero decode loss |
| `balanced` | 128 GiB | L1 R2-3 RAM, R0-1 NVMe / L14 NVMe + 2 GiB/rank cache | ~58 GiB (~108 GiB) | ~439 s (-124 s) | `c=32` ~93%, 32K prefill ~96% | 128 GiB hosts keeping headroom for CPU KV offload |
| `nvme-cache` | 96–128 GiB | L1 & L14 NVMe + 2 GiB/rank cache + TP4 head interleave | ~13–22 GiB (~63 GiB) | ~429 s (-134 s) | `c=32` ~90% | Low-RAM servers; head interleaving equalizes miss rates (~39.7%) |
| `nvme` | 32–64 GiB | L1 & L14 pure NVMe (`cache=0`) + TP4 head interleave | ~5.7 GiB (**20.5 GiB** post-evict) | **~355 s** (-208 s) | **`c=32` 1,325.3 tok/s** (`91%`), **32K prefill `8,111 tok/s`** (`99%`) | **64 GiB RAM servers** and fastest cold/warm boot |

### 2. PCIe Collective Mode (`HDLAB_PCIE_AR_IMPL`)

Check your GPU interconnect with `nvidia-smi topo -m`:

| Topology (`nvidia-smi topo -m`) | Setting | Notes |
| :--- | :--- | :--- |
| Auto-detect *(default)* | `auto` | Inspects `nvidia-smi topo -m` at startup (`NV*` -> `off`, 2+2 `PXB` -> `ce-int8-hier`, otherwise `ce-int8`) |
| Root-complex (`NODE` / `PHB`) or single PEX switch (`PIX`) | `ce-int8` | Flat 4-rank vectorized single-shot block-64 INT8 DMA AllReduce (`24..3072` rows, ~2x less PCIe traffic than BF16) |
| Dual PEX switches (`PXB` pairs `(0,1)` and `(2,3)`) | `ce-int8-hier` | 2-stage hierarchical INT8 AllReduce (4x less cross-RC traffic than BF16) |
| NVLink (`NV#`, e.g. SXM4/SXM5) | `off` | Disables custom PCIe AllReduce and uses NCCL over NVLink |

### 3. CPU RAM KV Cache Offloading (`HDLAB_KV_OFFLOADING_SIZE`)

DeepSeek-V4.1 uses replicated MLA (`num_kv_heads=1`), so with `patch_offload_dsv41.py` all 4 TP ranks share a single deduplicated `/dev/shm` mmap (4x capacity per GiB), skip non-offloadable `CircularBufferSpec` compressor groups cleanly, retain EAGLE sparse-retention exact-replay boundaries in `SlidingWindowManager`, and enforce chunk alignment in `OffloadingConnectorScheduler` across all prompt lengths (`pt % 128`). Adjust `HDLAB_KV_OFFLOADING_SIZE` in `.env` (or pass it on the command line to `./scripts/run.sh`) to trade host RAM for long-context prefix retention:

| `HDLAB_KV_OFFLOADING_SIZE` | Host RAM Added (`/dev/shm`) | Approx. Offloaded Capacity | Recommended Host RAM (`hybrid` Engram) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `0` | 0 GiB | GPU VRAM only (~376K–666K tok) | 64–128 GiB (`nvme` / `balanced`) | Lowest RAM footprint; no CPU reload |
| `8` | ~8.6 GiB | ~9M tokens | 128–160 GiB | Good for `balanced` / `nvme-cache` on 128 GiB hosts |
| `16` | ~17.2 GiB | ~18.5M tokens (~24x VRAM KV) | 160–256 GiB | Verified: `38.8K` (`pt=38,787`, `%128=3`) VRAM-evicted prompt reloads in **`0.300 s`** (`10.88x` vs `3.269 s` cold, `exact_match=True`); `v7` `66K` prompt reloads in **`0.365 s` TTFT** vs `15.43 s` cold (**42.3x** faster, `20.4 GB/s` H2D) |
| `32` / `64` | ~34 / ~69 GiB | ~37M / ~74M tokens | 256–512 GiB | Multi-tenant long-context chat & coding agents |
| `auto` *(default)* | Dynamic | Sized from host/cgroup RAM | Any | Computes `(min(MemAvailable, cgroup_max) - engram_est - 24 GiB)` rounded to 8 GiB steps, capped at `64 GiB` (`0` if headroom `< 16 GiB`) |

### 4. Interactive Priority-Exclusive Lane (`HDLAB_PRIORITY_EXCLUSIVE`)

Build with `ENABLE_PM_EXCLUSIVE=1` (default) to install the scheduler patch, Anthropic priority support, offload helper, and proxy from the same extension revision.

When one server handles both background batch jobs (`c=16..32`) and interactive chat requests, normal continuous batching drops interactive decode speed to per-worker batch speed (~30-50 tok/s). Enabling `HDLAB_PRIORITY_EXCLUSIVE=1` temporarily pauses lower-priority batch decoding whenever a high-priority request (`priority <= HDLAB_PRIORITY_MAX`, default `-10`) arrives, allowing interactive turns to run at near `c=1` speed (~210-400+ tok/s) and resuming background workers immediately afterward.

| Env Var | Default | Notes |
| :--- | :---: | :--- |
| `HDLAB_PRIORITY_EXCLUSIVE` | `1` | `1` enables priority-exclusive preemption (`--scheduling-policy priority`); `0` disables |
| `HDLAB_PRIORITY_PROXY` | `1` | Runs `pm_proxy.py` on `PORT` in front of internal vLLM so one API URL exposes both normal and `-priority` models; set `0` to expose vLLM directly |
| `HDLAB_PRIORITY_MODEL_SUFFIX` | `-priority` | Suffix added to `SERVED_NAME` for the priority lane (e.g., `deepseek-v4.1-flash-priority`) |
| `HDLAB_PRIORITY_UPSTREAM_PORT` | `18000` | Internal loopback port for vLLM when the proxy is enabled |
| `HDLAB_PRIORITY_MAX` | `-10` | Requests with `priority <= -10` enter the exclusive interactive lane |
| `HDLAB_PRIORITY_MAX_EXCLUSIVE_S` | `15` | After this many seconds of continuous priority work, the batch lane gets one step. Set `0` for an unlimited window. |
| `HDLAB_PRIORITY_KV_RESERVE_TOKENS` | `0` | Required on the priority-exclusive path, including when CPU KV offloading is disabled |

### 5. Causal Encoder-Decoder (CED) Prefill Mode (`HDLAB_PREFILL_CED_MODE`)

DeepSeek-V4.1-Flash shares layer 20's main KV & indexer-K cache across layers `20..39`, while each upper layer keeps only a local `128`-token sliding-window KV cache. HDLAB's scheduler-driven CED prefill (`patches/patch_prefill_layer20.py`) reduces work in the upper layers. The v8 reference measurements below use `exact` mode.

| Mode | 40-Layer Tail | Measured 32K Prefill (`4x CMP 170HX`) | Behavior |
| :--- | :---: | :---: | :--- |
| `exact` *(default)* | `2,560` tok (`20 × 128`, `+128` EAGLE pad -> `2,688`) | **`16,265 tok/s`** SYN / **`14,661 tok/s`** NAT (**~1.7–1.8x** vs `off`, `SYN_8K 13,215 tok/s`) | Preserves the full receptive field for layers `20..39`, stamps verified local/CPU-offloaded SWA hashes across async scheduling, and rolls back cache state on mid-prefix branches (0% prefix-cache pollution, 100% quality) |
| `fast` *(opt-in)* | `128` tok (`1 × 128`) | Highest long-prompt throughput (slight tail approximation) | Uses per-request sliding-window clamping and bounded rollback |
| `off` *(opt-in)* | Full prompt | `~9,009–9,160 tok/s` baseline | Runs all 40 layers on every prefill token |

### 6. Asymmetric-SM EPLB Weighting (`HDLAB_SM_EPLB`)

> **Asymmetric-SM GPUs only (e.g., CMP 170HX `128/126/110/108` SMs):** This option is only meaningful on mixed/asymmetric-SM cards where GPUs in the same TP/EP group have different SM counts. It is **off by default**, and `entrypoint.sh` automatically keeps it disabled on homogeneous GPUs (such as 4x A100 or 4x H100 where all cards share the same SM count).

On asymmetric-SM GPUs, HDLAB's `patch_sm80_kernels.py` adds SM-weighted expert packing to vLLM's default EPLB policy:

- `off` *(default)*: disables SM-weighted EPLB (`HDLAB_SM_WEIGHTED_EPLB=0`).
- `on`: enables `--enable-eplb` with HDLAB's bounded DeepSeek-V4.1 EPLB (synchronous expert swaps over `torch_gloo`, `window_size` 1000, `step_interval` 4000, fused router kept by default via `HDLAB_EPLB_KEEP_FUSED_ROUTER=1`) **only when visible GPUs have differing SM counts**; ignored on uniform-SM GPUs. Opt-in: live 4-GPU serving with `HDLAB_SM_EPLB=on` + `HDLAB_EPLB_KEEP_FUSED_ROUTER=1` passed `GSM8K 12/12` (`c=32` `1,470.3` vs `1,462.8 tok/s` default `off`, `c=1` `276.9` vs `288.1 tok/s` mean).
- `auto`: exports `HDLAB_SM_WEIGHTED_EPLB=1` on asymmetric-SM GPUs without passing `--enable-eplb`, so nothing is rebalanced.

---

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/pora1245/hdlab-dsv41f-recipe.git
cd hdlab-dsv41f-recipe
cp .env.example .env
```

Edit `.env` to match your host:

```dotenv
MODEL_DIR=<checkpoint-directory>
GPU_DEVICES=0,1,2,3
PORT=8000

# Engram, PCIe & CPU KV presets (see tables above)
HDLAB_ENGRAM_MODE=hybrid
HDLAB_PCIE_AR_IMPL=auto
HDLAB_KV_OFFLOADING_SIZE=auto # 0 (off), auto, or GiB (e.g. 8, 16, 32, 64)

# Interactive priority-exclusive lane (included in the default build)
HDLAB_PRIORITY_EXCLUSIVE=1
HDLAB_PRIORITY_PROXY=1
HDLAB_PRIORITY_MODEL_SUFFIX=-priority
HDLAB_PRIORITY_MAX=-10
HDLAB_PRIORITY_MAX_EXCLUSIVE_S=15
HDLAB_PRIORITY_KV_RESERVE_TOKENS=0

# Optional: pin to the NUMA node attached to your GPUs (check `nvidia-smi topo -m`)
# CPUSET_CPUS=<gpu-local-cpu-list>
# CPUSET_MEMS=<gpu-local-numa-node-list>
# MEM_LIMIT=<memory-limit>
```

### 2. Build the HDLAB extensions

Set `CUSTOM_BASE_IMAGE` in `.env` to a compatible vLLM image, preferably by digest. The base needs Python 3.12, the prepatched `vllm/models/deepseek_v4_1/ampere` layout, and the source anchors expected by the installers. Use a CUDA devel image for the default CUDA modules. For `BASE_STAGE=vllm-source`, provide a compatible `VLLM_REPO` and `VLLM_COMMIT` with the same prerequisites.

```bash
docker compose build
```

The build fetches the exact HDLAB extensions commit and records it in `HDLAB_EXTENSIONS_SHA`, `HDLAB_GIT_SHA`, and the OCI revision label. If the configured remote lacks the pin, set `HDLAB_REPO` to a Git mirror that contains it and is reachable from the builder. For a branch or tag override, also set `HDLAB_GIT_SHA` to its resolved full SHA. The build checks that the fetched revision matches the label.

Module 5 applies the SM80 kernel installer first, followed by paged MQA, prefill TBO when PCIe is enabled, inverse RoPE, layer-20 CED, V2 greedy argmax, and the PCIe MoE epilogue. Later installers depend on earlier patch anchors. `HDLAB_ENABLE_EPLB_PATCH=1` makes EPLB installation failures fatal. The default `auto` permits unsupported bases to skip that patch.

```bash
# Build without the priority lane
docker compose build --build-arg ENABLE_PM_EXCLUSIVE=0

# NVLink SXM nodes (skip PCIe AllReduce)
docker compose build --build-arg ENABLE_PCIE_AR=0

# Use a nearby Ubuntu mirror
docker compose build --build-arg APT_MIRROR=https://mirror.example/ubuntu
```

`CLEAN_BASE=1` removes legacy artifacts from the final filesystem. Base layers remain part of the image. Use a base cleared for redistribution before publishing the image.

### 3. Start the server

```bash
docker compose up -d
docker compose logs -f
```

Set `GPU_DEVICES` to a comma-separated list of four host GPU indices or UUIDs. Compose passes that list to the NVIDIA device reservation and `NVIDIA_VISIBLE_DEVICES`. The plain Docker launcher `./scripts/run.sh` uses `--gpus "device=…"`. CUDA enumerates the exposed devices within the container in PCI bus order.

Initial startup loads the 48 shards, repacks weights for Marlin, and captures `FULL` and `PIECEWISE` CUDA graphs (typically ~7-9 minutes on first boot; subsequent boots reuse compiled kernels from `CACHE_DIR`).

---

## Using from Another Project

### Prepare the checkpoint and build the image

Follow [Checkpoint Setup](#checkpoint-setup) to download and verify the model on local NVMe. Set `MODEL_DIR` to the real directory containing the checkpoint index and shards. For a direct Docker bind mount, use `-v /path/to/DeepSeek-V4.1-Flash-1017:/models/model:ro`. A wrapper directory with relative symlinks into an external depot leaves the shard targets outside the mount, so safetensors shard resolution fails inside the container. If the checkpoint directory itself is a symlink, resolve it with `realpath` before mounting.

From the recipe checkout, follow [Quick Start](#quick-start) to copy `.env.example` to `.env`. Add or update these entries and replace `<base-image>` with a vLLM base image that supports DeepSeek-V4.1.

```dotenv
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017
BASE_STAGE=custom-base
CUSTOM_BASE_IMAGE=<base-image>
IMAGE=hdlab-dsv41f:v8.2
```

```bash
docker compose build
docker compose up -d
```

Set `IMAGE=hdlab-dsv41f:v8.2` before building and launching to use a versioned tag. Both launchers default to `hdlab-dsv41f:latest`. Set `ENABLE_PM_EXCLUSIVE=0` in `.env` to build without the priority lane.

To start the built image with plain Docker, use the following in place of `docker compose up -d`. The launcher loads the recipe's `.env`, and the command-line environment takes precedence.

```bash
MODEL_DIR="$(realpath /path/to/DeepSeek-V4.1-Flash-1017)" \
  IMAGE=hdlab-dsv41f:v8.2 ./scripts/run.sh
```

### Hardware and Core Defaults

Use four SM80 or newer NVIDIA GPUs with 80 GiB VRAM each. See [Requirements](#requirements) for host RAM, storage, and software.

| Setting | Default |
| --- | --- |
| `HDLAB_ENGRAM_MODE` | `hybrid` |
| `HDLAB_PCIE_AR_IMPL` | `auto` |
| `HDLAB_KV_OFFLOADING_SIZE` | `auto` (`16` GiB is a fixed-size option) |
| `HDLAB_PREFILL_CED_MODE` | `exact` |
| `HDLAB_ADAPTIVE_VERIFICATION` | `true` |
| `SPEC_TOKENS` | `5` |
| `HDLAB_SM80_MID_M_MOE` | `1` (`M=48..192`) |
| `HDLAB_PAGED_MQA_CUDA` | `1` |
| `HDLAB_MLA_DECODE_FUSE_INV_ROPE` | `1` |
| `HDLAB_MHC_MIX_SK_FUSED` | `1` |
| `HDLAB_MHC_SMALL_M` | `1` |
| `HDLAB_ROUTER_TOPK_ONLY` | `1` |
| `HDLAB_MXFP8_ASYM_WAVE` | `0` |
| `HDLAB_SM_EPLB` | `off` |
| `HDLAB_PRIORITY_EXCLUSIVE` | `1` |
| `HDLAB_PRIORITY_PROXY` | `1` |
| `MAX_NUM_BATCHED_TOKENS` | `3072` |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | `128` (entrypoint default) |
| `KV_CACHE_MEMORY` | `1200000000` bytes |

**Required for 80 GiB GPUs:** Keep `MAX_NUM_BATCHED_TOKENS=3072`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, and `KV_CACHE_MEMORY=1200000000`. The combination of a `4096` batched-token limit and a `192` MB sparse-indexer logits cap causes CUDA OOM on this configuration.

### Call the API

Use `deepseek-v4.1-flash` for normal requests and `deepseek-v4.1-flash-priority` for interactive requests on a build with the priority proxy enabled. Both examples call each model.

```bash
for model in deepseek-v4.1-flash deepseek-v4.1-flash-priority; do
  curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    --data @- <<JSON
{
  "model": "$model",
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "max_tokens": 64
}
JSON
  printf '\n'
done
```

```python
import json
from urllib.request import Request, urlopen

url = "http://127.0.0.1:8000/v1/chat/completions"
for model in ("deepseek-v4.1-flash", "deepseek-v4.1-flash-priority"):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is 17 times 23?"}],
        "max_tokens": 64,
    }
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        print(model, json.load(response)["choices"][0]["message"]["content"])
```

The priority-enabled build also propagates request priority through the Anthropic-compatible `/v1/messages` endpoint. Direct requests can use the `X-Vllm-Priority` header or the JSON `priority` field.

### Stop the server and diagnose common errors

- **Shutdown.** Run `docker compose down -t 30` from the recipe checkout. The service also sets `stop_grace_period: 30s`. With plain Docker, `./scripts/run.sh stop` confirms the container has exited before removing it and waits up to 120 seconds for each assigned GPU to reach at most 100 MiB in use. Pinned Engram host memory can take roughly 25–35 seconds to release. `./scripts/run.sh restart` checks the cache directory and image before stopping the old container.
- **`io_uring` permission errors.** Compose and `run.sh` provide the required seccomp setting for non-`ram` Engram modes. With a custom seccomp profile, allow `io_uring_setup`, `io_uring_enter`, and `io_uring_register`.
- **Missing safetensors shards.** Check that `MODEL_DIR` points to the real checkpoint and that each shard referenced by the index resolves inside the read-only mount.
- **NUMA slowdown.** Use `nvidia-smi topo -m` to identify the GPU-local NUMA node. Set `CPUSET_CPUS` and `CPUSET_MEMS` in `.env` and launch with `run.sh` to apply both pinning settings.
- **CUDA OOM.** Verify the three required 80 GiB settings above. For long-prefill failures, see [Troubleshooting](#troubleshooting).

---

## Using the Priority-Exclusive Lane

With `HDLAB_PRIORITY_EXCLUSIVE=1` and `HDLAB_PRIORITY_PROXY=1` (the defaults), you only need a **single OpenAI-compatible API endpoint** (`$SERVER_URL/v1`). The built-in proxy (`tools/pm_proxy.py` in `model` mode) exposes two model names from that endpoint:

- **`deepseek-v4.1-flash`** — normal batch lane. Requests run with standard continuous batching alongside other background jobs.
- **`deepseek-v4.1-flash-priority`** — exclusive interactive lane. The proxy strips `-priority` and injects `"priority": -10` before forwarding to vLLM, temporarily pausing background batch workers so the interactive turn decodes at near `c=1` speed (~210-400+ tok/s).

### Check exposed models

Set `SERVER_URL` to your server origin, including its port.

```bash
curl -s "$SERVER_URL/v1/models" | jq '.data[].id'
# "deepseek-v4.1-flash"
# "deepseek-v4.1-flash-priority"
```

### Route requests by model name

```bash
# Normal / background batch request
curl -s "$SERVER_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "Summarize this log batch..."}]
  }'

# Interactive priority-exclusive request (preempts active batch workers)
curl -s "$SERVER_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-priority",
    "messages": [{"role": "user", "content": "Explain why this test failed."}]
  }'
```

### Standard OpenAI UIs (Open WebUI, Cursor, Continue, Cline)

Configure **one** OpenAI base URL (`$SERVER_URL/v1`). Both `deepseek-v4.1-flash` and `deepseek-v4.1-flash-priority` appear in the client's model dropdown — pick `-priority` for interactive chat and the base name for batch/agent workers.

- **Direct priority without proxy**: set `HDLAB_PRIORITY_PROXY=0` and pass `"priority": -10` directly in your request JSON body.
- **Dedicated interactive port (legacy)**: run `PM_PROXY_MODE=port` via `tools/pm_proxy.py` if you prefer separating lanes by port instead of model name.

---

## Verification

### 1. Health & smoke test

The wrapper runs the image's bundled `tests/verify_all.sh` against the server. It checks `/health`, a deterministic completion, the installed libraries, and the kernel `NVRM: Xid` log. Unreadable logs are marked SKIPPED. Set `GSM8K_FILE` to test GSM8K at `c=1` and `c=24`. Optional GPU checks use the server container's image unless you set `IMAGE` explicitly.

```bash
URL="$SERVER_URL" ./scripts/verify.sh
GSM8K_FILE=/path/to/gsm8k.jsonl STRICT=1 ./scripts/verify.sh
```

Or check manually with `curl`:

```bash
curl -sf "$SERVER_URL/health" && echo "OK"

curl -s "$SERVER_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 32
  }'
```

### 2. Verify 4-GPU PCIe collectives (0-bit cross-rank divergence)

Stop the server first (`docker compose stop`) so the test has the four GPUs to itself. The test checks cross-rank bit equality, CUDA-graph replay and accuracy against an FP32 reference for `24..256` rows (and `3072` rows eagerly for `ce-int8`), plus the opt-in butterfly when the build has it. `--help` lists options such as `--rows`. To run this check through the wrapper against the stopped container's image, use `CHECK_SERVER=0 RUN_PCIE_TEST=1 ./scripts/verify.sh`.

```bash
docker compose stop
docker compose run --rm --entrypoint torchrun hdlab-dsv41f \
  --nproc_per_node=4 --standalone /opt/hdlab/tests/test_pcie_hier.py
docker compose start
```

### 3. Check GPU health

```bash
sudo dmesg | grep -i "NVRM: Xid" | wc -l   # Expected: 0
```

---

## Optional v8.2 Runtime Switches

| Setting | Default | Effect |
| :--- | :---: | :--- |
| `HDLAB_SM80_MID_M_BM32` | `0` | Opt-in 32-row dense tiles for hot MXFP4 experts |
| `HDLAB_MXFP8_SMALL_SM_M128` | `1` | Enables the measured `M=97..128` bucket and DSpark schedule on 108/110-SM ranks |
| `HDLAB_MXFP8_SMALL_SM_TUNE` | `1` | Enables additional small-SM plans when `HDLAB_MXFP8_SMALL_SM_M128=1` |
| `HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS` | `0` | Opt-in two-hop PCIe butterfly for up to eight rows |
| `HDLAB_PCIE_AR_BUTTERFLY_GRID` | `16x64` | Launch grid for the butterfly |
| `HDLAB_ADAPTIVE_FASTPATH` | `1` | Uses CPU-known adaptive verification offsets and the uniform indexer fast path |
| `HDLAB_EPLB_KEEP_FUSED_ROUTER` | `1` | Keeps the fused router when bounded EPLB is enabled with `HDLAB_SM_EPLB=on` |

*(For kernel-level microbenchmarks and hardware coverage notes, see [pora1245/hdlab-vllm-sm80](https://github.com/pora1245/hdlab-vllm-sm80#readme).)*

### Verified v8.2 Serving & Runtime Switch Results (4× CMP 170HX)

Measured on `hdlab-dsv41f:v8` (`4× CMP 170HX` with `[128, 110, 108, 126]` SMs, `NODE` topology, `HDLAB_PRIORITY_EXCLUSIVE=1`, `HDLAB_PRIORITY_PROXY=1`; note `max_num_seqs=32` reserves 1 priority slot so `worker_slots=31`):

- **Default v8.2 full suite (`v6_hybrid_bench.py`)**: `GSM8K c=1` **`12/12`**, `c=24` **`24/24`**, `32K_NEEDLE` **`13,147.0 tok/s`** (`PASS=True`), `SYN_8K r2` **`13,138.6 tok/s`**, `SYN_32K r2` **`16,107.7 tok/s`**, `NAT_32K` **`12,275.0 tok/s`** cold / **`14,694.9 tok/s`** warm; Decode `NONKR_AVG` `c=1` **`269.8`**, `c=8` **`724.4`**, `c=16` **`1,139.0`** (`CODING 1,278.6`), `c=32` **`1,407.2 tok/s`** (`worker_slots=31`), `KR_MIXED c=32` **`1,350.5 tok/s`**.
- **Prefix-cache & CPU RAM KV offload verification (`16 GiB`, `HDLAB_PREFILL_CED_MODE=exact`)**: Short repeats (`608`/`1024` tok) and cliff sweep (`pt=256..290` across `pt % 128 in 0..34`) hit consistently across OpenAI (`/v1/completions`, `/v1/chat/completions`) and Anthropic (`/v1/messages`, `cache_read_input_tokens=256`). On `38.8K` `DOC_A` (`pt=38,787`, `pt % 128 = 3`): cold **`3.269 s`** (`11,864.8 tok/s`) → GPU hit **`0.296 s`** (`cached=38,656`, **`11.05x`**, `exact=True`) → after `13×34K` (~442K token) eviction flood, CPU RAM offload reload in **`0.300 s`** (`129,117.6 tok/s`, `cached=38,656`, **`10.88x`**, `exact_match=True`, `293.1 MB` H2D in `15.3 ms`) → post-reload GPU hit **`0.243 s`** (`cached=38,656`, **`13.44x`**, `exact=True`). Mid-prefix `20K` branch (`pt=20,067`) passed with `0%` SWA pollution and `GSM8K c=1` passed **`12/12`**.
- **Live priority lane (`test_priority_live.py` → `PRIORITY_LANE_LIVE_PASS`)**: Solo OpenAI `-priority` `0.096–0.097 s`, solo Anthropic `/v1/messages` (`priority=-10`) `0.136–0.174 s`; under `c=16` saturation: OpenAI `-priority` `HTTP 200` (`0.120–1.322 s`), Anthropic (`X-Vllm-Priority=-10`) `0.373–0.388 s` at **`249.7–254.8 tok/s`**, `16/16` background completed.

| Switch / Test | Configuration | Measured Result | Default Decision |
| :--- | :--- | :--- | :---: |
| `HDLAB_ADAPTIVE_FASTPATH` | `1` *(default)* vs `0` (`short_gate_v81`, 3 repeats) | `=1`: `c=1` **`288.1`** mean (**`292.9`** median), `c=32` **`1,462.8 tok/s`** vs `=0`: `283.4` / `282.8`, `1,420.7 tok/s` (**`+10.1` `c=1` median / `+3.0%` `c=32`**) | Keep **`1`** |
| `HDLAB_SM80_MID_M_BM32` | `1` vs `0` *(default)* | 108-SM kernel: `1.095×` geomean, **`1.466×–1.493×`** `six_hot`; live `=1`: `GSM8K 12/12`, `c=1` `275.6` / `272.9`, `c=32` `1,418.7` vs `=0` **`1,462.8 tok/s`** | Keep **`0`** *(opt-in)* |
| `HDLAB_SM_EPLB` + `HDLAB_EPLB_KEEP_FUSED_ROUTER` | `on` + `1` vs `off` *(default)* | `logical-id (fused router kept)` (`40` layers, `0.26 s`); `GSM8K 12/12`, `c=1` `276.9` / `279.8`, `c=32` **`1,470.3`** vs `1,462.8 tok/s` (`+0.5%`) | Keep **`off`** *(opt-in)* |
| `HDLAB_MXFP8_SMALL_SM_M128` + `_TUNE` | `bench_t2_mxfp8_m128.py` (108-SM / 128-SM) | 108-SM `all full RESULT: PASS` (`227/227`, `86/86` parity, `-288.2 µs` `M=16`, **`-970.3 µs` `M=112`**); 128-SM `fallback full RESULT: PASS` (`0` changed plans) | Keep **`1`** |
| `HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS` + `T9` | `test_pcie_hier.py` & `bench_t3_butterfly.py` | `test_pcie_hier.py`: **`ALL PASS: 21 cases`** (`M=1..8` `exact=True`); `bench_t3_butterfly`: `39.6–54.2 µs` vs `10.3–12.5 µs` FlashInfer `TRUE_RING` (`+263.6% to +341.1%`) | Keep **`0`** |

All GPU runs recorded **`0` new kernel `NVRM: Xid` events** (`XID_COUNT=0` across all verification runs) and **`0` OOMs** (`--runtime=nvidia` with `NVIDIA_VISIBLE_DEVICES=1,2,3,4` and UUIDs verified to isolate strictly the 4 compute GPUs).

---

## Troubleshooting

- **`io_uring_setup: Operation not permitted (EPERM)`**: Non-`ram` Engram modes require `io_uring`. `compose.yml` sets `security_opt: ["seccomp:unconfined"]` automatically; if using a hardened seccomp profile, allow `io_uring_setup`, `io_uring_enter`, and `io_uring_register`.
- **High host RAM usage right after startup**: Linux keeps recently read safetensors shards in the OS page cache. Run the bundled `drop-model-pagecache` helper against the mounted model directory inside the container (or wait for the launcher's automatic post-health eviction) to reclaim page cache without touching pinned Engram memory.
- **Multi-socket NUMA slowdown**: Check `nvidia-smi topo -m` and set `CPUSET_CPUS` and `CPUSET_MEMS` in `.env` to the NUMA node directly attached to your 4 GPUs.
- **CUDA OOM on long prefill (32K-131K)**: Keep `DSV41_PREFILL_CHUNK_REQS=1`, `DSV41_INDEXER_BUF_MULT=6`, and `KV_CACHE_MEMORY=1200000000` (defaults in `compose.yml`, ~376K GPU KV tokens with adaptive verification enabled).

---

## Related Repository & License

- Core extensions & patches: [pora1245/hdlab-vllm-sm80](https://github.com/pora1245/hdlab-vllm-sm80) (`main` for base extensions; `feat/priority-exclusive` for the interactive priority lane included by default here)
- License: **Apache License 2.0** (all runtime extensions and patches are Apache-2.0 / MIT; zero AGPL/GPL quantization dependencies).
