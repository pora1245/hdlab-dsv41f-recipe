# hdlab-dsv41f-recipe

From-source Docker recipe for serving **DeepSeek-V4.1-Flash** (`MXFP8` linear + `MXFP4` MoE + `Engram`) on 4x PCIe SM80+ GPUs using [HDLAB vLLM extensions](https://github.com/pora1245/hdlab-vllm-sm80).

Everything in this recipe is built from official public base images and readable source/patches — no prebuilt third-party container images or closed binaries are used. By default, this recipe builds against the [`feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive) branch of `hdlab-vllm-sm80` so the interactive priority-exclusive lane is available via `.env` without rebuilding (pass `--build-arg HDLAB_EXTENSIONS_REF=main` if you prefer a build without the priority scheduler patch).

---

## Requirements

- **GPUs**: 4x NVIDIA GPUs with `SM >= 8.0` and ~80 GiB VRAM each (~320 GiB total VRAM; e.g., 4x CMP 170HX 80 GiB, 4x A100 80 GiB PCIe, 4x H100/H200 PCIe/SXM).
- **Host RAM**: 64 GiB minimum (`nvme` mode), 128 GiB recommended (`hybrid` / `nvme-cache`), 256+ GiB for full in-RAM Engram (`ram` mode).
- **Storage**: >= 500 GiB free on an **NVMe SSD** for the 476 GiB checkpoint. Non-`ram` Engram modes read directly from the checkpoint shards via `O_DIRECT` + `io_uring`, so local NVMe is strongly recommended over SATA or network storage.
- **Software**: Linux host with NVIDIA driver (`>= 570`), `nvidia-container-toolkit`, Docker Engine + Docker Compose v2.

---

## Checkpoint Setup

This recipe does not distribute model weights. Download the official **DeepSeek-V4.1-Flash-1017** checkpoint ([`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), `MXFP8` linear with `ue8m0` 32x32 block scales + `MXFP4` experts) to an NVMe directory of your choice:

```bash
MODEL_DIR="$(pwd)/DeepSeek-V4.1-Flash-1017"
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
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

DeepSeek-V4.1 uses replicated MLA (`num_kv_heads=1`), so with `patch_offload_dsv41.py` all 4 TP ranks share a single deduplicated `/dev/shm` mmap (4x capacity per GiB) while skipping non-offloadable `CircularBufferSpec` compressor groups cleanly. Adjust `HDLAB_KV_OFFLOADING_SIZE` in `.env` (or pass it on the command line to `./scripts/run.sh`) to trade host RAM for long-context prefix retention:

| `HDLAB_KV_OFFLOADING_SIZE` | Host RAM Added (`/dev/shm`) | Approx. Offloaded Capacity | Recommended Host RAM (`hybrid` Engram) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `0` | 0 GiB | GPU VRAM only (~376K–666K tok) | 64–128 GiB (`nvme` / `balanced`) | Lowest RAM footprint; no CPU reload |
| `8` | ~8.6 GiB | ~9M tokens | 128–160 GiB | Good for `balanced` / `nvme-cache` on 128 GiB hosts |
| `16` *(default)* | ~17.2 GiB | ~18.5M tokens (~24x VRAM KV) | 160–256 GiB | Verified: 66K VRAM-evicted prompt reloads in **`0.365 s` TTFT** vs `15.43 s` cold (**42.3x** faster, `20.4 GB/s` H2D) |
| `32` / `64` | ~34 / ~69 GiB | ~37M / ~74M tokens | 256–512 GiB | Multi-tenant long-context chat & coding agents |
| `auto` | Dynamic | Sized from host/cgroup RAM | Any | Computes `(min(MemAvailable, cgroup_max) - engram_est - 24 GiB)` rounded to 8 GiB steps, capped at `64 GiB` (`0` if headroom `< 16 GiB`) |

### 4. Interactive Priority-Exclusive Lane (`HDLAB_PRIORITY_EXCLUSIVE`)

Included in this recipe by default via [`hdlab-vllm-sm80@feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive).

When one server handles both background batch jobs (`c=16..32`) and interactive chat requests, normal continuous batching drops interactive decode speed to per-worker batch speed (~30-50 tok/s). Enabling `HDLAB_PRIORITY_EXCLUSIVE=1` temporarily pauses lower-priority batch decoding whenever a high-priority request (`priority <= HDLAB_PRIORITY_MAX`, default `-10`) arrives, allowing interactive turns to run at near `c=1` speed (~210-400+ tok/s) and resuming background workers immediately afterward.

| Env Var | Default | Notes |
| :--- | :---: | :--- |
| `HDLAB_PRIORITY_EXCLUSIVE` | `1` | `1` enables priority-exclusive preemption (`--scheduling-policy priority`); `0` disables |
| `HDLAB_PRIORITY_PROXY` | `1` | Runs `pm_proxy.py` on `PORT` in front of internal vLLM so one API URL exposes both normal and `-priority` models; set `0` to expose vLLM directly |
| `HDLAB_PRIORITY_MODEL_SUFFIX` | `-priority` | Suffix added to `SERVED_NAME` for the priority lane (e.g., `deepseek-v4.1-flash-priority`) |
| `HDLAB_PRIORITY_MAX` | `-10` | Requests with `priority <= -10` enter the exclusive interactive lane |
| `HDLAB_PRIORITY_MAX_EXCLUSIVE_S` | `15` | Max seconds an interactive turn can hold exclusive access before yielding (prevents batch starvation; `0` = no limit) |
| `HDLAB_PRIORITY_KV_RESERVE_TOKENS` | `0` | Leave `0` when CPU RAM KV offloading is enabled (evicted 32K/66K context reloads in `0.179–0.365 s` E2E TTFT); set `65536` or `131072` only when running with `HDLAB_KV_OFFLOADING_SIZE=0` |

### 5. Causal Encoder-Decoder (CED) Prefill Mode (`HDLAB_PREFILL_CED_MODE`)

DeepSeek-V4.1-Flash shares layer 20's main KV & indexer-K cache across layers `20..39`, while each upper layer keeps only a local `128`-token sliding-window KV cache. HDLAB's scheduler-driven CED prefill (`patches/patch_prefill_layer20.py`) reduces work in the upper layers. The v8 reference measurements below use `exact` mode.

| Mode | 40-Layer Tail | Behavior |
| :--- | :---: | :--- |
| `exact` *(default)* | `2,560` tok (`20 × 128`) | Preserves the full receptive field for layers `20..39` and rolls back cache state on mid-prefix branches |
| `fast` *(opt-in)* | `128` tok (`1 × 128`) | Uses per-request sliding-window clamping and bounded rollback |
| `off` *(opt-in)* | Full prompt | Runs all 40 layers on every prefill token |

### 6. Asymmetric-SM EPLB Weighting (`HDLAB_SM_EPLB`)

On asymmetric-SM GPUs (such as CMP 170HX `128/126/110/108` SMs), HDLAB's `patch_sm80_kernels.py` adds SM-weighted expert packing to vLLM's default EPLB policy:

- `auto` *(default)*: exports `HDLAB_SM_WEIGHTED_EPLB=1` without forcing `--enable-eplb` (safe on upstream `DeepSeek-V4.1-Flash`, which does not yet register vLLM's `SupportsEplb` / `expert_load_view`).
- `on`: enables `HDLAB_SM_WEIGHTED_EPLB=1` and passes `--enable-eplb` with `"use_async":false` and `"communicator":"torch_gloo"` (avoids PCIe NIXL/UCX hangs on models implementing `SupportsEplb`).
- `off`: disables SM-weighted EPLB (`HDLAB_SM_WEIGHTED_EPLB=0`).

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
HDLAB_KV_OFFLOADING_SIZE=16   # 0 (off), auto, or GiB (e.g. 8, 16, 32, 64)

# Interactive priority-exclusive lane (built in by default from feat/priority-exclusive)
HDLAB_PRIORITY_EXCLUSIVE=1
HDLAB_PRIORITY_PROXY=1
HDLAB_PRIORITY_MODEL_SUFFIX=-priority
HDLAB_PRIORITY_MAX=-10
HDLAB_PRIORITY_MAX_EXCLUSIVE_S=15
HDLAB_PRIORITY_KV_RESERVE_TOKENS=0

# Optional: pin to the NUMA node attached to your GPUs (check `nvidia-smi topo -m`)
# CPUSET_CPUS=0-23,48-71
# CPUSET_MEMS=0
# MEM_LIMIT=235g
```

### 2. Build from source

```bash
docker compose build
```

The `Dockerfile` starts from an official NVIDIA CUDA / upstream vLLM base, pulls [HDLAB extensions](https://github.com/pora1245/hdlab-vllm-sm80) (`HDLAB_EXTENSIONS_REF=feat/priority-exclusive` by default), applies the plain-text Apache-2.0 SM80 patches, and compiles `libpcie_ar.so`, `libengram_nvme.so`, `libsm80_kernels.so`, and `drop-model-pagecache` from source.

To reproduce the final verified v8 build, select an `HDLAB_EXTENSIONS_REF` that includes Fix #3 (piecewise-graph-safe decode inverse RoPE fusion) and Fix #7 (split-token small-M mHC chain). The recipe defaults to `HDLAB_MLA_DECODE_FUSE_INV_ROPE=1` and `HDLAB_MHC_SMALL_M=1`. The Dockerfile applies the paged MQA and MLA decode inverse RoPE patches when the selected ref provides them.

Optional build overrides:

```bash
# Build without the priority-exclusive scheduler patch (clean main branch)
docker compose build --build-arg HDLAB_EXTENSIONS_REF=main

# NVLink SXM nodes (skip PCIe AllReduce)
docker compose build --build-arg ENABLE_PCIE_AR=0
```

### 3. Start the server

```bash
docker compose up -d
docker compose logs -f
```

*(Prefer plain Docker without Compose? Use `./scripts/run.sh` with the same environment variables.)*

Initial startup loads the 48 shards, repacks weights for Marlin, and captures `FULL` and `PIECEWISE` CUDA graphs (typically ~7-9 minutes on first boot; subsequent boots reuse compiled kernels from `CACHE_DIR`).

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

Run the bundled smoke-test script (checks `/health`, deterministic completion, and kernel `NVRM: Xid` count):

```bash
URL="$SERVER_URL" ./scripts/verify.sh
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

```bash
docker compose run --rm --entrypoint torchrun hdlab-dsv41f \
  --nproc_per_node=4 --standalone /opt/hdlab/tests/test_pcie_hier.py
```

### 3. Check GPU health

```bash
sudo dmesg | grep -i "NVRM: Xid" | wc -l   # Expected: 0
```

---

## Verified HDLAB v8 Benchmarks

The final v8 full-suite run used four SM80 GPUs (80 GiB each, PCIe Gen4 x16, `NODE` topology) with TP4+EP4, DSpark 5-token adaptive verification, and exact CED prefill. The non-Korean decode average covers `CODING`, `MATH_JSON`, and `EN_PROSE`.

| Decode workload | Throughput |
| :--- | ---: |
| `c=32` non-Korean average | **1,627.8 tok/s** |
| `c=32` `CODING` | 1,757.5 tok/s |
| `c=32` `MATH_JSON` | 1,723.7 tok/s |
| `c=32` `EN_PROSE` | 1,402.2 tok/s |
| `c=32` `KR_MIXED` | 1,467.4 tok/s |
| `c=16` non-Korean average | 1,134.0 tok/s |
| `c=8` non-Korean average | 739.6 tok/s |
| `c=1` non-Korean average | 271.2 tok/s |

At `c=1` with `K=5` speculative tokens, adaptive verification uses the `M=6` CUDA Graph capture bucket and runs at a steady 13.16 ms/step.

| Prefill workload (exact CED) | Throughput |
| :--- | ---: |
| `SYN_8K` | 13,215.4 tok/s |
| `SYN_32K` | 16,264.5 tok/s |
| `NAT_32K` | 14,660.8 tok/s |

| Quality and safety check | Result |
| :--- | :--- |
| GSM8K | **12/12** at `c=1` and **24/24** at `c=24` |
| 32K Needle | **PASS** at 13,054.9 tok/s |
| 32K Quality | **8/8 PASS** |
| CED prefix-cache pollution | **0%** across all five branches |
| CPU KV offload | `exact=True`, `exact_match=True` |
| GPU stability | `Xid=0`, `OOM=0` |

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
