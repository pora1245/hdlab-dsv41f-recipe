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

This recipe does not distribute model weights. Download the official **DeepSeek-V4.1-Flash-1017** checkpoint ([`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), `MXFP8` linear with `ue8m0` 32x32 block scales + `MXFP4` experts) to a local NVMe directory, for example `/data/models/DeepSeek-V4.1-Flash-1017`:

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --local-dir /data/models/DeepSeek-V4.1-Flash-1017
```

*(Also compatible with [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).)*

Verify the checkpoint directory before starting the container:

```text
/data/models/DeepSeek-V4.1-Flash-1017/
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

All five modes are bit-exact (`0 ULP` parity, GSM8K `12/12` + `24/24`). Relative decode/prefill impacts below were measured across all five modes on the same 4x CMP 170HX server:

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

DeepSeek-V4.1-Flash shares layer 20's main KV & indexer-K cache across layers `20..39`, while each upper layer keeps only a local `128`-token sliding-window KV cache. HDLAB's scheduler-driven CED prefill (`patches/patch_prefill_layer20.py`) accelerates long prefills to **15,000–16,200+ tok/s** with **zero prefix-cache or CPU KV offload pollution**:

| Mode | 40-Layer Tail | 32K Prefill (`hybrid`, `16 GiB KV`) | Prefix Cache & CPU KV Safety | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `exact` *(default)* | `2,560` tok (`20 × 128`) | **16,155.7 tok/s** (`SYN_32K`) / **14,793.2 tok/s** (`NAT_32K`) | **0% pollution** (`0` replay on multi-turn; exact rollback on mid-prefix branch) | Mathematically exact receptive field for layers `20..39` (`\|Δlp0\| <= 1.7e-5` vs `off`) |
| `fast` *(opt-in)* | `128` tok (`1 × 128`) | **16,285.6 tok/s** (`33.6K`) / **16,242.7 tok/s** (`47K`) | **0% pollution** (per-request SWA clamping + bounded rollback) | Maximum prefill speed for long-context workloads |
| `off` *(opt-in)* | Full prompt | **9,008.7 tok/s** (`SYN_32K`) / **8,279.3 tok/s** (`NAT_32K`) | Standard 40-layer prefill | Upstream behavior on every prefill token |

### 6. Asymmetric-SM EPLB Weighting (`HDLAB_SM_EPLB`)

On asymmetric-SM GPUs (such as CMP 170HX `128/126/110/108` SMs), HDLAB's `patch_sm80_kernels.py` adds SM-weighted expert packing to vLLM's default EPLB policy:

- `auto` *(default)*: exports `HDLAB_SM_WEIGHTED_EPLB=1` without forcing `--enable-eplb` (safe on upstream `DeepSeek-V4.1-Flash`, which does not yet register vLLM's `SupportsEplb` / `expert_load_view`).
- `on`: enables `HDLAB_SM_WEIGHTED_EPLB=1` and passes `--enable-eplb` with `"communicator":"torch_gloo"` (avoids PCIe NIXL/UCX hangs on models implementing `SupportsEplb`).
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
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017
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

With `HDLAB_PRIORITY_EXCLUSIVE=1` and `HDLAB_PRIORITY_PROXY=1` (the defaults), you only need a **single OpenAI-compatible API endpoint** (`http://<host>:8000/v1`). The built-in proxy (`tools/pm_proxy.py` in `model` mode) exposes two model names from that endpoint:

- **`deepseek-v4.1-flash`** — normal batch lane. Requests run with standard continuous batching alongside other background jobs.
- **`deepseek-v4.1-flash-priority`** — exclusive interactive lane. The proxy strips `-priority` and injects `"priority": -10` before forwarding to vLLM, temporarily pausing background batch workers so the interactive turn decodes at near `c=1` speed (~210-400+ tok/s).

### Check exposed models

```bash
curl -s http://127.0.0.1:8000/v1/models | jq '.data[].id'
# "deepseek-v4.1-flash"
# "deepseek-v4.1-flash-priority"
```

### Route requests by model name

```bash
# Normal / background batch request
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "Summarize this log batch..."}]
  }'

# Interactive priority-exclusive request (preempts active batch workers)
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-priority",
    "messages": [{"role": "user", "content": "Explain why this test failed."}]
  }'
```

### Standard OpenAI UIs (Open WebUI, Cursor, Continue, Cline)

Configure **one** OpenAI base URL (`http://<host>:8000/v1`). Both `deepseek-v4.1-flash` and `deepseek-v4.1-flash-priority` appear in the client's model dropdown — pick `-priority` for interactive chat and the base name for batch/agent workers.

- **Direct priority without proxy**: set `HDLAB_PRIORITY_PROXY=0` and pass `"priority": -10` directly in your request JSON body.
- **Dedicated interactive port (legacy)**: run `PM_PROXY_MODE=port` via `tools/pm_proxy.py` if you prefer separating lanes by port instead of model name.

---

## Verification

### 1. Health & smoke test

Run the bundled smoke-test script (checks `/health`, deterministic completion, and kernel `NVRM: Xid` count):

```bash
URL=http://127.0.0.1:8000 ./scripts/verify.sh
```

Or check manually with `curl`:

```bash
curl -sf http://127.0.0.1:8000/health && echo "OK"

curl -s http://127.0.0.1:8000/v1/chat/completions \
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

## Reference Measurements

Measured on **4x NVIDIA CMP 170HX (SM80, 80 GiB, asymmetric `128/126/110/108` SMs, PCIe Gen4 x16, single-NUMA `NODE`)**, TP4+EP4, `HDLAB_PCIE_AR_IMPL=auto` (`ce-int8` 1-round `M<=64` + 2-round `3072`-row vectorized block-64 INT8 with 2-bank FIFO ping-pong + fused `q8_begin`/`q8_sync`/`q8_mHC` + `HDLAB_MOE_Q8_EPILOGUE_FUSE=1`, `HDLAB_PCIE_CE_FANOUT=0`, `rows=24..3072`), `HDLAB_PREFILL_TBO=1`, `HDLAB_PREFILL_CAUSAL_EDGE4=1`, `HDLAB_PREFILL_PRUNE_LAYER=0` (100% exact 40-layer prefill), `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, `HDLAB_V2_GREEDY_ARGMAX=1`, `VLLM_MARLIN_USE_ATOMIC_ADD=1`, `HDLAB_ADAPTIVE_VERIFICATION=true`, HDLAB Apache-2.0 SM80 custom CUDA kernels (`libsm80_kernels.so`) + `io_uring` `READ_FIXED`/`FIXED_FILE` cross-chunk Engram prefetch:

Primary decode throughput is measured via exact `usage.completion_tokens` on **3 uniform non-Korean categories** (English technical prose, Coding/algorithms, and Math/structured JSON); Korean-included mixed multilingual throughput is listed separately below.

| Metric | **HDLAB v7 (`hybrid`, `16 GiB KV`)** | **HDLAB v7 (`ram`, `kv=0`)** | **HDLAB v7 (`nvme`, `kv=0`)** | Notes |
| :--- | :---: | :---: | :---: | :--- |
| GSM8K `c=1` / `c=24` & 37K Needle | **12/12 & 24/24** + PASS (`8,223 tok/s`) | 4/4 sanity PASS | 4/4 sanity PASS | Greedy, `Xid=0`, `0` OOM retries |
| Decode `c=1` *(non-Korean 3-cat avg)* | **229.2–244.6 tok/s** | **194.3 tok/s** | **199.7 tok/s** | `hybrid`: Math/JSON `306.6`, Coding `282.5`, EN Prose `153.6` |
| Decode `c=8` *(non-Korean 3-cat avg)* | **701.3–733.2 tok/s** | **656.8 tok/s** | — | `hybrid`: Coding `748.6–769.3`, Math/JSON `750.0–788.6` |
| Decode `c=16` *(non-Korean 3-cat avg)* | **1,068.6–1,088.7 tok/s** | **971.2 tok/s** | — | `hybrid`: mean `66.8–68.0 tok/s/worker` (Math/JSON `1,152–1,168`, Coding `1,145–1,182`) |
| Decode `c=32` *(non-Korean 3-cat avg)* | **1,492.1 tok/s** | **1,456.5 tok/s** | **1,325.3 tok/s** | `hybrid`: mean `46.6 tok/s/worker` (**Coding `1,597.4`**, **Math/JSON `1,561.9`**, **EN Prose `1,317.1`**) |
| Decode `c=32` *(Korean-included mixed)* | **1,363.4–1,390.4 tok/s** | **1,316.4 tok/s** | **1,213.9 tok/s** | Separate multilingual reference (`42.6–43.5 tok/s/worker`) |
| Prefill 8K *(synthetic, ~8.4K tok, exact 40L)* | **9,144.0 tok/s** (`0.922 s`) | **9,160.4 tok/s** (`0.920 s`) | **6,002.9 tok/s** (`1.383 s`) | Exact 40-layer prefill |
| Prefill 32K *(synthetic, ~33.6K tok, exact 40L)* | **9,008.7 tok/s** (`3.733 s`) | **9,053.8 tok/s** (`3.714 s`) | **8,111.4 tok/s** (`4.074 s`) | Exact 40-layer prefill |
| Prefill 32K *(natural prose, ~31–37K tok, exact 40L)* | **8,279.3 tok/s** (`3.788 s` warm) | **8,329.0 tok/s** (`36,873` tok) | — | Cold natural `8,191.0 tok/s` |
| CPU KV offload (`16 GiB`, `/dev/shm`) | **`0.179 s` reload** (`17.1x–25.6x`) | Disabled (`0`) | Disabled (`0`) | 4x deduplicated replicated MLA (`21.5 GB/s` D2H, `exact=True`) |
| Container RAM / GPU Free VRAM | **128.5–131.2 GiB** (`825–997 MiB` free) | **204.2 GiB** (`437–549 MiB` free) | **20.5 GiB** (`531–643 MiB` free) | `nvme` runs in **20.5 GiB** container RAM (`355 s` warm boot) |

Per-category `c=32` non-Korean breakdown (`v7 hybrid`, `320` completion tokens × 32 workers = `10,240` tokens per category):
`CODING 49.92` · `MATH_JSON 48.81` · `EN_PROSE 41.16 tok/s/worker` (aggregate **`1,492.1 tok/s`**, `46.63 tok/s/worker`).

Causal Encoder-Decoder (CED) prefill acceleration (`HDLAB_PREFILL_CED_MODE=exact|fast|off`, default `exact`; measured on `v7 hybrid` with `--enable-prefix-caching` and `16 GiB` CPU RAM KV offloading both ON):
- **`exact` *(default, mathematically exact `2,560`-tok tail)***: `SYN_8K` **`13,342.4 tok/s`** (`0.632 s`), `SYN_32K` **`16,155.7 tok/s`** (`2.082 s`, `1.79x`), `NAT_32K` **`14,793.2 tok/s`** (`2.120 s`, `1.79x`), `8/8` 32K QA + `43K` Needle PASS, `Decode c=32` `1,478.0 tok/s` (zero regression), `0` replay on multi-turn hits (`0.393 s` CPU KV reload), zero cache pollution on mid-prefix branches (`|Δlp0| <= 1.7e-5` vs `off`)
- **`fast` *(opt-in max speed, `128`-tok tail)***: `SYN_8K` *(11.6K)* **`14,500.3 tok/s`**, `33.6K` **`16,285.6 tok/s`**, `47K` **`16,242.7 tok/s`**, zero cache pollution (`0.383 s` CPU KV reload, `ALL_PASS=True`)
- **`off` *(opt-in full 40L)***: `SYN_8K` `9,144.0 tok/s`, `SYN_32K` `9,008.7 tok/s`, `NAT_32K` `8,279.3 tok/s`

---

## Troubleshooting

- **`io_uring_setup: Operation not permitted (EPERM)`**: Non-`ram` Engram modes require `io_uring`. `compose.yml` sets `security_opt: ["seccomp:unconfined"]` automatically; if using a hardened seccomp profile, allow `io_uring_setup`, `io_uring_enter`, and `io_uring_register`.
- **High host RAM usage right after startup**: Linux keeps recently read safetensors shards in the OS page cache. Run `/usr/local/bin/drop-model-pagecache "$MODEL_DIR"` (or wait for the launcher's automatic post-health eviction) to reclaim page cache without touching pinned Engram memory.
- **Multi-socket NUMA slowdown**: Check `nvidia-smi topo -m` and set `CPUSET_CPUS` and `CPUSET_MEMS` in `.env` to the NUMA node directly attached to your 4 GPUs.
- **CUDA OOM on long prefill (32K-131K)**: Keep `DSV41_PREFILL_CHUNK_REQS=1`, `DSV41_INDEXER_BUF_MULT=6`, and `KV_CACHE_MEMORY=1200000000` (defaults in `compose.yml`, ~376K GPU KV tokens with adaptive verification enabled).

---

## Related Repository & License

- Core extensions & patches: [pora1245/hdlab-vllm-sm80](https://github.com/pora1245/hdlab-vllm-sm80) (`main` for base extensions; `feat/priority-exclusive` for the interactive priority lane included by default here)
- License: **Apache License 2.0** (all runtime extensions and patches are Apache-2.0 / MIT; zero AGPL/GPL quantization dependencies).
