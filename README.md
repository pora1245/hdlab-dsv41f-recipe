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

| Mode | Host RAM Required | Layer 1 / Layer 14 Placement | Engram RAM (Container RSS) | Boot Time | Relative Throughput vs `ram` | Best For |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| `ram` | 256+ GiB | L1 RAM / L14 RAM (`RAM_HOST_GATHER=1`) | ~190 GiB (~205 GiB) | ~615 s | Baseline (`100%`) | Dedicated 256+ GiB servers maximizing peak throughput |
| `hybrid` *(default)* | 128-256 GiB | L1 RAM / L14 NVMe + 1 GiB/rank cache | ~98 GiB (~113 GiB) | ~507 s (-108 s) | `c=1` ~0%, `c=32` ~-1.7% | Best default: saves **~95 GiB RAM** with near-zero decode loss |
| `balanced` | 128 GiB | L1 R2-3 RAM, R0-1 NVMe / L14 NVMe + 2 GiB/rank cache | ~58 GiB (~108 GiB) | ~439 s (-176 s) | `c=1` ~-5%, `c=32` ~-7.7%, 32K prefill ~96% | 128 GiB hosts keeping headroom for CPU KV offload |
| `nvme-cache` | 96-128 GiB | L1 & L14 NVMe + 2 GiB/rank cache + TP4 head interleave | ~13-22 GiB (~63 GiB) | ~429 s (-186 s) | `c=1` ~-6%, `c=32` ~-9.6% | Low-RAM servers; head interleaving equalizes miss rates across TP4 (~39.7%) |
| `nvme` | 64 GiB | L1 & L14 pure NVMe (`cache=0`) + TP4 head interleave | ~5.7 GiB (~57 GiB) | ~404 s (-211 s) | `c=1` ~-5%, `c=32` ~-17.7% | **64 GiB RAM servers** and fastest cold boot |

### 2. PCIe Collective Mode (`HDLAB_PCIE_AR_IMPL`)

Check your GPU interconnect with `nvidia-smi topo -m`:

| Topology (`nvidia-smi topo -m`) | Setting | Notes |
| :--- | :--- | :--- |
| Auto-detect *(default)* | `auto` | Inspects `nvidia-smi topo -m` at startup (`NV*` -> `off`, 2+2 `PXB` -> `ce-int8-hier`, otherwise `ce-int8`) |
| Root-complex (`NODE` / `PHB`) or single PEX switch (`PIX`) | `ce-int8` | Flat 4-rank block-32 INT8 DMA AllReduce (2x less PCIe traffic than BF16) |
| Dual PEX switches (`PXB` pairs `(0,1)` and `(2,3)`) | `ce-int8-hier` | 2-stage hierarchical INT8 AllReduce (4x less cross-RC traffic than BF16) |
| NVLink (`NV#`, e.g. SXM4/SXM5) | `off` | Disables custom PCIe AllReduce and uses NCCL over NVLink |

### 3. Interactive Priority-Exclusive Lane (`HDLAB_PRIORITY_EXCLUSIVE`)

Included in this recipe by default via [`hdlab-vllm-sm80@feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive).

When one server handles both background batch jobs (`c=16..32`) and interactive chat requests, normal continuous batching drops interactive decode speed to per-worker batch speed (~30-50 tok/s). Enabling `HDLAB_PRIORITY_EXCLUSIVE=1` temporarily pauses lower-priority batch decoding whenever a high-priority request (`priority <= HDLAB_PRIORITY_MAX`, default `-10`) arrives, allowing interactive turns to run at near `c=1` speed (~210-400+ tok/s) and resuming background workers immediately afterward.

| Env Var | Default | Notes |
| :--- | :---: | :--- |
| `HDLAB_PRIORITY_EXCLUSIVE` | `1` | `1` enables priority-exclusive preemption (`--scheduling-policy priority`); `0` disables |
| `HDLAB_PRIORITY_PROXY` | `1` | Runs `pm_proxy.py` on `PORT` in front of internal vLLM so one API URL exposes both normal and `-priority` models; set `0` to expose vLLM directly |
| `HDLAB_PRIORITY_MODEL_SUFFIX` | `-priority` | Suffix added to `SERVED_NAME` for the priority lane (e.g., `deepseek-v4.1-flash-priority`) |
| `HDLAB_PRIORITY_MAX` | `-10` | Requests with `priority <= -10` enter the exclusive interactive lane |
| `HDLAB_PRIORITY_MAX_EXCLUSIVE_S` | `15` | Max seconds an interactive turn can hold exclusive access before yielding (prevents batch starvation; `0` = no limit) |
| `HDLAB_PRIORITY_KV_RESERVE_TOKENS` | `0` | Leave `0` when CPU RAM KV offloading is enabled (evicted 67K context reloads in ~14-15 ms); set `65536` or `131072` only when running without CPU KV offload |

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

# Engram & PCIe presets (see tables above)
HDLAB_ENGRAM_MODE=hybrid
HDLAB_PCIE_AR_IMPL=auto
HDLAB_KV_OFFLOADING_SIZE=0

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

Measured on **4x NVIDIA CMP 170HX (SM80, 80 GiB, asymmetric `128/126/110/108` SMs, PCIe Gen4 x16, single-NUMA `NODE`)**, TP4+EP4, `HDLAB_ENGRAM_MODE=hybrid`, `HDLAB_PCIE_AR_IMPL=auto` (`ce-int8`, `rows=48..3072`), `HDLAB_ADAPTIVE_VERIFICATION=true`, HDLAB Apache-2.0 SM80 kernels (`mxfp8_sm80.cu` high-M cuBLAS prefill + wave alignment + SM-weighted EPLB + upstream Marlin decode + SM80 Triton Sparse MLA Split-K + fused mHC):

| Metric | Value | Notes |
| :--- | :--- | :--- |
| GSM8K `c=1` / `c=24` | 12/12 & 24/24 | Greedy, `max_tokens=1024`, `Xid=0` |
| Decode `c=8` steady | 684.9 tok/s | 20 s steady window (+22.8% vs v1) |
| Decode `c=16` steady | 949.3 tok/s | 20 s steady window (+39.7% vs v1) |
| Decode `c=32` steady | 1,097.4 tok/s | 20 s steady window (up to 1,100.6 tok/s, +26.9% vs v1) |
| Prefill 8K / 32K | 5,070 / 4,621 tok/s | `1.76 s` / `7.88 s` TTFT, `Xid=0` (+18.5% / +17.2% vs v1) |
| Container RSS (`hybrid`) | 114.0 GiB | ~95 GiB less than `ram` mode |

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
