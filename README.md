# hdlab-dsv41f-recipe

From-source Docker recipe for serving **DeepSeek-V4.1-Flash** (`MXFP8` linear + `MXFP4` MoE + `Engram`) on 4x PCIe SM80+ GPUs using [HDLAB vLLM extensions](https://github.com/pora1245/hdlab-vllm-sm80).

Everything in this recipe is built transparently from official public base images and readable source/patches — no prebuilt third-party container images or closed binaries are used.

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

## Choosing a Preset (Host RAM & PCIe Topology)

### 1. Engram Mode (`HDLAB_ENGRAM_MODE`)

| Host RAM | Recommended Mode | Layer 1 | Layer 14 | Typical Container RSS |
| :--- | :--- | :--- | :--- | :---: |
| **256+ GiB** | `ram` | Pinned RAM | Pinned RAM | ~205 GiB |
| **128-256 GiB** | `hybrid` *(default)* | Pinned RAM | NVMe + 1 GiB/rank cache | ~113 GiB |
| **128 GiB** | `balanced` | R2-3 RAM / R0-1 NVMe | NVMe + 2 GiB/rank cache | ~108 GiB |
| **96-128 GiB** | `nvme-cache` | NVMe + 2 GiB/rank cache | NVMe + 2 GiB/rank cache | ~63 GiB |
| **64 GiB** | `nvme` | Pure NVMe (`cache=0`) | Pure NVMe (`cache=0`) | ~57 GiB |

### 2. PCIe Collective Mode (`HDLAB_PCIE_AR_IMPL`)

Check your GPU interconnect with `nvidia-smi topo -m`:

| Topology (`nvidia-smi topo -m`) | Setting | Notes |
| :--- | :--- | :--- |
| Root-complex (`NODE` / `PHB`) or single PEX switch (`PIX`) | `ce-int8` *(default)* | Flat 4-rank block-32 INT8 DMA AllReduce (2x less PCIe traffic than BF16) |
| Dual PEX switches (`PXB` pairs `(0,1)` and `(2,3)`) | `ce-int8-hier` | 2-stage hierarchical INT8 AllReduce (4x less cross-RC traffic than BF16) |
| NVLink (`NV#`, e.g. SXM4/SXM5) | `off` | Disables custom PCIe AllReduce and uses NCCL over NVLink |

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

# Pick from the preset tables above
HDLAB_ENGRAM_MODE=hybrid
HDLAB_PCIE_AR_IMPL=ce-int8
HDLAB_KV_OFFLOADING_SIZE=0

# Optional: pin to the NUMA node attached to your GPUs (check `nvidia-smi topo -m`)
# CPUSET_CPUS=0-23,48-71
# CPUSET_MEMS=0
# MEM_LIMIT=235g
```

### 2. Build from source

```bash
docker compose build
```

The `Dockerfile` starts from an official NVIDIA CUDA / upstream vLLM base, applies the plain-text Apache-2.0 SM80 patches and [HDLAB extensions](https://github.com/pora1245/hdlab-vllm-sm80), and compiles `libpcie_ar.so`, `libengram_nvme.so`, and `drop-model-pagecache` from source.

On NVLink SXM nodes, you can skip compiling the PCIe AllReduce extension:

```bash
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

## Verification

### 1. Health & smoke test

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

Measured on **4x NVIDIA CMP 170HX (SM80, 80 GiB, PCIe Gen4 x16, single-NUMA `NODE`)**, TP4+EP4, `HDLAB_ENGRAM_MODE=hybrid`, `HDLAB_PCIE_AR_IMPL=ce-int8`, upstream SM80 Marlin kernels (`MarlinMxfp8LinearKernel` + `MarlinExperts` + SM80 Triton Sparse MLA Split-K + fused mHC):

| Metric | Value | Notes |
| :--- | :--- | :--- |
| GSM8K `c=1` / `c=24` | 12/12 & 24/24 | Greedy, `max_tokens=1024`, `Xid=0` |
| Decode `c=1` (Prose / Math / Code / Struct) | 211.2 / 235.8 / 310.3 / 402.4 tok/s | DSpark 5-token spec decode |
| Decode `c=8` steady | 557.7 tok/s | 20 s steady window |
| Decode `c=16` steady | 679.4 tok/s | 20 s steady window |
| Decode `c=32` steady | 864.9 tok/s | 20 s steady window (peak engine 990.3 tok/s) |
| Prefill 8K / 32K | 4,280 / 3,942 tok/s | `Xid=0` |
| Container RSS (`hybrid`) | 113.4 GiB | ~95 GiB less than `ram` mode |

---

## Troubleshooting

- **`io_uring_setup: Operation not permitted (EPERM)`**: Non-`ram` Engram modes require `io_uring`. `compose.yml` sets `security_opt: ["seccomp:unconfined"]` automatically; if using a hardened seccomp profile, allow `io_uring_setup`, `io_uring_enter`, and `io_uring_register`.
- **High host RAM usage right after startup**: Linux keeps recently read safetensors shards in the OS page cache. Run `/usr/local/bin/drop-model-pagecache "$MODEL_DIR"` (or wait for the launcher's automatic post-health eviction) to reclaim page cache without touching pinned Engram memory.
- **Multi-socket NUMA slowdown**: Check `nvidia-smi topo -m` and set `CPUSET_CPUS` and `CPUSET_MEMS` in `.env` to the NUMA node directly attached to your 4 GPUs.
- **CUDA OOM on long prefill (32K-131K)**: Keep `DSV41_PREFILL_CHUNK_REQS=1` and `DSV41_INDEXER_BUF_MULT=6` enabled (defaults in `compose.yml`) and reduce `KV_CACHE_MEMORY` (e.g., `1600000000`) if needed.
- **Interactive chat feels slow during heavy batch jobs**: Switch the HDLAB extension ref in `Dockerfile` to the [`feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive) branch and enable `HDLAB_PRIORITY_EXCLUSIVE=1`.

---

## Related Repository & License

- Core extensions & patches: [pora1245/hdlab-vllm-sm80](https://github.com/pora1245/hdlab-vllm-sm80)
- License: **Apache License 2.0** (all runtime extensions and patches are Apache-2.0 / MIT; zero AGPL/GPL quantization dependencies).
