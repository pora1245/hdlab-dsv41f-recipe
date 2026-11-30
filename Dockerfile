# syntax=docker/dockerfile:1.7
# hdlab-dsv41f-recipe — Modular Docker Recipe for DeepSeek-V4.1-Flash on SM80+ GPUs
#
# Default build (BASE_STAGE=custom-base):
#   Applies HDLAB Apache-2.0 extensions & SM80 CUDA kernels from source onto a compatible
#   DeepSeek-V4.1 (vllm/models/deepseek_v4_1) base image passed via CUSTOM_BASE_IMAGE.
# Optional from-source vLLM stage (BASE_STAGE=vllm-source):
#   Builds upstream vLLM from source (note: upstream vllm-project/vllm renamed
#   deepseek_v4_1 -> deepseek_v41 at cf1584f373d0; supply a deepseek_v4_1-layout VLLM_REPO/VLLM_COMMIT).
# NVLink SXM: pass --build-arg ENABLE_PCIE_AR=0

ARG CUDA_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_COMMIT=cf1584f373d0
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"
ARG BASE_STAGE=custom-base
ARG CUSTOM_BASE_IMAGE=vllm/vllm-openai:latest

# ---------------------------------------------------------------------------
# Stage 1a: Official CUDA devel + upstream vLLM built from source
# ---------------------------------------------------------------------------
FROM ${CUDA_IMAGE} AS vllm-source

ARG VLLM_REPO
ARG VLLM_COMMIT
ARG TORCH_CUDA_ARCH_LIST
ARG MAX_JOBS=16

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    VLLM_TARGET_DEVICE=cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-dev python3-pip python3-venv \
      git curl ca-certificates build-essential ninja-build cmake patch pkg-config \
      libnuma-dev liburing-dev \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python3 \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --break-system-packages \
      --index-url https://download.pytorch.org/whl/cu130 \
      torch torchvision torchaudio \
    && python3 -m pip install --no-cache-dir --break-system-packages \
      packaging ninja setuptools setuptools-rust setuptools-scm wheel cmake triton

RUN git clone --filter=blob:none "${VLLM_REPO}" /tmp/vllm-src && \
    cd /tmp/vllm-src && \
    git checkout "${VLLM_COMMIT}" && \
    MAX_JOBS="${MAX_JOBS}" python3 -m pip install --no-cache-dir --break-system-packages --no-build-isolation . && \
    cd / && rm -rf /tmp/vllm-src

# ---------------------------------------------------------------------------
# Stage 1b: Optional pre-built local vLLM base (for fast iteration)
# ---------------------------------------------------------------------------
FROM ${CUSTOM_BASE_IMAGE} AS custom-base

# ---------------------------------------------------------------------------
# Stage 2: Fetch & compile HDLAB Apache-2.0 extensions & SM80 patches from source
# ---------------------------------------------------------------------------
FROM ${BASE_STAGE} AS final

ARG HDLAB_REPO=https://github.com/pora1245/hdlab-vllm-sm80.git
ARG HDLAB_EXTENSIONS_REF=feat/priority-exclusive
ARG ENABLE_SM80_PATCHES=1
ARG ENABLE_ENGRAM_NVME=1
ARG ENABLE_PCIE_AR=1
ARG ENABLE_ADAPTIVE_VERIFY_SM80=1
ARG ENABLE_SM80_KERNELS=1
ARG ENABLE_KV_OFFLOAD_DSV41=1
ARG CLEAN_BASE=1
ARG HDLAB_ENABLE_EPLB_PATCH=auto

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl patch ca-certificates build-essential liburing-dev \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch "${HDLAB_EXTENSIONS_REF}" "${HDLAB_REPO}" /opt/hdlab

# Strip any unused third-party/AGPL leftovers if building on a custom base
RUN if [ "${CLEAN_BASE}" = "1" ]; then \
      python3 /opt/hdlab/patches/patch_clean_base.py; \
    fi

# Apply Apache-2.0 SM80 attention/mHC/router/DSpark patches
# Older extension refs lack the module-only wo_a installer for prepatched bases.
RUN if [ "${ENABLE_SM80_PATCHES}" = "1" ]; then \
      chmod +x /opt/hdlab/patches/sm80/apply_sm80_patches.sh && \
      /opt/hdlab/patches/sm80/apply_sm80_patches.sh /usr/local/lib/python3.12/dist-packages; \
    elif [ "${ENABLE_SM80_KERNELS}" = "1" ] && \
      grep -qs -- '--install-module-only' /opt/hdlab/patches/sm80/patch_wo_a_free.py; then \
      python3 /opt/hdlab/patches/sm80/patch_wo_a_free.py /usr/local/lib/python3.12/dist-packages --install-module-only; \
    fi && \
    if [ "${ENABLE_SM80_KERNELS}" = "1" ]; then \
      mhc_module=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/mhc/dsv41_mhc_fused.py; \
      if [ -f "$mhc_module" ]; then \
        cp /opt/hdlab/patches/sm80/dsv41_mhc_fused.py "$mhc_module"; \
      fi; \
    fi

# Module 2: PCIe Multi-GPU Collectives (SM >= 8.0 fatbin, compiled from source)
RUN if [ "${ENABLE_PCIE_AR}" = "1" ]; then \
      cp -r /opt/hdlab/extensions/pcie_ar /opt/pcie-ar && \
      make -C /opt/pcie-ar && \
      python3 /opt/hdlab/patches/patch_comm_v41.py && \
      python3 -m py_compile /opt/pcie-ar/pcie_ar.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py; \
    fi

# Module 1: 5-Mode Engram Offloading (O_DIRECT + io_uring + RAM Host-Node Gather, compiled from source)
RUN if [ "${ENABLE_ENGRAM_NVME}" = "1" ]; then \
      cp -r /opt/hdlab/extensions/engram_nvme /opt/engram-nvme && \
      make -C /opt/engram-nvme && \
      python3 /opt/hdlab/patches/patch_engram_v41.py && \
      python3 -m py_compile /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/engram.py; \
    fi

# Module 4: DSpark Adaptive Verification on SM80 CUDA
RUN if [ "${ENABLE_ADAPTIVE_VERIFY_SM80}" = "1" ]; then \
      python3 /opt/hdlab/patches/patch_adaptive_verify_sm80.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/indexer.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere/ampere_sparse.py; \
    fi

# Module 3: Native CPU RAM KV Offloading for DeepSeek-V4.1 (CircularBufferSpec + replicated MLA)
RUN if [ "${ENABLE_KV_OFFLOAD_DSV41}" = "1" ]; then \
      test -f /opt/hdlab/patches/patch_offload_dsv41.py && \
      python3 /opt/hdlab/patches/patch_offload_dsv41.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py; \
    fi

# Module 5: SM80 Custom Compute Kernels & 4-Edge Compute<->CE-DMA Prefill Overlap
RUN if [ "${ENABLE_SM80_KERNELS}" = "1" ]; then \
      test -d /opt/hdlab/extensions/sm80_kernels && \
      cp -r /opt/hdlab/extensions/sm80_kernels /opt/sm80-kernels && \
      make -B -j"$(nproc)" -C /opt/sm80-kernels && \
      HDLAB_ENABLE_EPLB_PATCH="${HDLAB_ENABLE_EPLB_PATCH}" python3 /opt/hdlab/patches/patch_sm80_kernels.py && \
      if [ -f /opt/hdlab/patches/patch_paged_mqa_dsv41.py ]; then \
        python3 /opt/hdlab/patches/patch_paged_mqa_dsv41.py; \
      fi && \
      if [ "${ENABLE_PCIE_AR}" = "1" ] && [ -f /opt/hdlab/patches/patch_prefill_tbo.py ]; then \
        python3 /opt/hdlab/patches/patch_prefill_tbo.py; \
      fi && \
      if [ -f /opt/hdlab/patches/patch_mla_decode_inv_rope.py ]; then \
        python3 /opt/hdlab/patches/patch_mla_decode_inv_rope.py; \
      fi && \
      test -f /opt/hdlab/patches/patch_prefill_layer20.py && \
      python3 /opt/hdlab/patches/patch_prefill_layer20.py && \
      test -f /opt/hdlab/patches/patch_v2_greedy_argmax.py && \
      python3 /opt/hdlab/patches/patch_v2_greedy_argmax.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/mxfp8/marlin.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/ops/mqa_logits_triton.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/amd/rocm.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/attention.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere/ampere_sparse.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere/dsv41_wo_a.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/ops/cache_utils.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/sparse_attn_indexer.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/mhc/dsv41_mhc_fused.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/nvidia/model.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/runner/moe_runner.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/sample/hdlab_tp_greedy.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/eplb/policy/default.py; \
    fi && \
    if [ "${ENABLE_PCIE_AR}" = "1" ]; then \
      test -f /opt/hdlab/patches/patch_moe_epilogue.py && \
      python3 /opt/hdlab/patches/patch_moe_epilogue.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/runner/moe_runner.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py; \
    fi

# Record compiled module capabilities for runtime scripts
RUN printf 'HDLAB_CAP_SM80_PATCHES=%s\nHDLAB_CAP_ENGRAM=%s\nHDLAB_CAP_PCIE_AR=%s\nHDLAB_CAP_ADAPTIVE_VERIFY=%s\nHDLAB_CAP_SM80_KERNELS=%s\nHDLAB_CAP_KV_OFFLOAD=%s\n' \
      "${ENABLE_SM80_PATCHES}" "${ENABLE_ENGRAM_NVME}" "${ENABLE_PCIE_AR}" \
      "${ENABLE_ADAPTIVE_VERIFY_SM80}" "${ENABLE_SM80_KERNELS}" "${ENABLE_KV_OFFLOAD_DSV41}" \
      > /opt/hdlab-capabilities.env

# Optional: Interactive Priority-Exclusive scheduler lane (included when HDLAB_EXTENSIONS_REF=feat/priority-exclusive)
RUN if [ -f /opt/hdlab/patches/pm-exclusive.patch ]; then \
      command -v patch >/dev/null 2>&1 || (apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*) && \
      (cd /usr/local/lib/python3.12/dist-packages && patch -p1 -N --fuzz=0 < /opt/hdlab/patches/pm-exclusive.patch) && \
      if [ -f /opt/hdlab/patches/anthropic-priority.patch ]; then \
        (cd /usr/local/lib/python3.12/dist-packages && patch -p1 -N --fuzz=0 < /opt/hdlab/patches/anthropic-priority.patch); \
      fi && \
      if [ -f /opt/hdlab/patches/patch_scheduler_pm_offload.py ]; then \
        python3 /opt/hdlab/patches/patch_scheduler_pm_offload.py; \
      fi && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py \
        /usr/local/lib/python3.12/dist-packages/vllm/entrypoints/anthropic/protocol.py \
        /usr/local/lib/python3.12/dist-packages/vllm/entrypoints/anthropic/serving.py && \
      if [ -f /opt/hdlab/tools/pm_proxy.py ]; then \
        python3 -m py_compile /opt/hdlab/tools/pm_proxy.py; \
      fi && \
      printf 'HDLAB_CAP_PM_EXCLUSIVE=1\n' >> /opt/hdlab-capabilities.env; \
    fi

# Page-cache eviction helper
RUN gcc -O2 /opt/hdlab/tools/drop-model-pagecache.c -o /usr/local/bin/drop-model-pagecache

COPY scripts/entrypoint.sh /usr/local/bin/hdlab-entrypoint.sh
RUN chmod +x /usr/local/bin/hdlab-entrypoint.sh

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/hdlab-entrypoint.sh"]
