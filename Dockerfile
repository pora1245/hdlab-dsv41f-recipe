# syntax=docker/dockerfile:1.7
# hdlab-dsv41f-recipe — Transparent From-Source Dockerfile for DeepSeek-V4.1-Flash on SM80+ GPUs
#
# Default build: 100% from-source starting from official nvidia/cuda:13.0.0-devel-ubuntu24.04
#                + pinned upstream vllm-project/vllm commit + pora1245/hdlab-vllm-sm80.
# Fast rebuild:  pass --build-arg BASE_STAGE=custom-base --build-arg CUSTOM_BASE_IMAGE=<your-vllm-image>
#                (skips recompiling upstream vLLM C++/CUDA kernels while compiling all HDLAB extensions from source).
# NVLink SXM:    pass --build-arg ENABLE_PCIE_AR=0

ARG CUDA_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_COMMIT=179dd0fa9
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"
ARG BASE_STAGE=vllm-source
ARG CUSTOM_BASE_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04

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
      packaging ninja setuptools wheel cmake triton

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
ARG CLEAN_BASE=1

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
RUN if [ "${ENABLE_SM80_PATCHES}" = "1" ]; then \
      chmod +x /opt/hdlab/patches/sm80/apply_sm80_patches.sh && \
      /opt/hdlab/patches/sm80/apply_sm80_patches.sh /usr/local/lib/python3.12/dist-packages; \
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

# Module 5: SM80 Custom Compute Kernels (MXFP8 prefill cuBLAS, wave align, SM-weighted EPLB)
RUN if [ "${ENABLE_SM80_KERNELS}" = "1" ] && [ -d /opt/hdlab/extensions/sm80_kernels ]; then \
      cp -r /opt/hdlab/extensions/sm80_kernels /opt/sm80-kernels && \
      make -C /opt/sm80-kernels && \
      python3 /opt/hdlab/patches/patch_sm80_kernels.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/mxfp8/marlin.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/eplb/policy/default.py; \
    fi

# Optional: Interactive Priority-Exclusive scheduler lane (included when HDLAB_EXTENSIONS_REF=feat/priority-exclusive)
RUN if [ -f /opt/hdlab/patches/pm-exclusive.patch ]; then \
      (cd /usr/local/lib/python3.12/dist-packages && patch -p1 -N < /opt/hdlab/patches/pm-exclusive.patch) && \
      if [ -f /opt/hdlab/patches/patch_scheduler_pm_offload.py ]; then \
        python3 /opt/hdlab/patches/patch_scheduler_pm_offload.py; \
      fi && \
      python3 -m py_compile /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py; \
    fi

# Page-cache eviction helper
RUN gcc -O2 /opt/hdlab/tools/drop-model-pagecache.c -o /usr/local/bin/drop-model-pagecache

COPY scripts/entrypoint.sh /usr/local/bin/hdlab-entrypoint.sh
RUN chmod +x /usr/local/bin/hdlab-entrypoint.sh

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/hdlab-entrypoint.sh"]
