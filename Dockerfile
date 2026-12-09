# syntax=docker/dockerfile:1.7
# SPDX-License-Identifier: Apache-2.0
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
ARG APT_MIRROR=

# ---------------------------------------------------------------------------
# Stage 1a: Official CUDA devel + upstream vLLM built from source
# ---------------------------------------------------------------------------
FROM ${CUDA_IMAGE} AS vllm-source

ARG VLLM_REPO
ARG VLLM_COMMIT
ARG TORCH_CUDA_ARCH_LIST
ARG MAX_JOBS=16
ARG APT_MIRROR

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    VLLM_TARGET_DEVICE=cuda

# archive.ubuntu.com / security.ubuntu.com can be slow or drop connections: retry every apt
# download, and optionally use a closer mirror (APT_MIRROR=http://<mirror>/ubuntu).
RUN printf 'Acquire::Retries "5";\nAcquire::http::Timeout "60";\nAcquire::https::Timeout "60";\n' \
      > /etc/apt/apt.conf.d/80-hdlab-retries && \
    if [ -n "${APT_MIRROR}" ]; then \
      for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        if [ -f "$f" ]; then \
          sed -i -E "s#https?://(archive|security)\.ubuntu\.com/ubuntu/?#${APT_MIRROR%/}/#g" "$f"; \
        fi; \
      done; \
    fi

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-dev python3-pip python3-venv \
      git curl ca-certificates build-essential ninja-build cmake patch pkg-config \
      libnuma-dev \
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
ARG HDLAB_EXTENSIONS_REF=dd09518c5900bc01ed448beadaaad568beeaf58a
ARG HDLAB_GIT_SHA=${HDLAB_EXTENSIONS_REF}
ARG ENABLE_SM80_PATCHES=1
ARG ENABLE_ENGRAM_NVME=1
ARG ENABLE_PCIE_AR=1
ARG ENABLE_ADAPTIVE_VERIFY_SM80=1
ARG ENABLE_SM80_KERNELS=1
ARG ENABLE_KV_OFFLOAD_DSV41=1
ARG ENABLE_PM_EXCLUSIVE=1
ARG ENABLE_FP4_KV=1
ARG ENABLE_KV_BURGER=1
ARG ENABLE_INDEXER_K_FP4=1
ARG ENABLE_KV_CONTROLS=1
ARG STRICT_SPILL=1
ARG CLEAN_BASE=1
ARG HDLAB_ENABLE_EPLB_PATCH=auto
ARG HDLAB_V10_VERSION=hdlab-v10
ARG APT_MIRROR

LABEL org.opencontainers.image.revision="${HDLAB_GIT_SHA}" \
      com.hdlab.engine.version="${HDLAB_V10_VERSION}"

ENV DEBIAN_FRONTEND=noninteractive

# Fail early, with a clear message, when the base image cannot take the HDLAB patches
RUN test -d /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere || { \
      echo "ERROR: the base image has no vllm/models/deepseek_v4_1/ampere in python3.12 dist-packages." >&2; \
      echo "Set CUSTOM_BASE_IMAGE (BASE_STAGE=custom-base) or VLLM_REPO/VLLM_COMMIT (BASE_STAGE=vllm-source)" >&2; \
      echo "to a compatible prepatched DeepSeek-V4.1 vLLM build." >&2; \
      exit 1; } && \
    if [ "${ENABLE_PCIE_AR}" = "1" ] || [ "${ENABLE_SM80_KERNELS}" = "1" ]; then \
      command -v nvcc >/dev/null || { \
        echo "ERROR: nvcc not found; libpcie_ar.so and libsm80_kernels.so build from source." >&2; \
        echo "Use a CUDA devel base, or ENABLE_PCIE_AR=0 ENABLE_SM80_KERNELS=0." >&2; \
        exit 1; }; \
    fi

# archive.ubuntu.com / security.ubuntu.com can be slow or drop connections: retry every apt
# download, and optionally use a closer mirror (APT_MIRROR=http://<mirror>/ubuntu).
RUN printf 'Acquire::Retries "5";\nAcquire::http::Timeout "60";\nAcquire::https::Timeout "60";\n' \
      > /etc/apt/apt.conf.d/80-hdlab-retries && \
    if [ -n "${APT_MIRROR}" ]; then \
      for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        if [ -f "$f" ]; then \
          sed -i -E "s#https?://(archive|security)\.ubuntu\.com/ubuntu/?#${APT_MIRROR%/}/#g" "$f"; \
        fi; \
      done; \
    fi

RUN if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1 || \
       ! command -v patch >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1 || \
       ! command -v make >/dev/null 2>&1 || [ ! -f /usr/include/numa.h ]; then \
      apt-get update && apt-get install -y --no-install-recommends \
        git curl patch ca-certificates build-essential libnuma-dev \
      && rm -rf /var/lib/apt/lists/*; \
    fi

# HDLAB_EXTENSIONS_REF may be a branch, a tag or a full commit SHA. The fetch is retried because
# the network can drop; the commit actually built is recorded as HDLAB_EXTENSIONS_SHA below.
RUN rm -rf /opt/hdlab && \
    git init -q /opt/hdlab && cd /opt/hdlab && git remote add origin "${HDLAB_REPO}" && \
    for attempt in 1 2 3 4 5; do \
      if git fetch -q --depth 1 origin "${HDLAB_EXTENSIONS_REF}"; then break; fi; \
      if [ "$attempt" = 5 ]; then exit 1; fi; \
      sleep $((attempt * 10)); \
    done && \
    git checkout -q --detach FETCH_HEAD && \
    revision=$(git rev-parse HEAD) && \
    if [ "$revision" != "${HDLAB_GIT_SHA}" ]; then \
      echo "ERROR: HDLAB_GIT_SHA must match the fetched extension commit ($revision)." >&2; \
      exit 1; \
    fi

# Strip any unused third-party/AGPL leftovers if building on a custom base
RUN if [ "${CLEAN_BASE}" = "1" ]; then \
      python3 -B /opt/hdlab/patches/patch_clean_base.py; \
    fi

# Apply Apache-2.0 SM80 attention/mHC/router/DSpark patches
# Older extension refs lack the module-only wo_a installer for prepatched bases.
RUN if [ "${ENABLE_SM80_PATCHES}" = "1" ]; then \
      chmod +x /opt/hdlab/patches/sm80/apply_sm80_patches.sh && \
      PYTHONDONTWRITEBYTECODE=1 /opt/hdlab/patches/sm80/apply_sm80_patches.sh /usr/local/lib/python3.12/dist-packages; \
    elif [ "${ENABLE_SM80_KERNELS}" = "1" ] && \
      grep -qs -- '--install-module-only' /opt/hdlab/patches/sm80/patch_wo_a_free.py; then \
      python3 -B /opt/hdlab/patches/sm80/patch_wo_a_free.py /usr/local/lib/python3.12/dist-packages --install-module-only; \
    fi && \
    if [ "${ENABLE_SM80_KERNELS}" = "1" ]; then \
      mhc_module=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/mhc/dsv41_mhc_fused.py; \
      if [ -f "$mhc_module" ]; then \
        cp /opt/hdlab/patches/sm80/dsv41_mhc_fused.py "$mhc_module"; \
      fi; \
    fi

# Module 2: PCIe Multi-GPU Collectives (SM >= 8.0 fatbin, compiled from source)
RUN rm -rf /opt/pcie-ar && \
    if [ "${ENABLE_PCIE_AR}" = "1" ]; then \
      cp -r /opt/hdlab/extensions/pcie_ar /opt/pcie-ar && \
      make -B -C /opt/pcie-ar && \
      python3 -B /opt/hdlab/patches/patch_comm_v41.py && \
      python3 -m py_compile /opt/pcie-ar/pcie_ar.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py; \
    fi

# Module 1: 5-Mode Engram Offloading (O_DIRECT + io_uring + RAM Host-Node Gather, compiled from source)
RUN rm -rf /opt/engram-nvme && \
    if [ "${ENABLE_ENGRAM_NVME}" = "1" ]; then \
      cp -r /opt/hdlab/extensions/engram_nvme /opt/engram-nvme && \
      make -B -C /opt/engram-nvme && \
      python3 -B /opt/hdlab/patches/patch_engram_v41.py && \
      python3 -m py_compile /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/engram.py; \
    fi

# Module 3: Native CPU RAM KV Offloading for DeepSeek-V4.1 (CircularBufferSpec + replicated MLA)
RUN if [ "${ENABLE_KV_OFFLOAD_DSV41}" = "1" ]; then \
      test -f /opt/hdlab/patches/patch_offload_dsv41.py && \
      python3 -B /opt/hdlab/patches/patch_offload_dsv41.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/core/single_type_kv_cache_manager.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py; \
    fi

# Module 5 (Base): SM80 Custom Compute Kernels + ptxas 0 B spill gate + v8 base hooks
RUN rm -rf /opt/sm80-kernels && \
    if [ "${ENABLE_SM80_KERNELS}" = "1" ]; then \
      test -d /opt/hdlab/extensions/sm80_kernels && \
      cp -r /opt/hdlab/extensions/sm80_kernels /opt/sm80-kernels && \
      make -B -j"$(nproc)" -C /opt/sm80-kernels EXTRA_NVCCFLAGS="--ptxas-options=-v" \
        > /opt/sm80-kernels/ptxas_v10.log 2>&1 && \
      if [ "${STRICT_SPILL}" = "1" ]; then \
        python3 -B /opt/hdlab/tools/check_ptxas_spill.py /opt/sm80-kernels/ptxas_v10.log; \
      else \
        python3 -B /opt/hdlab/tools/check_ptxas_spill.py --warn-only /opt/sm80-kernels/ptxas_v10.log; \
      fi && \
      HDLAB_ENABLE_EPLB_PATCH="${HDLAB_ENABLE_EPLB_PATCH}" python3 -B /opt/hdlab/patches/patch_sm80_kernels.py && \
      if [ "${ENABLE_PCIE_AR}" = "1" ] && [ -f /opt/hdlab/patches/patch_prefill_tbo.py ]; then \
        python3 -B /opt/hdlab/patches/patch_prefill_tbo.py; \
      fi && \
      if [ -f /opt/hdlab/patches/patch_mla_decode_inv_rope.py ]; then \
        python3 -B /opt/hdlab/patches/patch_mla_decode_inv_rope.py --require-cuda; \
      fi && \
      if [ "${ENABLE_PCIE_AR}" = "1" ] && [ -f /opt/hdlab/patches/patch_moe_epilogue.py ]; then \
        python3 -B /opt/hdlab/patches/patch_moe_epilogue.py; \
      fi; \
    fi && rm -rf /tmp/__pycache__

# Interactive Priority-Exclusive scheduler (32+1) & proxy from the same checked-out revision.
RUN set -e; \
    if [ "${ENABLE_PM_EXCLUSIVE}" = "1" ]; then \
      for asset in patches/pm-exclusive.patch patches/anthropic-priority.patch \
                   patches/patch_scheduler_pm_offload.py tools/pm_proxy.py; do \
        if [ ! -f "/opt/hdlab/$asset" ]; then \
          echo "ERROR: ENABLE_PM_EXCLUSIVE=1 requires /opt/hdlab/$asset." >&2; \
          exit 1; \
        fi; \
      done; \
      cd /usr/local/lib/python3.12/dist-packages; \
      for pm_patch in pm-exclusive.patch anthropic-priority.patch; do \
        if ! patch -R -p1 --dry-run --fuzz=0 < "/opt/hdlab/patches/$pm_patch" >/dev/null 2>&1; then \
          patch -p1 -N --fuzz=0 --no-backup-if-mismatch < "/opt/hdlab/patches/$pm_patch"; \
        fi; \
      done; \
      python3 -B /opt/hdlab/patches/patch_scheduler_pm_offload.py; \
      python3 -m py_compile \
        vllm/v1/core/sched/scheduler.py \
        vllm/entrypoints/anthropic/protocol.py \
        vllm/entrypoints/anthropic/serving.py \
        /opt/hdlab/tools/pm_proxy.py; \
      CUDA_VISIBLE_DEVICES="" python3 -B -c "from vllm.v1.core.sched.scheduler import Scheduler; from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest as R; assert hasattr(Scheduler, '_init_pm_exclusive') and 'priority' in R.model_fields"; \
    else \
      rm -f /opt/hdlab/tools/pm_proxy.py; \
    fi

# HDLAB v10 Canonical Patch Sequence (verified idempotent via 2-pass execution)
RUN set -eu && \
    PATCH_LIST="" && \
    if [ "${ENABLE_SM80_KERNELS}" = "1" ] && [ "${ENABLE_FP4_KV}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_fp4_kv_dsv41.py"; fi && \
    PATCH_LIST="${PATCH_LIST} patch_entrypoint_v9.py" && \
    if [ "${ENABLE_SM80_KERNELS}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_v91_vram_speed.py patch_prefill_layer20.py"; fi && \
    if [ "${ENABLE_SM80_KERNELS}" = "1" ] && [ "${ENABLE_KV_BURGER}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_kv_burger_dsv41.py"; fi && \
    if [ "${ENABLE_PM_EXCLUSIVE}" = "1" ] || [ "${ENABLE_KV_OFFLOAD_DSV41}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_v93_sched_offload.py"; fi && \
    if [ "${ENABLE_SM80_KERNELS}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_paged_mqa_dsv41.py"; fi && \
    if [ "${ENABLE_SM80_KERNELS}" = "1" ] && [ "${ENABLE_INDEXER_K_FP4}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_indexer_k_mxfp4.py"; fi && \
    if [ "${ENABLE_SM80_KERNELS}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_v2_greedy_argmax.py"; fi && \
    if [ "${ENABLE_ADAPTIVE_VERIFY_SM80}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_adaptive_verify_sm80.py"; fi && \
    if [ "${ENABLE_KV_OFFLOAD_DSV41}" = "1" ] && [ "${ENABLE_KV_CONTROLS}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_v10_kv_controls.py"; fi && \
    if [ "${ENABLE_KV_OFFLOAD_DSV41}" = "1" ]; then PATCH_LIST="${PATCH_LIST} patch_v10_persistent_shm.py"; fi && \
    for p in ${PATCH_LIST}; do \
      echo "=== Applying $p (pass 1) ===" && \
      python3 -B "/opt/hdlab/patches/$p" && \
      echo "=== Verifying idempotency $p (pass 2) ===" && \
      python3 -B "/opt/hdlab/patches/$p"; \
    done && \
    python3 -m py_compile \
      /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/output.py \
      /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/request_queue.py \
      /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py \
      /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py \
      /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/indexer.py \
      /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py \
      /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/mxfp8/marlin.py \
      /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/attention.py \
      /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere/ampere_sparse.py \
      /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/nvidia/model.py \
      /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/sample/hdlab_tp_greedy.py && \
    rm -rf /tmp/__pycache__

# Page-cache eviction helper
RUN gcc -O2 /opt/hdlab/tools/drop-model-pagecache.c -o /usr/local/bin/drop-model-pagecache

# Record compiled module capabilities BEFORE import_smoke.py
RUN printf 'HDLAB_CAP_SM80_PATCHES=%s\nHDLAB_CAP_ENGRAM=%s\nHDLAB_CAP_PCIE_AR=%s\nHDLAB_CAP_ADAPTIVE_VERIFY=%s\nHDLAB_CAP_SM80_KERNELS=%s\nHDLAB_CAP_KV_OFFLOAD=%s\nHDLAB_CAP_PM_EXCLUSIVE=%s\nHDLAB_CAP_KV_BURGER=%s\nHDLAB_CAP_GLOBAL_FP4_KV=%s\nHDLAB_CAP_INDEXER_K_FP4=%s\nHDLAB_CAP_KV_CONTROLS=%s\nHDLAB_CAP_NVME_KV=0\nHDLAB_V10_VERSION=%s\nHDLAB_V10_GIT_SHA=%s\nHDLAB_EXTENSIONS_SHA=%s\nHDLAB_GIT_SHA=%s\n' \
      "${ENABLE_SM80_PATCHES}" "${ENABLE_ENGRAM_NVME}" "${ENABLE_PCIE_AR}" \
      "${ENABLE_ADAPTIVE_VERIFY_SM80}" "${ENABLE_SM80_KERNELS}" "${ENABLE_KV_OFFLOAD_DSV41}" \
      "${ENABLE_PM_EXCLUSIVE}" \
      "$([ "${ENABLE_SM80_KERNELS}" = "1" ] && [ "${ENABLE_KV_BURGER}" = "1" ] && echo 1 || echo 0)" \
      "$([ "${ENABLE_SM80_KERNELS}" = "1" ] && [ "${ENABLE_FP4_KV}" = "1" ] && echo 1 || echo 0)" \
      "$([ "${ENABLE_SM80_KERNELS}" = "1" ] && [ "${ENABLE_INDEXER_K_FP4}" = "1" ] && echo 1 || echo 0)" \
      "$([ "${ENABLE_KV_OFFLOAD_DSV41}" = "1" ] && [ "${ENABLE_KV_CONTROLS}" = "1" ] && echo 1 || echo 0)" \
      "${HDLAB_V10_VERSION}" "${HDLAB_GIT_SHA}" "${HDLAB_GIT_SHA}" "${HDLAB_GIT_SHA}" \
      > /opt/hdlab-capabilities.env

# Import the patched modules after recording the final build capabilities.
RUN CUDA_VISIBLE_DEVICES="" python3 -B /opt/hdlab/tools/import_smoke.py

COPY scripts/entrypoint.sh /usr/local/bin/hdlab-entrypoint.sh
RUN chmod +x /usr/local/bin/hdlab-entrypoint.sh

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/hdlab-entrypoint.sh"]
