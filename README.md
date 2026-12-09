# hdlab-dsv41f-recipe

From-source Docker recipe for serving **DeepSeek-V4.1-Flash** (`MXFP8` linear + `MXFP4` MoE + `Engram`) up to **262,144 tokens** on **4× PCIe SM80+ 80 GiB GPUs** using [HDLAB v10 extensions](https://github.com/pora1245/hdlab-vllm-sm80).

This recipe compiles HDLAB v10 (`341` `sm_80` kernels verified at **`0 B` register spill** via `ptxas -v`) against a compatible `vllm/models/deepseek_v4_1` base image, pins `HDLAB_EXTENSIONS_REF` to `dd09518c5900bc01ed448beadaaad568beeaf58a`, and defaults to a clean **32 + 1** slot layout (`32` shared worker slots + `1` `-priority` interactive lane = `33` concurrent sequences).

---

## Why HDLAB v10 — Verified Benchmarks (`4× CMP 170HX`)

Measured end-to-end on **4× CMP 170HX 80 GiB PCIe Gen4 x16 GPUs** (`[128, 110, 108, 126]` SMs, `NODE` topology, no NVLink, `TP4+EP4`, DSpark 5-token adaptive verification, `exact` CED prefill, `hybrid` Engram, `64 GiB` CPU `/dev/shm` KV warehouse):

- **262K Context + `3.88×` Capacity**: **`1,017,561` logical tokens** (`393,216` Hot HBM tokens at `384 B/tok` Global FP4 KV + `64 GiB` persistent `/dev/shm` warehouse; **`0 B` real-time SSD writes**)
- **High-throughput Batch Decode (`c=32`)**: **`1,549.47 tok/s`** (`t=0`) / **`1,550.46 tok/s`** (`t=0.7`), **`1,645.2 tok/s`** on Agent Hybrid (`R-3`; `2,002–2,010 tok/s` under solo harness), **`1,180.1 tok/s`** (`R-1` mixed)
- **Fast Single-Stream Interactive Decode (`c=1`)**: **`192.17 tok/s`** median (`176.05–204.06 tok/s`) on v10.3 `262K` full gate; **~`104.5 ms` TTFT** for `-priority` interactive requests even under `40`-worker saturation + `256` idle keep-alive sockets
- **Fast Long-Context Prefill**: **`14,891.1 p-tok/s`** at `117K`, **`13,812.1 p-tok/s`** (`18.28 s`) on `252.5K` **6-Needle Passkey** (`6/6` exact: `sum=3000`, `policy=240`, `code=389` PASS)
- **Zero-Mlock Bounce-DMA Reload**: `320 MiB` (`252K` FP4) loads at **`12.76 GB/s`** (`172.24 ms` DMA; **`1.599 s` E2E vs `18.01 s` cold = `11.3×`**, **`0%`** `c=8` `ITL p50` interference `28.5 vs 28.6 ms`) while keeping pinned `Mlocked` RAM at **`27.0 MiB`**
- **Cross-Restart Prefix Persistence**: **`120,832 / 120,867` (`100.00%`)** hit across container restarts (`8.12 s → 0.63–1.26 s`)
- **P/D Step Separation Tail-Latency Protection**: active decode `ITL p99` drops **`717.6 ms → 170.3 ms` (`-76.3%`)** during mixed `120K` prefills (`0` errors on `192/192` JSON + `12/12` `6.5K` prefills)
- **Stability & Accuracy**: `GSM8K c=24` **`24/24`** (`4.22 s`), `252.5K` 6-Needle **`6/6` PASS**, post-stress free VRAM **`[247, 331, 341, 307] MiB`**, **`Mlocked=27.0 MiB`**, **`Xid=0`**, **`0` Tracebacks**

### Verified v10 End-to-End Benchmarks (`4× CMP 170HX`, `262K`, `32+1`)

**Common Measurement Regime**: `4× NVIDIA CMP 170HX 80 GiB` (`[128, 110, 108, 126]` SMs, PCIe Gen4 x16, `NODE` topology, `TP4+EP4`), `DeepSeek-V4.1-Flash` (`MXFP8` linear + `MXFP4` MoE, DSpark `K=5` adaptive verification), `MAX_MODEL_LEN=262144`, `MAX_NUM_SEQS=33` (`32+1`), `MAX_NUM_BATCHED_TOKENS=4096`, `KV_CACHE_MEMORY=1150000000`, `Global FP4 KV` (`384 B/tok`), `Indexer K MXFP4` (`68 B/tok`), `KV Burger` (`HOT=3072`), `exact` CED prefill, `hybrid` Engram, `P/D` step separation, `TP-local` Gumbel/argmax, and `STRICT_SPILL=1` across `341` `sm_80` kernels.

Two end-to-end passes under this `v10` regime differ only by host `/dev/shm` warehouse size (`64 GiB` full host staging vs. `16 GiB` default recipe container gate):

| Benchmark / Gate | `v10.3` Host Run (`64 GiB /dev/shm`) | Final Recipe Container Gate (`16 GiB /dev/shm`) | Scope / Notes |
| :--- | :---: | :---: | :--- |
| `sm_80` Register Spill (`ptxas -v`) | **`0 B` (`341` kernels)** | **`0 B` (`341` kernels)** | Enforced at build time via `STRICT_SPILL=1` |
| `B1` (`c=1` Decode) | **`192.17 tok/s`** median (`176.05–204.06`) | **`179.83 tok/s`** median | `262K` regime (`+54.9%` vs `v10.0` `124.05`) |
| `B4` / `B5` (`c=32`, `t=0` / `t=0.7`) | **`1,549.47`** / **`1,550.46 tok/s`** | **`1,537.46`** / **`1,457.88 tok/s`** | Agent Hybrid `R-3`: `1,645.2` / `1,537.9 tok/s`; Mixed `R-1`: `1,180.1` / `1,156.7 tok/s` |
| `B6b` (`192` JSON + `12×6.5K` prefill) | **`0.87 s` JSON**, **`0` errors** (`23.02 s`) | **`0` errors** (`22.71 s`) | `192/192` strict JSON schema pass |
| `B7` (`117K` Prefill) | **`14,891.1 p-tok/s`** | **`14,289.3 p-tok/s`** | `exact` CED prefill (`0%` prefix pollution) |
| `252.5K` 6-Needle Extraction | **`13,812.1 p-tok/s`** (`18.28 s`, **`6/6`**) | **`13,340.0 p-tok/s`** (`18.93 s`, **`6/6`**) | `sum=3000`, `policy=240`, `code=389` PASS |
| `GSM8K` (`c=24`) | **`24/24 PASS`** (`4.22 s`) | **`24/24 PASS`** (`4.29 s`) | Parity verified w/ FP4 KV + MXFP4 Indexer + CED |
| Priority `-priority` Saturation + `256` KA | **`4.6 ms` header / `104.5 ms` TTFT** | **`4.67 ms` header / `104.57 ms` TTFT** (`0.373 s` max vs `5.807 s`) | `40/40` workers + `1/1` `-priority` PASS, `100%` JSON exact |
| Restart `/dev/shm` Prefix Recovery | **`120,832/120,867` (`100.00%`)** (`8.12 → 1.26 s`) | **`120,832/120,867` (`100.00%`)** (`8.39 → 0.90 s = 9.33×`) | `1,955`-tok short: `1,920/1,955` (`100%`, `17.51 MB` DMA) |
| Agent KV Isolation & Admin Controls | Cross-salt `0` leaks, `tombstone=2.00 ms` | Cross-salt `0` leaks, `tombstone=2.37 ms`, `PIN 99.56%` survival | OpenAI + Anthropic; `1,759,806`-tok eviction storm (`0 B` ephemeral offload) |
| Post-Stress Health | `[247, 331, 341, 307] MiB` free, `Mlocked=27.0 MiB` | `libsm80_kernels`, `io_uring`, **`Xid=0`** | `0` Tracebacks, `0 B` real-time NVMe KV writes |

---

## Requirements & Checkpoint Setup

- **GPUs**: 4× NVIDIA GPUs with `SM >= 8.0` and ~80 GiB VRAM each (~320 GiB total VRAM; e.g., 4× CMP 170HX, A100 80 GiB, H100/H200).
- **Host RAM**: 64 GiB minimum (`nvme` Engram mode), 128 GiB recommended (`hybrid` / `nvme-cache`), 256+ GiB for full in-RAM Engram + `64 GiB` persistent `/dev/shm` KV warehouse (`hybrid` or `ram`).
- **Storage**: `>= 500 GiB` free on NVMe SSD for the 476 GiB DeepSeek-V4.1-Flash checkpoint. Non-`ram` Engram modes use `O_DIRECT` + direct Linux `io_uring` syscalls. Real-time KV eviction never writes to SSD (`HDLAB_CAP_NVME_KV=0`).
- **Software**: Linux host, NVIDIA driver `>= 570`, `nvidia-container-toolkit`, Docker Engine + Docker Compose v2.

### Compatible Base Image Requirement (`CUSTOM_BASE_IMAGE`)

By default (`BASE_STAGE=custom-base`), `Dockerfile` layers HDLAB v10 over an external `CUSTOM_BASE_IMAGE` containing:
- **Python 3.12** (`/usr/local/lib/python3.12/dist-packages`), **CUDA 12.8+/13.0 devel** (`nvcc` required to compile `libsm80_kernels.so` and `libpcie_ar.so`), PyTorch (`cu130`), Triton, FlashInfer, and TileLang.
- **Pre-`#56741` DeepSeek-V4.1 package tree** (`vllm/models/deepseek_v4_1/`, i.e. upstream `<= 10e8d56`; upstream `cf1584f373d0` renamed `deepseek_v4_1` → `deepseek_v41`) plus the `ampere/{ampere_sparse,dsv41_wo_a}.py` SM8x sparse MLA backend (`ENABLE_SM80_PATCHES=1` can apply those Apache-2.0 base patches onto an unpatched `deepseek_v4_1` tree).

The `Dockerfile` verifies `/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere` at Layer 1 and fails closed on incompatible bases. For the full base-image contract and standalone-module vs. anchor-installer breakdown, see [`docs/BASE_AND_PATCH_ARCHITECTURE.md`](https://github.com/pora1245/hdlab-vllm-sm80/blob/main/docs/BASE_AND_PATCH_ARCHITECTURE.md).

Download **DeepSeek-V4.1-Flash-1017** (`MXFP8` linear + `MXFP4` experts) to an NVMe directory (`~476 GiB`, 48 safetensors shards, mount `:ro`):

```bash
MODEL_DIR="$(pwd)/DeepSeek-V4.1-Flash-1017"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir "$MODEL_DIR"
```

---

## Complete v10 Option Reference & Measured `4× CMP 170HX` Impact

Every tunable option exposed by `compose.yml`, `.env.example`, and `scripts/run.sh` is documented below alongside **what changes when toggled** and its **measured A/B delta on `4× CMP 170HX`** (with explicit `[regime]` tags where isolated or `v7`/`v8.2` `131K` A/B sweeps provide the baseline).

### 1. Slot Layout & Priority-Exclusive Lane (`32 + 1`)

The simplified v10 recipe replaces complex multi-tier lanes with **`32` shared batch worker slots** (`<SERVED_NAME>`) plus **`1` exclusive interactive slot** (`<SERVED_NAME>-priority`, `MAX_NUM_SEQS=33`).

| Option | Default | What Changes When Changed | Measured Result (`4× CMP 170HX`) |
| :--- | :---: | :--- | :--- |
| `PM_PROXY_WORKER_SLOTS` | `32` | Sets concurrent worker requests allowed into vLLM (`SlotGatekeeper`) | `32` workers saturate batch throughput (`1,549.47 tok/s` `B4`) without starving queues |
| `PM_PROXY_PRIORITY_SLOTS` | `1` | Reserves `N` slot(s) exclusively for `-priority` / `priority <= -10` requests | `40` saturated workers + `256` idle sockets: `-priority` proxy header **`4.6 ms`**, TTFT **`104.5 ms`** |
| `PM_PROXY_ENABLE_TIERS` | `0` | `0`: exposes `<model>` + `<model>-priority` (`32+1`). `1`: enables legacy extra sub-tier suffix routing | Default `0` keeps `/v1/models` clean (`2` model IDs) while retaining full gatekeeper protection |
| `HDLAB_PRIORITY_EXCLUSIVE` | `1` | `1`: scheduler pauses lower-priority decode steps while priority request runs. `0`: standard continuous batching | Reserved lane max **`0.66–0.80 s`** vs saturated worker **`5.88–6.20 s`** |
| `HDLAB_PRIORITY_MAX_EXCLUSIVE_S` | `15` | Caps continuous exclusive window before giving workers 1 fairness step (`0` = unlimited) | Prevents indefinite worker starvation during sustained `-priority` streaming |
| `PM_PROXY_MAX_IDLE_KA` | `128` | Caps persistent upstream HTTP keep-alive sockets cached per proxy | `64`-req burst (`4×16`) **`89.8%` GPU hit** in `20.09 s` under keep-alive load |
| `HDLAB_AFFINITY_MAX_BYPASS` | `8` | O(1) prefix-cache affinity reordering limit inside `PriorityRequestQueue` (`0` = strict FIFO) | Groups warm-prefix worker turns together while guaranteeing starvation bound `<= 8` bypasses |

### 2. Global FP4 KV & Indexer K MXFP4 (`262K` Context & VRAM Tiering)

| Option | Default | What Changes When Changed | Measured Result (`4× CMP 170HX`) |
| :--- | :---: | :--- | :--- |
| `HDLAB_GLOBAL_FP4_KV` | `1` | `1`: stores global MLA KV in FP4 (**`384 B/tok`**). `0`: falls back to **`584 B/tok`** | Hot HBM **`262K → 393K`** (**`+50%`**), Cold UVA **`5.27 → 3.46 GiB`** (**`-34.3%`**), `/dev/shm` **`+40%`** blocks (`225,216 → 160,896 B/blk`), `v10.0` `c=32` **`+11.4%`** over `v9.4` FP4 (`1,131 → 1,260`, `1,549.47` in `v10.3`) |
| `HDLAB_INDEXER_K_FP4` | `1` | `1`: quantizes sparse indexer keys to MXFP4 using `sm_80` kernels. `0`: higher-precision indexer K | Indexer K HBM bandwidth **`132 → 68 B/tok`** (**`-48.5%`**), group size **`21.8 KB <= 38,016 B`** (**`0 B` SWA padding**) |
| `HDLAB_INDEXER_K_FP4_LAYERS` | `all` | Selects layers quantized to Indexer K MXFP4 (`all` vs subset e.g. `l2_8_14`) | `all` applies the `-48.5%` HBM reduction across all 40 layers with `GSM8K 24/24` parity |
| `KV_CACHE_MEMORY` | `1150000000` | Explicit KV memory headroom setting on 80 GiB GPUs for `262,144` max context | Yields `1,017,561` logical tokens (`3.88×` @ `262K`), leaving `[247, 331, 341, 307] MiB` free VRAM post-stress |
| `HDLAB_CUDAGRAPH_MODE` | `FULL_DECODE_ONLY` | Uses 15 curated decode buckets `[1..192]` + auto top bucket instead of `FULL_AND_PIECEWISE` | CUDA graph VRAM drops **`2.21 → 0.56 GiB`** |
| `HDLAB_DECODE_LOGITS_CAP_MB` | `64` | Bounds decode logits workspace instead of allocating full 262K buffer | Saves **`-226 MiB`** VRAM per GPU at `262K` |
| `HDLAB_MXFP8_SCRATCH_MAX_ELEMS` | `38000000` | Caps persistent MXFP8 dequantization scratch tensor elements | Scratch shrinks **`300 → 72.48 MiB`**; RoPE cache capped at `MAX_MODEL_LEN` (`768 → 64 MiB`) |

### 3. KV Burger Write-Through Hot-HBM + Cold-UVA Tiering

| Option | Default | What Changes When Changed | Measured Result (`4× CMP 170HX`) |
| :--- | :---: | :--- | :--- |
| `HDLAB_KV_BURGER` | `1` | `1`: enables Write-Through Hot-HBM (`3072` blocks) + Cold-UVA mirror + async Cold→Hot promotion. `0`: Hot-HBM only | Write-Through eliminates `-13.3%` decode / `-30%` prefill cold penalty; restores 16-agent `64K` shared-root speedup from **`-37.3% → +0.5%`** |
| `HDLAB_KV_BURGER_HOT_BLOCKS` | `3072` | Hot HBM block pool size for frequently accessed sparse blocks | Defaults to `3072` when `HDLAB_GLOBAL_FP4_KV=1` (`2048` otherwise) |
| `HDLAB_KV_BURGER_ROOT_PROTECT_BLOCKS` | `64` | Protects first `N` root prefix blocks from Cold-UVA eviction | `200`-cycle eviction flood test recorded **`0` root cache pollution** |
| `HDLAB_KV_BURGER_PROMOTE_PER_STEP` | `256` | Max Cold-UVA blocks promoted back to Hot HBM per decode step | Balances Cold→Hot warming overhead vs decode step latency |
| `HDLAB_KV_BURGER_BYPASS_GATHER` | `1` | `1`: gathers directly from unified Hot/Cold table without extra staging copies | Removes redundant copy overhead during sparse attention |
| `HDLAB_KV_BURGER_MIN_ANCHOR_BYTES` | `38016` | Minimum block byte anchor required before activating KV Burger placement | Matches Indexer K MXFP4 `21.8 KB <= 38,016 B` zero-padding alignment |

### 4. Unpinned SHM Bounce-DMA, Persistent `/dev/shm` Warehouse & Agent KV Controls

| Option | Default | What Changes When Changed | Measured Result (`4× CMP 170HX`) |
| :--- | :---: | :--- | :--- |
| `HDLAB_OFFLOAD_UNPINNED_SHM` | `1` | `1`: stages `/dev/shm` transfers via fixed **pinned Bounce-DMA buffers** instead of mlocking the whole pool. `0`: legacy `cudaHostAlloc` | Pinned `Mlocked` RAM stays **`27.0 MiB`** even with `64 GiB` `/dev/shm` warehouse (prevents Linux OOM/mlock failures) |
| `HDLAB_BOUNCE_DMA_DOUBLE_BUF` | `1` | `1`: overlaps D2H/H2D DMA with host memcpy using `HDLAB_BOUNCE_DMA_THREADS=4` + `64 MiB` bounce (`HDLAB_OFFLOAD_BOUNCE_MB=64`) | `320 MiB (252K FP4)`: DMA load **`6.61 → 12.76 GB/s` (`1.93×`)**, store **`6.69 → 12.04 GB/s` (`1.80×`)**, **`172.24 ms`** DMA (**`1.599 s` E2E vs `18.01 s` cold = `11.3×`**), **`0%`** `c=8` `ITL p50` interference (`28.5 vs 28.6 ms`) |
| `HDLAB_PERSISTENT_SHM_KV` | `1` | `1`: persists deduplicated `/dev/shm` KV warehouse across container restarts using `PYTHONHASHSEED=42` + config/hash fingerprint check. `0`: ephemeral per boot | Container restart `120K`: **`120,832 / 120,867` (`100.00%`)** hit (`8.12 s → 0.63–1.26 s`); `1,955`-tok short: **`1,920 / 1,955` (`100.00%`, `0.42 → 0.23 s`, `0` CED rollback)** |
| `HDLAB_KV_OFFLOADING_SIZE` | `auto` | `auto`: dynamically sizes from `min(MemAvailable, cgroup_max) - engram_est - 24 GiB` (8 GiB steps, max `64 GiB`). `0`: disables CPU KV offload | Saves up to `64 GiB` (`~74M` replicated MLA tokens) safely without OOM |
| `HDLAB_KV_PIN_MAX_FRAC` | `0.15` | Caps fraction of GPU / `/dev/shm` KV pool lockable via `X-Hdlab-Kv-Policy: pin` or `/v1/admin/kv/pin` | `2.00 ms` namespace tombstone (`/v1/admin/kv/tombstone`), `0 B` ephemeral offload, **`99.6%` PIN survival** after `1.76M`-token eviction storm, `0` cross-salt leaks `[v10 · 262K FP4]` |

### 5. P/D Step Separation, Dynamic Throttle & Prefill CED

| Option | Default | What Changes When Changed | Measured Result (`4× CMP 170HX`) |
| :--- | :---: | :--- | :--- |
| `HDLAB_PD_STEP_SEPARATION` | `1` | `1`: separates heavy prefill chunks (`HDLAB_ACTIVE_DECODE_PREFILL_CHUNK=1024`) from decode bursts (`HDLAB_DECODE_STEPS_PER_PREFILL=2`) when decoders are active. `0`: unseparated mixed steps | Active decode `ITL p99` **`717.6 → 170.3 ms` (`-76.3%`)**; mixed `120K` TTFT **`20.47 → 15.14 s` (`+35%`)**; `192/192` JSON + `12/12` `6.5K` prefill **`0` errors** |
| `VLLM_DYNAMIC_CONCURRENCY_THROTTLE` | `1` | Dynamically throttles admissions above `VLLM_MIN_DYNAMIC_RUNNING=8` if decode step time exceeds `VLLM_TARGET_MAX_DECODE_STEP_MS=90` ms | Protects interactive tail step latency under extreme KV pressure |
| `HDLAB_PREFILL_CED_MODE` | `exact` | `exact`: `2,560`-tok (`+128`) 40-layer tail, exact math, async SWA stamping/rollback. `fast`: `128`-tok tail. `off`: full 40 layers | `exact` delivers `14,891 p-tok/s` (`117K`) / `13,812 p-tok/s` (`252.5K` 6-Needle, `6/6` PASS) with `0%` prefix pollution (`SYN_32K 16,265` vs `~9,100` `off`) |

### 6. DSpark Sampling & SM80 Kernel Switches (Including Verified Default-`0` Switches)

| Option | Default | What Changes When Changed | Measured Result (`4× CMP 170HX`) |
| :--- | :---: | :--- | :--- |
| `HDLAB_V2_GREEDY_ARGMAX` + `HDLAB_XGRAMMAR_PREWARM` + `HDLAB_ADAPTIVE_SM80_KERNEL` + `HDLAB_DSPARK_FAST_CTX_KV` | `1` | Enables TP-local greedy/Gumbel sampling, XGrammar prewarm, SM80 adaptive verification kernel, and fast DSpark KV copy | Together **`+56.5%` on `B1 c=1`** (`v9.4 → v10.0`) `[v10 · 262K FP4]` and cold JSON TTFT **`730 → 260 ms`**. Greedy + C++ Gumbel beats `probabilistic` by **`+9%..+11%` at `c=32`** (`1,558–1,579` vs `1,383–1,413 tok/s`) |
| `HDLAB_ADAPTIVE_FASTPATH` | `1` | CPU-known adaptive verification offsets + uniform indexer fast path | `[v8.2 · 131K FP8 A/B]`: **`+10.1 tok/s` `c=1` median** (`292.9 vs 282.8`), **`+3.0%` `c=32`** (`1,462.8 vs 1,420.7`) |
| `HDLAB_MXFP8_SMALL_SM_M128` + `_TUNE` | `1` | Uses measured `M=97..128` & DSpark plans on 108/110-SM ranks (zero-diff fallback on 128-SM) | `[1-GPU 108/128-SM + v8.2]`: `108-SM` `227/227` PASS, **`-288.2 µs` `M=16`**, **`-970.3 µs` `M=112`**; `128-SM` `0` changed plans |
| `HDLAB_MHC_FN_BF16_CACHE` | **`0`** | Caching BF16 mHC linear normalization weights vs computing dynamically | `[v10 · 262K FP4 A/B]`: enabling `=1` measured **`-0.09%` `c=32`**, **`-4.8%` `252K` prefill**, and **`-86 MiB/GPU` VRAM** → **Keep `0`** |
| `HDLAB_PLD_SUFFIX_HYBRID` | **`0`** | Prompt-lookup-decoding suffix hybrid proposer | `[v10 · 262K FP4 A/B]`: enabling `=1` measured **`-1.4% to -4.2%`** on Agent Hybrid (`R-3`) → **Keep `0`** |
| `HDLAB_SM80_MID_M_BM32` | **`0`** | 32-row dense tiles for hot experts in mid-M MXFP4 MoE | Isolated kernel `[1-GPU 108-SM]` fast (`1.466–1.493×` hot), but live `c=32` `[v8.2 · 131K FP8 A/B]` measured **`-3.0%`** (`1,418.7 vs 1,462.8`) → **Keep `0`** *(opt-in)* |
| `HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS` | **`0`** | 2-hop butterfly PCIe AllReduce for small `M <= N` (`test_pcie_hier`: `21/21` PASS) | `[4-GPU PCIe microbench]` on `NODE`: **`39.6–54.2 µs`** vs FlashInfer `TRUE_RING` **`10.3–12.5 µs`** (`+264%..+341%` slower) → **Keep `0`** |
| `HDLAB_SM_EPLB` | **`off`** | Bounded synchronous expert swaps for mixed-SM cards (`off` on uniform-SM GPUs) | `[v8.2 · 131K FP8 A/B]`: `on` gave **`+0.5%` `c=32`** (`1,470.3 vs 1,462.8`) but **`-3.9%` `c=1`** (`276.9 vs 288.1`) → **Keep `off`** *(opt-in)* |

### 7. Engram 5-Mode Offloading (`HDLAB_ENGRAM_MODE`) & PCIe Topology (`HDLAB_PCIE_AR_IMPL`)

> Note: The 5-mode Engram RAM vs. throughput sweep below was benchmarked under the **`[v7 · 131K FP8 · 16 GiB CPU KV]`** baseline (except `v10`'s `hybrid` `262K` default documented in the main table above).

| `HDLAB_ENGRAM_MODE` | Host RAM Required | Placement | Engram RSS (`kv=0`) | Warm Boot | Measured Throughput (`4× CMP 170HX`) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `ram` | 256+ GiB | L1 RAM / L14 RAM (`RAM_HOST_GATHER=1`) | ~190 GiB (`204.2 GiB`) | ~563 s | Baseline (`100%`, `0 ULP`) |
| `hybrid` *(default)* | 128–256 GiB | L1 RAM / L14 NVMe + 1 GiB/rank cache | ~98 GiB (`128.5–131.2 GiB` w/ 16G KV) | ~467 s | **`c=32 1,488.2 tok/s`** (v7 preset table; saves **~73–90 GiB** RAM) |
| `balanced` | 128 GiB | L1 R2-3 RAM, R0-1 NVMe / L14 NVMe + 2 GiB/rank cache | ~58 GiB (`~108 GiB`) | ~439 s | `c=32` ~93%, 32K prefill ~96% |
| `nvme-cache` | 96–128 GiB | L1 & L14 NVMe + 2 GiB/rank cache + TP4 head interleave | ~13–22 GiB (`~63 GiB`) | ~429 s | `c=32` ~90% (miss rates ~39.7%) |
| `nvme` | 32–64 GiB | Pure NVMe (`cache=0`) + TP4 head interleave | ~5.7 GiB (`20.5 GiB` post-evict) | **~355 s** | **`c=32 1,325.3 tok/s` (`91%`)**, **`32K` `8,111 tok/s` (`99%`)** |

Check `nvidia-smi topo -m` for `HDLAB_PCIE_AR_IMPL` (`auto` default picks `ce-int8` on `NODE`/`PHB`/`PIX`, `ce-int8-hier` on 2+2 `PXB`, and `off` on NVLink `NV*`). On `4× CMP 170HX` (`NODE`), `ce-int8` handles `48..3072` rows with ~2× less PCIe traffic than BF16.

---

## Quick Start

### 1. Configure & Build

```bash
git clone https://github.com/pora1245/hdlab-dsv41f-recipe.git
cd hdlab-dsv41f-recipe
cp .env.example .env
# Edit MODEL_DIR, GPU_DEVICES, CUSTOM_BASE_IMAGE (prepatched DeepSeek-V4.1 vLLM image), HDLAB_ENGRAM_MODE
docker compose build
```

You can toggle compile-time modules via `--build-arg` (e.g., `ENABLE_PCIE_AR=0` on NVLink SXM, `ENABLE_PM_EXCLUSIVE=0` to omit the priority scheduler, `STRICT_SPILL=1` to enforce `0 B` register spill via `ptxas -v`).

### 2. Start & Call the `32 + 1` Endpoint

```bash
# With Docker Compose:
docker compose up -d

# Or with the standalone launcher (supports --clear-warehouse to reset persistent SHM KV cleanly):
./scripts/run.sh start
./scripts/run.sh restart --clear-warehouse
```

Verify exposed models (`32` batch slots + `1` `-priority` interactive slot):

```bash
curl -s http://127.0.0.1:8000/v1/models | jq '.data[].id'
# "deepseek-v4.1-flash"           -> 32 shared worker slots
# "deepseek-v4.1-flash-priority"  -> 1 reserved interactive priority-exclusive lane
```

---

## Agent KV Admin APIs (`X-Hdlab-*` & `/v1/admin/kv/*`)

When `HDLAB_PRIORITY_PROXY=1` and `HDLAB_KV_OFFLOADING_SIZE!=0` are enabled, `pm_proxy.py` exposes request-level namespace isolation, ephemeral bypass, TTL pinning, and localhost-only admin controls across OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) routes:

### Request Headers

- **Namespace isolation (`X-Hdlab-Namespace: <ns>`)**: overwrites `"cache_salt"` with a server-owned unguessable salt (`hdlab:<ns>:v<epoch>:<16-hex-nonce>`). Any unauthenticated body `"cache_salt"` without this header is sandboxed as `"raw:<value>"` (`0` cross-salt leaks).
- **Zero-offload scratch turns (`X-Hdlab-Kv-Policy: ephemeral`)**: forces a unique `ephemeral:<uuid4>` salt and `max_offload_tokens=0` (`0 B` GPU prefix cache / `/dev/shm` writes).
- **Bounded TTL pinning (`X-Hdlab-Kv-Policy: pin` + optional `X-Hdlab-Kv-Pin-Ttl: <10..86400>`)**: pins finished-request prompt blocks across Global MLA, Indexer, SWA tail, and Compressor up to `HDLAB_KV_PIN_MAX_FRAC=0.15` (`15%` pool cap; emergency-evicted on OOM).
- **Background prefill queue (`X-Hdlab-Prefill-Queue: background`)**: routes background warmups to `bg_prefill` (`priority=30`, `PM_PROXY_BG_PREFILL_SLOTS=1`).

### Localhost-Only Admin Endpoints (`127.0.0.1` / `::1`)

- **Inspect epochs, prefetch counters & slots**: `GET /v1/admin/kv/status`
- **Invalidate a namespace immediately (`~2 ms`, zero impact on in-flight requests)**:
  ```bash
  curl -sf http://127.0.0.1:8000/v1/admin/kv/tombstone \
    -H 'Content-Type: application/json' -d '{"namespace":"<agent-id>"}'
  ```
- **Pin critical prefixes via 1-token warmup (`ttl_s` `10..86400`)**:
  ```bash
  curl -sf http://127.0.0.1:8000/v1/admin/kv/pin \
    -H 'Content-Type: application/json' \
    -d '{"model":"deepseek-v4.1-flash","namespace":"<agent-id>","ttl_s":3600,"messages":[{"role":"system","content":"..."}]}'
  ```
- **Warm reload (`/dev/shm` → GPU HBM, forced `priority=30`, `async: true|false`)**:
  ```bash
  curl -sf http://127.0.0.1:8000/v1/admin/kv/prefetch \
    -H 'Content-Type: application/json' \
    -d '{"model":"deepseek-v4.1-flash","namespace":"<agent-id>","ttl_s":120,"async":true,"messages":[{"role":"system","content":"..."}]}'
  ```

> Note: There are no `/v1/admin/kv/drop` or `/v1/admin/kv/unpin` endpoints. Use `POST /v1/admin/kv/tombstone` for instant invalidation; pinned prefix groups expire by `ttl_s` or epoch bump.

---

## Verification, Quality Scope & Shutdown

```bash
# Live endpoint check (runs image's verify_all.sh + 32+1 /v1/models + /v1/admin/kv/status check):
URL=http://127.0.0.1:8000 ./scripts/verify.sh
GSM8K_FILE=/path/to/gsm8k.jsonl STRICT=1 ./scripts/verify.sh

# Clean shutdown (120s grace period for persistent SHM warehouse flush + Engram release):
./scripts/run.sh stop        # or: docker compose down -t 120
```

- **Bundled vs. Extended Quality Evaluation**: `scripts/verify.sh` and the release regression gates validate `0 B` kernel spill (`STRICT_SPILL=1`), deterministic completion, `GSM8K` (`c=1` `12/12`, `c=24` `24/24`), `252.5K` 6-Needle + policy + code extraction (`6/6`), strict JSON schema concurrency (`192/192`), zero-pollution CED prefix-cache replay, and arbitrary user-provided JSONL checks via `GSM8K_FILE=...`. Broader multi-domain academic benchmarks (e.g., full MMLU-Pro, LiveCodeBench/HumanEval+, LongBench, or open-ended multilingual grading comparing `Global FP4 KV` vs `FP8 KV`) are not bundled in this repository and should be evaluated on target workloads.

- **Related Repository**: [pora1245/hdlab-vllm-sm80](https://github.com/pora1245/hdlab-vllm-sm80) (`main` unifies SM80 FP4/KV Burger/Bounce-DMA/Warehouse kernels and the `32+1` priority-exclusive scheduler/proxy).
- **License**: **Apache License 2.0** (zero AGPL/GPL quantization dependencies).
