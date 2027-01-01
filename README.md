<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-readme-hero-dark-1600x420.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-readme-hero-light-1600x420.svg">
  <img alt="BloodEngine — Native Hardware-First LLM & Omnimodal Inference in Blood (v0.0.28)" src="docs/assets/banner-readme-hero-dark-1600x420.svg" width="100%">
</picture>

<br>

<a href="https://github.com/anomalyco/blood"><img src="docs/assets/badge-written-in-blood.svg" alt="Written in Blood v0.0.28 · Zero GC" height="28"></a>
<a href="docs/METAL.md"><img src="docs/assets/badge-engine-metal.svg" alt="Engine 01 · Apple Metal 3 + 4 NAX" height="28"></a>
<a href="docs/CUDA-SPARK.md"><img src="docs/assets/badge-engine-spark.svg" alt="Engine 02 · DGX Spark GB10 · RoCEv2" height="28"></a>
<a href="docs/CUDA-BLACKWELL.md"><img src="docs/assets/badge-engine-blackwell.svg" alt="Engine 03 · Blackwell GB300 & PRO 6000" height="28"></a>
<a href="docs/CAMPAIGN-MATRIX.md"><img src="docs/assets/badge-verified-0ulp.svg" alt="0-ULP Silicon Verified" height="28"></a>

<p>
  <a href="https://bloodengine.ai"><strong>Website</strong></a> ·
  <a href="https://bloodengine.ai/zh/">中文</a> ·
  <a href="https://bloodengine.ai/kr/">한국어</a> ·
  <a href="https://bloodengine.ai/jp/">日本語</a> ·
  <a href="https://bloodengine.ai/ru/">Русский</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/CLI-FLAGS.md">CLI Contract</a> ·
  <a href="docs/CAMPAIGN-MATRIX.md">Silicon Matrix</a> ·
  <a href="https://bloodengine.ai/llms.txt"><code>llms.txt</code></a> ·
  <a href="#license-attribution--provenance">License &amp; Attribution</a>
</p>

<p>
  <strong>Native, hardware-first LLM and omnimodal inference engine written in <a href="https://github.com/anomalyco/blood">Blood</a> (<code>v0.0.28</code>)</strong> — uniting one memory-safe, zero-GC, compile-time zero-allocation control plane with three dedicated silicon execution engines behind a single <code>~150 ns</code> C11 Engine ABI v2 crossing.
</p>

<p>
  <sub>Engineered by <a href="https://github.com/jjang-ai"><strong>Jinho "Eric" Jang</strong></a> (<a href="https://x.com/dealignai"><code>@dealignai</code></a>) and <a href="https://github.com/Blackwellboy"><strong>Blackwellboy</strong></a> (<a href="https://github.com/Blackwellboy"><code>@Blackwellboy</code></a>)</sub>
</p>

</div>

---

## Silicon Targets at a Glance

| Layer / Engine | Target Silicon & Fabric | Compilation & Verification Gate | Signature Hardware Capabilities |
|---|---|---|---|
| **Blood Core**<br>`pkg/{core,formats,runtime,serve,cli}` | Cross-platform control plane (`Blood v0.0.28`, zero GC, generational safety) | **`223 / 223` workspace tests PASS** · `0` lint findings · `@budget(max_heap_allocs: 0)` | `1.33–79.07 ns` `@derive(std.SoA)` hot paths, `linear struct` DMA tickets, Rule-0 6-lane SpecDec, MFlashKV 4K-delta SSD cache, Strata 3-tier MoE, 5-Door HTTP/1.1+SSE server |
| **01 · Metal Engine**<br>[`pkg/metal`](pkg/metal) · [`native/metal`](native/metal) | **Apple Silicon M1–M5 Max / Ultra**<br>Metal 3.2 `simdgroup_matrix` + Metal 4.0 M5 NAX/MPP | **`583 / 583` dual-target AOT PSOs** · `< 1.0 ms` startup · `0` warnings · `100% MaxT=1024` · `0` `AGX_G17S` hazards | Default `Q8_0` (`INT8`) KV, hardware M5 NAX `INT8×INT8→INT32` & `BF16`, zero-copy `pread` + `F_NOCACHE` arenas (`0 MiB` page-cache bloat), 1-CommandBuffer Sparse MoE, full Metal 3.2 parity |
| **02 · CUDA Spark Engine**<br>[`pkg/cuda_spark`](pkg/cuda_spark) · [`native/cuda/spark`](native/cuda/spark) | **1× / 2× / 3× / 4× NVIDIA DGX Spark**<br>`GB10` (`sm_121a`/`sm_121f`), 128 GiB LPDDR5X UMA, 200–800 GbE ConnectX-7 RoCEv2 | **`1,305 / 1,305` kernels @ `0` spills / `0 B` stack / `0` warnings** · `718/718` PDL clean · `32/32` host suites PASS | Default `FP8 E4M3` KV (`FP4Paged` `890 B/tok` 1M MLA), switchless 2-hop RoCEv2 ring (`13.77 µs` 4× AR) & `3×` Open-Chain, `NVFP4 OMMA.SF` & `MXFP8 QMMA.SF`, `io_uring` `O_DIRECT` `190 GiB` Engram |
| **03 · CUDA Blackwell Engine**<br>[`pkg/cuda_blackwell`](pkg/cuda_blackwell) · [`native/cuda/blackwell`](native/cuda/blackwell) | **DGX Station GB300 & B300** (`sm_103a/f`), **B200** (`sm_100a`), **RTX PRO 6000** (`sm_120a`, 96 GB GDDR7) | **`1,223 / 1,223` multi-arch compilations @ `0` spills / `0 B` stack** · **`20 / 20` live hardware verify PASS** on GB300 & PRO 6000 | `5,784 GB/s` HBM3e & `1,585.8 GB/s` (`88.5%` peak) GDDR7 `split5` PDL GEMV, `tcgen05`/TMEM + `OMMA.SF` (`144.7 TF/s`), zero-sync strided MoE, per-GPU heterogeneous `sm_103a` + `sm_120a` isolation |

---

## Single-Crossing Architecture

Blood owns every stateful control-plane subsystem — tensor-header format resolution, advisory memory placement, prefix caching, speculative tree scheduling, continuous ragged batching, BPE tokenization, grammar FSMs, and HTTP/SSE serving — while native Metal and CUDA libraries remain strictly behind a clean-room C11 boundary ([`native/include/bloodengine_abi.h`](native/include/bloodengine_abi.h)).

```mermaid
flowchart TB
    subgraph BLOOD["Blood v0.0.28 Core — Zero-GC · @budget(max_heap_allocs: 0) · @derive(std.SoA)"]
        direction LR
        SERVE["5-Door HTTP/1.1 + SSE<br/>OpenAI · Responses · Anthropic · Ollama<br/>79.07 ns JSON Schema FSM"]
        SCHED["Rule-0 Adaptive SpecDec<br/>DFlash2 · DFly2 · DSpark · MTP<br/>LiLiCorr · Eagle-3 · 12.72 ns SAM"]
        CACHE["MFlashKV & Strata Storage<br/>14.70 ns SIMD Prefix · 4.49 ns Evict<br/>13.41 ns 3-Tier SSD MoE · 1.33 ns Engram"]
        FMT["Per-Tensor Codec Planner<br/>35+ Formats · All 31 GGUF<br/>Advisory Memory (Never Blocks Load)"]
    end

    ABI[["C11 Engine ABI v2 — Single ~150 ns Crossing · linear struct Handles · defer keep(buf)"]]

    subgraph SILICON["Dedicated Native GPU Execution Backends"]
        direction LR
        METAL["01 · Apple Metal 3.2 + 4.0 NAX<br/>583 AOT PSOs (<1.0 ms load)<br/>Q8_0 KV · F_NOCACHE SSD Arenas"]
        SPARK["02 · 1x–4x NVIDIA DGX Spark GB10<br/>1,305 Zero-Spill sm_121a Kernels<br/>Switchless ConnectX-7 RoCEv2 + io_uring"]
        BWELL["03 · NVIDIA Blackwell Datacenter/Pro<br/>1,223 Zero-Spill sm_100a/103a/120a<br/>GB300 HBM3e · B300 · RTX PRO 6000 GDDR7"]
    end

    BLOOD ==> ABI
    ABI ==> METAL
    ABI ==> SPARK
    ABI ==> BWELL
```

---

## Live-Verified Hardware Benchmarks

> [!NOTE]
> All throughput and latency figures below are **live silicon measurements** (median of $\ge 3$ probes after warmup, clock/thermal-monitored, greedy `0-ULP` token invariance verified against exact `M=1` / FP64 references). Kernel-verified subsystems awaiting full multi-node checkpoint sweeps are explicitly labeled as such.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-throughput-scaling-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/chart-throughput-scaling-light.svg">
  <img alt="Live Decode Throughput — Autoregressive (T=0) vs Rule-0 0-ULP SpecDec Scaling" src="docs/assets/chart-throughput-scaling-dark.svg" width="100%">
</picture>
</div>

### 1. NVIDIA DGX Spark GB10 (`sm_121a`, `1× / 2× / 3× / 4×` Switchless ConnectX-7 RoCEv2)

| Model & Architecture | Weight Format | Topology | Cold Prefill | AR Decode (`T=0`) | Rule-0 SpecDec (`0-ULP`) | Key Hardware Receipt |
|---|---|---:|---:|---:|---:|---|
| **`Muse-Glimmer-1.5-30B`** | `JANGH2` (2b `FWHT-32`) | `4×` Ring (`TP=4`) | **`5,914 tok/s`** | `55.72 tok/s` | **`408.76 tok/s`** (`DFlash2`) | `7.34×` SpecDec, `13.77 µs` 4 KB RoCEv2 AR |
| **`Muse-Glimmer-1.5-30B`** | `JANG_4M` (4b g64) | `4×` Ring (`TP=4`) | **`5,900 tok/s`** | `39.25 tok/s` | **`339.60 tok/s`** (`DFlash2`) | `8.65×` SpecDec, `B=16` `223.0 tok/s`, `4×` SSD `28.5 ms` |
| **`Muse-Glimmer-1.5-30B`** | `JANGH2` (2b `FWHT-32`) | `1×` UMA (`TP=1`) | **`2,282 tok/s`** | `18.88 tok/s` | **`189.84 tok/s`** (`DFlash2`) | `11.88 GB` resident, Fast-Pages `+10%` BW |
| **`LFM2.5-8B-A1B`** (ShortConv + 32E) | `GGUF Q4_K_M` | `1×` UMA (`TP=1`) | **`3,666 tok/s`** | `151.21 tok/s` | **`155.55 tok/s`** | `16.46×` Expert-Grouped FP8 TC prefill |
| **`Hy4.1-Flash`** (`512E` LatentMoE) | `NVFP4` + `119 GiB` Engram | `2×` Direct (`TP=2`) | **`4,826 tok/s`** | `37.59 tok/s` | **`95.33 tok/s`** (`DFly2.1+SAM`) | `3-Sub` Graph, `71/71` `0-ULP`, `20.8 s` `O_DIRECT` load |
| **`Qwen4-35B-A3B`** (`256E` GDN+QSA+mHC) | `JANGHT2.3` / `JANG_4M` | `1×` UMA (`TP=1`) | — | `62.32 tok/s` | **`75.59 tok/s`** (`Native MTP`) | Quad-format `0-ULP` (`JANGHT` / `JANG` / `GGUF` / `EXL3`) |
| **`Ling-3.3-Flash`** (`512E` 63L KDA+MLA) | `JANGT1.5` (1.5b trellis) | `3×` Open-Chain | **`953 tok/s`** | `20.66 tok/s` | **`56.74 tok/s`** (`DSpark`) | Switchless 3-node open chain (`0` switch, `98.1%` code acc) |
| **`Muse-Glimmer-1.5-30B`** | `GGUF UD-Q4_K_XL` / `EXL3 4.0` | `2×` Direct (`TP=2`) | **`3,809` / `3,588`** | `24.94` / `19.50` | **`42.78 tok/s`** (`1×` GGUF) | Native GPU `.trellis` (`18.2×` load) & `DP4A` GGUF (`1.96×` TP2) |
| **`DeepSeek-V4.1-Flash`** (`384E` MLA) | `JANGHT1.4` + `190 GiB` SSD | `1×` UMA (`TP=1`) | **`1,333 tok/s`** | `22.51 tok/s` | **`38.81 tok/s`** (`DSpark`) | Live `190 GiB` `io_uring` NVMe Engram, `0.00 MB` page-cache Δ |

*Additional wired Spark frontier runtimes (`0` register spills, strict PDL clean, live GB10 FP64 & `M=1 == M=8` `0-ULP` kernel-verified; full multi-node checkpoint sweeps in progress):* **`GLM-5.4`** (`106` eff. `LoopSparse` layers, `30/30` 0-spill kernels, `33/33` live GB10 tests PASS) and **`Kimi-K3.1-Pro`** (`93L`, `896E` Ragged-`JANGT` + `69L` KDA + `24L` DSA-MLA + `AttnRes`, `42/42` 0-spill kernels, `51/51` live GB10 tests PASS).

### 2. Apple Silicon Metal 4.0 NAX & Metal 3.2 (`Apple M5 Max`, 40-Core GPU, 128 GiB UMA)

| Model & Architecture | Weight Format | Cold Prefill (M5 NAX) | AR Decode | Rule-0 SpecDec (`0-ULP`) | Metal 3.2 (`NO_NAX`) & Storage Notes |
|---|---|---:|---:|---:|---|
| **`Qwen3-VL-2B`** (Vision-Language) | `4-bit` Affine | — | — | **`388.2 tok/s`** (`SAM`) | **`390.9 tok/s`** Metal 3.2 · `64/64` `0-ULP` VL cache parity |
| **`OLMoE-1B-7B`** (`64E` Sparse MoE) | `GGUF Q4_K_M` | **`6,906 tok/s`** | **`342.7 tok/s`** | — | Single-CommandBuffer zero-host-sync GGUF MoE |
| **`MiniCPM5-2B`** + `DSpark` | `MLX` / `GGUF Q8_0` | **`12,606 tok/s`** | `141.6–180.0 tok/s` | **`295.8 tok/s`** (`449.9` CLI) | `80,703 tok/s` 4-turn RAM · `B=8` `748.4 tok/s` · M3.2 `208.0 tok/s` |
| **`LFM2.5-24B-A2B`** (`ShortConv` + `64E`) | `JANGH2` (`FWHT-32`) | — | `186.4 tok/s` | **`259.6 tok/s`** (`BakerSam`) | M3.2 `177.2 tok/s` · `48/48` `0-ULP` PASS |
| **`DeepSeek-V2-Lite`** (`64E` Absorbed MLA) | `4-bit` (`7.6 MB` KV) | **`4,008 tok/s`** | **`216.2 tok/s`** | — | `42×` MLA KV savings · `B=8` `526.8 tok/s` · M3.2 `142.6 tok/s` |
| **`Gemma-4-E2B-it`** (12L Audio Conformer) | `MXFP4` / `4-bit` | **`7,301–8,654 tok/s`** | **`201.3 tok/s`** | — | Speech Conformer **`164.3×` RTFx** (`21.9 ms`, `48/48` M5 == M3.2) |
| **`Qwen4-35B-A3B`** (`256E` GDN+QSA+PLE) | `JANG_6M` / `JANGHT2.3` | **`5,596 tok/s`** | `103.2 tok/s` | **`166.7 tok/s`** (`DFlash2`) | **`23.5 ms`** Warm SSD TTFT (`6.3×`), `24,806 tok/s` 4-turn prefix |
| **`Qwen3-4B`** (33 KiB `BeIqGrids` I-Quant) | `GGUF IQ4_XS` | **`5,550 tok/s`** (`9.53×`) | **`135.8 tok/s`** (`4.98×`) | — | Metal 3.2 **`1,420 tok/s` PF (`43.47×`) / `137.3 tok/s` Dec** |
| **`Gemma-4-26B-A4B`** (`128E` Parallel MoE) | `OCP MXFP4` (`12.5 GB`) | **`1,419 tok/s`** | **`132.2 tok/s`** | — | `854 ms` load · Metal 3.2 **`1,274 PF / 132.5 Dec`** (`24/24` exact!) |
| **`Qwen3.5-4B`** / **`Qwen3-4B`** | `NVFP4` / `MXFP8` / `EXL3` | **`7,205` / `7,970` / `5,782`** | **`158.0` / `104.9` / `79.3`** | — | Native compressed GPU `.trellis` & hardware microscale decode |
| **`Nanbeige4.3-33B`** (`num_loops=2`, 44-pass) | `JANG_4D` | — | `22.7 tok/s` | **`41.4 tok/s`** (`SAM M=5`) | `1.82×` looped-layer batch verification (`0-diff`) |

### 3. NVIDIA Blackwell Datacenter (`GB300` `sm_103a`) & Workstation (`RTX PRO 6000` `sm_120a`)

All **`1,223 / 1,223`** multi-architecture kernel compilations (`sm_100a;103a;103f;120a`) pass with **`0` warnings, `0 B` stack frame, and `0 B` spills**, and **`20 / 20`** `be_blackwell_verify` hardware subsystems pass live on both silicon classes:

| Verified Blackwell Subsystem | `DGX Station GB300` (`sm_103a`, 250–288 GB HBM3e) | `RTX PRO 6000 Blackwell` (`sm_120a`, 96 GB ECC GDDR7) | Parity & Architecture Notes |
|---|---|---|---|
| **5-Way Horizontal `split5` PDL BF16 GEMV** | **`34.82 µs` · `5,784 GB/s`** (`5,108 GB/s` co-resident) | **`127.01 µs` · `1,585.8 GB/s`** (**`88.5%`** physical GDDR7 peak) | Zero-cuBLAS `L1::no_allocate`, `0-ULP` `M=1 == 4 == 8 == 16` |
| **Block-Scaled `NVFP4 OMMA.SF` / `MXFP8 QMMA.SF`** | Dynamic `libcublas` `tcgen05`/TMEM `M_PAD=8` zero-copy | **`144.7 TFLOP/s`** (`NVFP4`) · **`99.6 TFLOP/s`** (`MXFP8`) | Bank-conflict-free `64×64` tile (`fp64 err = 7.63e-6`) |
| **Zero-Host-Sync Strided Overflow MoE (`2,048` routes)** | **`119.36 µs`** | **`196.10 µs`** (**`2.71×`** vs `530.82 µs` host-sync) | `cublasGemmStridedBatchedEx` + `m16n8k16` TC, CUDA-Graph safe |
| **Compact 4-Bit Affine `LM Head` (`[65536, 2048]`, `M=4`)** | Verified `0-ULP` `M=1 == 4 == 8 == 16` | **`69.38 µs` · `1,096 GB/s`** (**`2.48×`** vs `172.22 µs` BF16) | Keeps discrete GDDR7 `D=3` MTP heads bandwidth-bound |
| **Split-KV Gated SDPA (`seq=4097`) & Q8 QSA (`137` blk)** | **`45.28 µs`** SDPA · **`34.85 µs`** QSA gather | **`41.38 µs`** SDPA · **`34.94 µs`** QSA gather | Odd unaligned lengths (`137`, `1025`, `4097`) vs FP64 exact |
| **2-Phase L2-Resident TC WY Chunked GDN (`T=4097`)** | **`933.28 µs`** (`y_err=1.22e-4`, `st_err=3.28e-7`) | **`862.30 µs`** | `Hv=32, Dv=128` linear-attention cold prefill |
| **9-Launch Zero-cuBLAS PDL Decode Graph** | **`44.13 µs`** | **`38.11 µs`** | **`256 / 256` tokens `0-ULP`** `AR (M=1 Graph+PDL) == MTP (M=4)` |

<br>

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-silicon-efficiency-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/chart-silicon-efficiency-light.svg">
  <img alt="Achieved Silicon Bandwidth & Sub-80ns Zero-Alloc Blood Control Plane" src="docs/assets/chart-silicon-efficiency-dark.svg" width="100%">
</picture>
</div>

---

## 35+ Per-Tensor Weight Formats & All 31 GGUF Codecs

BloodEngine resolves weight formats **strictly per projection** from actual tensor headers and dimensions (`pkg/formats/detect.blood`, `pkg/formats/gguf.blood`) — never assuming uniform bitwidths across a layer, router, embedding, shared expert, or `lm_head`:

| Codec Family | Live Native GPU Formats (Zero CPU/BF16 Expansion) |
|---|---|
| **All 31 GGUF v3 Codecs + Dynamic 2.0 (`UD-*`)** | Dense `F32`, `F16`, `BF16`; Legacy `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`; K-Quants `Q2_K`–`Q8_K`; **Importance Lattice `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`** (via **33 KiB GPU-resident `BeIqGrids`**); Ternary/Binary/Microscale `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`; Unsloth Dynamic 2.0 mixed 3D MoE recipes |
| **`JANG` / `JANGH` v2 / `JANGT` v1 / `JANGHT`** | `JANG` / MLX Affine (`2/3/4/5/6/8-bit`, `gs=32/64/128`, `BF16`/`F16`/`F32` scales); **`JANGH` v2** (`.tq2_packed` `OddCubicV2` `2/3/4/6/8-bit` + `FWHT-32`, 2D & 3D MoE); **`JANGT` v1** (`1.0–3.0 bpw` 12-bit state trellis + `FWHT-128` + original-basis `F16` outliers); **`JANGHT`** (`1.4 / 1.5 / 2.3 / 2.4 / 3.0`) per-tensor hybrids |
| **ExLlamaV3 `EXL3` (`1.0–8.0 bpw`)** | Native compressed GPU `.trellis` across integer (`1..8 bpw`) and half-integer (`1.5, 2.5, 2.75, 3.5, 4.5 bpw`) bitrates (`3INST` / `MCG` / `MUL1` 256-state tail-biting rings + Sylvester `FWHT-128` + 1D row-trellis embeddings/PLE) — bit-exact between Metal and CUDA |
| **Block-Scaled Float & Lossless Packing** | **NVIDIA `NVFP4`** (`ModelOpt` `.weight_scale_2`, `Compressed-Tensors` reciprocal global scale, MLX `/2688`), **OCP `MXFP4`** & **`MXFP8`** (`UE8M0` block-32), **`FP8 E4M3`** (`128×128` block / per-channel / `TorchAO`), **Lossless `BF12`** (`1.5 B/param` BF16 = `133.8%` effective GB10 bus bandwidth) |
| **Ternary Hadamard & Ecosystem Quants** | **Prism `Bonsai`** (`FWHT-512` / `FWHT-1024` + `.signs` `1.75b`/`2b`), multi-group **`Compressed-Tensors`** (`W8A16`, `W8A8`, `W4A16`, `FP8`, `NVFP4` with `ignore` lists), **`bitsandbytes NF4/FP4`** (single & double quant), **`GPTQ-Int4`**, **`AWQ-Int4`** |

---

## Runtime, Omnimodal & Serving Capabilities

- **Hardware-Matched Default KV Cache & 10M Context Hardening:**
  - **Apple Silicon Metal:** Default **`Q8_0` (`INT8`) KV** (`FP4Paged` override on compressed MLA; `+72.6%` 32K `FP8` KV fast path; explicit `BF16`/`FP8`/`TQ4`/`TQ2` pins).
  - **NVIDIA CUDA (Spark & Blackwell):** Default **`FP8 E4M3` Direct-FlashMMA KV** (`0 B` KV16 scratch), auto-routing to **`FP4Paged` (`890 B/tok`, `~906 MiB` @ 1M ctx)** or WHT-rotated MSE `INT4` (`288 B/row`) on MLA, lossless **`BF16` (`ΔNLL = 0.0`)** on `DCP=4` sparse KV, and word-packed **`TQ4`** on `CompactAuto` `>= 16K` GQA — paired with 10M YaRN guards and $O(1)$ hybrid SSM/GDN/KDA recurrent state checkpoints.
- **MFlashKV Terminal-Wait 4K-Delta SSD Prefix Cache:**
  - Flushes dirty 4K token blocks asynchronously via `O_DIRECT` / `F_NOCACHE` (`0.04 ms` client `tw_save` = **`263×`** faster, `0.00 MB` OS page-cache bloat, $O(1)$ `4.49 ns` intrusive slab recycling), delivering **`56,258 tok/s`** effective prefill over 16-turn pure-SSD sessions with thinking-strip immunity and chronological multimodal media-digest isolation.
- **Uncapped Rule-0 6-Lane Speculative Decoding:**
  - Runtime adaptive depth ladder (`DFlash2` · `DFly2` · `DSpark` · `LiLiCorr` · `Native MTP` · `Eagle-3` + `12.72 ns` `SkeletonSam` + `Y-Tree`, never hard-capped) with `0-ULP` batch verification, exact GDN/KDA/ShortConv recurrent rollback, and speculative-safe `ScopedFsmCheckpoint` structured JSON rollback (`79.07 ns/op`).
- **Strata 3-Tier SSD MoE & `190 GiB` Dual-Mode Engram / PLE:**
  - Columnar `ExpertSlot.SoA` (`13.41 ns` top-8 resolve over 256 experts) + W-TinyLFU/GDSF eviction + `LookaheadRouter` `L+2` layer-ahead NVMe `O_DIRECT`/`io_uring` expert slot pager across 10 codecs (`0-ULP` PDL slot GEMV, `0 B` UMA RAM bounce, `-24.3%` SSD reads, `17.7 GB/s` macOS NVMe). Memory estimators are strictly **advisory** — BloodEngine never refuses to load a model.
- **Native Omnimodal Pipelines (Diffusion, 3D Video, Speech ASR, Streaming TTS & Decision):**
  - **Image Gen & Edit:** `FLUX.2-Klein-4B` (`txt2img` & 4D-RoPE `edit`, **`57.6 ms/step`** @ `256²` / **`143.7 ms/step`** @ `512²` = `71.8%` M5 NAX roofline; `240.2 ms/step` GB10), `Z-Image-Turbo` (`82.0 ms/step`), WHT-256 `W8A8` DiT (`1.42×` NAX / `1.40×` M3, `0.99999` INT8 attn cosine), and 9 MFLUX families (`Q8`/`FP8`/`INT8`/`Q4`).
  - **3D Causal Video Gen:** `Wan 2.1 T2V 1.3B` (`UMT5-XXL` `FP8` + 30L 3D DiT + single-CB `WanVAE3D`: **`49.2 ms/step`** CUDA BF16, **`24.2 ms/step`** `9×128²` / **`129.2 ms/step`** `5×640×384` Metal NAX INT8).
  - **Speech Recognition & Streaming TTS:** `Parakeet-TDT 0.6B v3` (**`197.8×` RTFx** Metal NAX INT8 / `39.0×` CUDA, bit-exact TDT tokens), `Moonshine-tiny` (**`323.7×` RTFx**), `Whisper-large-v3-turbo` (`3.92×` NAX encoder), `Gemma-4` 12L Conformer (**`164.3×` RTFx**), and clause-chunked 24 kHz `Kokoro-82M` TTS (**`55.3–63.7×` RTFx**, closed-loop Kokoro → Whisper verbatim roundtrip PASS).
  - **Embeddings, Rerankers & Guardrails:** `BGE-small-en-v1.5` (`152,759 tok/s`), `DeBERTa-v3-base` (`73,526 tok/s`, `6.72 ms` `B=1`), `ModernBERT-base` (`39,962 tok/s`), `BGE-reranker-v2-m3`, `Qwen3-Embedding-0.6B` & `Qwen3-Reranker-0.6B`.
- **Universal 5-Door HTTP/1.1 + SSE Server (`pkg/serve`):**
  - Zero-dependency native Blood server speaking **OpenAI `/v1/chat/completions`**, stateful **OpenAI `/v1/responses`** (`GET`/`DELETE`), **Anthropic `/v1/messages`** + `count_tokens`, **Ollama `/api/chat` + `/api/ps` + `/api/version`**, and **`/tokenize` · `/detokenize` · `/metrics` · `/health`** with CUDA-graphed 16-token SpecDec SSE burst streaming across C ABI v2, no-think prefill fast-path, and 512 MiB multimodal payload handling.

---

## Quickstart

For an optional **Windows / Linux llama.cpp CUDA** path, see [LLAMA-CUDA.md](docs/LLAMA-CUDA.md).
This supports standalone GGUF greedy completions with `run --backend llama-cuda`.
Use `tokenize --model FILE --prompt TEXT` to inspect input IDs without running inference.

### 1. Build & Verify the Blood Workspace (`macOS` & `Linux`)

```sh
# Install the workspace-pinned Blood v0.0.30 toolchain
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"

# Typecheck, lint, run workspace tests and compile the CLI
blood check
blood lint
blood test --show-output
blood build bloodengine.cli.main -o ./bloodengine
```

### 2. Build Native GPU Backends

```sh
# Apple Silicon Metal (M1–M5 Max/Ultra, dual-target Metal 3.2 + Metal 4.0 NAX AOT metallib)
./scripts/build_metal_aot.sh

# NVIDIA CUDA 13+ (DGX Spark sm_121a + Blackwell GB300/B300/B200/RTX PRO 6000)
cmake -S native/cuda -B native/cuda/build \
  -DBE_SPARK_ARCHS="121a" \
  -DBE_BLACKWELL_ARCHS="100a;103a;103f;120a"
cmake --build native/cuda/build -j
```

### 3. Discover, Inspect, Run, or Serve (`auto` Hardware Defaults)

```sh
# Silicon topology discovery, physical rooflines, live GPU selftest, and per-tensor plan
./bloodengine discover
./bloodengine roofline
./bloodengine selftest
./bloodengine inspect /path/to/model

# Interactive / one-shot generation (auto-selects Q8_0/FP8 KV, bundled SpecDec & SSD tiers)
./bloodengine run --model /path/to/Qwen4-35B-A3B-JANGHT2.3 --prompt "Explain FlashMLA in 5 bullets."

# Launch the 5-Door HTTP/1.1 + SSE server with bounded 4K-delta SSD prefix caching
./bloodengine serve \
  --model /path/to/Qwen4-35B-A3B-JANGHT2.3 \
  --port 8080 \
  --prefix-cache ssd \
  --prefix-cache-dir /var/cache/bloodengine-kv \
  --prefix-cache-gb 16
```

See [`docs/CLI-FLAGS.md`](docs/CLI-FLAGS.md) for the complete standardized flag & environment contract across `1×–4×` Spark RoCEv2, Apple Metal, and Blackwell nodes.

---

## Documentation Map

| Document | Scope |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layered Blood core + single-crossing C11 Engine ABI v2 contract |
| [`docs/BLOOD-PERFORMANCE.md`](docs/BLOOD-PERFORMANCE.md) | Blood `v0.0.28` `@budget(0,0)`, `@derive(std.SoA)`, `CachePadded` atomics, `linear struct` DMA, and async FFI pinning |
| [`docs/CLI-FLAGS.md`](docs/CLI-FLAGS.md) | Unified zero-config `auto` defaults and canonical CLI / environment flags across all 3 engines |
| [`docs/EXTREME-TRAITS.md`](docs/EXTREME-TRAITS.md) | Terminal-wait 4K-delta SSD prefix cache, `B=1..64` batching, 6-lane SpecDec, Strata SSD MoE, and omnimodal contract |
| [`docs/METAL.md`](docs/METAL.md) | **Engine 01:** Apple Silicon Metal 3.2 & Metal 4.0 M5 NAX + `F_NOCACHE` arenas + optional `mlx-c` bridge |
| [`docs/CUDA-SPARK.md`](docs/CUDA-SPARK.md) | **Engine 02:** NVIDIA DGX Spark GB10 (`sm_121a/f`) UMA + switchless ConnectX-7 RoCEv2 + `io_uring` `O_DIRECT` |
| [`docs/CUDA-BLACKWELL.md`](docs/CUDA-BLACKWELL.md) | **Engine 03:** NVIDIA DGX Station GB300 / B300 (`sm_103a`) & RTX PRO 6000 Blackwell (`sm_120a`) |
| [`docs/FORMATS-AND-MODELS.md`](docs/FORMATS-AND-MODELS.md) | Per-tensor weight format detector (`35+` codecs, all `31` GGUF types) and `40+` model family planners |
| [`docs/CAMPAIGN-MATRIX.md`](docs/CAMPAIGN-MATRIX.md) | Full hardware verification receipts, SASS/PSO hygiene gates, and model-by-model silicon scorecard |
| [`docs/SPECDEC-AND-CACHE.md`](docs/SPECDEC-AND-CACHE.md) | Rule-0 adaptive speculative decoding, `MFlashKV` delta slabs, and recurrent state rollback |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Milestone status distinguishing live-verified hardware receipts from active multi-node integration work |

---

## Authors & Credits

- **Jinho "Eric" Jang** (장진호) — GitHub [`@jjang-ai`](https://github.com/jjang-ai) · X [`@dealignai`](https://x.com/dealignai)
- **Blackwellboy** — GitHub [`@Blackwellboy`](https://github.com/Blackwellboy)

```bibtex
@software{bloodengine2026,
  title   = {BloodEngine: Native Hardware-First LLM and Omnimodal Inference Written in Blood},
  author  = {Jang, Jinho and Blackwellboy},
  year    = {2026},
  url     = {https://github.com/jjang-ai/bloodengine},
  note    = {Apple Metal 3/4 NAX, NVIDIA DGX Spark GB10 RoCEv2, and NVIDIA Blackwell GB300/B300/RTX PRO 6000}
}
```

---

## License, Attribution & Provenance

BloodEngine is released under the **MIT License with Mandatory Attribution & Provenance Terms** — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).

> [!IMPORTANT]
> **Mandatory Attribution & Anti-Misappropriation Notice:** You are free to use, modify, benchmark, and redistribute BloodEngine in source or binary form, **strictly provided** that all copies, forks, wrappers, ports, or translations (including kernel or codec ports across Blood, C/C++, Rust, Python, CUDA/PTX/SASS, and Metal Shading Language) retain [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md) intact and display clear, prominent attribution to **BloodEngine** and its original authors — **Jinho "Eric" Jang (`@jjang-ai` / `@dealignai`)** and **Blackwellboy (`@Blackwellboy`)** — with a link to [`https://github.com/jjang-ai/bloodengine`](https://github.com/jjang-ai/bloodengine). Stripping copyright headers, obscuring provenance, or presenting BloodEngine's GPU kernels, `JANG`/`JANGH`/`JANGT`/`JANGHT` codecs, speculative decoding pipelines, or runtime subsystems as uncredited third-party original work constitutes a material breach that automatically terminates all rights granted under [`LICENSE`](LICENSE).
