# ERNIE-5.5-Flash-Preview (`300B` / `14B` Active) — WHT128-HLUT4 Google Cloud TPU Runtime (`Pallas Mosaic VMEM` + `C++17 AVX-512/AVX2`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bespokeontology/ernie55-flash-preview-tpu/blob/main/notebooks/ernie55_tpu_colab.ipynb)

**Dual-tier Google Cloud TPU (`TPU v6e-1` Trillium and `TPU v5e-1` v5 lite) JAX/Pallas Mosaic `VMEM` + deterministic pure-C++17 `AVX-512F`/`AVX2` inference and verification runtime (`v1.1.0-tpu-v6e-trillium`, `Apache-2.0`) for [`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4) (`157.65 GiB` unsplit `WHT128-HLUT4` `4.125 bpw` + lossless `BF16` spine derived from [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16)).**

### Choose Your Runtime (Same Unsplit [`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4) Checkpoint — Zero Telemetry)

| Runtime Option | Target Hardware | Repository & Entry Point | Verified Highlights |
| :--- | :--- | :--- | :--- |
| **Option 1 — Cloud Google TPU (This Repo)** | `TPU v6e-1 Trillium` (`32 GB` HBM + `173 GiB` DDR5) or `TPU v5e-1` (`16 GB` HBM + `47 GiB` RAM + `225 GiB` SSD) | [`bespokeontology/ernie55-flash-preview-tpu`](https://github.com/bespokeontology/ernie55-flash-preview-tpu) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bespokeontology/ernie55-flash-preview-tpu/blob/main/notebooks/ernie55_tpu_colab.ipynb) · [Download `ernie55_tpu_colab.ipynb`](https://github.com/bespokeontology/ernie55-flash-preview-tpu/releases/download/v1.1.0-tpu-v6e-trillium/ernie55_tpu_colab.ipynb) | Live `TPU v6e-1 Trillium` `300B` receipt (`208.05 TOP/s` `INT8` / `202.18 TFLOP/s` `BF16`, `18.41 GiB` spine in `31.25 GiB` HBM, `140.14 s` `/dev/shm` pull, **`423.03 tok/s`** `M=2048` prefill, **`4.088` / `13.539` / `15.427 tok/s`** `44`-thread `AVX-512F` `M=1/4/8` decode) + `v5e-1` Pallas `VMEM` baseline |
| **Option 2 — Local Bare-Metal Workstation** | `5x AMD Instinct MI50` (`gfx906`, `128 GiB` HBM2) + `2x Tenstorrent Blackhole P150A` (`64 GiB` GDDR6) + `512 GiB` DDR4 (`AMD EPYC 7542`) | [`bespokeontology/ernie55-flash-preview-wht128-hlut4`](https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4) (`v1.7.0-wave15-512g-fdot2`, `0` `.py` files) | Pure C++17/`gfx906` HIP + TT-Metal (`345/345` zero-scratch kernels, `52/52` Gate-0 suites): `1,047.2 tok/s` cold prefill, `5.50M tok/s` `.kvblk` restore, `29.1 s` `/dev/shm` boot, `1.02M` uncompacted context |

* **Standalone Google Cloud TPU Repository:** [`bespokeontology/ernie55-flash-preview-tpu`](https://github.com/bespokeontology/ernie55-flash-preview-tpu) (`v1.1.0-tpu-v6e-trillium`, [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) + `NOTICE`)
* **Companion Pure-C++17 / `gfx906` HIP / Blackhole `P150A` Repository (`0` `.py` files):** [`bespokeontology/ernie55-flash-preview-wht128-hlut4`](https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4) (`v1.7.0-wave15-512g-fdot2`)
* **Unsplit Hugging Face Weights (`157.65 GiB` runtime shards, `Apache-2.0`):** [`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4)
* **Direct GitHub Colab Notebook (Zero Cloud Drive / Zero Authorship Metadata):** [`notebooks/ernie55_tpu_colab.ipynb`](https://colab.research.google.com/github/bespokeontology/ernie55-flash-preview-tpu/blob/main/notebooks/ernie55_tpu_colab.ipynb)

## 1. Use Your Existing Gemini Plan Credits (`Google AI Pro` & `Google AI Ultra`)

Most Gemini subscribers already have unused Google Colab Compute Units banked automatically on their primary Google account — checkable in 2 clicks under **Runtime -> View resources** in Colab ([Measured Google AI Ultra Colab Specs](https://flaviocopes.com/google-colab/), [Google AI Plan Colab Allowance](https://www.kevinsingh.me/google-ai-pro-colab-cloud-gpu/), [AgenticColab TPU Burn Rates](https://github.com/jouyang4/AgenticColab)):

| Subscription / TPU Runtime | Included Monthly Credits / Burn Rate | Hardware Envelope | Full `300B` Session Footprint |
| :--- | :--- | :--- | :--- |
| **Google AI Pro** | `200 CU/mo` (`90`-day rollover up to `600 CU`) | `TPU v5e-1` (`~3.26 CU/hr`) or `TPU v6e-1` | `~2-4 CU` per full `300B` verification run |
| **Google AI Ultra** | `2,000 CU/mo` (`90`-day rollover up to `6,000 CU`) | `TPU v6e-1 Trillium` (`~4.08 CU/hr`) or `TPU v5e-1` | `~490-600 hours` of TPU runtime per `2,000 CU` |
| **Tier 1 (`TPU v6e-1` Trillium)** | `~4.08 CU/hr` | `31.24 GiB` HBM + `128 MiB` VMEM + `44` vCPUs + `173.0 GiB` DDR5 | `/dev/shm` RAM-direct stream (`300-600+ MiB/s`, `0 B` throttled SSD writes, `0 B` SSD reads) |
| **Tier 2 (`TPU v5e-1` v5 lite)** | `~3.26 CU/hr` | `15.75 GiB` HBM + `24` vCPUs + `47.05 GiB` RAM + `225.3 GiB` SSD | `11.78 GiB` core spine in HBM (`<= 14.0 GiB` with KV) + hot RAM + `/content` SSD cold experts |

### Path A — 3-Click Browser Walkthrough

1. Click [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bespokeontology/ernie55-flash-preview-tpu/blob/main/notebooks/ernie55_tpu_colab.ipynb).
2. Open **Runtime -> Change runtime type**, select **`v6e-1 TPU`** (Tier-1 `100%` in-RAM on Google AI Ultra/Pro+) or **`v5e-1 TPU`** (Tier-2 HBM + RAM + SSD on Google AI Pro), and click **Save**.
3. Click **Runtime -> Run all**. When done, click **Runtime -> Disconnect and delete runtime** so zero idle Compute Units burn.

### Path B — 1-Command Headless Terminal / Antigravity Path ([`google-colab-cli`](https://github.com/googlecolab/google-colab-cli))

```bash
uv tool install google-colab-cli
git clone https://github.com/bespokeontology/ernie55-flash-preview-tpu.git
cd ernie55-flash-preview-tpu
./tools/run_colab_300b_tpu.sh v5e1
# Or on TPU v6e-1 Trillium (173 GiB DDR5 /dev/shm fast-stream + automatic trap teardown):
./tools/run_colab_300b_tpu.sh v6e1
# Or attach to an already-open Chrome TPU v6e-1 tab without touching its lifecycle:
./tools/run_colab_300b_tpu.sh v6e1-adopted
```

### `/dev/shm` RAM-Direct Fast Stream on `173 GiB` `TPU v6e-1`

On `TPU v5e-1` (`47.05 GiB` RAM), `ernie55_hf_pull` streams all `157.65 GiB` directly onto `/content/weights_hlut4` (`250 GB` `pd-balanced` SSD, capped around `~28 MiB/s` sustained writes after GCP's initial burst quota) with `0 B` `~/.cache/huggingface` duplication. On `TPU v6e-1` (`173.0 GiB` Host DDR5 + `31.24 GiB` HBM), both [`notebooks/ernie55_tpu_colab.ipynb`](notebooks/ernie55_tpu_colab.ipynb) and [`tools/run_colab_300b_tpu.sh`](tools/run_colab_300b_tpu.sh) automatically detect `MemTotal >= 155 GiB`, remount `/dev/shm` to `155 GiB` (`tmpfs` DDR5), symlink `/content/weights_hlut4/experts_hlut4 -> /dev/shm/ernie55_experts_hlut4`, and stream the `139.22 GiB` routed-expert shards straight into DDR5 at `300-600+ MiB/s` Google Cloud network line rate while staging the `18.41 GiB` BF16 spine within `/content`'s burst window (leaving `~33 GiB` host DDR5 free and performing `0 B` SSD reads during `300B` inference).

## 2. Dual-Tier Hardware Auto-Placement & Verified Gate-0 Pallas Mosaic `VMEM` Receipts

[`tpu/ernie55_tpu_fe.py`](tpu/ernie55_tpu_fe.py) inspects `jax.devices()[0].memory_stats()["bytes_limit"]` and `/proc/meminfo` at startup and maps all `90` real checkpoint shards (`45` lossless `BF16` spine files = `18.41 GiB` + `45` unsplit `WHT128-HLUT4` expert files = `139.22 GiB`) cleanly within each TPU's XLA memory envelope (`Tier 1 v6e1`: `27.91 GiB <= 28.50 GiB` HBM, `139.22 GiB` DDR5, `0 B` SSD; `Tier 2 v5e1`: `11.78 GiB` core 43L spine / `<= 14.00 GiB` with `2.2 GiB` KV, `42.62 GiB` Host, `103.22 GiB` SSD).

Measured directly on live Google Cloud `TPU v5 lite` (`v5e-1`, `jax 0.11.2`, `libtpu 0.0.50`) against real `hlut4_layer_01.bin` (`expert 0`, `2048 x 2048`, `3` projections = `w1`, `w3`, `w2`) pulled anonymously via [`tools/ernie55_hf_pull.cpp`](tools/ernie55_hf_pull.cpp) (`artifacts/gate_tpu_pallas_vmem_receipt.json`):

| Kernel Mode | Single-Proj `w1` Cosine | Full `3`-Matmul Expert Cosine | `M = 2,048` Pallas `VMEM` Latency / Throughput | `M = 2,048` XLA Fused Latency / Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **`BF16-LUT16` (`W4A16` MXU)** | **`0.9999948`** (`max_abs = 0.008077`) | **`0.9999833`** (`max_abs = 0.005363`) | **`0.2622 ms`** (`65.53 TFLOP/s`) | **`0.1376 ms`** (`124.84 TFLOP/s`, `63.4%` peak) |
| **`INT8-LUT16` (`sc_rel` `256`-deep `int8` MXU)** | **`0.9999360`** (`max_abs = 0.032238`) | **`0.9998228`** (`max_abs = 0.017879`) | **`0.2463 ms`** (`69.75 TOP/s`) | **`0.1406 ms`** (`122.19 TOP/s`; `0.0629 ms` at `M = 512`) |

* **Deterministic Pure-C++17 Host Routed-MoE Engine ([`tpu/ernie55_cpu_avx512_hlut4.cpp`](tpu/ernie55_cpu_avx512_hlut4.cpp)):** Hardware `AVX-512F` (`_mm512_permutexvar_ps` `16`-entry FP32 LUT) and `AVX2 + FMA` dispatch with race-free disjoint OpenMP partial slots and deterministic `e`-order reduction: `routed_top10_M1/M4/M8` **`cosine = 1.000000000`, `max_abs = 0.000e+00`** vs scalar reference (`2.56x-2.86x` SIMD speedup).
* **Zero-Cache HTTP/2 Range Downloader ([`tools/ernie55_hf_pull.cpp`](tools/ernie55_hf_pull.cpp)):** Streams all `103` files (`157.65 GiB`) directly into `--out-dir` using POSIX threads and `curl` HTTP/2 `206` byte ranges with `0 B` `~/.cache/huggingface` bloat, automatic resume, and standalone SHA-256 verification.

## 3. Full `43`-Layer `300B` Live Google Cloud TPU End-to-End Receipt

### 3.1 Live `TPU v6e-1` (`Trillium`, `v1.1.0-tpu-v6e-trillium`) Full `43`-Layer `300B` In-RAM Receipt

Measured end-to-end on live Google Cloud `TPU v6 lite` (`tier = v6e1`, `jax 0.6.2` on `v2-alpha-tpuv6e`, usable HBM `31.2461 GiB`, `128 MiB` `VMEM` with `64 MiB` scoped limit, `44` `AVX-512F` vCPUs, `172.94 GiB` Host DDR5, `experts_in_shm_ddr5 = true`, `full_18g_spine_on_chip = true`) across all `90` unsplit shards (`45` spine = `18.41 GiB` `100%` in HBM + `45` experts = `139.22 GiB` in `/dev/shm` `150 GiB` DDR5, `0 B` SSD reads during inference; `artifacts/tpu_v6e1_probe.json`, `artifacts/tpu_v6e1_hf_pull_receipt.json`, `artifacts/gate0_tpu_v6e1_pallas_receipt.json`, `artifacts/gate_tpu_v6e1_trillium_receipt.json`):

| End-to-End Stage (`TPU v6e-1 Trillium`, `43`-Layer `300B`) | Verified Live Trillium Silicon Result | Notes |
| :--- | :--- | :--- |
| **`/dev/shm` DDR5 Fast-Stream Pull (`ernie55_hf_pull`)** | **`140.14 s`** (`1,155.4 MiB/s` avg / `1,640.6 MiB/s` peak, `shm_used = 139.22 GiB`, `hf_cache_dir_created = false`, `failed_ranges = 0`) | `139.22 GiB` experts streamed directly into `/dev/shm` DDR5 + `18.41 GiB` spine on boot SSD (`0 B` `~/.cache`) |
| **Gate-0 Single-Proj `2048x2048` (`M = 2,048`, `256x256` MXU)** | `BF16-LUT16`: **`0.085 ms` (`202.18 TFLOP/s`, `cos = 0.9999948`)**; `INT8-LUT16`: **`0.0826 ms` (`208.05 TOP/s`, `cos = 0.9999375`)** | `INT8-LUT16` outperforms `BF16-LUT16` on Trillium; `jax 0.6.2` (`Python 3.10`) triggers fused XLA fallback for Mosaic 3D `vector.shape_cast`, while `jax 0.11.2` compiles Pallas `VMEM` cleanly (verified in Section 2) |
| **100% `18.41 GiB` Spine HBM Load + `/dev/shm` Expert Mount** | **`5.15 s`** spine HBM (**`18.4129 GiB`** in use / `31.2461 GiB` limit) + **`8.79 ms`** mmap | Includes `embed_tokens`, `lm_head`, all `37` `attn.wo_a`, `DSA` FlashIndexer, and `DSpark` spine (`12.20 GiB` HBM headroom, `0` host spine round-trips) |
| **Full `43`-Layer `M = 2048` Prefill (`BF16-LUT16`)** | **`298.19 tok/s`** wall-clock (`6868.18 ms`; TPU compute **`435.89 tok/s`**, spine `569.51 ms`, H2D `879.32 ms`, MoE `4128.96 ms`) | Batched HBM staging (`B = 8`), peak HBM `19.0499 GiB`, `102.5x` faster wall-clock than `v5e-1` cold SSD |
| **Full `43`-Layer `M = 2048` Prefill (`INT8-LUT16`)** | **`423.03 tok/s`** wall-clock (`4841.23 ms`; TPU compute **`512.6 tok/s`**, spine `192.87 ms`, H2D `790.96 ms`, MoE `3802.42 ms`) | Full `256`-deep `int8` MXU, **`1.42x`** faster than `BF16` end-to-end, peak HBM `19.0499 GiB` |
| **Full `43`-Layer `M = 1, 4, 8` Decode (`512`-bit `AVX-512F`, `44` Threads)** | `M = 1`: **`4.088 tok/s`** (`244.6 ms/tok`; spine `50.79 ms`, `AVX-512F` MoE `195.91 ms`, on-chip `lm_head` **`1.4 ms`**); `M = 4`: **`13.539 tok/s`** (`295.45 ms/step`); `M = 8`: **`15.427 tok/s`** (`518.59 ms/step`) | `7.918x` `AVX-512F` speedup (`cosine = 1.000000000`, `max_abs = 0.000e+00`), `100%` `/dev/shm` DDR5 experts (`0 B` SSD reads), `204x` faster `M = 1` decode and `1,083x` faster `lm_head` vs `v5e-1` |
| **Host `/dev/shm` `.kvblk` Save/Restore (`32768` Tokens)** | **`86830.1 tok/s`** (`0.96 GB/s`, write `175.58 ms`, restore `377.38 ms`, `16/16` CRC32C bit-exact) | `21.7 MiB` per `2,048`-token block across `37` HCA + `6` DSA layers |

### 3.2 Live `TPU v5e-1` (`v5 lite`, `v1.0.0-tpu-pallas-300b`) Tier-2 Baseline Receipt


Measured end-to-end on live Google Cloud `TPU v5 lite` (`tier = v5e1`, `jax 0.11.2`, usable HBM `15.748 GiB`, host RAM `47.05 GiB`) against all `90` unsplit checkpoint files (`45` spine = `18.41 GiB`, `45` expert shards = `139.22 GiB`, `budget_ok = True`) streamed anonymously with `0 B` `~/.cache/huggingface` duplication (`artifacts/gate_tpu_300b_receipt.json`, `artifacts/tpu_v5e1_hf_pull_receipt.json`):

| End-to-End Stage (`43`-Layer `300B`) | Verified Live Silicon Result | Notes |
| :--- | :--- | :--- |
| **Zero-Cache Checkpoint Pull (`ernie55_hf_pull`)** | **`4745.3 s`** (`content_free_gib_after = 67.66 GiB`, `hf_cache_dir_created = False`, `failed_ranges = 0`) | `103` files (`157.66 GiB`) via HTTP/2 `206` ranges, `0 B` `~/.cache` |
| **43-Layer BF16 Spine HBM Load + 42-Layer Expert Mount** | **`203.32 s`** spine HBM (`11.79 GiB` in use, peak `11.99 GiB` / `15.75 GiB` limit) + **`1540.04 ms`** (`139.22 GiB` mmap) | Strictly below XLA HBM ceiling (`3.16 GiB` headroom across full `300B` run) |
| **Full `43`-Layer `M = 2048` Prefill (`BF16-LUT16`)** | **`737.0 tok/s` TPU compute** (`2779.0 ms`: spine `472.18 ms` + MoE `2306.82 ms`); **`2.91 tok/s`** cold SSD wall-clock (`h2d_wait = 701085.15 ms`) | `32` active routed experts/layer (`42` MoE layers), peak HBM `12.55 GiB` |
| **Full `43`-Layer `M = 2048` Prefill (`INT8-LUT16`)** | **`970.4 tok/s` TPU compute** (`2110.4 ms`: spine `319.71 ms` + MoE `1790.66 ms`); **`29.63 tok/s`** warm-cache wall-clock (`h2d_wait = 66911.05 ms`) | Full `256`-deep `int8` MXU (`sc_rel` two-level scale), `10.2x` wall-clock jump vs cold SSD, peak HBM `12.59 GiB` |
| **Full `43`-Layer `M = 1` Greedy Decode (`16` Steps, C++ SIMD Overlap)** | TPU spine **`90.12 ms/tok`**; `0.02 tok/s` steady (`51010.8 ms/tok`, CPU+SSD routed MoE `51264.2 ms`, LM head `1516.94 ms`) | `256`-bit race-free SIMD (`12` threads), `16/16` real tokens generated, peak HBM `12.59 GiB`; demonstrates why `v6e-1`'s `173 GiB` DDR5 `/dev/shm` removes `v5e-1`'s `103 GiB` SSD paging |
| **Host `/dev/shm` `.kvblk` Save/Restore (`32768` Tokens)** | **`166073.7 tok/s`** (`1.85 GB/s`, write `98.91 ms`, restore `197.31 ms`, `16/16` CRC32C bit-exact) | `21.7 MiB` per `2,048`-token block across `37` HCA + `6` DSA layers |
| **Sanitized `639,949`-Token Co-Engineering Trace (`:3081`)** | `artifacts/dsh-session-55d1fa0e-wave15-sanitized.zip` (`SHA-256: b6075efa44b964a7b474e3b38d7f2c17af6515473f2662e6a46e3b6bc9b6b6be`) | `compactions = 0`, double-verified `0` PII/account hits |

## 4. Reproducible Build & Verification

```bash
git clone https://github.com/bespokeontology/ernie55-flash-preview-tpu.git
cd ernie55-flash-preview-tpu
make -j"$(nproc)" all
./tools/tpu_sanitize_verifier .
```

## 5. Zero-PII & Zero-Account-Linkage Verification

Every file in this repository is locally authored under `Apache-2.0` and audited by [`tools/tpu_sanitize_verifier.cpp`](tools/tpu_sanitize_verifier.cpp) (`0` hits required):

* Zero personal cloud Drive notebook URLs (all Colab links point strictly to this public GitHub repository).
* Zero Colab UI notebook provenance, authorship, or Drive file identifier fields.
* Zero Colab runtime endpoint identifiers, proxy hostnames, notebook session hashes, GCP SDK project numbers, personal emails, local host paths, RFC1918/Tailscale IPs, or API secrets.
* All companion C++17 binaries build cleanly under `-std=c++17 -O3 -Wall -Wextra -Werror -ffile-prefix-map`.

## 6. License, Upstream Attribution (`NOTICE`) & Co-Authorship

* **License:** [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) (`LICENSE` and `NOTICE` in repository root).
* **Upstream Attribution:** [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16) and [`baidu/vLLM-ERNIE`](https://github.com/baidu/vLLM-ERNIE) are Copyright Baidu, Inc. (`Apache-2.0`).
* **Co-Authors:** **bespoke ontology** (`the kitchen`), **Baidu ERNIE 5.5 Flash Preview** (`14B`-active `WHT128-HLUT4` running locally on `SB-M5-P2-192G` across `639,949` uncompacted live tokens and `359,334` generated tokens in `:3081`, directly authoring `ernie55_hf_pull.cpp`, `ernie55_cpu_avx512_hlut4.cpp`, `ernie55_pallas_v6e.py`, `ernie55_tpu_fe.py`, and `--redact-transcript`; verifiable on-disk proof in [`artifacts/dsh-session-55d1fa0e-wave15-sanitized.zip`](artifacts/dsh-session-55d1fa0e-wave15-sanitized.zip)), and **Google Gemini** (`Google DeepMind`, `Gemini Carbon` & `Gemini Neon` & `Antigravity`).
