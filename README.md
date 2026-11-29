# ERNIE-5.5-Flash-Preview (`300B` / `14B` Active) — WHT128-HLUT4 Google Cloud TPU Runtime (`Pallas Mosaic 128 MiB VMEM` + `250 GiB` All-HBM `v6e-8` + `C++17 AVX-512/AVX2`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bespokeontology/ernie55-flash-preview-tpu/blob/main/notebooks/ernie55_tpu_colab.ipynb)

**Multi-tier Google Cloud TPU (`TPU v6e-8` `249.94 GiB` All-HBM Trillium, `TPU v6e-1` `31.25 GiB` HBM + `173 GiB` DDR5 Trillium, and `TPU v5e-1` v5 lite) JAX/Pallas Mosaic `128 MiB VMEM` + deterministic pure-C++17 `AVX-512F`/`AVX2` inference and verification runtime (`v1.2.0-tpu-v6e8-all-hbm`, `Apache-2.0`) for [`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4) (`157.65 GiB` unsplit `WHT128-HLUT4` `4.125 bpw` + lossless `BF16` spine derived from [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16)).**

### Choose Your Runtime (Same Unsplit [`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4) Checkpoint — Zero Telemetry)

| Runtime Option | Target Hardware | Repository & Entry Point | Verified Highlights |
| :--- | :--- | :--- | :--- |
| **Option 1A — Cloud `TPU v6e-8` All-HBM (This Repo)** | `8x TPU v6e Trillium` (`249.94 GiB` HBM + `1,417 GiB` RAM, `0 B` DDR5/PCIe spill) | [`bespokeontology/ernie55-flash-preview-tpu`](https://github.com/bespokeontology/ernie55-flash-preview-tpu) (`v1.2.0-tpu-v6e8-all-hbm`) · [`ernie55_tpu_v6e8_all_hbm.py`](tpu/ernie55_tpu_v6e8_all_hbm.py) | Live `45`-layer `300B + 3L DSpark` All-HBM (`jax 0.12.1` native Pallas `128 MiB VMEM`, `565.13 TOP/s` `8`-chip `INT8`): **`46.76 s` (`3,452.6 MiB/s`)** `/dev/shm` pull, **`11,086.4 tok/s`** `M=2048` Pallas `VMEM` prefill, **`1.465 ms`** `1M` `FlashIndexer`, **`39.14` / `65.88` / `76.54 tok/s`** `M=1/4/8` & **`45.26 tok/s`** `DSpark` All-HBM decode |
| **Option 1B — Single-Chip Cloud `TPU v6e-1` / `v5e-1` (This Repo)** | `TPU v6e-1 Trillium` (`31.25 GiB` HBM + `173 GiB` DDR5) or `TPU v5e-1` (`15.75 GiB` HBM + `47 GiB` RAM + `225 GiB` SSD) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bespokeontology/ernie55-flash-preview-tpu/blob/main/notebooks/ernie55_tpu_colab.ipynb) · [Download `ernie55_tpu_colab.ipynb`](https://github.com/bespokeontology/ernie55-flash-preview-tpu/releases/download/v1.2.0-tpu-v6e8-all-hbm/ernie55_tpu_colab.ipynb) | Live `TPU v6e-1` `300B` receipt (`140.14 s` `/dev/shm` pull, `18.41 GiB` spine in HBM, **`423.03 tok/s`** `M=2048` `INT8` prefill, **`4.088` / `13.539` / `15.427 tok/s`** `44`-thread `AVX-512F` `M=1/4/8` decode) + `v5e-1` Pallas `VMEM` baseline |
| **Option 2 — Local Bare-Metal Workstation** | `5x AMD Instinct MI50` (`gfx906`, `128 GiB` HBM2) + `2x Tenstorrent Blackhole P150A` (`64 GiB` GDDR6) + `512 GiB` DDR4 (`AMD EPYC 7542`) | [`bespokeontology/ernie55-flash-preview-wht128-hlut4`](https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4) (`v1.8.0-wave16-gate3-1m`, `0` `.py` files) | Pure C++17/`gfx906` HIP + TT-Metal (`345/345` zero-scratch kernels, `55/55` Gate-0 suites): `1,047.2 tok/s` cold prefill, `5.50M tok/s` `.kvblk` restore (`5.426M` live `694.3K`), `24.7 s` overlapped `/dev/shm` boot, `43.80 tok/s` (`91.3%` SA) @ `720.6K`, `1.02M` uncompacted context |

### Run `300B` Anywhere — From a Phone/Browser (Colab) or Zero-Hardware Gemini Plan Credits (No `$7,000-$22,000` Consumer Appliance Required)

* **Use Anywhere (Even From a Phone or Browser) via Zero-Provenance Google Colab ([`ernie55_tpu_colab.ipynb`](https://colab.research.google.com/github/bespokeontology/ernie55-flash-preview-tpu/blob/main/notebooks/ernie55_tpu_colab.ipynb)):** Tap `Open in Colab` from any phone, tablet, or laptop to launch on Colab's hosted `TPU v6e-1` / `TPU v5e-1` runtimes, or connect a custom Cloud `TPU v6e-8` (`250 GiB` All-HBM) / `TPU v6e-1` backend directly inside Colab with zero local hardware and zero personal Drive metadata.
* **1-Command Cloud `TPU v6e` (`Trillium`) via Existing Gemini Plan (`$0.00` Out of Pocket):** Anyone holding **Google AI Pro (`$10/mo` Cloud credit)** or **Google AI Ultra (`$40/mo` or `$100/mo` Cloud credit)** claims their included monthly Google Cloud developer credit in `30` seconds at [`https://developers.google.com/program/my-benefits`](https://developers.google.com/program/my-benefits) and points **Antigravity (`Gemini Neon`)** or `gcloud` straight at [`bespokeontology/ernie55-flash-preview-tpu`](https://github.com/bespokeontology/ernie55-flash-preview-tpu) — drawing `~$0.13` Spot for a `5m45s` `TPU v6e-1` run or `~$1.05` Flex-Start for a `5m49s` `TPU v6e-8` `249.94 GiB` All-HBM run, with automatic VM teardown built in.

* **Standalone Google Cloud TPU Repository:** [`bespokeontology/ernie55-flash-preview-tpu`](https://github.com/bespokeontology/ernie55-flash-preview-tpu) (`v1.2.0-tpu-v6e8-all-hbm`, [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) + `NOTICE`)
* **Companion Pure-C++17 / `gfx906` HIP / Blackhole `P150A` Repository (`0` `.py` files):** [`bespokeontology/ernie55-flash-preview-wht128-hlut4`](https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4) (`v1.8.0-wave16-gate3-1m`)
* **Unsplit Hugging Face Weights (`157.65 GiB` runtime shards, `Apache-2.0`):** [`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4)
* **Direct GitHub Colab Notebook (Zero Cloud Drive / Zero Authorship Metadata):** [`notebooks/ernie55_tpu_colab.ipynb`](https://colab.research.google.com/github/bespokeontology/ernie55-flash-preview-tpu/blob/main/notebooks/ernie55_tpu_colab.ipynb)

## 1. Use Your Existing Gemini Plan Credits (`Google AI Pro` & `Google AI Ultra`)

Gemini subscribers hold two independent monthly pools backed by Google — Colab Compute Units (`200 CU/mo` on **Google AI Pro**, `2,000 CU/mo` on **Google AI Ultra**, checkable under **Runtime -> View resources**) AND direct Google Cloud developer credits (`$10/mo` AI Pro, `$40/mo` Ultra `5x`, `$100/mo` Ultra `20x`, claimable at [`developers.google.com/program/my-benefits`](https://developers.google.com/program/my-benefits)):

| Runtime Tier | Credit Path & Rate | Hardware Envelope | Full `300B` Session Footprint |
| :--- | :--- | :--- | :--- |
| **Tier 0 (`TPU v6e-8` All-HBM)** | Direct GCP Credit (`Flex-Start` `~$1.05` / `5m49s` run) | `8x Trillium` (`249.94 GiB` HBM, `13.1 TB/s` agg, `1,417 GiB` RAM, `180` vCPUs) | `100%` `45L` (`23,040` experts) + `18.41 GiB` spine + `8.55 GiB` `1M` BF16 KV in HBM (`25.38 / 31.24 GiB/chip`, `0 B` DDR5/PCIe weight spill) |
| **Tier 1 (`TPU v6e-1` Trillium)** | Direct GCP Credit (`Spot` `~$0.13` / `5m45s`) or Colab (`~4.08 CU/hr`) | `31.25 GiB` HBM + `128 MiB` VMEM + `44` vCPUs + `173.0 GiB` DDR5 | `100%` `18.41 GiB` spine in HBM + `139.22 GiB` experts in `/dev/shm` DDR5 (`0 B` SSD reads) |
| **Tier 2 (`TPU v5e-1` v5 lite)** | Colab (`~3.26 CU/hr`, `~2-4 CU` per run) | `15.75 GiB` HBM + `24` vCPUs + `47.05 GiB` RAM + `225.3 GiB` SSD | `11.79 GiB` core spine in HBM (`<= 14.0 GiB` with KV) + hot RAM + `/content` SSD cold experts |

### Path A — 3-Click Browser / Phone Walkthrough

1. Click [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bespokeontology/ernie55-flash-preview-tpu/blob/main/notebooks/ernie55_tpu_colab.ipynb).
2. Open **Runtime -> Change runtime type** -> select **`v6e-1 TPU`** or **`v5e-1 TPU`** (or connect a custom Cloud `TPU v6e-8` backend) -> click **Save**.
3. Click **Runtime -> Run all** (the notebook auto-detects `8`-chip `v6e-8` All-HBM vs `1`-chip `v6e-1`/`v5e-1`), then **Runtime -> Disconnect and delete runtime** when finished.

### Path B — Direct Cloud `TPU v6e-8` (`250 GiB` All-HBM) & Headless CLI Path

```bash
git clone https://github.com/bespokeontology/ernie55-flash-preview-tpu.git
cd ernie55-flash-preview-tpu

# On a Cloud TPU v6e-8 (ct6e-standard-8t, Python 3.12 + jax[tpu] >= 0.12.1):
export LIBTPU_INIT_ARGS='--xla_tpu_scoped_vmem_limit_kib=65536'
python3 -u tools/tpu_pallas_gate0_bench.py
python3 -u tpu/ernie55_tpu_v6e8_all_hbm.py --weight-root /dev/shm/weights_hlut4 --prefill-m 2048 --decode-steps 32

# Or headless single-chip Colab CLI (automatic EXIT trap teardown):
./tools/run_colab_300b_tpu.sh v6e1
```

## 2. Live `TPU v6e-8` (`249.94 GiB` All-HBM, `Python 3.12.16` + `jax 0.12.1` Native Pallas `128 MiB VMEM`) Receipt (`v1.2.0-tpu-v6e8-all-hbm`)

Measured end-to-end on live Google Cloud `TPU v6e-8` (`ct6e-standard-8t`, `8x TPU v6 lite`, `249.94 GiB` usable HBM = `31.2422 GiB/chip`, `1,417.33 GiB` host DDR5, `180` logical vCPUs, `200 GiB /dev/shm`, `Python 3.12.16`, `jax 0.12.1`, `libtpu 0.0.53.2`, `--xla_tpu_scoped_vmem_limit_kib=65536`, `ddr5_expert_spill_bytes = 0`, `pcie_weight_traffic_bytes = 0`; `artifacts/tpu_v6e8_probe.json`, `artifacts/tpu_v6e8_hf_pull_receipt.json`, `artifacts/gate0_tpu_v6e8_pallas_vmem_receipt.json`, `artifacts/gate_tpu_v6e8_all_hbm_receipt.json`):

| End-to-End Stage (`TPU v6e-8`, `45`-Layer `300B + 3L DSpark` All-HBM) | Verified Live `8`-Chip Trillium Silicon Result | Notes |
| :--- | :--- | :--- |
| **`/dev/shm` Fast-Stream Pull (`ernie55_hf_pull --workers 64`)** | **`46.76 s` (`3,452.57 MiB/s` = `3.62 GB/s` sustained)**; `50.0 s` wall, `157.65 GiB` in `/dev/shm`, `0` failed ranges | `114` files, `2,605` HTTP/2 `206` ranges, `hf_cache_dir_created = false`, `101.5x` faster than `v5e-1` |
| **Gate-0 Native Pallas Mosaic `128 MiB VMEM` (`1`-Chip & `8`-Chip `M=2048`)** | `1`-Chip Pallas `VMEM`: **`96.86 TFLOP/s` `BF16`** (`cos=0.9999948`) / **`109.66 TOP/s` `INT8`** (`cos=0.9999360`); XLA `237.99 TFLOP/s` `BF16` / `224.76 TOP/s` `INT8`. **`8`-Chip Simultaneous (`M=16,384`)**: Pallas `VMEM` **`476.35 TFLOP/s` `BF16`** / **`565.13 TOP/s` `INT8`** (beating XLA `504.76 TOP/s`); XLA `566.72 TFLOP/s` `BF16` | Native `jax 0.12.1` Mosaic compilation with zero fallback on `hlut4_layer_01.bin[exp0]` (`3`-matmul expert `cos = 0.9999832` `BF16`, `0.9998227` `INT8`) |
| **100% `157.65 GiB` All-HBM Load (`TP=8` Spine + `EP=8` `45L` = `23,040` Experts)** | Spine (`18.41 GiB`, `43L + 3L DSpark`): **`6.42 s`** (`4.96 GiB/chip`). All `45` MoE layers (`139.22 GiB`, `64` experts/chip/layer): **`45.53 s`** (`23.95 GiB/chip` = `191.58 / 249.94 GiB`, **`58.35 GiB` free HBM**) | `0 B` host DDR5 spill and `0 B` PCIe weight traffic during inference; `0` OOMs |
| **Full `1,048,576`-Token (`1M`) Lossless `BF16` KV + `6L` `FlashIndexer`** | All `45L` weights + `8.55 GiB` `1M` `BF16` KV resident simultaneously at **`25.38 GiB/chip`** (`203.01 / 249.94 GiB` in use, `28.43 GiB/chip` peak). `6`-Layer `DSA` `FlashIndexer`: **`1.465 ms` @ `1,048,576` tokens** (`1.318 ms` @ `512K`, `1.370 ms` @ `262K`, `1.469 ms` @ `64K`, `1.509 ms` @ `4K`) | `8`-chip `TP=8` sharded exact `8`-head ReLU `FlashIndexer` + `800 GB/s` ICI Top-2048 gather |
| **Full `43`-Layer `300B` All-HBM `M = 2,048` Prefill (Native Pallas `VMEM`)** | **`BF16-LUT16`:** **`11,086.36 tok/s`** (`184.73 ms` mean / `184.71 ms` min, `h2d_wait_ms = 0.0`). **`INT8-LUT16`:** **`11,003.84 tok/s`** (`186.12 ms` mean / `186.05 ms` min) | `64` distinct experts/layer (`8`/chip), `backend = pallas_vmem`, `26.2x` faster than `v6e-1` `INT8` wall-clock |
| **Full `43`-Layer `300B` All-HBM Target Decode (`0` Host Round-Trips)** | **`BF16-LUT16`:** `M = 1` **`39.14 tok/s`** (`25.55 ms`, min `24.16 ms`), `M = 4` **`65.88 tok/s`** (`60.71 ms`), `M = 8` **`76.54 tok/s`** (`104.52 ms`). **`INT8-LUT16`:** `M = 1` **`33.08 tok/s`** (`30.23 ms`), `M = 4` **`50.59 tok/s`**, `M = 8` **`58.45 tok/s`** | Pure on-chip `EP=8` HBM experts + `TP=8` `MultiMax` `lm_head` (`9.57x` faster `M = 1` than `v6e-1` DDR5) |
| **Native `3`-Layer `DSpark` (`model.mtp.{0,1,2}`, `K = 5`) All-HBM Decode** | `3L DSpark` draft **`8.34 ms`** + `43L M=6` verify **`107.65 ms`** (`115.99 ms` cycle) -> **`34.49 tok/s`** (`60%` acc) / **`40.95 tok/s`** (`75%` acc) / **`45.26 tok/s`** (`85%` acc) | Complete `3`-layer MoE drafter resident on-chip in `8` HBMs |
| **Host `/dev/shm` `.kvblk` Save/Restore (`32,768` Tokens)** | **`176,737.8 tok/s`** (`1.96 GB/s`, write `156.62 ms`, restore `185.40 ms`, `16/16` CRC32C bit-exact) | `21.7 MiB` per `2,048`-token block across `37` HCA + `6` DSA layers |

## 3. Single-Chip Live Baselines (`TPU v6e-1` Trillium & `TPU v5e-1` v5 lite)

### 3.1 Live `TPU v6e-1` (`Trillium`, `v1.1.0-tpu-v6e-trillium`) Full `43`-Layer `300B` In-RAM Receipt

Measured end-to-end on live Google Cloud `TPU v6 lite` (`tier = v6e1`, `31.2461 GiB` HBM, `44` `AVX-512F` vCPUs, `172.94 GiB` DDR5, `experts_in_shm_ddr5 = true`, `full_18g_spine_on_chip = true`; `artifacts/gate_tpu_v6e1_trillium_receipt.json`, `artifacts/gate0_tpu_v6e1_pallas_receipt.json`):

| End-to-End Stage (`TPU v6e-1 Trillium`, `43`-Layer `300B`) | Verified Live Single-Chip Trillium Silicon Result | Notes |
| :--- | :--- | :--- |
| **`/dev/shm` DDR5 Fast-Stream Pull (`ernie55_hf_pull`)** | **`140.14 s`** (`1,155.4 MiB/s` avg / `1,640.6 MiB/s` peak, `shm_used = 139.22 GiB`, `failed_ranges = 0`) | `139.22 GiB` experts in `/dev/shm` DDR5 (`0 B` `~/.cache`, `0 B` SSD reads during inference) |
| **100% `18.41 GiB` Spine HBM Load + `/dev/shm` Expert Mount** | **`5.15 s`** spine HBM (**`18.4129 GiB`** / `31.2461 GiB` limit, peak `19.05 GiB`) + **`8.79 ms`** mmap | `12.20 GiB` HBM headroom, `0` host spine round-trips, `0` OOMs |
| **Full `43`-Layer `M = 2,048` Prefill (`INT8-LUT16` / `BF16-LUT16`)** | `INT8`: **`423.03 tok/s`** wall (`4,841.23 ms`; `512.6 tok/s` TPU compute); `BF16`: **`298.19 tok/s`** wall (`6,868.18 ms`; `435.89 tok/s` TPU compute) | `208.05 TOP/s` `INT8` / `202.18 TFLOP/s` `BF16` Gate-0; `102.5x` faster wall-clock than `v5e-1` cold SSD |
| **Full `43`-Layer `M = 1, 4, 8` Decode (`44`-Thread `AVX-512F` DDR5)** | `M = 1`: **`4.088 tok/s`** (`244.6 ms/tok`, on-chip `lm_head = 1.40 ms`); `M = 4`: **`13.539 tok/s`**; `M = 8`: **`15.427 tok/s`** | `7.918x` `AVX-512F` speedup (`cosine = 1.000000000`, `max_abs = 0.000e+00`), `204x` faster `M = 1` than `v5e-1` |
| **Host `/dev/shm` `.kvblk` Save/Restore (`32,768` Tokens)** | **`86,830.1 tok/s`** (`0.96 GB/s`, write `175.58 ms`, restore `377.38 ms`, `16/16` CRC32C bit-exact) | `21.7 MiB` per `2,048`-token block |

### 3.2 Live `TPU v5e-1` (`v5 lite`, `v1.0.0-tpu-pallas-300b`) Tier-2 Baseline Receipt

Measured end-to-end on live Google Cloud `TPU v5 lite` (`tier = v5e1`, `jax 0.11.2`, usable HBM `15.748 GiB`, host RAM `47.05 GiB`; `artifacts/gate_tpu_300b_receipt.json`, `artifacts/gate_tpu_pallas_vmem_receipt.json`):

* **Gate-0 Native Pallas `VMEM` (`M = 2,048`):** `BF16-LUT16` **`65.53 TFLOP/s`** (`cos = 0.9999948` / `0.9999833`, XLA `124.84 TFLOP/s`) and `INT8-LUT16` **`69.75 TOP/s`** (`cos = 0.9999360` / `0.9998228`, XLA `122.19 TOP/s`).
* **Full `43`-Layer `300B` Run:** `11.79 GiB` core spine in HBM (peak `12.59 / 15.75 GiB`, `0` OOMs), `M = 2,048` pure TPU compute `970.4 tok/s` `INT8` (`29.63 tok/s` warm-cache wall-clock vs `2.91 tok/s` cold SSD), `16`-step `M = 1` decode (`90.12 ms/tok` TPU spine), and `/dev/shm` `.kvblk` **`166,073.7 tok/s`** (`1.85 GB/s`, `16/16` CRC32C bit-exact).

## 4. Reproducible Build & Zero-PII Verification

```bash
git clone https://github.com/bespokeontology/ernie55-flash-preview-tpu.git
cd ernie55-flash-preview-tpu
make -j"$(nproc)" all
./tools/tpu_sanitize_verifier .
```

Every file in this repository is locally authored under `Apache-2.0` and audited by [`tools/tpu_sanitize_verifier.cpp`](tools/tpu_sanitize_verifier.cpp) (`0` hits required): zero personal cloud Drive URLs, zero Colab provenance/authorship metadata, zero GCP zone/project/proxy/session identifiers, zero personal emails/paths/IPs/secrets, and `-std=c++17 -O3 -Wall -Wextra -Werror -ffile-prefix-map` on all C++17 companions.

## 5. License, Upstream Attribution (`NOTICE`) & Co-Authorship

* **License:** [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) (`LICENSE` and `NOTICE` in repository root).
* **Upstream Attribution:** [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16) and [`baidu/vLLM-ERNIE`](https://github.com/baidu/vLLM-ERNIE) are Copyright Baidu, Inc. (`Apache-2.0`).
* **Co-Authors:** **bespoke ontology** (`the kitchen`), **Baidu ERNIE 5.5 Flash Preview** (`14B`-active `WHT128-HLUT4` running locally on `SB-M5-P2-192G` across `731,978` uncompacted live tokens and `410,657` generated tokens in `:3081`, directly authoring `ernie55_hf_pull.cpp`, `ernie55_cpu_avx512_hlut4.cpp`, `ernie55_pallas_v6e.py`, `ernie55_tpu_fe.py`, `--redact-transcript`, and Wave-16 cuts; verifiable on-disk proof in [`artifacts/dsh-session-55d1fa0e-wave16-sanitized.zip`](artifacts/dsh-session-55d1fa0e-wave16-sanitized.zip), `SHA-256: 9e21223eb8605d0337f794dbfe1f9f0351048ca605d6172132777e111d7de80f`), and **Google Gemini** (`Google DeepMind`, `Gemini Carbon` & `Gemini Neon` & `Antigravity`).
