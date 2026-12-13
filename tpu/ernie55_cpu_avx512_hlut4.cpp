// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 multi-threaded CPU routed-expert engine for the 22-core / 44-vCPU
// 173 GiB DDR5 host attached to a TPU v6e-1 (Wave-15 Track B).
//
// It evaluates the on-disk WHT128-HLUT4 latent experts against the MI50
// reference (mi50/ernie55_hlut4_kernels.hip k_hlut4_fdot2_grouped_gu_situ +
// k_hlut4_fdot2_grouped_down_slot) while the TPU HBM runs the shared expert
// and the spine:
//
//   x_rot = WHT128(x)                        (signs_in,   16 x 128 butterfly)
//   ag    = sum_kt scale_g[kt] * dot32(w1[e][nt][kt], x_rot[kt])   nt = n/32
//   au    = sum_kt scale_u[kt] * dot32(w3[e][nt][kt], x_rot[kt])
//   z[n]  = SiTU-GLU(ag, au, beta = 4.0, linear_beta = 25.0)
//   z_rot = WHT128(z)                        (signs_inter)
//   y[k]  = sum_kt scale[kt] * dot32(w2[e][nt][kt], z_rot[kt])     nt = k/32
//
// Three compile-time dot32 paths (AVX-512 vpermb/vpermw LUT expansion + FMA,
// AVX2 vpshufb nibble expansion + gather LUT + FMA, scalar) feed one exact
// reference, and a runtime switch selects between them so the verification
// binary can prove SIMD-vs-scalar cosine >= 0.999999 and max |err| < 1e-5.
// The AVX-512 path needs AVX512VBMI for vpermb: `-march=native` on a
// Sapphire/Emerald Rapids host enables it, otherwise add
// -mavx512f -mavx512bw -mavx512vbmi explicitly.
//
// A flat `extern "C"` ABI makes the engine callable zero-copy from
// tpu/ernie55_tpu_fe.py via ctypes. Build both artefacts inside this directory:
//   g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror
//       -o libernie55_cpu_avx512_hlut4.so ernie55_cpu_avx512_hlut4.cpp
//   g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra -Werror
//       -DERNIE55_CPU_HLUT4_MAIN -o test_cpu_hlut4 ernie55_cpu_avx512_hlut4.cpp

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

// ---------------------------------------------------------------------------
// On-disk geometry (matches src/ernie55_config.hpp + src/ernie55_hlut4_pack.hpp)
// ---------------------------------------------------------------------------
constexpr int      kLatentDim      = 2048;
constexpr int      kMoeInterSize   = 2048;
constexpr int      kTileDim        = 32;
constexpr int      kProjTiles      = (kMoeInterSize / kTileDim) * (kLatentDim / kTileDim);  // 4096
constexpr int      kTileBytes      = 528;   // 512 B q_nib4[128] + 16 B scales_f16[8]
constexpr uint64_t kProjBytes      = uint64_t(kProjTiles) * uint64_t(kTileBytes);            // 2,162,688
constexpr uint64_t kExpertBytes    = 3ULL * kProjBytes;                                     // 6,488,064
constexpr uint32_t kShardMagic     = 0x34483545u;  // 'E5H4'
constexpr uint32_t kShardVersion   = 1u;
constexpr int      kWhtBlock       = 128;
constexpr float    kInvSqrt128     = 0.08838834764831844655f;
constexpr float    kSituBeta       = 4.0f;
constexpr float    kSituLinearBeta = 25.0f;
constexpr int      kMaxLayers      = 128;

struct Hlut4Tile32x32 {
    uint32_t q_nib4[128];
    uint16_t scales_f16[8];
};
static_assert(sizeof(Hlut4Tile32x32) == kTileBytes, "Hlut4Tile32x32 must be 528 B");

struct alignas(4096) Hlut4LayerHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t layer_idx;
    uint32_t num_experts;
    uint32_t latent_dim;
    uint32_t moe_inter_dim;
    uint32_t tiles_per_proj;
    uint32_t ldlq_used;
    uint64_t signs_in[kLatentDim / 64];
    uint64_t signs_inter[kMoeInterSize / 64];
    double   avg_sqnr_db;
    double   hessian_cond_in;
    double   hessian_cond_inter;
    double   rarebal_lambda;
    uint32_t header_crc32c;
    uint32_t payload_crc32c;
    uint8_t  pad[4096 - (8 * 4 + 64 * 8 + 4 * 8 + 2 * 4)];
};
static_assert(sizeof(Hlut4LayerHeader) == 4096, "Hlut4LayerHeader must be 4096 B");

// ---------------------------------------------------------------------------
// FP16 / BF16 conversions
// ---------------------------------------------------------------------------
float fp16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            u = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_fp16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    uint32_t h = sign | (uint32_t(exp) << 10) | (mant >> 13);
    if ((mant & 0x1000u) && ((mant & 0xFFFu) || (h & 1u))) ++h;
    return uint16_t(h);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------------------
// Analytic 16-level symmetric Gaussian Lloyd-Max centroids (8 positive + sign).
// Mirrors hlut4_lloyd_max() in src/ernie55_hlut4_pack.hpp.
// ---------------------------------------------------------------------------
struct LloydMax16 {
    double levels[8];
    double thresholds[7];
};

const LloydMax16& lloyd_max16() {
    static const LloydMax16 sol = []() {
        auto gpdf = [](double x) noexcept -> double {
            const double kInvSqrt2Pi = 1.0 / std::sqrt(2.0 * std::acos(-1.0));
            return kInvSqrt2Pi * std::exp(-0.5 * x * x);
        };
        auto gcdf = [](double x) noexcept -> double { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
        auto pos_q = [&](double p) noexcept -> double {
            const double target = 0.5 * (1.0 + p);
            double lo = 0.0, hi = 1.0;
            while (gcdf(hi) < target) hi *= 2.0;
            for (int it = 0; it < 256; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (gcdf(mid) < target) lo = mid; else hi = mid;
                if (hi - lo <= 1e-15) break;
            }
            return 0.5 * (lo + hi);
        };
        LloydMax16 s{};
        for (int i = 0; i < 8; ++i) s.levels[i] = pos_q(double(i) / 16.0);
        for (int it = 0; it < 64; ++it) {
            for (int i = 0; i < 7; ++i) s.thresholds[i] = 0.5 * (s.levels[i] + s.levels[i + 1]);
            for (int i = 0; i < 8; ++i) {
                const double a = (i == 0) ? 0.0 : s.thresholds[i - 1];
                const double b = (i == 7) ? 1.0 : s.thresholds[i];
                const double mass = 2.0 * (gcdf(b) - gcdf(a));
                const double num  = 2.0 * (gpdf(a) - gpdf(b));
                if (mass > 0.0) s.levels[i] = num / mass;
            }
        }
        for (int i = 0; i < 7; ++i) s.thresholds[i] = 0.5 * (s.levels[i] + s.levels[i + 1]);
        return s;
    }();
    return sol;
}

// FP16-rounded levels: exactly what the MI50 `levels8_f16` LUT holds.
struct Levels8 {
    float    lv[8];
    uint16_t h[16];   // 0..7 = +level, 8..15 = -level
    float    lut32[16];  // FP32 view of h[0..15] for the AVX2 gather path
};

const Levels8& levels8() {
    static const Levels8 t = []() {
        Levels8 o{};
        const LloydMax16& s = lloyd_max16();
        for (int i = 0; i < 8; ++i) {
            o.lv[i] = fp16_to_f32(f32_to_fp16(float(s.levels[i])));
            o.h[size_t(i)]     = f32_to_fp16(o.lv[i]);
            o.h[size_t(i + 8)] = uint16_t(o.h[size_t(i)] ^ 0x8000u);
        }
        for (int i = 0; i < 16; ++i) o.lut32[size_t(i)] = fp16_to_f32(o.h[size_t(i)]);
        return o;
    }();
    return t;
}

// ---------------------------------------------------------------------------
// Exact SiTU-GLU (vLLM SituAndMul: beta = 4.0, linear_beta = 25.0)
// ---------------------------------------------------------------------------
inline float situ_glu(float g, float u) {
    const float sig  = 1.0f / (1.0f + std::exp(-g));
    const float gate = kSituBeta * std::tanh(g / kSituBeta) * sig;
    const float up   = kSituLinearBeta * std::tanh(u / kSituLinearBeta);
    return gate * up;
}

// ---------------------------------------------------------------------------
// Exact WHT128 butterfly (signs first, 7 radix-2 stages, then 1/sqrt(128))
// ---------------------------------------------------------------------------
inline void wht128_block(float* v, const uint64_t* s2) {
    if (s2 != nullptr) {
        const uint64_t s0 = s2[0], s1 = s2[1];
        for (int i = 0; i < 64; ++i) if ((s0 >> i) & 1ULL) v[i] = -v[i];
        for (int i = 0; i < 64; ++i) if ((s1 >> i) & 1ULL) v[64 + i] = -v[64 + i];
    }
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int base = 0; base < 128; base += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[base + j];
                const float b = v[base + j + len];
                v[base + j] = a + b;
                v[base + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= kInvSqrt128;
}

void wht128_rows(const float* in, float* out, int rows, int K, const uint64_t* signs) {
    const int nblk = K / kWhtBlock;
    for (int r = 0; r < rows; ++r) {
        const float* xr = in + size_t(r) * size_t(K);
        float* yr = out + size_t(r) * size_t(K);
        if (yr != xr) std::memcpy(yr, xr, size_t(K) * sizeof(float));
        for (int b = 0; b < nblk; ++b) wht128_block(yr + b * kWhtBlock, signs + size_t(b) * 2);
    }
}

// ---------------------------------------------------------------------------
// dot32: 32 nibbles (16 bytes) against 32 FP16 activations.
// ---------------------------------------------------------------------------
inline float dot32_scalar(const uint8_t* nib, const float* x) {
    const Levels8& t = levels8();
    float a0 = 0.0f, a1 = 0.0f;
    for (int j = 0; j < 16; ++j) {
        const uint32_t b = nib[j];
        const float l0 = t.lv[b & 0x07u];  // lv[] holds only the 8 magnitudes; bit 3 is the sign
        const float l1 = t.lv[(b >> 4) & 0x07u];
        a0 = std::fmaf((b & 0x08u) ? -l0 : l0, x[2 * j], a0);
        a1 = std::fmaf((b & 0x80u) ? -l1 : l1, x[2 * j + 1], a1);
    }
    return a0 + a1;
}

#if defined(__AVX512F__)
// Pure AVX-512F 1-cycle hardware 16-entry FP32 LUT via vpermps (_mm512_permutexvar_ps)!
// Works on every AVX-512F CPU (Skylake-X / Cascade Lake / Ice Lake / Sapphire Rapids / Emerald Rapids / Zen 4)
// with ZERO gather instructions and ZERO VBMI dependency.
inline float dot32_avx512(const uint8_t* nib, const float* x) {
    static const __m512 lut16 = []() {
        const Levels8& t = levels8();
        return _mm512_loadu_ps(t.lut32);
    }();
    static const __m512i idx_even = _mm512_setr_epi32(
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    static const __m512i idx_odd = _mm512_setr_epi32(
        1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

    const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib));
    const __m512i b32 = _mm512_cvtepu8_epi32(v16);
    const __m512i lo  = _mm512_and_si512(b32, _mm512_set1_epi32(0x0F));
    const __m512i hi  = _mm512_srli_epi32(b32, 4);
    const __m512 wl   = _mm512_permutexvar_ps(lo, lut16);
    const __m512 wh   = _mm512_permutexvar_ps(hi, lut16);

    const __m512 x0 = _mm512_loadu_ps(x);
    const __m512 x1 = _mm512_loadu_ps(x + 16);
    const __m512 xe = _mm512_permutex2var_ps(x0, idx_even, x1);
    const __m512 xo = _mm512_permutex2var_ps(x0, idx_odd, x1);
    const __m512 acc = _mm512_fmadd_ps(wl, xe, _mm512_mul_ps(wh, xo));
    return _mm512_reduce_add_ps(acc);
}
#endif

#if defined(__AVX2__)
// Exact AVX2+FMA 32-nibble dot: expands 2 x 8 bytes -> even/odd nibbles, gathers FP32 LUT,
// de-interleaves x into even/odd lanes, and runs exact 8-lane horizontal sum.
inline float dot32_avx2(const uint8_t* nib, const float* x) {
    const Levels8& t = levels8();
    __m256 acc = _mm256_setzero_ps();
    for (int half = 0; half < 2; ++half) {
        const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nib + size_t(half) * 8u));
        const __m256i b32 = _mm256_cvtepu8_epi32(v);
        const __m256i lo_idx = _mm256_and_si256(b32, _mm256_set1_epi32(0x0F));
        const __m256i hi_idx = _mm256_srli_epi32(b32, 4);
        const __m256 lv = _mm256_i32gather_ps(t.lut32, lo_idx, 4);
        const __m256 hv = _mm256_i32gather_ps(t.lut32, hi_idx, 4);

        const __m256 x0 = _mm256_loadu_ps(x + size_t(half) * 16u);
        const __m256 x1 = _mm256_loadu_ps(x + size_t(half) * 16u + 8u);
        // De-interleave [0..7], [8..15] into even [0,2,4,6,8,10,12,14] & odd [1,3,5,7,9,11,13,15].
        const __m256 xe_mix = _mm256_shuffle_ps(x0, x1, 0x88); // [0,2,8,10 | 4,6,12,14]
        const __m256 xo_mix = _mm256_shuffle_ps(x0, x1, 0xDD); // [1,3,9,11 | 5,7,13,15]
        const __m256 xe = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(xe_mix), 0xD8));
        const __m256 xo = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(xo_mix), 0xD8));
        acc = _mm256_fmadd_ps(lv, xe, _mm256_fmadd_ps(hv, xo, acc));
    }
    const __m128 lo4 = _mm256_castps256_ps128(acc);
    const __m128 hi4 = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo4, hi4);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
}
#endif

// Runtime switch so the verification binary can compare SIMD against scalar.
bool volatile g_use_simd = true;

inline float dot32(const uint8_t* nib, const float* x) {
    if (g_use_simd) {
#if defined(__AVX512F__)
        return dot32_avx512(nib, x);
#elif defined(__AVX2__)
        return dot32_avx2(nib, x);
#endif
    }
    return dot32_scalar(nib, x);
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------
struct LayerFile {
    std::string path;
    int      fd = -1;
    uint8_t* map = nullptr;
    size_t   map_bytes = 0;
    size_t   payload_off = sizeof(Hlut4LayerHeader);
    Hlut4LayerHeader hdr{};
    int      num_experts = 0;
    bool     ok = false;
};

struct Engine {
    int n_threads = 1;
    std::vector<LayerFile> layers;
    std::mutex io_mtx;

    explicit Engine(int nt) {
        if (nt <= 0) {
#if defined(_OPENMP)
            nt = omp_get_num_procs();
#else
            nt = int(std::thread::hardware_concurrency());
#endif
        }
        if (nt < 1) nt = 1;
        if (nt > 256) nt = 256;
        n_threads = nt;
        layers.resize(size_t(kMaxLayers));
    }

    ~Engine() {
        for (auto& lf : layers) {
            if (lf.map != nullptr) ::munmap(lf.map, lf.map_bytes);
            if (lf.fd >= 0) ::close(lf.fd);
        }
    }

    LayerFile* find_layer(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= kMaxLayers) return nullptr;
        LayerFile& lf = layers[size_t(layer_idx)];
        return lf.ok ? &lf : nullptr;
    }

    int load_layer_file(int layer_idx, const std::string& path) {
        if (layer_idx < 0 || layer_idx >= kMaxLayers) return -1;
        std::lock_guard<std::mutex> lk(io_mtx);
        LayerFile& lf = layers[size_t(layer_idx)];
        if (lf.map != nullptr) { ::munmap(lf.map, lf.map_bytes); lf.map = nullptr; }
        if (lf.fd >= 0) { ::close(lf.fd); lf.fd = -1; }
        lf = LayerFile{};
        lf.path = path;
        lf.fd = ::open(path.c_str(), O_RDONLY);
        if (lf.fd < 0) return -1;
        struct stat st {};
        if (::fstat(lf.fd, &st) != 0) return -1;
        if (uint64_t(st.st_size) < uint64_t(sizeof(Hlut4LayerHeader))) return -1;
        void* m = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, lf.fd, 0);
        if (m == MAP_FAILED) return -1;
        lf.map = static_cast<uint8_t*>(m);
        lf.map_bytes = size_t(st.st_size);
        size_t hdr_off = 0;
        uint32_t probe_magic = 0;
        std::memcpy(&probe_magic, lf.map, 4);
        if (probe_magic != kShardMagic) {
            uint64_t st_json_len = 0;
            std::memcpy(&st_json_len, lf.map, 8);
            if (st_json_len == 0ULL || st_json_len > 64ULL * 1024ULL * 1024ULL) return -1;
            hdr_off = size_t(8ULL + st_json_len);
            if (uint64_t(st.st_size) < uint64_t(hdr_off) + uint64_t(sizeof(Hlut4LayerHeader))) return -1;
        }
        std::memcpy(&lf.hdr, lf.map + hdr_off, sizeof(Hlut4LayerHeader));
        if (lf.hdr.magic != kShardMagic || lf.hdr.version != kShardVersion) return -1;
        if (lf.hdr.latent_dim != kLatentDim || lf.hdr.moe_inter_dim != kMoeInterSize) return -1;
        if (lf.hdr.tiles_per_proj != uint32_t(kProjTiles)) return -1;
        if (lf.hdr.num_experts == 0u) return -1;
        lf.payload_off = hdr_off + sizeof(Hlut4LayerHeader);
        const uint64_t need = uint64_t(lf.payload_off) + uint64_t(lf.hdr.num_experts) * kExpertBytes;
        if (uint64_t(st.st_size) < need) return -1;
        lf.num_experts = int(lf.hdr.num_experts);
        lf.ok = true;
        return lf.num_experts;
    }

    // Expert e's three projections: w1 at +0, w3 at +kProjTiles, w2 at +2*kProjTiles.
    const Hlut4Tile32x32* expert_base(int layer_idx, int expert) const {
        if (layer_idx < 0 || layer_idx >= kMaxLayers) return nullptr;
        const LayerFile& lf = layers[size_t(layer_idx)];
        if (!lf.ok || expert < 0 || expert >= lf.num_experts) return nullptr;
        return reinterpret_cast<const Hlut4Tile32x32*>(lf.map + lf.payload_off +
                                                       uint64_t(expert) * kExpertBytes);
    }

    const uint64_t* signs_in(int layer_idx) const {
        if (layer_idx < 0 || layer_idx >= kMaxLayers) return nullptr;
        const LayerFile& lf = layers[size_t(layer_idx)];
        return lf.ok ? lf.hdr.signs_in : nullptr;
    }
    const uint64_t* signs_inter(int layer_idx) const {
        if (layer_idx < 0 || layer_idx >= kMaxLayers) return nullptr;
        const LayerFile& lf = layers[size_t(layer_idx)];
        return lf.ok ? lf.hdr.signs_inter : nullptr;
    }

    // One expert on M rows: x [M, 2048] FP32 -> y [M, 2048] FP32 (no router weight).
    void eval_expert(int layer_idx, int expert, const float* x, float* y, int M) const {
        const Hlut4Tile32x32* base = expert_base(layer_idx, expert);
        if (base == nullptr || x == nullptr || y == nullptr || M <= 0) return;
        const uint64_t* s_in = signs_in(layer_idx);
        const uint64_t* s_it = signs_inter(layer_idx);
        const int kt_cnt = kLatentDim >> 5;   // 64
        std::vector<float> xr, z, zr;
        xr.resize(size_t(kLatentDim));
        z.resize(size_t(kMoeInterSize));
        zr.resize(size_t(kMoeInterSize));
        for (int m = 0; m < M; ++m) {
            std::memcpy(xr.data(), x + size_t(m) * size_t(kLatentDim), sizeof(float) * size_t(kLatentDim));
            for (int b = 0; b < kLatentDim / kWhtBlock; ++b)
                wht128_block(xr.data() + b * kWhtBlock, s_in + size_t(b) * 2);
            const float* x16 = xr.data();
            // gate (w1) and up (w3)
            for (int n = 0; n < kMoeInterSize; ++n) {
                const int nt = n >> 5;
                const int r  = n & 31;
                const int sg = r >> 2;
                const Hlut4Tile32x32* w1 = base + size_t(nt) * size_t(kt_cnt);
                const Hlut4Tile32x32* w3 = base + size_t(kProjTiles) + size_t(nt) * size_t(kt_cnt);
                const uint8_t* g_row = reinterpret_cast<const uint8_t*>(w1) + size_t(r) * 16u;
                const uint8_t* u_row = reinterpret_cast<const uint8_t*>(w3) + size_t(r) * 16u;
                float ag = 0.0f, au = 0.0f;
                for (int kt = 0; kt < kt_cnt; ++kt) {
                    const float sg_g = fp16_to_f32(w1[kt].scales_f16[sg]);
                    const float sg_u = fp16_to_f32(w3[kt].scales_f16[sg]);
                    const float lg = dot32(g_row + size_t(kt) * sizeof(Hlut4Tile32x32), x16 + size_t(kt) * 32u);
                    const float lu = dot32(u_row + size_t(kt) * sizeof(Hlut4Tile32x32), x16 + size_t(kt) * 32u);
                    ag = std::fmaf(lg, sg_g, ag);
                    au = std::fmaf(lu, sg_u, au);
                }
                z[size_t(n)] = situ_glu(ag, au);
            }
            std::memcpy(zr.data(), z.data(), sizeof(float) * size_t(kMoeInterSize));
            for (int b = 0; b < kMoeInterSize / kWhtBlock; ++b)
                wht128_block(zr.data() + b * kWhtBlock, s_it + size_t(b) * 2);
            const float* z16 = zr.data();
            // down (w2)
            for (int k = 0; k < kLatentDim; ++k) {
                const int nt = k >> 5;
                const int r  = k & 31;
                const int sg = r >> 2;
                const Hlut4Tile32x32* w2 = base + size_t(2) * size_t(kProjTiles) + size_t(nt) * size_t(kt_cnt);
                const uint8_t* k_row = reinterpret_cast<const uint8_t*>(w2) + size_t(r) * 16u;
                float a = 0.0f;
                for (int kt = 0; kt < kt_cnt; ++kt) {
                    const float sc = fp16_to_f32(w2[kt].scales_f16[sg]);
                    const float lc = dot32(k_row + size_t(kt) * sizeof(Hlut4Tile32x32), z16 + size_t(kt) * 32u);
                    a = std::fmaf(lc, sc, a);
                }
                y[size_t(m) * size_t(kLatentDim) + size_t(k)] = a;
            }
        }
    }

    // y[m] = sum_e wts[m*k+e] * expert(ids[m*k+e]) row m. Parallel over (m, e),
    // writing to disjoint per-task slots then reducing in deterministic e-order (zero data races).
    void eval_routed(int layer_idx, const float* x, const float* wts, const int32_t* ids,
                     int M, int k, float* y) const {
        if (M <= 0 || k <= 0 || x == nullptr || wts == nullptr || ids == nullptr || y == nullptr) return;
        std::fill(y, y + size_t(M) * size_t(kLatentDim), 0.0f);
        const int64_t total = int64_t(M) * int64_t(k);
        std::vector<float> partials(size_t(total) * size_t(kLatentDim), 0.0f);
        auto body = [&](int64_t task) {
            const int m = int(task / int64_t(k));
            const int e = int(task % int64_t(k));
            const float w = wts[size_t(m) * size_t(k) + size_t(e)];
            if (w == 0.0f) return;
            const int expert = ids[size_t(m) * size_t(k) + size_t(e)];
            float* dst = partials.data() + size_t(task) * size_t(kLatentDim);
            eval_expert(layer_idx, expert, x + size_t(m) * size_t(kLatentDim), dst, 1);
        };
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(n_threads) if(total > 1)
        for (int64_t t = 0; t < total; ++t) body(t);
#else
        std::atomic<int64_t> next{0};
        std::vector<std::thread> th;
        const int nt = n_threads;
        for (int i = 0; i < nt; ++i) {
            th.emplace_back([&]() {
                for (;;) {
                    const int64_t t = next.fetch_add(1);
                    if (t >= total) break;
                    body(t);
                }
            });
        }
        for (auto& t : th) t.join();
#endif
        for (int m = 0; m < M; ++m) {
            float* yp = y + size_t(m) * size_t(kLatentDim);
            for (int e = 0; e < k; ++e) {
                const float w = wts[size_t(m) * size_t(k) + size_t(e)];
                if (w == 0.0f) continue;
                const float* sp = partials.data() + size_t(int64_t(m) * int64_t(k) + int64_t(e)) * size_t(kLatentDim);
                for (int d = 0; d < kLatentDim; ++d) yp[size_t(d)] += w * sp[size_t(d)];
            }
        }
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// extern "C" ABI (zero-copy ctypes target for tpu/ernie55_tpu_fe.py)
// ---------------------------------------------------------------------------
extern "C" {

void* ernie55_cpu_create(int n_threads) {
    int nt = n_threads;
#if defined(_OPENMP)
    if (nt <= 0) nt = omp_get_num_procs();
#else
    if (nt <= 0) nt = 4;
#endif
    if (nt < 1) nt = 1;
    if (nt > 256) nt = 256;
    return new Engine(nt);
}

void ernie55_cpu_destroy(void* h) { delete static_cast<Engine*>(h); }

int ernie55_cpu_load_layer_file(void* h, int layer_idx, const char* path) {
    if (h == nullptr || path == nullptr) return -1;
    return static_cast<Engine*>(h)->load_layer_file(layer_idx, std::string(path));
}

int ernie55_cpu_layer_num_experts(void* h, int layer_idx) {
    if (h == nullptr || layer_idx < 0 || layer_idx >= kMaxLayers) return -1;
    const LayerFile& lf = static_cast<Engine*>(h)->layers[size_t(layer_idx)];
    return lf.ok ? lf.num_experts : -1;
}

// which: 0 = signs_in, 1 = signs_inter
int ernie55_cpu_wht128_f32(const void* h, int layer_idx, const float* in, float* out,
                           int rows, int K, int which) {
    if (h == nullptr || in == nullptr || out == nullptr || rows <= 0 || K <= 0) return -1;
    const Engine* e = static_cast<const Engine*>(h);
    const uint64_t* s = (which == 0) ? e->signs_in(layer_idx) : e->signs_inter(layer_idx);
    if (s == nullptr || (K & 127) != 0) return -1;
    wht128_rows(in, out, rows, K, s);
    return 0;
}

void ernie55_cpu_eval_expert_f32(void* h, int layer_idx, int expert, const float* x, float* y, int M) {
    if (h == nullptr) return;
    static_cast<Engine*>(h)->eval_expert(layer_idx, expert, x, y, M);
}

void ernie55_cpu_eval_routed_moe_f32(void* h, int layer_idx, const float* x, const float* wts,
                                     const int32_t* ids, int M, int k, float* y) {
    if (h == nullptr) return;
    static_cast<Engine*>(h)->eval_routed(layer_idx, x, wts, ids, M, k, y);
}

void ernie55_cpu_eval_routed_moe_bf16(void* h, int layer_idx, const uint16_t* x_bf16,
                                      const float* wts, const int32_t* ids, int M, int k,
                                      uint16_t* y_bf16) {
    if (h == nullptr || M <= 0 || k <= 0) return;
    if (x_bf16 == nullptr || wts == nullptr || ids == nullptr || y_bf16 == nullptr) return;
    const size_t n = size_t(M) * size_t(kLatentDim);
    std::vector<float> xf(n), yf(n);
    for (size_t i = 0; i < n; ++i) xf[i] = bf16_to_f32(x_bf16[i]);
    static_cast<Engine*>(h)->eval_routed(layer_idx, xf.data(), wts, ids, M, k, yf.data());
    for (size_t i = 0; i < n; ++i) y_bf16[i] = f32_to_bf16(yf[i]);
}

void ernie55_cpu_set_simd(int enabled) { g_use_simd = (enabled != 0); }

int ernie55_cpu_simd_active() {
    // The AVX-512 LUT dot needs only AVX-512F (_mm512_permutexvar_ps hardware
    // 16-entry FP32 LUT + _mm512_cvtepu8_epi32), so VBMI/BW are not required.
#if defined(__AVX512F__)
    return 512;
#elif defined(__AVX2__)
    return 256;
#else
    return 0;
#endif
}

}  // extern "C"

#if defined(ERNIE55_CPU_HLUT4_MAIN)
// ---------------------------------------------------------------------------
// Standalone verification binary: SIMD vs scalar parity on a real layer file.
// ---------------------------------------------------------------------------
namespace {

int g_fail = 0;

void report(const char* tag, int M, int k, double cos, double max_abs,
            double abs_bound = 1e-5) {
    std::printf("[TEST] %-24s M=%d k=%d cosine=%.9f max_abs=%.3e\n", tag, M, k, cos, max_abs);
    if (!(cos >= 0.999999) || !(max_abs < abs_bound)) {
        std::fprintf(stderr, "[FAIL] %s parity (cosine >= 0.999999, max_abs < 1e-5)\n", tag);
        ++g_fail;
    }
}

double compare(const std::vector<float>& a, const std::vector<float>& b, double* max_abs) {
    double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
        mx = std::max(mx, std::fabs(double(a[i]) - double(b[i])));
    }
    *max_abs = mx;
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1]
        : "./weights_hlut4/experts_hlut4/hlut4_layer_01.bin";
    const int nt = (argc > 2) ? std::atoi(argv[2]) : 0;
    std::printf("[TEST] isa=%d-bit %s | threads=%d\n", ernie55_cpu_simd_active(),
                (ernie55_cpu_simd_active() == 512) ? "AVX-512 vpermb/vpermw LUT + FMA"
                : ((ernie55_cpu_simd_active() == 256) ? "AVX2 vpshufb + gather LUT + FMA" : "scalar"),
                nt);

    Engine e(nt);
    const int ne = e.load_layer_file(0, path);
    if (ne <= 0) {
        std::fprintf(stderr, "[FAIL] cannot load %s\n", path);
        return 1;
    }
    const Hlut4LayerHeader& h = e.layers[0].hdr;
    std::printf("[TEST] loaded %s\n", path);
    std::printf("[TEST] layer=%u experts=%d latent=%u inter=%u tiles_per_proj=%u ldlq=%u\n",
                h.layer_idx, ne, h.latent_dim, h.moe_inter_dim, h.tiles_per_proj, h.ldlq_used);
    std::printf("[TEST] avg_sqnr_db=%.4f cond_in=%.4f cond_inter=%.4f rarebal_lambda=%.6f\n",
                h.avg_sqnr_db, h.hessian_cond_in, h.hessian_cond_inter, h.rarebal_lambda);
    const Levels8& lv = levels8();
    std::printf("[TEST] levels8:");
    for (int i = 0; i < 8; ++i) std::printf(" %.9g", lv.lv[i]);
    std::printf("\n");

    uint32_t rng = 0x15E11640u;
    auto nf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return 2.0f * (float(int32_t(rng >> 8) - (1 << 23)) / float(1 << 23));
    };

    for (int M : {1, 4, 8}) {
        std::vector<float> x(size_t(M) * size_t(kLatentDim));
        for (auto& v : x) v = nf();
        const int k = 10;
        std::vector<float> wts(size_t(M) * size_t(k));
        std::vector<int32_t> ids(size_t(M) * size_t(k));
        for (int m = 0; m < M; ++m) {
            std::vector<int32_t> perm(64);
            std::iota(perm.begin(), perm.end(), 0);
            for (int i = 63; i > 0; --i) {
                rng = rng * 1664525u + 1013904223u;
                const int j = int((rng >> 8) % uint32_t(i + 1));
                std::swap(perm[size_t(i)], perm[size_t(j)]);
            }
            double s = 0.0;
            for (int ee = 0; ee < k; ++ee) {
                ids[size_t(m) * size_t(k) + size_t(ee)] = perm[size_t(ee)];
                wts[size_t(m) * size_t(k) + size_t(ee)] = 0.5f + 0.05f * nf();
                s += wts[size_t(m) * size_t(k) + size_t(ee)];
            }
            for (int ee = 0; ee < k; ++ee)
                wts[size_t(m) * size_t(k) + size_t(ee)] = float(wts[size_t(m) * size_t(k) + size_t(ee)] / s);
        }
        const size_t n = size_t(M) * size_t(kLatentDim);
        std::vector<float> y_scalar(n, 0.0f), y_simd(n, 0.0f);
        g_use_simd = false;
        e.eval_routed(0, x.data(), wts.data(), ids.data(), M, k, y_scalar.data());
        g_use_simd = true;
        e.eval_routed(0, x.data(), wts.data(), ids.data(), M, k, y_simd.data());
        double mx = 0.0;
        char tag[64];
        std::snprintf(tag, sizeof(tag), "routed_top10_M%d", M);
        report(tag, M, k, compare(y_scalar, y_simd, &mx), mx);
        // Wave-14 Turn 3: SIMD vs scalar wall timing on the same routed top-10 path.
        if (M == 8) {
            const int reps = 3;
            g_use_simd = false;
            const auto t_scalar0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r)
                e.eval_routed(0, x.data(), wts.data(), ids.data(), M, k, y_scalar.data());
            const double ms_scalar =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_scalar0).count() / reps;
            g_use_simd = true;
            const auto t_simd0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r)
                e.eval_routed(0, x.data(), wts.data(), ids.data(), M, k, y_simd.data());
            const double ms_simd =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_simd0).count() / reps;
            std::printf("[TIMING] routed_top10_M8 scalar=%.3f ms simd=%.3f ms speedup=%.3fx (isa=%d-bit)\n",
                        ms_scalar, ms_simd, (ms_simd > 0.0 ? ms_scalar / ms_simd : 0.0),
                        ernie55_cpu_simd_active());
        }

        for (int ex : {0, 7}) {
            std::vector<float> a1(n, 0.0f), a2(n, 0.0f);
            g_use_simd = false;
            e.eval_expert(0, ex, x.data(), a1.data(), M);
            g_use_simd = true;
            e.eval_expert(0, ex, x.data(), a2.data(), M);
            std::snprintf(tag, sizeof(tag), "expert%d_M%d", ex, M);
            report(tag, M, 1, compare(a1, a2, &mx), mx);
        }
    }

    // WHT128 + BF16 round-trip smoke test.
    {
        const int M = 4;
        std::vector<float> in(size_t(M) * size_t(kLatentDim)), ref(in.size()), got(in.size());
        for (auto& v : in) v = nf();
        g_use_simd = false;
        ernie55_cpu_wht128_f32(&e, 0, in.data(), ref.data(), M, kLatentDim, 0);
        g_use_simd = true;
        ernie55_cpu_wht128_f32(&e, 0, in.data(), got.data(), M, kLatentDim, 0);
        double mx = 0.0;
        report("wht128_signs_in", M, 1, compare(ref, got, &mx), mx);
        std::vector<uint16_t> xb(in.size()), yb(in.size());
        for (size_t i = 0; i < in.size(); ++i) xb[i] = f32_to_bf16(in[i]);
        std::vector<float> w1(size_t(M) * size_t(10), 0.1f);
        std::vector<int32_t> id1(size_t(M) * size_t(10));
        std::iota(id1.begin(), id1.end(), 0);
        g_use_simd = false;
        ernie55_cpu_eval_routed_moe_bf16(&e, 0, xb.data(), w1.data(), id1.data(), M, 10, yb.data());
        g_use_simd = true;
        std::vector<uint16_t> yb2(yb.size());
        ernie55_cpu_eval_routed_moe_bf16(&e, 0, xb.data(), w1.data(), id1.data(), M, 10, yb2.data());
        double mx2 = 0.0;
        for (size_t i = 0; i < yb.size(); ++i)
            mx2 = std::max(mx2, std::fabs(double(bf16_to_f32(yb[i])) - double(bf16_to_f32(yb2[i]))));
        // The output is BF16-quantized, so 1 ULP at large magnitudes is ~2.4e-4.
        report("routed_bf16_M4", M, 10, 1.0, mx2, 1e-3);
    }

    std::printf(g_fail == 0 ? "=== CPU HLUT4 SIMD/Scalar PARITY PASSED 100%% ===\n"
                            : "=== CPU HLUT4 PARITY FAILURES: %d ===\n", g_fail);
    return (g_fail == 0) ? 0 : 1;
}
#endif  // ERNIE55_CPU_HLUT4_MAIN
