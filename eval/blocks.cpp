// CPU reference baselines. 32 weights per block, FP16 scale, Q8_0 / Q4_0
// packing or an analogous signed two-bit code. No Bellows code or planes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

static inline float value(uint16_t v) {
    uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

extern "C" void pack(const uint16_t *w, uint8_t *out, int64_t blocks, int bits) {
    const int stride = 4 * bits + 2, half = 1 << (bits - 1);
    #pragma omp parallel for schedule(static) if(blocks > 2048)
    for (int64_t i = 0; i < blocks; ++i) {
        auto *dst = out + i * stride;
        float peak = 0;
        float x[32];
        for (int j = 0; j < 32; ++j) {
            x[j] = value(w[i*32+j]);
            if (std::abs(x[j]) > std::abs(peak)) peak = x[j];
        }
        float d = bits == 8 ? std::abs(peak)/127 : -peak/half;
        float inv = d == 0 ? 0 : 1/d;
        uint16_t scale = _cvtss_sh(d, 0);
        std::memcpy(dst, &scale, 2);
        std::memset(dst+2, 0, stride-2);
        for (int j = 0; j < 32; ++j) {
            if (bits == 8) {
                dst[2+j] = static_cast<int8_t>(std::round(x[j]*inv));
            } else {
                int q = std::clamp(int(x[j]*inv + half + 0.5f), 0, 2*half-1);
                dst[2+j%(stride-2)] |= q << (bits*(j/(stride-2)));
            }
        }
    }
}

template<int bits>
static inline __m256 unpack8(const uint8_t *src, int j, __m256 d) {
    constexpr int width = bits*4;
    auto raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src+2+j%width));
    auto q = _mm256_cvtepi8_epi32(raw);
    if constexpr (bits < 8) {
        q = _mm256_and_si256(_mm256_srli_epi32(q, bits*(j/width)), _mm256_set1_epi32((1<<bits)-1));
        q = _mm256_sub_epi32(q, _mm256_set1_epi32(1<<(bits-1)));
    }
    return _mm256_mul_ps(d, _mm256_cvtepi32_ps(q));
}

template<int bits, bool matvec>
static void apply(const uint8_t *in, int rows, int cols, float *out, const float *x) {
    constexpr int stride = 4*bits+2;
    #pragma omp parallel for schedule(static) if(int64_t(rows)*cols > 65536)
    for (int r=0; r<rows; ++r) {
        const uint8_t *src = in + int64_t(r)*(cols/32)*stride;
        __m256 sum = _mm256_setzero_ps();
        for (int c=0; c<cols; c+=32,src+=stride) {
            uint16_t scale;
            std::memcpy(&scale, src, 2);
            auto d = _mm256_set1_ps(_cvtsh_ss(scale));
            for (int j=0; j<32; j+=8) {
                auto v = unpack8<bits>(src,j,d);
                if constexpr (matvec) sum = _mm256_fmadd_ps(v,_mm256_loadu_ps(x+c+j),sum);
                else _mm256_storeu_ps(out+int64_t(r)*cols+c+j,v);
            }
        }
        if constexpr (matvec) {
            __m128 a = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum,1));
            a = _mm_hadd_ps(a,a);
            out[r] = _mm_cvtss_f32(_mm_hadd_ps(a,a));
        }
    }
}

extern "C" void compute(const uint8_t *in, int rows, int cols, float *out, const float *x, int bits) {
    #define DISPATCH(b) case b: if (x) apply<b,true>(in,rows,cols,out,x); \
        else apply<b,false>(in,rows,cols,out,x); break
    switch (bits) {
        DISPATCH(2);
        DISPATCH(4);
        DISPATCH(8);
    }
}
