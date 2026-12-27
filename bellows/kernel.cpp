// One group = 32 BF16 weights. Base: BF16 max + 16 sign/magnitude
// bytes. Exact refinement: 32 low bytes + 16 packed high nibbles.
// For i and i+16 the low/high nibbles share a byte (two SIMD lanes).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif

using byte = uint8_t;
using word = uint16_t;

static inline float fp(word v) {
    uint32_t bits = uint32_t(v) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline word bf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

static inline int nib(const byte* p, int i) {
    return (p[i % 16] >> (i / 16 * 4)) & 15;
}
static inline void put(byte* p, int i, int v) {
    if (i < 16) p[i] = v & 15;
    else p[i-16] |= (v & 15) << 4;
}

extern "C" int encode(const word* src, byte* base, byte* ref, long groups, int threads) {
    int errors = 0;
    #pragma omp parallel for num_threads(threads) reduction(+:errors)
    for (long g = 0; g < groups; ++g) {
        const word* x = src + 32*g;
        byte *b = base + 18*g, *r = ref + 48*g;
        int peak = 0, smallest = 32767;
        for (int i=0; i<32; ++i) {
            int mag = x[i] & 32767;
            peak = std::max(peak, mag);
            if (mag) smallest = std::min(smallest, mag);
        }
        if (peak >= 0x7f80) { ++errors; continue; }
        // Outliers spanning >30 binary orders use a literal bit split.
        // In that exceptional group only, the low-mode estimate is zero.
        bool literal = peak - smallest > 3966;
        word tag = peak | (literal ? 0x8000 : 0);
        memcpy(b, &tag, 2);
        double mul = peak ? 7.0 / fp(peak) : 0;
        for (int i=0; i<32; ++i) {
            int mag = x[i] & 32767;
            int q = int(fp(mag)*mul + 0.5);
            // BF16 rank error about a coarse predictor, reserving 4095 for zero.
            int d = mag ? peak + 16*q - mag : 4095;
            int code = q | ((x[i] >> 12) & 8);
            if (literal) { code = x[i] >> 12; d = x[i] & 4095; }
            put(b+2, i, code);
            r[i] = d;
            put(r+32, i, d >> 8);
        }
    }
    return errors;
}

static inline void exact(const byte* b, const byte* r, word* dst) {
    word peak;
    memcpy(&peak, b, 2);
#ifdef __AVX2__
    if (!(peak & 0x8000)) {
        auto q = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(b+2)));
        auto h = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r+32)));
        for (int i=0; i<32; i+=16) {
            auto lo = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r+i)));
            auto d = _mm256_or_si256(lo, _mm256_slli_epi16(h & _mm256_set1_epi16(15), 8));
            auto pred = _mm256_add_epi16(_mm256_set1_epi16(peak), _mm256_slli_epi16(q & _mm256_set1_epi16(7),4));
            auto mag = _mm256_andnot_si256(_mm256_cmpeq_epi16(d, _mm256_set1_epi16(4095)),
                                           _mm256_sub_epi16(pred,d));
            auto sign = _mm256_slli_epi16(q & _mm256_set1_epi16(8), 12);
            _mm256_storeu_si256((__m256i*)(dst+i), sign | mag);
            h = _mm256_srli_epi16(h,4);
            q = _mm256_srli_epi16(q,4);
        }
        return;
    }
#endif
    for (int i=0; i<32; ++i) {
        int q = nib(b+2,i), d = r[i] + (nib(r+32,i)<<8);
        dst[i] = (peak & 0x8000) ? (q<<12)|d :
                 ((q&8)<<12) | (d==4095 ? 0 : peak + 16*(q&7) - d);
    }
}

// Optional narrower refinement generated once on load. Signed delta
// in units of 1/16 of the base quantization step.
extern "C" void narrow(const byte* base, const byte* ref, byte* out, long groups, int threads) {
    #pragma omp parallel for num_threads(threads)
    for (long g=0; g<groups; ++g) {
        const byte* b = base + 18*g;
        word peak, tmp[32];
        memcpy(&peak, b, 2);
        exact(b, ref+48*g, tmp);
        double mul = peak && peak < 32768 ? 112.0 / fp(peak) : 0;
        for (int i=0; i<32; ++i) {
            int d = int(std::abs(fp(tmp[i]))*mul + 0.5) - 16*(nib(b+2,i)&7);
            put(out + 16*g, i, std::clamp(d,-8,7)+8);
        }
    }
}

static inline float scale(const byte* b, int bits) {
    word peak;
    memcpy(&peak,b,2);
    return peak & 32768 ? 0.f : fp(peak) / (bits==4 ? 7.f : 112.f);
}
static inline int quant(const byte* b, const byte* delta, int i) {
    int q = nib(b+2,i);
    int v = q & 7;
    if (delta) v = v*16 + nib(delta,i)-8;
    return q & 8 ? -v : v;
}
extern "C" void decode(const byte* base, const byte* ref, word* out, long groups, int bits, int threads) {
    #pragma omp parallel for num_threads(threads)
    for (long g=0; g<groups; ++g) {
        const byte* b = base + 18*g;
        if (bits == 16) exact(b, ref+48*g, out+32*g);
        else {
            float s = scale(b,bits);
            for (int i=0; i<32; ++i)
                out[32*g+i] = bf(s*quant(b, ref ? ref+16*g : nullptr,i));
        }
    }
}

extern "C" void gemv(const byte* base, const byte* ref, const float* x,
                     float* out, int rows, int cols, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int row=0; row<rows; ++row) {
#ifdef __AVX2__
        __m256 acc = _mm256_setzero_ps();
#else
        float acc = 0;
#endif
        for (int j=0; j<cols; j+=32) {
            long g = (long(row)*cols+j)/32;
            const byte* b = base+18*g;
            const byte* d = ref ? ref+16*g : nullptr;
            float s = scale(b, ref ? 8 : 4);
#ifdef __AVX2__
            auto q = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(b+2)));
            auto z = d ? _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)d)) : _mm256_setzero_si256();
            __m256 sum = _mm256_setzero_ps();
            for (int i=0; i<32; i+=16) {
                auto m = _mm256_and_si256(q, _mm256_set1_epi16(7));
                if (d) m = _mm256_sub_epi16(_mm256_add_epi16(_mm256_slli_epi16(m,4),
                               z & _mm256_set1_epi16(15)),_mm256_set1_epi16(8));
                m = _mm256_sign_epi16(m, _mm256_slli_epi16(q,12) | _mm256_set1_epi16(1));
                auto a = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(m)));
                auto c = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(m,1)));
                sum = _mm256_fmadd_ps(a, _mm256_loadu_ps(x+j+i), sum);
                sum = _mm256_fmadd_ps(c, _mm256_loadu_ps(x+j+i+8), sum);
                q = _mm256_srli_epi16(q,4);
                z = _mm256_srli_epi16(z,4);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(s),sum,acc);
#else
            for (int i=0; i<32; ++i) acc += x[j+i]*s*quant(b,d,i);
#endif
        }
#ifdef __AVX2__
        auto t = _mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));
        t = _mm_hadd_ps(t,t);
        out[row] = _mm_cvtss_f32(_mm_hadd_ps(t,t));
#else
        out[row] = acc;
#endif
    }
}
