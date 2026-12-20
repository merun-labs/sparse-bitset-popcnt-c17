/*
 * bitset_tu2_avx2.c -- Isolated Hardware POPCNT & AVX2 Translation Unit (TU2)
 * Compiled WITH /arch:AVX2 (MSVC) or -mavx2 -mpopcnt (GCC).
 * Dispatched ONLY after bitset_probe_cpu_caps() certifies CPUID support (ZND-08).
 *
 * Implements 4-way unrolled HW POPCNT and Mula-Kurz-Lemire AVX2 vpshufb
 * nibble-LUT popcount with 8-vector (256 B) inner flush (strictly <= 31 iters,
 * Z3 Proof 4 guarantees zero uint8 accumulator overflow).
 *
 * License: MIT
 */
#include "bitset_popcnt.h"

#include <immintrin.h>
#include <string.h>

static uint64_t hw_popcnt64(uint64_t x) {
#if defined(_MSC_VER)
    return (uint64_t)__popcnt64(x);
#else
    return (uint64_t)__builtin_popcountll(x);
#endif
}

uint64_t bitset_and_popcnt_hw(const uint64_t *a, const uint64_t *b, size_t n_words) {
    uint64_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
    size_t i = 0u;

    for (; i + 4u <= n_words; i += 4u) {
        c0 += hw_popcnt64(a[i] & b[i]);
        c1 += hw_popcnt64(a[i + 1u] & b[i + 1u]);
        c2 += hw_popcnt64(a[i + 2u] & b[i + 2u]);
        c3 += hw_popcnt64(a[i + 3u] & b[i + 3u]);
    }
    for (; i < n_words; ++i) {
        c0 += hw_popcnt64(a[i] & b[i]);
    }
    return c0 + c1 + c2 + c3;
}

static __m256i avx2_popcnt_byte_vec(__m256i v, __m256i lut, __m256i mask_lo) {
    __m256i lo = _mm256_and_si256(v, mask_lo);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_lo);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
}

static uint64_t hsum_epi64(__m256i total) {
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, total);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

static uint64_t popcnt_tail_bytes(const uint8_t *a, const uint8_t *b, size_t n_bytes, int op) {
    uint64_t total = 0u;
    size_t i = 0u;
    for (; i + 8u <= n_bytes; i += 8u) {
        uint64_t va = 0u, vb = 0u, w = 0u;
        memcpy(&va, a + i, 8u);
        memcpy(&vb, b + i, 8u);
        if (op == 0) w = va & vb;
        else if (op == 1) w = va | vb;
        else w = va ^ vb;
        total += hw_popcnt64(w);
    }
    for (; i < n_bytes; ++i) {
        uint8_t w = (op == 0) ? (uint8_t)(a[i] & b[i])
                  : (op == 1) ? (uint8_t)(a[i] | b[i])
                              : (uint8_t)(a[i] ^ b[i]);
        total += hw_popcnt64((uint64_t)w);
    }
    return total;
}

uint64_t bitset_and_popcnt_avx2(const uint8_t *a, const uint8_t *b, size_t n_bytes) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i total = zero;
    size_t i = 0u;

    /* Process 256 bytes (8 x 32B AVX2 vectors) per flush: max byte sum = 8*8 = 64 <= 248 */
    for (; i + 256u <= n_bytes; i += 256u) {
        __m256i acc = zero;
        int k;
        for (k = 0; k < 8; ++k) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i + (size_t)k * 32u));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i + (size_t)k * 32u));
            acc = _mm256_add_epi8(acc, avx2_popcnt_byte_vec(_mm256_and_si256(va, vb), lut, mask_lo));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(acc, zero));
    }
    if (i + 32u <= n_bytes) {
        __m256i acc = zero;
        for (; i + 32u <= n_bytes; i += 32u) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
            acc = _mm256_add_epi8(acc, avx2_popcnt_byte_vec(_mm256_and_si256(va, vb), lut, mask_lo));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(acc, zero));
    }
    return hsum_epi64(total) + popcnt_tail_bytes(a + i, b + i, n_bytes - i, 0);
}

uint64_t bitset_or_popcnt_avx2(const uint8_t *a, const uint8_t *b, size_t n_bytes) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i total = zero;
    size_t i = 0u;

    for (; i + 256u <= n_bytes; i += 256u) {
        __m256i acc = zero;
        int k;
        for (k = 0; k < 8; ++k) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i + (size_t)k * 32u));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i + (size_t)k * 32u));
            acc = _mm256_add_epi8(acc, avx2_popcnt_byte_vec(_mm256_or_si256(va, vb), lut, mask_lo));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(acc, zero));
    }
    if (i + 32u <= n_bytes) {
        __m256i acc = zero;
        for (; i + 32u <= n_bytes; i += 32u) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
            acc = _mm256_add_epi8(acc, avx2_popcnt_byte_vec(_mm256_or_si256(va, vb), lut, mask_lo));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(acc, zero));
    }
    return hsum_epi64(total) + popcnt_tail_bytes(a + i, b + i, n_bytes - i, 1);
}

uint64_t bitset_xor_popcnt_avx2(const uint8_t *a, const uint8_t *b, size_t n_bytes) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i total = zero;
    size_t i = 0u;

    for (; i + 256u <= n_bytes; i += 256u) {
        __m256i acc = zero;
        int k;
        for (k = 0; k < 8; ++k) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i + (size_t)k * 32u));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i + (size_t)k * 32u));
            acc = _mm256_add_epi8(acc, avx2_popcnt_byte_vec(_mm256_xor_si256(va, vb), lut, mask_lo));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(acc, zero));
    }
    if (i + 32u <= n_bytes) {
        __m256i acc = zero;
        for (; i + 32u <= n_bytes; i += 32u) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
            acc = _mm256_add_epi8(acc, avx2_popcnt_byte_vec(_mm256_xor_si256(va, vb), lut, mask_lo));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(acc, zero));
    }
    return hsum_epi64(total) + popcnt_tail_bytes(a + i, b + i, n_bytes - i, 2);
}

void bitset_jaccard_counts_avx2(const uint8_t *a, const uint8_t *b, size_t n_bytes,
                                uint64_t *out_and, uint64_t *out_or) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i tot_and = zero;
    __m256i tot_or = zero;
    size_t i = 0u;

    for (; i + 256u <= n_bytes; i += 256u) {
        __m256i acc_and = zero;
        __m256i acc_or = zero;
        int k;
        for (k = 0; k < 8; ++k) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i + (size_t)k * 32u));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i + (size_t)k * 32u));
            acc_and = _mm256_add_epi8(acc_and, avx2_popcnt_byte_vec(_mm256_and_si256(va, vb), lut, mask_lo));
            acc_or  = _mm256_add_epi8(acc_or,  avx2_popcnt_byte_vec(_mm256_or_si256(va, vb),  lut, mask_lo));
        }
        tot_and = _mm256_add_epi64(tot_and, _mm256_sad_epu8(acc_and, zero));
        tot_or  = _mm256_add_epi64(tot_or,  _mm256_sad_epu8(acc_or,  zero));
    }
    if (i + 32u <= n_bytes) {
        __m256i acc_and = zero;
        __m256i acc_or = zero;
        for (; i + 32u <= n_bytes; i += 32u) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
            acc_and = _mm256_add_epi8(acc_and, avx2_popcnt_byte_vec(_mm256_and_si256(va, vb), lut, mask_lo));
            acc_or  = _mm256_add_epi8(acc_or,  avx2_popcnt_byte_vec(_mm256_or_si256(va, vb),  lut, mask_lo));
        }
        tot_and = _mm256_add_epi64(tot_and, _mm256_sad_epu8(acc_and, zero));
        tot_or  = _mm256_add_epi64(tot_or,  _mm256_sad_epu8(acc_or,  zero));
    }
    *out_and = hsum_epi64(tot_and) + popcnt_tail_bytes(a + i, b + i, n_bytes - i, 0);
    *out_or  = hsum_epi64(tot_or)  + popcnt_tail_bytes(a + i, b + i, n_bytes - i, 1);
}
