/*
 * bitset_tu1_portable.c -- Portable Baseline Translation Unit (TU1) for ZND-15
 * Compiled WITHOUT -mavx2 / -mpopcnt / /arch:AVX2 (ZND-08 Multi-TU Isolation).
 * Audited via isa_gate.py (ZND-06): 0 FP, 0 FMA, 0 DIV, 0 CHK, 0 ABI, 0 EVEX.
 *
 * License: MIT
 */
#include "bitset_popcnt.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

BitsetCpuCaps bitset_probe_cpu_caps(void) {
    BitsetCpuCaps caps = { 0, 0 };
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = { 0, 0, 0, 0 };
    __cpuid(info, 0);
    if (info[0] >= 7) {
        int info1[4] = { 0, 0, 0, 0 };
        int info7[4] = { 0, 0, 0, 0 };
        __cpuid(info1, 1);
        caps.has_popcnt = (info1[2] & (1 << 23)) ? 1 : 0;
        if ((info1[2] & (1 << 27)) && (info1[2] & (1 << 28))) {
            unsigned long long xcr0 = _xgetbv(0);
            if ((xcr0 & 6ULL) == 6ULL) {
                __cpuidex(info7, 7, 0);
                caps.has_avx2 = (info7[1] & (1 << 5)) ? 1 : 0;
            }
        }
    }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) >= 7u) {
        __cpuid(1, eax, ebx, ecx, edx);
        caps.has_popcnt = (ecx & (1u << 23)) ? 1 : 0;
        if ((ecx & (1u << 27)) && (ecx & (1u << 28))) {
            unsigned int xlo = 0, xhi = 0;
            __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
            if ((xlo & 6u) == 6u) {
                __cpuid_count(7, 0, eax, ebx, ecx, edx);
                caps.has_avx2 = (ebx & (1u << 5)) ? 1 : 0;
            }
        }
    }
#endif
    return caps;
}

/* Exact 64-bit SWAR Hamming weight (proved exact across all uint64_t via Z3 Proof 3) */
uint64_t bitset_popcnt64_swar(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (x * 0x0101010101010101ULL) >> 56;
}

uint64_t bitset_and_popcnt_swar(const uint64_t *a, const uint64_t *b, size_t n_words) {
    uint64_t total = 0u;
    size_t i;
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
    for (i = 0u; i < n_words; ++i) {
        total += bitset_popcnt64_swar(a[i] & b[i]);
    }
    return total;
}

uint64_t bitset_and_popcnt_skip_swar(const uint64_t *a, const uint64_t *b, size_t n_words) {
    uint64_t total = 0u;
    size_t i;
    for (i = 0u; i < n_words; ++i) {
        uint64_t w = a[i] & b[i];
        if (w != 0u) {
            total += bitset_popcnt64_swar(w);
        }
    }
    return total;
}

uint64_t bitset_xor_popcnt_swar(const uint64_t *a, const uint64_t *b, size_t n_words) {
    uint64_t total = 0u;
    size_t i;
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
    for (i = 0u; i < n_words; ++i) {
        total += bitset_popcnt64_swar(a[i] ^ b[i]);
    }
    return total;
}

void bitset_jaccard_counts_swar(const uint64_t *a, const uint64_t *b, size_t n_words,
                                uint64_t *out_and, uint64_t *out_or) {
    uint64_t c_and = 0u;
    uint64_t c_or = 0u;
    size_t i;
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
    for (i = 0u; i < n_words; ++i) {
        uint64_t ai = a[i];
        uint64_t bi = b[i];
        c_and += bitset_popcnt64_swar(ai & bi);
        c_or  += bitset_popcnt64_swar(ai | bi);
    }
    *out_and = c_and;
    *out_or  = c_or;
}
