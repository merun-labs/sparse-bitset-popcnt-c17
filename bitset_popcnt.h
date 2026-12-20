/*
 * bitset_popcnt.h -- Multi-TU Zero-FP Bitwise Sparse Vector Primitives (ISO C17)
 * Companion artifact to ZND-15 (sparse-bitset-popcnt-c17).
 *
 * TU1 (bitset_tu1_portable.c): Portable baseline C17 SWAR (0 FP, 0 DIV, 0 VEX/EVEX).
 * TU2 (bitset_tu2_avx2.c):     Isolated AVX2 + POPCNT kernels dispatched via CPUID.
 *
 * License: MIT
 */
#ifndef BITSET_POPCNT_H
#define BITSET_POPCNT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int has_popcnt;
    int has_avx2;
} BitsetCpuCaps;

/* Runtime x86-64 CPUID + XGETBV capability probe (safe on non-x86, returns 0/0). */
BitsetCpuCaps bitset_probe_cpu_caps(void);

/* --- TU1: Portable ISO C17 SWAR Kernels (0 FP, 0 DIV, 0 VEX/EVEX) --- */
uint64_t bitset_popcnt64_swar(uint64_t x);
uint64_t bitset_and_popcnt_swar(const uint64_t *a, const uint64_t *b, size_t n_words);
uint64_t bitset_and_popcnt_skip_swar(const uint64_t *a, const uint64_t *b, size_t n_words);
uint64_t bitset_xor_popcnt_swar(const uint64_t *a, const uint64_t *b, size_t n_words);
void     bitset_jaccard_counts_swar(const uint64_t *a, const uint64_t *b, size_t n_words,
                                    uint64_t *out_and, uint64_t *out_or);

/* --- TU2: Isolated Hardware POPCNT & AVX2 vpshufb Kernels (CPUID-gated) --- */
uint64_t bitset_and_popcnt_hw(const uint64_t *a, const uint64_t *b, size_t n_words);
uint64_t bitset_and_popcnt_avx2(const uint8_t *a, const uint8_t *b, size_t n_bytes);
uint64_t bitset_or_popcnt_avx2(const uint8_t *a, const uint8_t *b, size_t n_bytes);
uint64_t bitset_xor_popcnt_avx2(const uint8_t *a, const uint8_t *b, size_t n_bytes);
void     bitset_jaccard_counts_avx2(const uint8_t *a, const uint8_t *b, size_t n_bytes,
                                    uint64_t *out_and, uint64_t *out_or);

#ifdef __cplusplus
}
#endif

#endif /* BITSET_POPCNT_H */
