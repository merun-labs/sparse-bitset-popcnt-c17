/*
 * bitset_bench.c -- Multi-Layer Empirical Audit & ABBA Benchmark for ZND-15
 * (sparse-bitset-popcnt-c17): Bitwise Operations on Binary Sparse Vectors
 * (POPCNT, SWAR/AVX2 Multi-TU Isolation, 64-Byte Cache-Line Alignment, and
 * Sparsity Crossover) following the MerunBench ABBA/rIQR protocol (ZND-01/33).
 *
 * License: MIT
 */
#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif

#include "bitset_popcnt.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sched.h>
#include <time.h>
#include <unistd.h>
#endif

static uint64_t xs64_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static uint64_t fnv64_u64(uint64_t h, uint64_t v) {
    int b;
    for (b = 0; b < 8; ++b) {
        h ^= (v >> (b * 8)) & 0xFFu;
        h *= 1099511628211ULL;
    }
    return h;
}

static int pin_core2(void) {
#if defined(_WIN32)
    DWORD_PTR mask = (DWORD_PTR)1u << 2;
    return SetThreadAffinityMask(GetCurrentThread(), mask) != 0 ? 1 : 0;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(2, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0 ? 1 : 0;
#else
    return 0;
#endif
}

static double now_ns(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1e9 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
#endif
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double quantile_sorted(const double *a, size_t n, double q) {
    double pos = q * (double)(n - 1u);
    size_t lo = (size_t)pos;
    size_t hi = (lo + 1u < n) ? (lo + 1u) : lo;
    double frac = pos - (double)lo;
    return a[lo] + frac * (a[hi] - a[lo]);
}

static uint8_t *align64_ptr(void *raw) {
    uintptr_t p = (uintptr_t)raw;
    uintptr_t aligned = (p + 63u) & ~(uintptr_t)63u;
    return (uint8_t *)aligned;
}

static void fill_density(uint64_t *buf, size_t n_words, double density, uint64_t *rng) {
    uint64_t thr = (uint64_t)(density * 18446744073709551615.0);
    size_t i;
    int b;
    for (i = 0u; i < n_words; ++i) {
        uint64_t w = 0u;
        if (density >= 0.499 && density <= 0.501) {
            w = xs64_next(rng);
        } else {
            for (b = 0; b < 64; ++b) {
                if (xs64_next(rng) < thr) {
                    w |= (1ULL << b);
                }
            }
        }
        buf[i] = w;
    }
}

static volatile uint64_t g_sink = 0u;

/* --- Layer 0: Cross-OS Bit-Identity & Multi-Kernel Parity --- */
static int run_layer0_parity(BitsetCpuCaps caps) {
    uint64_t rng = 0x15D4EB2F165667C5ULL;
    uint64_t h = 14695981039346656037ULL;
    void *raw_a = malloc(16384u + 192u);
    void *raw_b = malloc(16384u + 192u);
    uint8_t *a_base = align64_ptr(raw_a);
    uint8_t *b_base = align64_ptr(raw_b);
    int mismatches = 0;
    int t;

    if (!raw_a || !raw_b) exit(2);

    /* Test 2000 variable-length random vectors (1..256 words) + edge patterns */
    for (t = 0; t < 2000; ++t) {
        size_t n_words = 1u + (size_t)(xs64_next(&rng) % 256u);
        size_t n_bytes = n_words * 8u;
        uint64_t *a = (uint64_t *)a_base;
        uint64_t *b = (uint64_t *)b_base;
        size_t i;
        uint64_t c_swar, c_skip, c_xor_s, j_and_s = 0u, j_or_s = 0u;
        uint64_t pop_a = 0u, pop_b = 0u;

        for (i = 0u; i < n_words; ++i) {
            if (t == 0) { a[i] = 0u; b[i] = 0u; }
            else if (t == 1) { a[i] = ~0ULL; b[i] = ~0ULL; }
            else if (t == 2) { a[i] = 0xAAAAAAAAAAAAAAAAULL; b[i] = 0x5555555555555555ULL; }
            else { a[i] = xs64_next(&rng); b[i] = xs64_next(&rng); }
            pop_a += bitset_popcnt64_swar(a[i]);
            pop_b += bitset_popcnt64_swar(b[i]);
        }

        c_swar = bitset_and_popcnt_swar(a, b, n_words);
        c_skip = bitset_and_popcnt_skip_swar(a, b, n_words);
        c_xor_s = bitset_xor_popcnt_swar(a, b, n_words);
        bitset_jaccard_counts_swar(a, b, n_words, &j_and_s, &j_or_s);

        if (c_swar != c_skip || c_swar != j_and_s) mismatches++;
        if (j_and_s + j_or_s != pop_a + pop_b) mismatches++;
        if (c_xor_s != (j_or_s - j_and_s)) mismatches++;

        if (caps.has_popcnt) {
            uint64_t c_hw = bitset_and_popcnt_hw(a, b, n_words);
            if (c_hw != c_swar) mismatches++;
        }
        if (caps.has_avx2) {
            uint64_t c_avx = bitset_and_popcnt_avx2(a_base, b_base, n_bytes);
            uint64_t c_or = bitset_or_popcnt_avx2(a_base, b_base, n_bytes);
            uint64_t c_xor = bitset_xor_popcnt_avx2(a_base, b_base, n_bytes);
            uint64_t j_and_a = 0u, j_or_a = 0u;
            bitset_jaccard_counts_avx2(a_base, b_base, n_bytes, &j_and_a, &j_or_a);
            if (c_avx != c_swar || c_or != j_or_s || c_xor != c_xor_s ||
                j_and_a != j_and_s || j_or_a != j_or_s) {
                mismatches++;
            }
            /* Also test +48 B unaligned copy parity on first 200 cases */
            if (t < 200) {
                memmove(a_base + 48u, a_base, n_bytes);
                memmove(b_base + 48u, b_base, n_bytes);
                if (bitset_and_popcnt_avx2(a_base + 48u, b_base + 48u, n_bytes) != c_swar) {
                    mismatches++;
                }
            }
        }
        h = fnv64_u64(h, c_swar);
        h = fnv64_u64(h, j_or_s);
        h = fnv64_u64(h, c_xor_s);
    }

    free(raw_a);
    free(raw_b);
    printf("LAYER0_PARITY | cases=2000 | mismatches=%d | PURE_BITSET_FNV64=0x%016llx\n",
           mismatches, (unsigned long long)h);
    return mismatches != 0;
}

static void report_abba_bw(const char *tag, const double *ta, const double *tb,
                           size_t r, double total_bytes_per_run) {
    double ratios[32], sa[32], sb[32], sr[32];
    size_t i;
    double med_a, med_b, med_r, q25, q75, p95_b, p99_b, max_b, riqr;

    for (i = 0u; i < r; ++i) {
        ratios[i] = ta[i] / tb[i];
        sa[i] = ta[i]; sb[i] = tb[i]; sr[i] = ratios[i];
    }
    qsort(sa, r, sizeof(double), cmp_double);
    qsort(sb, r, sizeof(double), cmp_double);
    qsort(sr, r, sizeof(double), cmp_double);

    med_a = quantile_sorted(sa, r, 0.5);
    med_b = quantile_sorted(sb, r, 0.5);
    med_r = quantile_sorted(sr, r, 0.5);
    q25 = quantile_sorted(sr, r, 0.25);
    q75 = quantile_sorted(sr, r, 0.75);
    p95_b = quantile_sorted(sb, r, 0.95);
    p99_b = quantile_sorted(sb, r, 0.99);
    max_b = sb[r - 1u];
    riqr = (med_r > 0.0) ? ((q75 - q25) / med_r * 100.0) : 999.0;

    printf("ABBA_%s | pairs=%zu | base_ms=%.3f (%.2f GB/s) | cand_ms=%.3f (%.2f GB/s) | p95=%.3f p99=%.3f max=%.3f ms | speedup=%.4fx | rIQR=%.2f%% | gate=%s\n",
           tag, r,
           med_a * 1e-6, total_bytes_per_run / med_a,
           med_b * 1e-6, total_bytes_per_run / med_b,
           p95_b * 1e-6, p99_b * 1e-6, max_b * 1e-6,
           med_r, riqr, (riqr <= 5.0) ? "PASS" : "WARN");
    printf("PAIR_RATIOS_%s =", tag);
    for (i = 0u; i < r; ++i) printf(" %.5f", ratios[i]);
    printf("\n");
}

/* --- Layer 1 & Layer 2: Footprint Sweep (L1D -> L2) + 64B Cache-Line Alignment --- */
static void run_layer1_and_layer2(BitsetCpuCaps caps) {
    const size_t sizes_bits[4] = { 4096u, 16384u, 65536u, 524288u };
    const size_t reps_per_run[4] = { 32768u, 8192u, 2048u, 256u };
    const size_t R = 15u;
    size_t s_idx;

    for (s_idx = 0u; s_idx < 4u; ++s_idx) {
        size_t bits = sizes_bits[s_idx];
        size_t n_words = bits / 64u;
        size_t n_bytes = bits / 8u;
        size_t reps = reps_per_run[s_idx];
        double total_bytes = (double)(2u * n_bytes) * (double)reps;
        void *raw_a = malloc(n_bytes + 256u);
        void *raw_b = malloc(n_bytes + 256u);
        uint8_t *a0 = align64_ptr(raw_a);
        uint8_t *b0 = align64_ptr(raw_b);
        uint64_t rng = 0xA1B2C3D4E5F60718ULL ^ (uint64_t)bits;
        size_t p, k;
        double ta[15], tb[15];
        char tag[64];

        if (!raw_a || !raw_b) exit(2);
        fill_density((uint64_t *)a0, n_words, 0.5, &rng);
        fill_density((uint64_t *)b0, n_words, 0.5, &rng);

        /* Warmup */
        for (p = 0u; p < 3u; ++p) {
            uint64_t acc = 0u;
            for (k = 0u; k < reps / 4u; ++k) {
                acc += bitset_and_popcnt_swar((const uint64_t *)a0, (const uint64_t *)b0, n_words);
            }
            g_sink ^= acc;
        }

        /* 1A: SWAR vs HW POPCNT (4-way unrolled) */
        if (caps.has_popcnt) {
            for (p = 0u; p < R; ++p) {
                double t0, t1, t2, t3, t4;
                uint64_t acc = 0u;
                t0 = now_ns();
                for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_swar((const uint64_t *)a0, (const uint64_t *)b0, n_words);
                t1 = now_ns();
                for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_hw((const uint64_t *)a0, (const uint64_t *)b0, n_words);
                t2 = now_ns();
                for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_hw((const uint64_t *)a0, (const uint64_t *)b0, n_words);
                t3 = now_ns();
                for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_swar((const uint64_t *)a0, (const uint64_t *)b0, n_words);
                t4 = now_ns();
                g_sink ^= acc;
                ta[p] = 0.5 * ((t1 - t0) + (t4 - t3));
                tb[p] = 0.5 * ((t2 - t1) + (t3 - t2));
            }
            snprintf(tag, sizeof(tag), "SWAR_VS_HW_D%zu", bits);
            report_abba_bw(tag, ta, tb, R, total_bytes);
        }

        /* 1B: SWAR vs AVX2 vpshufb (64B aligned) */
        if (caps.has_avx2) {
            for (p = 0u; p < R; ++p) {
                double t0, t1, t2, t3, t4;
                uint64_t acc = 0u;
                t0 = now_ns();
                for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_swar((const uint64_t *)a0, (const uint64_t *)b0, n_words);
                t1 = now_ns();
                for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_avx2(a0, b0, n_bytes);
                t2 = now_ns();
                for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_avx2(a0, b0, n_bytes);
                t3 = now_ns();
                for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_swar((const uint64_t *)a0, (const uint64_t *)b0, n_words);
                t4 = now_ns();
                g_sink ^= acc;
                ta[p] = 0.5 * ((t1 - t0) + (t4 - t3));
                tb[p] = 0.5 * ((t2 - t1) + (t3 - t2));
            }
            snprintf(tag, sizeof(tag), "SWAR_VS_AVX2_D%zu", bits);
            report_abba_bw(tag, ta, tb, R, total_bytes);

            /* 1C: HW POPCNT vs AVX2 vpshufb (4x reps keeps window >= 1.0 ms on fast cores) */
            if (caps.has_popcnt) {
                size_t reps_ha = reps * 4u;
                double bytes_ha = (double)(2u * n_bytes) * (double)reps_ha;
                for (p = 0u; p < R; ++p) {
                    double t0, t1, t2, t3, t4;
                    uint64_t acc = 0u;
                    t0 = now_ns();
                    for (k = 0u; k < reps_ha; ++k) acc += bitset_and_popcnt_hw((const uint64_t *)a0, (const uint64_t *)b0, n_words);
                    t1 = now_ns();
                    for (k = 0u; k < reps_ha; ++k) acc += bitset_and_popcnt_avx2(a0, b0, n_bytes);
                    t2 = now_ns();
                    for (k = 0u; k < reps_ha; ++k) acc += bitset_and_popcnt_avx2(a0, b0, n_bytes);
                    t3 = now_ns();
                    for (k = 0u; k < reps_ha; ++k) acc += bitset_and_popcnt_hw((const uint64_t *)a0, (const uint64_t *)b0, n_words);
                    t4 = now_ns();
                    g_sink ^= acc;
                    ta[p] = 0.5 * ((t1 - t0) + (t4 - t3));
                    tb[p] = 0.5 * ((t2 - t1) + (t3 - t2));
                }
                snprintf(tag, sizeof(tag), "HW_VS_AVX2_D%zu", bits);
                report_abba_bw(tag, ta, tb, R, bytes_ha);
            }

            /* Layer 2: 64-Byte Cache-Line Alignment Penalty (+48 B split vs +0 B aligned) */
            if (bits == 4096u || bits == 65536u || bits == 524288u) {
                void *raw_au = malloc(n_bytes + 256u);
                void *raw_bu = malloc(n_bytes + 256u);
                uint8_t *au = align64_ptr(raw_au) + 48u; /* 50% of 32B loads cross 64B cache lines */
                uint8_t *bu = align64_ptr(raw_bu) + 48u;
                size_t reps_al = reps * 4u; /* amplify AVX2 work into >= 2ms sweet spot */
                double bytes_al = (double)(2u * n_bytes) * (double)reps_al;

                if (!raw_au || !raw_bu) exit(2);
                memcpy(au, a0, n_bytes);
                memcpy(bu, b0, n_bytes);

                for (p = 0u; p < R; ++p) {
                    double t0, t1, t2, t3, t4;
                    uint64_t acc = 0u;
                    /* Base = split (+48B), Cand = aligned (+0B) -> speedup > 1 means aligned is faster */
                    t0 = now_ns();
                    for (k = 0u; k < reps_al; ++k) acc += bitset_and_popcnt_avx2(au, bu, n_bytes);
                    t1 = now_ns();
                    for (k = 0u; k < reps_al; ++k) acc += bitset_and_popcnt_avx2(a0, b0, n_bytes);
                    t2 = now_ns();
                    for (k = 0u; k < reps_al; ++k) acc += bitset_and_popcnt_avx2(a0, b0, n_bytes);
                    t3 = now_ns();
                    for (k = 0u; k < reps_al; ++k) acc += bitset_and_popcnt_avx2(au, bu, n_bytes);
                    t4 = now_ns();
                    g_sink ^= acc;
                    ta[p] = 0.5 * ((t1 - t0) + (t4 - t3));
                    tb[p] = 0.5 * ((t2 - t1) + (t3 - t2));
                }
                snprintf(tag, sizeof(tag), "ALIGN48_VS_ALIGN0_D%zu", bits);
                report_abba_bw(tag, ta, tb, R, bytes_al);

                free(raw_au);
                free(raw_bu);
            }
        }

        free(raw_a);
        free(raw_b);
    }
}

/* --- Layer 3: Sparsity Crossover (Class C: Branchless SWAR vs Zero-Skip SWAR, D=65536) --- */
static void run_layer3_sparsity(void) {
    const double densities[5] = { 0.001, 0.01, 0.05, 0.20, 0.50 };
    const char *names[5] = { "P001", "P010", "P050", "P200", "P500" };
    const size_t n_words = 1024u;
    const size_t n_bytes = n_words * 8u;
    const size_t reps = 2048u;
    const size_t R = 15u;
    void *raw_a = malloc(n_bytes + 128u);
    void *raw_b = malloc(n_bytes + 128u);
    uint64_t *a = (uint64_t *)align64_ptr(raw_a);
    uint64_t *b = (uint64_t *)align64_ptr(raw_b);
    size_t d_idx, p, k;
    double ta[15], tb[15];

    if (!raw_a || !raw_b) exit(2);

    for (d_idx = 0u; d_idx < 5u; ++d_idx) {
        uint64_t rng = 0xCAFEBABE12345678ULL + d_idx;
        size_t nonzero_and = 0u;
        char tag[64];

        fill_density(a, n_words, densities[d_idx], &rng);
        fill_density(b, n_words, densities[d_idx], &rng);
        for (k = 0u; k < n_words; ++k) {
            if ((a[k] & b[k]) != 0u) nonzero_and++;
        }

        /* Base = dense SWAR, Cand = zero-skip SWAR -> speedup > 1 means skip-zero wins */
        for (p = 0u; p < R; ++p) {
            double t0, t1, t2, t3, t4;
            uint64_t acc = 0u;
            t0 = now_ns();
            for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_swar(a, b, n_words);
            t1 = now_ns();
            for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_skip_swar(a, b, n_words);
            t2 = now_ns();
            for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_skip_swar(a, b, n_words);
            t3 = now_ns();
            for (k = 0u; k < reps; ++k) acc += bitset_and_popcnt_swar(a, b, n_words);
            t4 = now_ns();
            g_sink ^= acc;
            ta[p] = 0.5 * ((t1 - t0) + (t4 - t3));
            tb[p] = 0.5 * ((t2 - t1) + (t3 - t2));
        }
        printf("SPARSE_INFO_%s | density=%.3f | nonzero_and_words=%zu/%zu (%.1f%%)\n",
               names[d_idx], densities[d_idx], nonzero_and, n_words,
               100.0 * (double)nonzero_and / (double)n_words);
        snprintf(tag, sizeof(tag), "DENSE_VS_SKIP_%s", names[d_idx]);
        report_abba_bw(tag, ta, tb, R, (double)(2u * n_bytes) * (double)reps);
    }

    free(raw_a);
    free(raw_b);
}

/* --- Layer 4: Fused Single-Pass Jaccard (AND+OR) vs Two-Pass AVX2 (D=524288, L2) --- */
static void run_layer4_jaccard(BitsetCpuCaps caps) {
    const size_t n_words = 8192u;
    const size_t n_bytes = n_words * 8u; /* 64 KiB per vector = 128 KiB pair */
    const size_t reps = 512u;
    const size_t R = 15u;
    void *raw_a = malloc(n_bytes + 128u);
    void *raw_b = malloc(n_bytes + 128u);
    uint8_t *a = align64_ptr(raw_a);
    uint8_t *b = align64_ptr(raw_b);
    uint64_t rng = 0x777788889999AAAAULL;
    size_t p, k;
    double ta[15], tb[15];

    if (!caps.has_avx2) { free(raw_a); free(raw_b); return; }
    if (!raw_a || !raw_b) exit(2);

    fill_density((uint64_t *)a, n_words, 0.5, &rng);
    fill_density((uint64_t *)b, n_words, 0.5, &rng);

    for (p = 0u; p < R; ++p) {
        double t0, t1, t2, t3, t4;
        uint64_t acc = 0u;
        uint64_t ca = 0u, co = 0u;

        t0 = now_ns();
        for (k = 0u; k < reps; ++k) {
            ca = bitset_and_popcnt_avx2(a, b, n_bytes);
            co = bitset_or_popcnt_avx2(a, b, n_bytes);
            acc += ca + co;
        }
        t1 = now_ns();
        for (k = 0u; k < reps; ++k) {
            bitset_jaccard_counts_avx2(a, b, n_bytes, &ca, &co);
            acc += ca + co;
        }
        t2 = now_ns();
        for (k = 0u; k < reps; ++k) {
            bitset_jaccard_counts_avx2(a, b, n_bytes, &ca, &co);
            acc += ca + co;
        }
        t3 = now_ns();
        for (k = 0u; k < reps; ++k) {
            ca = bitset_and_popcnt_avx2(a, b, n_bytes);
            co = bitset_or_popcnt_avx2(a, b, n_bytes);
            acc += ca + co;
        }
        t4 = now_ns();
        g_sink ^= acc;
        ta[p] = 0.5 * ((t1 - t0) + (t4 - t3));
        tb[p] = 0.5 * ((t2 - t1) + (t3 - t2));
    }
    report_abba_bw("JACCARD_2PASS_VS_FUSED_AVX2", ta, tb, R, (double)(2u * n_bytes) * (double)reps);

    free(raw_a);
    free(raw_b);
}

int main(void) {
    int pinned = pin_core2();
    BitsetCpuCaps caps = bitset_probe_cpu_caps();
    int fail = 0;

    printf("=== ZND-15 sparse-bitset-popcnt-c17 (v1.1.0) ===\n");
    printf("AFFINITY | core2_pinned=%d | has_popcnt=%d | has_avx2=%d\n",
           pinned, caps.has_popcnt, caps.has_avx2);

    fail |= run_layer0_parity(caps);
    run_layer1_and_layer2(caps);
    run_layer3_sparsity();
    run_layer4_jaccard(caps);

    printf("SINK | 0x%016llx\n", (unsigned long long)g_sink);
    printf("OVERALL_STATUS | %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail;
}
