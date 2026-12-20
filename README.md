# sparse-bitset-popcnt-c17 (`ZND-15`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard: ISO C17](https://img.shields.io/badge/Standard-ISO%20C17-informational.svg)]()
[![Z3: 5.5.0](https://img.shields.io/badge/Z3-2%20SAT%20%2B%203%20UNSAT-brightgreen.svg)]()
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--8291--4263-A6CE39.svg)](https://orcid.org/0009-0009-8291-4263)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25451755.svg)](https://doi.org/10.5281/zenodo.25451755)

Zero-dependency Multi-TU ISO C17 library and Z3 5.5.0 formal verification artifact accompanying **ZND-15**:

- **English Preprint (`CC BY 4.0`):** [`paper/ZND-15_Sparse_Bitset_POPCNT_AVX2_Alignment_EN.pdf`](paper/ZND-15_Sparse_Bitset_POPCNT_AVX2_Alignment_EN.pdf)
- **Versão em Português (`CC BY 4.0`):** [`paper/ZND-15_Vetores_Esparsos_POPCNT_AVX2_Alinhamento_PT-BR.pdf`](paper/ZND-15_Vetores_Esparsos_POPCNT_AVX2_Alinhamento_PT-BR.pdf)

## Scientific Highlights

1. **Formal Verification (`Z3 5.5.0`, `2 SAT + 3 UNSAT` in `2,707.7 ms`):**
   - `SAT` counterexamples for naive `uint8` `vpshufb` byte-accumulator overflow (`iters=64 -> 512 mod 256 = 0`) and naive `uint16` total popcount overflow at $D=65{,}536$ bits.
   - `UNSAT` proofs of exact 64-bit SWAR popcount across all `uint64_t`, exact AVX2 `vpshufb` nibble-LUT equivalence + 31-iteration `uint8` accumulator safety ($\le 248 \le 255$), and bitwise inclusion–exclusion identities.
2. **Strict Multi-TU Isolation (`ZND-06` + `ZND-08`):**
   - `bitset_tu1_portable.c`: **`6/6 PASS`** on both **MSVC 19.50** and **GCC 15.2.0** (`0 FP / 0 FMA / 0 DIV / 0 CHK / 0 ABI / 0 EVEX`, `0 VEX/POPCNT` leaked).
   - `bitset_tu2_avx2.c` (CPUID + `OSXSAVE`/`XGETBV` gated): **`9/9 PASS`** (MSVC) and **`5/5 PASS`** (GCC), `0 FP / 0 FMA / 0 DIV / 0 CHK / 0 EVEX`.
3. **Dual-Silicon Bare-Metal Findings (AMD Zen 2 + Intel Arrow Lake):**
   - **100% Cross-OS Bit-Identity:** `PURE_BITSET_FNV64=0x02a9bd32758151d7`, `SINK=0x000000002921ac40`, `0` mismatches across `2,000` variable-length cases × all 5 kernels.
   - **Throughput Hierarchy (`D=65,536` bits):**
     - AMD Zen 2 (`MSVC 19.50`): `12.20 GB/s` (SWAR) → `52.01 GB/s` (`4× HW POPCNT`, `4.29×`) → **`91.35 GB/s`** (`AVX2 vpshufb`, **`7.52×`** vs. SWAR, **`1.77×`** vs. HW `POPCNT`).
     - Intel Arrow Lake (`GCC 15.2.0`): `22.68 GB/s` (SWAR) → `70.32 GB/s` (`4× HW POPCNT`, `3.11×`) → **`148.18 GB/s`** (`AVX2 vpshufb`, **`6.18×`** vs. SWAR, **`2.12×`** vs. HW `POPCNT`).
   - **64-Byte Cache-Line Split Tax (`+48 B` vs. `+0 B` AVX2):** Mild inside L1D (`1.007×`–`1.047×` Zen 2; `1.023×`–`1.029×` Arrow Lake), exploding to **`1.284×` (`+28.42%`, `rIQR=0.13%`)** when crossing into L2 (`128 KiB` working set) on Intel Arrow Lake (`110.65` vs. `142.13 GB/s`)!
   - **Sparsity Crossover (`Class C`, `D=65,536`):** Zero-skipping beats scalar SWAR up to $p=5\%$ (`2.63×` Zen 2 / `4.72×` Arrow Lake at $p=0.1\%$) and inverts on Zen 2 at $p\ge 20\%$ (`0.925×`–`0.856×`), yet **branchless AVX2 outperforms scalar zero-skipping at every tested density — even `0%` overlap (`140.5` vs. `106.5 GB/s` Arrow Lake; `91.4` vs. `31.6 GB/s` Zen 2)**.
   - **Fused Single-Pass Jaccard (`AND+OR` AVX2, `128 KiB` L2):** **`1.237×`** Zen 2 (`53.55` vs. `43.15 GB/s`) and **`1.056×`** Arrow Lake (`73.89` vs. `70.05 GB/s`).

## Reproduction

```bash
python3 verify_bitset_z3.py
make run          # Linux / GCC
build_msvc.bat    # Windows / MSVC x64 Native Tools
```

---

*Note: AI-assisted tooling was used for editorial drafting and verification scaffolding; all Z3 proofs, C17/AVX2 kernels, static ISA checks, and bare-metal benchmarks were independently executed and verified by the author.*
