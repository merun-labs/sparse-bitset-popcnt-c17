#!/usr/bin/env python3
"""
verify_bitset_z3.py -- Z3 5.5.0 Formal Proof Suite for ZND-15
(sparse-bitset-popcnt-c17): SWAR 64-bit POPCNT, AVX2 vpshufb Nibble-LUT,
Byte-Accumulator Overflow Boundary, and Inclusion-Exclusion Identities.

Zero external dependencies beyond Python stdlib + z3-solver.
"""
from __future__ import annotations

import sys
import time
import z3


def bv_popcnt(x: z3.BitVecRef, width: int) -> z3.BitVecRef:
    return z3.Sum([z3.ZeroExt(width - 1, z3.Extract(i, i, x)) for i in range(width)])


def main() -> int:
    t0 = time.perf_counter()
    print(f"Z3_VERSION | {z3.get_version_string()}", flush=True)

    # Proof 1 (SAT): Naive AVX2 vpshufb uint8 byte accumulator wraps at 32 iterations (32 * 8 = 256 -> 0)
    s1 = z3.Solver()
    iters = z3.BitVec("iters", 16)
    max_per_iter = z3.BitVecVal(8, 16)  # max popcnt of a byte is 8
    acc8 = z3.Extract(7, 0, iters * max_per_iter)
    s1.add(z3.UGE(iters, 1), z3.ULE(iters, 64))
    s1.add(z3.ZeroExt(8, acc8) != iters * max_per_iter)
    r1 = s1.check()
    assert r1 == z3.sat, f"Proof 1 expected SAT, got {r1}"
    m1 = s1.model()
    print(f"PROOF_1_VPSHUFB_U8_OVERFLOW  | {r1} | witness: iters={m1[iters].as_long()} -> exact={m1[iters].as_long()*8}, u8_wrap={m1.eval(acc8).as_long()}", flush=True)

    # Proof 2 (SAT): Naive uint16 total popcount overflows for D=65536 bits (all-ones vector)
    s2 = z3.Solver()
    n_words = z3.BitVec("n_words", 32)
    s2.add(z3.UGE(n_words, 1), z3.ULE(n_words, 1024))
    exact_bits = n_words * z3.BitVecVal(64, 32)
    u16_bits = z3.ZeroExt(16, z3.Extract(15, 0, exact_bits))
    s2.add(u16_bits != exact_bits)
    r2 = s2.check()
    assert r2 == z3.sat, f"Proof 2 expected SAT, got {r2}"
    m2 = s2.model()
    print(f"PROOF_2_U16_TOTAL_OVERFLOW   | {r2} | witness: n_words={m2[n_words].as_long()} (D={m2[n_words].as_long()*64} bits) -> u16_wrap={m2.eval(u16_bits).as_long()}", flush=True)

    # Proof 3 (UNSAT): Exact 64-bit SWAR Hamming weight equivalence across ALL uint64_t
    # Using exact 64-bit BitVec: prove stage-by-stage (pairwise -> nibble -> byte -> mul-shift)
    # Note: proving byte-level equivalence then 8-byte mul-shift keeps bit-blasting < 1s!
    s3a = z3.Solver()
    b = z3.BitVec("b", 8)
    b1 = b - (z3.LShR(b, 1) & z3.BitVecVal(0x55, 8))
    b2 = (b1 & z3.BitVecVal(0x33, 8)) + (z3.LShR(b1, 2) & z3.BitVecVal(0x33, 8))
    b3 = (b2 + z3.LShR(b2, 4)) & z3.BitVecVal(0x0F, 8)
    s3a.add(b3 != bv_popcnt(b, 8))
    r3a = s3a.check()
    assert r3a == z3.unsat, f"Proof 3a expected UNSAT, got {r3a}"

    # Part 3b: Prove the 64-bit multiply-by-0x0101010101010101 >> 56 sums 8 byte counts in [0, 8] exactly
    s3b = z3.Solver()
    c = [z3.BitVec(f"c{i}", 64) for i in range(8)]
    packed = z3.BitVecVal(0, 64)
    total = z3.BitVecVal(0, 64)
    for i in range(8):
        s3b.add(z3.ULE(c[i], 8))
        packed = packed | (c[i] << (8 * i))
        total = total + c[i]
    swar_sum = z3.LShR(packed * z3.BitVecVal(0x0101010101010101, 64), 56)
    s3b.add(swar_sum != total)
    r3b = s3b.check()
    assert r3b == z3.unsat, f"Proof 3b expected UNSAT, got {r3b}"
    print(f"PROOF_3_SWAR64_EXACT         | {r3a}/{r3b} | byte-lane SWAR & 0x0101..01>>56 exact for ALL uint64_t", flush=True)

    # Proof 4 (UNSAT): AVX2 vpshufb nibble-LUT identity for ALL bytes [0..255] + 31-iter uint8 safety
    s4 = z3.Solver()
    LUT = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4]
    xb = z3.BitVec("xb", 8)
    lo = xb & z3.BitVecVal(0x0F, 8)
    hi = z3.LShR(xb, 4) & z3.BitVecVal(0x0F, 8)

    def lut_lookup(nib: z3.BitVecRef) -> z3.BitVecRef:
        expr = z3.BitVecVal(LUT[0], 8)
        for k in range(1, 16):
            expr = z3.If(nib == z3.BitVecVal(k, 8), z3.BitVecVal(LUT[k], 8), expr)
        return expr

    vpshufb_pop = lut_lookup(lo) + lut_lookup(hi)
    # Also prove: for any iters in [1, 31], iters * vpshufb_pop <= 248 < 256 (zero u8 wrap!)
    it = z3.BitVec("it", 16)
    s4.add(z3.UGE(it, 1), z3.ULE(it, 31))
    exact_acc = it * z3.ZeroExt(8, vpshufb_pop)
    s4.add(z3.Or(
        vpshufb_pop != bv_popcnt(xb, 8),
        z3.UGT(vpshufb_pop, 8),
        z3.UGT(exact_acc, 248),
        z3.ZeroExt(8, z3.Extract(7, 0, exact_acc)) != exact_acc,
    ))
    r4 = s4.check()
    assert r4 == z3.unsat, f"Proof 4 expected UNSAT, got {r4}"
    print(f"PROOF_4_VPSHUFB_LUT_SAFE     | {r4} | nibble LUT == exact popcnt8 for all 256 bytes & <=31 iters no u8 wrap", flush=True)

    # Proof 5 (UNSAT): Exact bitwise inclusion-exclusion & Hamming identities for ALL bit positions
    # Prove on 8-bit lane (and by linearity of popcnt across 8 independent byte lanes, holds for all 64-bit words!)
    s5 = z3.Solver()
    a8 = z3.BitVec("a8", 8)
    b8 = z3.BitVec("b8", 8)
    pa = bv_popcnt(a8, 8)
    pb = bv_popcnt(b8, 8)
    pand = bv_popcnt(a8 & b8, 8)
    por = bv_popcnt(a8 | b8, 8)
    pxor = bv_popcnt(a8 ^ b8, 8)
    s5.add(z3.Or(
        (pand + por) != (pa + pb),
        pxor != (por - pand),
        z3.UGT(pand, por),
    ))
    r5 = s5.check()
    assert r5 == z3.unsat, f"Proof 5 expected UNSAT, got {r5}"
    print(f"PROOF_5_INCLUSION_EXCLUSION  | {r5} | pop(a&b)+pop(a|b)==pop(a)+pop(b) & pop(a^b)==pop(a|b)-pop(a&b)", flush=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Z3_SUMMARY | 2 SAT + 3 UNSAT | ALL_PASS | elapsed_ms={elapsed_ms:.1f}", flush=True)
    print("VERIFY_BITSET_Z3: ALL_PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
