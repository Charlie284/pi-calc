// Three-prime number-theoretic transform multiplication.
//
// Operands are split into 32-bit coefficients. Each prime is below 2^31 and
// has a 2^26-th root of unity, so a cyclic convolution of up to 2^26
// coefficients is exact once recombined: every coefficient is below
// 2^26 * 2^64 < p0 * p1 * p2 (about 2^90.47).
//
// The forward transform is radix-2 decimation-in-frequency from natural to
// bit-reversed order; the inverse is decimation-in-time from bit-reversed
// back to natural order, so no permutation pass is needed. A transform of
// 2^n points (n >= 12) runs as strided passes over the top n - 12 bits and
// one contiguous 4096-point pass. Each thread keeps 16 points in registers
// and applies four radix-2 stages between threadgroup-memory exchanges.

#include <metal_stdlib>
using namespace metal;

constexpr uint prime_p(uint i) {
    return i == 0 ? 469762049u : i == 1 ? 1811939329u : 2013265921u;
}
constexpr uint prime_pinv(uint i) {
    return i == 0 ? 0x1bffffffu : i == 1 ? 0x6bffffffu : 0x77ffffffu;
}
constexpr uint prime_pbar(uint i) {
    return i == 0 ? 9u : 2u;
}
// The primes are 7 * 2^26 + 1, 27 * 2^26 + 1 and 15 * 2^27 + 1, with -p^-1 mod
// 2^32 (Montgomery, R = 2^32) and floor(2^32 / p). Kernels are specialized per
// prime so multiplications by these constants become shifts.

// Per-prime table layout, in 32-bit words. W is the root of order 2^26.
constant uint TBL_STRIDE = 65536;
constant uint FWD_SMALL = 0;     // uint2 (w, shoup(w)) at index h + j: w_{2h}^j
constant uint INV_SMALL = 16384; // same with inverse roots
constant uint FWD_LO = 32768;    // Montgomery form of W^i, i < 8192
constant uint FWD_HI = 40960;    // Montgomery form of W^(8192 i)
constant uint INV_LO = 49152;
constant uint INV_HI = 57344;
constant uint ROOT_BITS = 26;

struct Params {
    uint log_n;    // log2 of the transform length L
    uint log_nq;   // log2 of the block this pass transforms
    uint rb;       // radix bits handled by this pass
    uint stride;   // L, the per-prime length
    uint in_words; // number of input words when reading raw input
    uint flags;    // FLAG_* below
    uint nw;       // output words
    uint nblocks;  // carry blocks
    uint scale[3]; // 2^64 / L mod p
};

constant uint FLAG_INPUT = 1;  // read raw input words
constant uint FLAG_SQUARE = 2; // multiply the operand by itself
constant uint FLAG_ADD = 4;    // add the pointwise product in buffer 5
constant uint FLAG_SUB = 8;    // subtract from the pointwise product in buffer 5
constant uint FLAG_SIGNED = 16; // coefficients may be negative
constant uint CARRY_BLOCK = 16;
constant uint COLS = 32;        // columns per strided tile
constant uint CONTIG_BITS = 12; // points per contiguous block
constant uint CONTIG = 1u << CONTIG_BITS;

template <uint PI> inline uint add_mod(uint a, uint b) {
    constexpr uint p = prime_p(PI);
    uint s = a + b;
    return s >= p ? s - p : s;
}

template <uint PI> inline uint sub_mod(uint a, uint b) {
    constexpr uint p = prime_p(PI);
    return a >= b ? a - b : a + p - b;
}

// x * w mod p for any 32-bit x, with ws = floor(w * 2^32 / p).
template <uint PI> inline uint shoup(uint x, uint w, uint ws) {
    constexpr uint p = prime_p(PI);
    uint q = mulhi(x, ws);
    uint r = x * w - q * p;
    return r >= p ? r - p : r;
}

// a * b / 2^32 mod p for a, b < p.
template <uint PI> inline uint mont(uint a, uint b) {
    constexpr uint p = prime_p(PI);
    ulong t = (ulong)a * b;
    uint lo = (uint)t;
    uint m = lo * prime_pinv(PI);
    uint r = (uint)(t >> 32) + mulhi(m, p) + (lo != 0 ? 1u : 0u);
    return r >= p ? r - p : r;
}

template <uint PI> inline uint reduce32(uint x) {
    constexpr uint p = prime_p(PI);
    uint q = mulhi(x, prime_pbar(PI));
    uint r = x - q * p;
    return r >= p ? r - p : r;
}

// Exponent of w_{2^log_nq}^v in powers of W, for v < 2^log_nq.
inline uint root_exp(uint v, uint log_nq) {
    return v << (ROOT_BITS - log_nq);
}

// Montgomery form of W^e for e < 2^26.
template <uint PI>
inline uint big_twiddle(device const uint *t, uint lo_off, uint hi_off, uint e) {
    return mont<PI>(t[hi_off + (e >> 13)], t[lo_off + (e & 8191u)]);
}

// K radix-2 DIF stages on registers x[q], q < 2^K, holding the points
// i = q * 2^S + lo (+ a multiple of 2^(S+K)). With S = 0 the stage twiddle
// for q mod 2^k = 0 is one and is skipped. The networks are written out in
// full: the Metal compiler keeps x in registers only for straight-line code,
// and the looped form ran about 3.5x slower.
#define DIF_BF(q, r, hq, j)                                                                   \
    {                                                                                          \
        uint u = x[q];                                                                         \
        uint v = x[r];                                                                         \
        x[q] = add_mod<PI>(u, v);                                                              \
        if (S == 0 && (j) == 0) {                                                              \
            x[r] = sub_mod<PI>(u, v);                                                          \
        } else {                                                                               \
            uint2 w = tw[((hq) << S) + ((j) << S) + lo];                                       \
            x[r] = shoup<PI>(u + prime_p(PI) - v, w.x, w.y);                                   \
        }                                                                                      \
    }
#define DIT_BF(q, r, hq, j)                                                                   \
    {                                                                                          \
        uint u = x[q];                                                                         \
        uint v = x[r];                                                                         \
        if (!(S == 0 && (j) == 0)) {                                                           \
            uint2 w = tw[((hq) << S) + ((j) << S) + lo];                                       \
            v = shoup<PI>(v, w.x, w.y);                                                        \
        }                                                                                      \
        x[q] = add_mod<PI>(u, v);                                                              \
        x[r] = sub_mod<PI>(u, v);                                                              \
    }
template <uint PI, int S>
inline void dif1(thread uint *x, device const uint2 *tw, uint lo) {
    DIF_BF(0, 1, 1, 0)
}
template <uint PI, int S>
inline void dif2(thread uint *x, device const uint2 *tw, uint lo) {
    DIF_BF(0, 2, 2, 0)
    DIF_BF(1, 3, 2, 1)
    DIF_BF(0, 1, 1, 0)
    DIF_BF(2, 3, 1, 0)
}
template <uint PI, int S>
inline void dif3(thread uint *x, device const uint2 *tw, uint lo) {
    DIF_BF(0, 4, 4, 0)
    DIF_BF(1, 5, 4, 1)
    DIF_BF(2, 6, 4, 2)
    DIF_BF(3, 7, 4, 3)
    DIF_BF(0, 2, 2, 0)
    DIF_BF(1, 3, 2, 1)
    DIF_BF(4, 6, 2, 0)
    DIF_BF(5, 7, 2, 1)
    DIF_BF(0, 1, 1, 0)
    DIF_BF(2, 3, 1, 0)
    DIF_BF(4, 5, 1, 0)
    DIF_BF(6, 7, 1, 0)
}
template <uint PI, int S>
inline void dif4(thread uint *x, device const uint2 *tw, uint lo) {
    DIF_BF(0, 8, 8, 0)
    DIF_BF(1, 9, 8, 1)
    DIF_BF(2, 10, 8, 2)
    DIF_BF(3, 11, 8, 3)
    DIF_BF(4, 12, 8, 4)
    DIF_BF(5, 13, 8, 5)
    DIF_BF(6, 14, 8, 6)
    DIF_BF(7, 15, 8, 7)
    DIF_BF(0, 4, 4, 0)
    DIF_BF(1, 5, 4, 1)
    DIF_BF(2, 6, 4, 2)
    DIF_BF(3, 7, 4, 3)
    DIF_BF(8, 12, 4, 0)
    DIF_BF(9, 13, 4, 1)
    DIF_BF(10, 14, 4, 2)
    DIF_BF(11, 15, 4, 3)
    DIF_BF(0, 2, 2, 0)
    DIF_BF(1, 3, 2, 1)
    DIF_BF(4, 6, 2, 0)
    DIF_BF(5, 7, 2, 1)
    DIF_BF(8, 10, 2, 0)
    DIF_BF(9, 11, 2, 1)
    DIF_BF(12, 14, 2, 0)
    DIF_BF(13, 15, 2, 1)
    DIF_BF(0, 1, 1, 0)
    DIF_BF(2, 3, 1, 0)
    DIF_BF(4, 5, 1, 0)
    DIF_BF(6, 7, 1, 0)
    DIF_BF(8, 9, 1, 0)
    DIF_BF(10, 11, 1, 0)
    DIF_BF(12, 13, 1, 0)
    DIF_BF(14, 15, 1, 0)
}
template <uint PI, int S>
inline void dit1(thread uint *x, device const uint2 *tw, uint lo) {
    DIT_BF(0, 1, 1, 0)
}
template <uint PI, int S>
inline void dit2(thread uint *x, device const uint2 *tw, uint lo) {
    DIT_BF(0, 1, 1, 0)
    DIT_BF(2, 3, 1, 0)
    DIT_BF(0, 2, 2, 0)
    DIT_BF(1, 3, 2, 1)
}
template <uint PI, int S>
inline void dit3(thread uint *x, device const uint2 *tw, uint lo) {
    DIT_BF(0, 1, 1, 0)
    DIT_BF(2, 3, 1, 0)
    DIT_BF(4, 5, 1, 0)
    DIT_BF(6, 7, 1, 0)
    DIT_BF(0, 2, 2, 0)
    DIT_BF(1, 3, 2, 1)
    DIT_BF(4, 6, 2, 0)
    DIT_BF(5, 7, 2, 1)
    DIT_BF(0, 4, 4, 0)
    DIT_BF(1, 5, 4, 1)
    DIT_BF(2, 6, 4, 2)
    DIT_BF(3, 7, 4, 3)
}
template <uint PI, int S>
inline void dit4(thread uint *x, device const uint2 *tw, uint lo) {
    DIT_BF(0, 1, 1, 0)
    DIT_BF(2, 3, 1, 0)
    DIT_BF(4, 5, 1, 0)
    DIT_BF(6, 7, 1, 0)
    DIT_BF(8, 9, 1, 0)
    DIT_BF(10, 11, 1, 0)
    DIT_BF(12, 13, 1, 0)
    DIT_BF(14, 15, 1, 0)
    DIT_BF(0, 2, 2, 0)
    DIT_BF(1, 3, 2, 1)
    DIT_BF(4, 6, 2, 0)
    DIT_BF(5, 7, 2, 1)
    DIT_BF(8, 10, 2, 0)
    DIT_BF(9, 11, 2, 1)
    DIT_BF(12, 14, 2, 0)
    DIT_BF(13, 15, 2, 1)
    DIT_BF(0, 4, 4, 0)
    DIT_BF(1, 5, 4, 1)
    DIT_BF(2, 6, 4, 2)
    DIT_BF(3, 7, 4, 3)
    DIT_BF(8, 12, 4, 0)
    DIT_BF(9, 13, 4, 1)
    DIT_BF(10, 14, 4, 2)
    DIT_BF(11, 15, 4, 3)
    DIT_BF(0, 8, 8, 0)
    DIT_BF(1, 9, 8, 1)
    DIT_BF(2, 10, 8, 2)
    DIT_BF(3, 11, 8, 3)
    DIT_BF(4, 12, 8, 4)
    DIT_BF(5, 13, 8, 5)
    DIT_BF(6, 14, 8, 6)
    DIT_BF(7, 15, 8, 7)
}
template <uint PI, int K, int S>
inline void dif_reg(thread uint *x, device const uint2 *tw, uint lo) {
    if (K == 1) dif1<PI, S>(x, tw, lo);
    if (K == 2) dif2<PI, S>(x, tw, lo);
    if (K == 3) dif3<PI, S>(x, tw, lo);
    if (K == 4) dif4<PI, S>(x, tw, lo);
}

template <uint PI, int K, int S>
inline void dit_reg(thread uint *x, device const uint2 *tw, uint lo) {
    if (K == 1) dit1<PI, S>(x, tw, lo);
    if (K == 2) dit2<PI, S>(x, tw, lo);
    if (K == 3) dit3<PI, S>(x, tw, lo);
    if (K == 4) dit4<PI, S>(x, tw, lo);
}

template <uint PI>
inline uint load_point(device const uint *d, device const uint *input, uint idx, bool from_input,
                       uint in_words) {
    if (from_input) {
        return idx < in_words ? reduce32<PI>(input[idx]) : 0u;
    }
    return d[idx];
}

// Rows k (in bit-reversed position r) of column c get w_{N_q}^(k * c).
// With RB > 4 a thread holds rows r = g * 16 + q, so k = rev4(q) * 2^(RB-4)
// + rev(g); the twiddles are a * step^rev(q), built as a shallow tree so the
// multiplications do not form one long dependency chain. Montgomery form
// throughout: mont(x, aR) = x * a.
template <uint PI>
inline void twiddle_tree1(thread uint *x, uint a, uint step) {
    uint t0 = a;
    uint t1 = mont<PI>(t0, step);
    x[0] = mont<PI>(x[0], t0);
    x[1] = mont<PI>(x[1], t1);
}

template <uint PI>
inline void twiddle_tree2(thread uint *x, uint a, uint step) {
    uint t0 = a;
    uint t1 = mont<PI>(t0, step);
    step = mont<PI>(step, step);
    uint t2 = mont<PI>(t0, step);
    uint t3 = mont<PI>(t1, step);
    x[0] = mont<PI>(x[0], t0);
    x[2] = mont<PI>(x[2], t1);
    x[1] = mont<PI>(x[1], t2);
    x[3] = mont<PI>(x[3], t3);
}

template <uint PI>
inline void twiddle_tree3(thread uint *x, uint a, uint step) {
    uint t0 = a;
    uint t1 = mont<PI>(t0, step);
    step = mont<PI>(step, step);
    uint t2 = mont<PI>(t0, step);
    uint t3 = mont<PI>(t1, step);
    step = mont<PI>(step, step);
    uint t4 = mont<PI>(t0, step);
    uint t5 = mont<PI>(t1, step);
    uint t6 = mont<PI>(t2, step);
    uint t7 = mont<PI>(t3, step);
    x[0] = mont<PI>(x[0], t0);
    x[4] = mont<PI>(x[4], t1);
    x[2] = mont<PI>(x[2], t2);
    x[6] = mont<PI>(x[6], t3);
    x[1] = mont<PI>(x[1], t4);
    x[5] = mont<PI>(x[5], t5);
    x[3] = mont<PI>(x[3], t6);
    x[7] = mont<PI>(x[7], t7);
}

template <uint PI>
inline void twiddle_tree4(thread uint *x, uint a, uint step) {
    uint t0 = a;
    uint t1 = mont<PI>(t0, step);
    step = mont<PI>(step, step);
    uint t2 = mont<PI>(t0, step);
    uint t3 = mont<PI>(t1, step);
    step = mont<PI>(step, step);
    uint t4 = mont<PI>(t0, step);
    uint t5 = mont<PI>(t1, step);
    uint t6 = mont<PI>(t2, step);
    uint t7 = mont<PI>(t3, step);
    step = mont<PI>(step, step);
    uint t8 = mont<PI>(t0, step);
    uint t9 = mont<PI>(t1, step);
    uint t10 = mont<PI>(t2, step);
    uint t11 = mont<PI>(t3, step);
    uint t12 = mont<PI>(t4, step);
    uint t13 = mont<PI>(t5, step);
    uint t14 = mont<PI>(t6, step);
    uint t15 = mont<PI>(t7, step);
    x[0] = mont<PI>(x[0], t0);
    x[8] = mont<PI>(x[8], t1);
    x[4] = mont<PI>(x[4], t2);
    x[12] = mont<PI>(x[12], t3);
    x[2] = mont<PI>(x[2], t4);
    x[10] = mont<PI>(x[10], t5);
    x[6] = mont<PI>(x[6], t6);
    x[14] = mont<PI>(x[14], t7);
    x[1] = mont<PI>(x[1], t8);
    x[9] = mont<PI>(x[9], t9);
    x[5] = mont<PI>(x[5], t10);
    x[13] = mont<PI>(x[13], t11);
    x[3] = mont<PI>(x[3], t12);
    x[11] = mont<PI>(x[11], t13);
    x[7] = mont<PI>(x[7], t14);
    x[15] = mont<PI>(x[15], t15);
}

template <uint PI, int RB, int K2>
inline void strided_twiddle(thread uint *x, device const uint *t, uint lo_off, uint hi_off,
                            uint g, uint col, uint log_nq) {
    uint gr = RB > 4 ? reverse_bits(g) >> (32 - (RB - 4)) : 0u;
    uint a = big_twiddle<PI>(t, lo_off, hi_off, root_exp(gr * col, log_nq));
    uint step = big_twiddle<PI>(t, lo_off, hi_off, root_exp(col << (RB - K2), log_nq));
    if (K2 == 1) twiddle_tree1<PI>(x, a, step);
    if (K2 == 2) twiddle_tree2<PI>(x, a, step);
    if (K2 == 3) twiddle_tree3<PI>(x, a, step);
    if (K2 == 4) twiddle_tree4<PI>(x, a, step);
}

// Strided forward pass over the top bits of a block of 2^log_nq points:
// a 2^RB-point DIF down each of 32 adjacent columns, then the twiddle that
// couples the columns to the remaining sub-transforms.
template <uint PI, int RB>
inline void fwd_strided_body(device uint *data, device const uint *input,
                             device const uint *tables, constant Params &pp, uint tgx, uint tid,
                             threadgroup uint *sh) {
    constexpr int K1 = RB > 4 ? RB - 4 : 0;
    constexpr int K2 = RB > 4 ? 4 : RB;
    device const uint *t = tables + PI * TBL_STRIDE;
    device const uint2 *tw = (device const uint2 *)(t + FWD_SMALL);
    device uint *d = data + PI * pp.stride;
    uint s_bits = pp.log_nq - RB;
    uint tiles_bits = s_bits - 5;
    uint block = tgx >> tiles_bits;
    uint col0 = (tgx & ((1u << tiles_bits) - 1)) << 5;
    uint base = (block << pp.log_nq) + col0;
    bool from_input = (pp.flags & FLAG_INPUT) != 0;
    uint c = tid & (COLS - 1);
    uint x[16];
    if (K1 > 0) {
        // Rows q * 16 + lo, stages with half sizes 2^(RB-1) .. 16. There are
        // 512 such groups and 2^(RB+1) threads.
        for (uint gi = tid; gi < 512; gi += 2u << RB) {
            uint lo = gi >> 5;
            uint cc = gi & (COLS - 1);
#pragma unroll
            for (uint q = 0; q < (1u << K1); q++) {
                uint r = q * 16 + lo;
                x[q] = load_point<PI>(d, input, base + (r << s_bits) + cc, from_input,
                                      pp.in_words);
            }
            dif_reg<PI, K1, 4>(x, tw, lo);
#pragma unroll
            for (uint q = 0; q < (1u << K1); q++) {
                sh[(q * 16 + lo) * COLS + cc] = x[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint g = tid >> 5;
#pragma unroll
    for (uint q = 0; q < (1u << K2); q++) {
        uint r = g * (1u << K2) + q;
        x[q] = K1 > 0 ? sh[r * COLS + c]
                      : load_point<PI>(d, input, base + (r << s_bits) + c, from_input,
                                       pp.in_words);
    }
    dif_reg<PI, K2, 0>(x, tw, 0);
    strided_twiddle<PI, RB, K2>(x, t, FWD_LO, FWD_HI, g, col0 + c, pp.log_nq);
#pragma unroll
    for (uint q = 0; q < (1u << K2); q++) {
        uint r = g * (1u << K2) + q;
        d[base + (r << s_bits) + c] = x[q];
    }
}

template <uint PI, int RB>
inline void inv_strided_body(device uint *data, device const uint *tables, constant Params &pp,
                             uint tgx, uint tid, threadgroup uint *sh) {
    constexpr int K1 = RB > 4 ? RB - 4 : 0;
    constexpr int K2 = RB > 4 ? 4 : RB;
    device const uint *t = tables + PI * TBL_STRIDE;
    device const uint2 *tw = (device const uint2 *)(t + INV_SMALL);
    device uint *d = data + PI * pp.stride;
    uint s_bits = pp.log_nq - RB;
    uint tiles_bits = s_bits - 5;
    uint block = tgx >> tiles_bits;
    uint col0 = (tgx & ((1u << tiles_bits) - 1)) << 5;
    uint base = (block << pp.log_nq) + col0;
    uint c = tid & (COLS - 1);
    uint x[16];
    uint g = tid >> 5;
#pragma unroll
    for (uint q = 0; q < (1u << K2); q++) {
        uint r = g * (1u << K2) + q;
        x[q] = d[base + (r << s_bits) + c];
    }
    strided_twiddle<PI, RB, K2>(x, t, INV_LO, INV_HI, g, col0 + c, pp.log_nq);
    dit_reg<PI, K2, 0>(x, tw, 0);
    if (K1 > 0) {
#pragma unroll
        for (uint q = 0; q < (1u << K2); q++) {
            sh[(g * 16 + q) * COLS + c] = x[q];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint gi = tid; gi < 512; gi += 2u << RB) {
            uint lo = gi >> 5;
            uint cc = gi & (COLS - 1);
#pragma unroll
            for (uint q = 0; q < (1u << K1); q++) {
                x[q] = sh[(q * 16 + lo) * COLS + cc];
            }
            dit_reg<PI, K1, 4>(x, tw, lo);
#pragma unroll
            for (uint q = 0; q < (1u << K1); q++) {
                d[base + ((q * 16 + lo) << s_bits) + cc] = x[q];
            }
        }
    } else {
#pragma unroll
        for (uint q = 0; q < (1u << K2); q++) {
            d[base + ((g * (1u << K2) + q) << s_bits) + c] = x[q];
        }
    }
}

template <int RB>
kernel void fwd_strided(device uint *data [[buffer(0)]],
                        device const uint *input [[buffer(1)]],
                        device const uint *tables [[buffer(2)]],
                        constant Params &pp [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 tpos [[thread_position_in_threadgroup]]) {
    threadgroup uint sh[RB > 4 ? (COLS << RB) : 1];
    switch (tg.y) {
    case 0: fwd_strided_body<0, RB>(data, input, tables, pp, tg.x, tpos.x, sh); break;
    case 1: fwd_strided_body<1, RB>(data, input, tables, pp, tg.x, tpos.x, sh); break;
    default: fwd_strided_body<2, RB>(data, input, tables, pp, tg.x, tpos.x, sh); break;
    }
}

template <int RB>
kernel void inv_strided(device uint *data [[buffer(0)]],
                        device const uint *tables [[buffer(2)]],
                        constant Params &pp [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 tpos [[thread_position_in_threadgroup]]) {
    threadgroup uint sh[RB > 4 ? (COLS << RB) : 1];
    switch (tg.y) {
    case 0: inv_strided_body<0, RB>(data, tables, pp, tg.x, tpos.x, sh); break;
    case 1: inv_strided_body<1, RB>(data, tables, pp, tg.x, tpos.x, sh); break;
    default: inv_strided_body<2, RB>(data, tables, pp, tg.x, tpos.x, sh); break;
    }
}

#define STRIDED(RB)                                                                            \
    template [[host_name("fwd_strided_" #RB)]] kernel void fwd_strided<RB>(                    \
        device uint *, device const uint *, device const uint *, constant Params &, uint3,      \
        uint3);                                                                                \
    template [[host_name("inv_strided_" #RB)]] kernel void inv_strided<RB>(                    \
        device uint *, device const uint *, constant Params &, uint3, uint3);
STRIDED(1)
STRIDED(2)
STRIDED(3)
STRIDED(4)
STRIDED(5)
STRIDED(6)
STRIDED(7)
STRIDED(8)

// Threadgroup index for contiguous blocks; one pad word per 16 keeps the
// three access patterns below free of bank conflicts.
inline uint pad(uint i) {
    return i + (i >> 4);
}

// The 4096-point DIF in three register rounds, 256 threads. On return,
// thread t holds points t * 16 + q in x[q].
template <uint PI>
inline void contig_dif(thread uint *x, threadgroup uint *sh, device const uint *d,
                       device const uint *input, bool from_input, uint in_words, uint base,
                       device const uint2 *tw, uint tid) {
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        x[q] = load_point<PI>(d, input, base + q * 256 + tid, from_input, in_words);
    }
    dif_reg<PI, 4, 8>(x, tw, tid);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        sh[pad(q * 256 + tid)] = x[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lo = tid & 15;
    uint hi = tid >> 4;
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        x[q] = sh[pad(hi * 256 + q * 16 + lo)];
    }
    dif_reg<PI, 4, 4>(x, tw, lo);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        sh[pad(hi * 256 + q * 16 + lo)] = x[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        x[q] = sh[pad(tid * 16 + q)];
    }
    dif_reg<PI, 4, 0>(x, tw, 0);
}

template <uint PI>
inline void fwd_contig_body(device uint *data, device const uint *input,
                            device const uint *tables, constant Params &pp, uint tgx, uint tid,
                            threadgroup uint *sh) {
    device const uint *t = tables + PI * TBL_STRIDE;
    device uint *d = data + PI * pp.stride;
    uint base = tgx << CONTIG_BITS;
    uint x[16];
    contig_dif<PI>(x, sh, d, input, (pp.flags & FLAG_INPUT) != 0, pp.in_words, base,
                   (device const uint2 *)(t + FWD_SMALL), tid);
    device uint4 *out = (device uint4 *)(d + base + tid * 16);
#pragma unroll
    for (uint v = 0; v < 4; v++) {
        out[v] = uint4(x[4 * v], x[4 * v + 1], x[4 * v + 2], x[4 * v + 3]);
    }
}

// Final forward pass of the second operand and pointwise product with the
// finished first operand, left untransformed for mul_contig to combine.
template <uint PI>
inline void prod_contig_body(device uint *data, device const uint *input,
                             device const uint *tables, constant Params &pp,
                             device const uint *other, uint tgx, uint tid,
                             threadgroup uint *sh) {
    device const uint *t = tables + PI * TBL_STRIDE;
    device uint *d = data + PI * pp.stride;
    uint base = tgx << CONTIG_BITS;
    uint x[16];
    contig_dif<PI>(x, sh, d, input, (pp.flags & FLAG_INPUT) != 0, pp.in_words, base,
                   (device const uint2 *)(t + FWD_SMALL), tid);
    device const uint4 *o = (device const uint4 *)(other + PI * pp.stride + base + tid * 16);
    device uint4 *out = (device uint4 *)(d + base + tid * 16);
#pragma unroll
    for (uint v = 0; v < 4; v++) {
        uint4 y = o[v];
        out[v] = uint4(mont<PI>(x[4 * v], y.x), mont<PI>(x[4 * v + 1], y.y),
                       mont<PI>(x[4 * v + 2], y.z), mont<PI>(x[4 * v + 3], y.w));
    }
}

// Final forward pass of the second operand, pointwise product with the
// finished first operand, and the first inverse pass, fused per block. With
// FLAG_ADD or FLAG_SUB the pointwise product is combined with another one,
// left in acc by prod_contig, so a sum of two products takes one inverse.
template <uint PI>
inline void mul_contig_body(device uint *data, device const uint *input,
                            device const uint *tables, constant Params &pp,
                            device const uint *other, device const uint *acc, uint tgx,
                            uint tid, threadgroup uint *sh) {
    device const uint *t = tables + PI * TBL_STRIDE;
    device uint *d = data + PI * pp.stride;
    uint base = tgx << CONTIG_BITS;
    uint x[16];
    contig_dif<PI>(x, sh, d, input, (pp.flags & FLAG_INPUT) != 0, pp.in_words, base,
                   (device const uint2 *)(t + FWD_SMALL), tid);
    uint scale = pp.scale[PI];
    if ((pp.flags & FLAG_SQUARE) != 0) {
#pragma unroll
        for (uint q = 0; q < 16; q++) {
            x[q] = mont<PI>(mont<PI>(x[q], x[q]), scale);
        }
    } else {
        device const uint4 *o =
            (device const uint4 *)(other + PI * pp.stride + base + tid * 16);
#pragma unroll
        for (uint v = 0; v < 4; v++) {
            uint4 y = o[v];
            x[4 * v] = mont<PI>(x[4 * v], y.x);
            x[4 * v + 1] = mont<PI>(x[4 * v + 1], y.y);
            x[4 * v + 2] = mont<PI>(x[4 * v + 2], y.z);
            x[4 * v + 3] = mont<PI>(x[4 * v + 3], y.w);
        }
        if ((pp.flags & (FLAG_ADD | FLAG_SUB)) != 0) {
            device const uint4 *a =
                (device const uint4 *)(acc + PI * pp.stride + base + tid * 16);
            bool sub = (pp.flags & FLAG_SUB) != 0;
#pragma unroll
            for (uint v = 0; v < 4; v++) {
                uint4 y = a[v];
                x[4 * v] = sub ? sub_mod<PI>(y.x, x[4 * v]) : add_mod<PI>(y.x, x[4 * v]);
                x[4 * v + 1] =
                    sub ? sub_mod<PI>(y.y, x[4 * v + 1]) : add_mod<PI>(y.y, x[4 * v + 1]);
                x[4 * v + 2] =
                    sub ? sub_mod<PI>(y.z, x[4 * v + 2]) : add_mod<PI>(y.z, x[4 * v + 2]);
                x[4 * v + 3] =
                    sub ? sub_mod<PI>(y.w, x[4 * v + 3]) : add_mod<PI>(y.w, x[4 * v + 3]);
            }
        }
#pragma unroll
        for (uint q = 0; q < 16; q++) {
            x[q] = mont<PI>(x[q], scale);
        }
    }
    device const uint2 *itw = (device const uint2 *)(t + INV_SMALL);
    dit_reg<PI, 4, 0>(x, itw, 0);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        sh[pad(tid * 16 + q)] = x[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lo = tid & 15;
    uint hi = tid >> 4;
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        x[q] = sh[pad(hi * 256 + q * 16 + lo)];
    }
    dit_reg<PI, 4, 4>(x, itw, lo);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        sh[pad(hi * 256 + q * 16 + lo)] = x[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        x[q] = sh[pad(q * 256 + tid)];
    }
    dit_reg<PI, 4, 8>(x, itw, tid);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        d[base + q * 256 + tid] = x[q];
    }
}

kernel void fwd_contig(device uint *data [[buffer(0)]],
                       device const uint *input [[buffer(1)]],
                       device const uint *tables [[buffer(2)]],
                       constant Params &pp [[buffer(3)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 tpos [[thread_position_in_threadgroup]]) {
    threadgroup uint sh[CONTIG + CONTIG / 16];
    switch (tg.y) {
    case 0: fwd_contig_body<0>(data, input, tables, pp, tg.x, tpos.x, sh); break;
    case 1: fwd_contig_body<1>(data, input, tables, pp, tg.x, tpos.x, sh); break;
    default: fwd_contig_body<2>(data, input, tables, pp, tg.x, tpos.x, sh); break;
    }
}

kernel void mul_contig(device uint *data [[buffer(0)]],
                       device const uint *input [[buffer(1)]],
                       device const uint *tables [[buffer(2)]],
                       constant Params &pp [[buffer(3)]],
                       device const uint *other [[buffer(4)]],
                       device const uint *acc [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 tpos [[thread_position_in_threadgroup]]) {
    threadgroup uint sh[CONTIG + CONTIG / 16];
    switch (tg.y) {
    case 0: mul_contig_body<0>(data, input, tables, pp, other, acc, tg.x, tpos.x, sh); break;
    case 1: mul_contig_body<1>(data, input, tables, pp, other, acc, tg.x, tpos.x, sh); break;
    default: mul_contig_body<2>(data, input, tables, pp, other, acc, tg.x, tpos.x, sh); break;
    }
}

kernel void prod_contig(device uint *data [[buffer(0)]],
                        device const uint *input [[buffer(1)]],
                        device const uint *tables [[buffer(2)]],
                        constant Params &pp [[buffer(3)]],
                        device const uint *other [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 tpos [[thread_position_in_threadgroup]]) {
    threadgroup uint sh[CONTIG + CONTIG / 16];
    switch (tg.y) {
    case 0: prod_contig_body<0>(data, input, tables, pp, other, tg.x, tpos.x, sh); break;
    case 1: prod_contig_body<1>(data, input, tables, pp, other, tg.x, tpos.x, sh); break;
    default: prod_contig_body<2>(data, input, tables, pp, other, tg.x, tpos.x, sh); break;
    }
}

struct U96 {
    uint w0, w1, w2;
};

inline U96 crt(device const uint *d, uint i, uint stride) {
    uint r0 = d[i];
    uint r1 = d[stride + i];
    uint r2 = d[2 * stride + i];
    const uint p0 = 469762049u, p1 = 1811939329u, p2 = 2013265921u;
    // Garner: x = r0 + p0 * y1 + p0 * p1 * y2.
    const uint inv01 = 1540148431u;  // p0^-1 mod p1
    const uint inv01s = (uint)(((ulong)inv01 << 32) / p1);
    const uint p0m2 = 469762049u;    // p0 mod p2
    const uint p0m2s = (uint)(((ulong)p0m2 << 32) / p2);
    const uint inv012 = 1050399624u; // (p0 * p1)^-1 mod p2
    const uint inv012s = (uint)(((ulong)inv012 << 32) / p2);
    uint y1 = shoup<1>(sub_mod<1>(r1, r0), inv01, inv01s);
    uint t2 = sub_mod<2>(sub_mod<2>(r2, r0), shoup<2>(y1, p0m2, p0m2s));
    uint y2 = shoup<2>(t2, inv012, inv012s);
    const ulong p01 = 851180331854725121ul;
    ulong a = (ulong)r0 + (ulong)p0 * y1;
    ulong mlo = (ulong)(uint)p01 * y2;
    ulong mhi = (ulong)(uint)(p01 >> 32) * y2;
    ulong s0 = (a & 0xffffffffu) + (mlo & 0xffffffffu);
    ulong s1 = (s0 >> 32) + (a >> 32) + (mlo >> 32) + (mhi & 0xffffffffu);
    U96 x;
    x.w0 = (uint)s0;
    x.w1 = (uint)s1;
    x.w2 = (uint)((s1 >> 32) + (mhi >> 32));
    return x;
}

// With FLAG_SIGNED a residue above M / 2, where M = p0 p1 p2, stands for the
// negative coefficient x - M; returns it as x - M + 2^96 and sets negative.
inline U96 crt_signed(device const uint *d, uint i, uint stride, bool is_signed,
                      thread bool &negative) {
    U96 x = crt(d, i, stride);
    // M / 2 and 2^96 - M, low word first.
    const uint h0 = 0x80000000u, h1 = 0x25c80000u, h2 = 0x02c4c000u;
    const uint c0 = 0xffffffffu, c1 = 0xb46ffffeu, c2 = 0xfa767fffu;
    negative = is_signed &&
               (x.w2 > h2 || (x.w2 == h2 && (x.w1 > h1 || (x.w1 == h1 && x.w0 > h0))));
    if (negative) {
        ulong s0 = (ulong)x.w0 + c0;
        ulong s1 = (s0 >> 32) + x.w1 + c1;
        x.w0 = (uint)s0;
        x.w1 = (uint)s1;
        x.w2 = (uint)((s1 >> 32) + x.w2 + c2);
    }
    return x;
}

// Carries between blocks lie in -1..3 and are stored offset by one, so a
// block's response to its carry-in is a map of five 3-bit entries.
constant int CARRY_STATES = 5;

// Recombines each coefficient and adds the overlapping 96-bit values into
// 32-bit words, one block per thread with carry-in zero, and records the
// block's carry-out for each carry-in. A negative coefficient j is taken as
// its 96-bit two's complement plus -1 in word j + 3.
kernel void crt_carry(device const uint *data [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      device uint *carry [[buffer(2)]],
                      constant Params &pp [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= pp.nblocks) {
        return;
    }
    uint L = pp.stride;
    bool is_signed = (pp.flags & FLAG_SIGNED) != 0;
    uint start = gid * CARRY_BLOCK;
    uint end = min(start + CARRY_BLOCK, pp.nw);
    U96 zero = {0, 0, 0};
    bool n1 = false, n2 = false, n3 = false;
    U96 c1 = (start >= 1 && start - 1 < L) ? crt_signed(data, start - 1, L, is_signed, n1) : zero;
    U96 c2 = (start >= 2 && start - 2 < L) ? crt_signed(data, start - 2, L, is_signed, n2) : zero;
    if (is_signed && start >= 3 && start - 3 < L) {
        crt_signed(data, start - 3, L, true, n3);
    }
    long acc = 0;
    bool ones = true;
    bool zeros = true;
    uint first = 0;
    for (uint j = start; j < end; j++) {
        bool n0 = false;
        U96 c0 = j < L ? crt_signed(data, j, L, is_signed, n0) : zero;
        acc += (long)c0.w0 + (long)c1.w1 + (long)c2.w2 - (n3 ? 1 : 0);
        uint w = (uint)acc;
        out[j] = w;
        if (j == start) {
            first = w;
        } else {
            ones = ones && (w == 0xffffffffu);
            zeros = zeros && (w == 0u);
        }
        acc >>= 32;
        c2 = c1;
        c1 = c0;
        n3 = n2;
        n2 = n1;
        n1 = n0;
    }
    // A carry-in c > 0 ripples out of the block only if the words after the
    // first are all ones and the first overflows; a carry-in of -1 only if
    // they are all zero and so is the first.
    int cout = (int)acc;
    uint map = 0;
    for (int c = -1; c <= 3; c++) {
        int r = cout;
        if (c > 0 && ones && first >= 0u - (uint)c) {
            r += 1;
        } else if (c < 0 && zeros && first == 0u) {
            r -= 1;
        }
        map |= (uint)(r + 1) << (3 * (c + 1));
    }
    carry[gid] = map;
}

constant uint IDENTITY_MAP = 0u | (1u << 3) | (2u << 6) | (3u << 9) | (4u << 12);

// g after f.
inline uint compose(uint g, uint f) {
    uint r = 0;
    for (int c = 0; c < CARRY_STATES; c++) {
        r |= ((g >> (3 * ((f >> (3 * c)) & 7u))) & 7u) << (3 * c);
    }
    return r;
}

constant uint SCAN_GROUP = 1024;

// Inclusive scan of the block maps within each group of 1024 blocks; the
// group's full composition goes to totals.
kernel void carry_scan(device uint *carry [[buffer(2)]],
                       constant Params &pp [[buffer(3)]],
                       device uint *totals [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 tpos [[thread_position_in_threadgroup]]) {
    threadgroup uint sh[SCAN_GROUP];
    uint tid = tpos.x;
    uint j = tg.x * SCAN_GROUP + tid;
    uint v = j < pp.nblocks ? carry[j] : IDENTITY_MAP;
    sh[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 1; off < SCAN_GROUP; off <<= 1) {
        uint prev = tid >= off ? sh[tid - off] : IDENTITY_MAP;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = compose(v, prev);
        sh[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (j < pp.nblocks) {
        carry[j] = v;
    }
    if (tid == SCAN_GROUP - 1) {
        totals[tg.x] = v;
    }
}

// Turns group totals into the carry state entering each group, in place,
// and stores the carry out of the top word after them. Few enough groups
// that one thread suffices.
kernel void carry_groups(constant Params &pp [[buffer(3)]],
                         device uint *totals [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid != 0) {
        return;
    }
    uint groups = (pp.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
    uint cin = 1; // carry 0
    for (uint g = 0; g < groups; g++) {
        uint total = totals[g];
        totals[g] = cin;
        cin = (total >> (3 * cin)) & 7u;
    }
    totals[groups] = cin;
}

kernel void carry_resolve(device uint *out [[buffer(1)]],
                          device const uint *carry [[buffer(2)]],
                          constant Params &pp [[buffer(3)]],
                          device const uint *totals [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid == 0 || gid >= pp.nblocks) {
        return;
    }
    uint state = totals[gid / SCAN_GROUP];
    if (gid % SCAN_GROUP != 0) {
        state = (carry[gid - 1] >> (3 * state)) & 7u;
    }
    long cin = (long)state - 1;
    uint start = gid * CARRY_BLOCK;
    uint end = min(start + CARRY_BLOCK, pp.nw);
    for (uint j = start; j < end && cin != 0; j++) {
        long s = (long)out[j] + cin;
        out[j] = (uint)s;
        cin = s >> 32;
    }
}
