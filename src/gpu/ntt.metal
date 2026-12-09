// Three-prime mixed-radix number-theoretic transform multiplication.
//
// Operands are split into 32-bit coefficients. Each prime is below 2^31 and
// has an ORDER = 15 * 2^23-th root of unity, supporting smooth transform
// lengths L = M * 2^k with M in {1, 3, 5, 15} up to 15 * 2^22 = 62,914,560
// coefficients: every product coefficient is below (L / 2) * 2^64 and every
// signed merge sum/difference fits in (-M_prod/2, M_prod/2) since
// p0 * p1 * p2 ≈ 2^90.11 > 62,914,560 * 2^64.
//
// The two smaller primes (PI < 2) lie below 2^30, so 4 * p < 2^32 and their
// radix-2 butterfly networks use Harvey lazy reduction in [0, 2p).
//
// Forward transforms run decimation-in-frequency from natural to permuted
// order; inverse transforms run decimation-in-time in exact reverse, so no
// permutation pass is needed.

#include <metal_stdlib>
using namespace metal;

constexpr uint prime_p(uint i) {
    return i == 0 ? 754974721u : i == 1 ? 880803841u : 2013265921u;
}
constexpr uint prime_pinv_pos(uint i) {
    return i == 0 ? 0xd3000001u : i == 1 ? 0xcb800001u : 0x88000001u;
}
constexpr uint prime_pbar(uint i) {
    return i == 0 ? 5u : i == 1 ? 4u : 2u;
}
constexpr bool prime_lazy(uint i) { return i < 2; }

// Constants for 3-point and 5-point Winograd DFTs (val and floor(val * 2^32 / p)).
constexpr uint dft3_c1(uint i) {
    return i == 0 ? 377487360u : i == 1 ? 440401920u : 1006632960u;
}
constexpr uint dft3_c1s(uint i) {
    return i == 0 ? 2147483645u : i == 1 ? 2147483645u : 2147483646u;
}
constexpr uint dft3_c2(uint i) {
    return i == 0 ? 74423709u : i == 1 ? 609793630u : 308090163u;
}
constexpr uint dft3_c2s(uint i) {
    return i == 0 ? 423388210u : i == 1 ? 2973469887u : 657259014u;
}
constexpr uint dft5_c1(uint i) {
    return i == 0 ? 188743680u : i == 1 ? 220200960u : 503316480u;
}
constexpr uint dft5_c1s(uint i) {
    return i == 0 ? 1073741822u : i == 1 ? 1073741822u : 1073741823u;
}
constexpr uint dft5_c2(uint i) {
    return i == 0 ? 718856772u : i == 1 ? 763127070u : 226992162u;
}
constexpr uint dft5_c2s(uint i) {
    return i == 0 ? 4089496297u : i == 1 ? 3721152946u : 484249945u;
}
constexpr uint dft5_u1(uint i) {
    return i == 0 ? 538025574u : i == 1 ? 690446628u : 1928538430u;
}
constexpr uint dft5_u1s(uint i) {
    return i == 0 ? 3060767705u : i == 1 ? 3366749267u : 4114215315u;
}
constexpr uint dft5_u2(uint i) {
    return i == 0 ? 68006149u : i == 1 ? 417189810u : 1680025451u;
}
constexpr uint dft5_u2s(uint i) {
    return i == 0 ? 386879424u : i == 1 ? 2034296975u : 3584054293u;
}

// Per-prime table layout, in 32-bit words. W has order 15 * 2^23 = 125,829,120.
constant uint TBL_STRIDE = 81920;
constant uint FWD_SMALL = 0;      // uint2 (w, shoup(w)) at index h + j: w_{2h}^j, h <= 4096
constant uint INV_SMALL = 16384;  // same with inverse roots
constant uint FWD_LO = 32768;     // Montgomery form of W^i, i < 16384
constant uint FWD_HI = 49152;     // Montgomery form of W^(16384 i), i < 7680
constant uint INV_LO = 57344;
constant uint INV_HI = 73728;

struct Params {
    uint stride;      // L, total per-prime transform length
    uint nq;          // block length for this pass (R * inner_s)
    uint inner_s;     // stride between rows in this pass (multiple of 32)
    uint s_bits;      // log2(inner_s) when inner_s is a power of two, else 0 (single outer block)
    uint exp_step;    // ORDER / nq
    uint r_exp_step;  // ORDER / (M << rb) for mixed-radix passes
    uint in_words;    // effective shifted input words
    uint flags;       // FLAG_* below
    uint nw;          // output words
    uint nblocks;     // carry blocks
    uint scale[3];    // 2^64 / L mod p
    uint raw_words;   // unshifted word count of input buffer
    uint shift_words; // whole 32-bit words of left shift on raw input
    uint shift_bits;  // bit shift (0..31) on raw input
};

constant uint FLAG_INPUT = 1;   // read raw input words
constant uint FLAG_SQUARE = 2;  // multiply the operand by itself
constant uint FLAG_ADD = 4;     // add the pointwise product in buffer 5
constant uint FLAG_SUB = 8;     // subtract from the pointwise product in buffer 5
constant uint FLAG_SIGNED = 16; // coefficients may be negative
constant uint FLAG_SCALE = 64;  // multiply by 2^64 / L mod p in this pass
constant uint FLAG_BATCH = 128; // index into buffer(6) using tg.z
constant uint CARRY_BLOCK = 32;
constant uint COLS = 32;
constant uint CONTIG_BITS = 12;
constant uint CONTIG = 1u << CONTIG_BITS;

struct BatchItem {
    uint data_off;    // uint32 word offset into buffer(0)
    uint in_off;      // uint32 word offset into buffer(1) (input or out)
    uint aux1_off;    // uint32 word offset into buffer(4) (other) or buffer(2) (carry)
    uint aux2_off;    // uint32 word offset into buffer(5) (acc) or buffer(4) (totals)
    uint in_words;    // effective shifted input words, or nw for crt/carry
    uint raw_words;   // unshifted word count, or nblocks for crt/carry
    uint shift_words; // left shift words
    uint shift_bits;  // left shift bits
    uint flags_or;    // per-item flags OR'd into pp.flags
    uint _pad;
};

template <uint PI> inline uint add_mod(uint a, uint b) {
    constexpr uint p = prime_p(PI);
    uint s = a + b;
    return s >= p ? s - p : s;
}

template <uint PI> inline uint sub_mod(uint a, uint b) {
    constexpr uint p = prime_p(PI);
    return a >= b ? a - b : a + p - b;
}

template <uint PI> inline uint reduce_p(uint x) {
    constexpr uint p = prime_p(PI);
    return x >= p ? x - p : x;
}

template <uint PI> inline uint add_2p(uint a, uint b) {
    constexpr uint p2 = 2u * prime_p(PI);
    uint s = a + b;
    return s >= p2 ? s - p2 : s;
}

template <uint PI> inline uint sub_2p(uint a, uint b) {
    constexpr uint p2 = 2u * prime_p(PI);
    return a >= b ? a - b : a + p2 - b;
}

// x * w mod p for any 32-bit x, with ws = floor(w * 2^32 / p).
template <uint PI> inline uint shoup(uint x, uint w, uint ws) {
    constexpr uint p = prime_p(PI);
    uint q = mulhi(x, ws);
    uint r = x * w - q * p;
    return r >= p ? r - p : r;
}

// Lazy Shoup returning [0, 2p) for any 32-bit x (used when p < 2^30).
template <uint PI> inline uint shoup_lazy(uint x, uint w, uint ws) {
    constexpr uint p = prime_p(PI);
    uint q = mulhi(x, ws);
    return x * w - q * p;
}

// a * b / 2^32 mod p for a, b < p (subtractive Montgomery).
template <uint PI> inline uint mont(uint a, uint b) {
    constexpr uint p = prime_p(PI);
    uint lo = a * b;
    uint hi = mulhi(a, b);
    uint m = lo * prime_pinv_pos(PI);
    uint mh = mulhi(m, p);
    return hi >= mh ? hi - mh : hi - mh + p;
}

template <uint PI> inline uint reduce32(uint x) {
    constexpr uint p = prime_p(PI);
    uint q = mulhi(x, prime_pbar(PI));
    uint r = x - q * p;
    return r >= p ? r - p : r;
}

// Montgomery form of W^e for e < 15 * 2^23 = 125,829,120.
template <uint PI>
inline uint big_twiddle(device const uint *t, uint lo_off, uint hi_off, uint e) {
    return mont<PI>(t[hi_off + (e >> 14)], t[lo_off + (e & 16383u)]);
}

// Butterfly helpers: lazy [0, 2p) for PI < 2, exact [0, p) for PI == 2.
template <uint PI> inline void dif_bf_id(thread uint &xq, thread uint &xr) {
    uint u = xq, v = xr;
    if (prime_lazy(PI)) {
        xq = add_2p<PI>(u, v);
        xr = sub_2p<PI>(u, v);
    } else {
        xq = add_mod<PI>(u, v);
        xr = sub_mod<PI>(u, v);
    }
}

template <uint PI> inline void dif_bf_tw(thread uint &xq, thread uint &xr, uint2 w) {
    uint u = xq, v = xr;
    if (prime_lazy(PI)) {
        xq = add_2p<PI>(u, v);
        xr = shoup_lazy<PI>(u + 2u * prime_p(PI) - v, w.x, w.y);
    } else {
        xq = add_mod<PI>(u, v);
        xr = shoup<PI>(u + prime_p(PI) - v, w.x, w.y);
    }
}

template <uint PI> inline void dit_bf_id(thread uint &xq, thread uint &xr) {
    uint u = xq, v = xr;
    if (prime_lazy(PI)) {
        xq = add_2p<PI>(u, v);
        xr = sub_2p<PI>(u, v);
    } else {
        xq = add_mod<PI>(u, v);
        xr = sub_mod<PI>(u, v);
    }
}

template <uint PI> inline void dit_bf_tw(thread uint &xq, thread uint &xr, uint2 w) {
    uint u = xq, v = xr;
    if (prime_lazy(PI)) {
        v = shoup_lazy<PI>(v, w.x, w.y);
        xq = add_2p<PI>(u, v);
        xr = sub_2p<PI>(u, v);
    } else {
        v = shoup<PI>(v, w.x, w.y);
        xq = add_mod<PI>(u, v);
        xr = sub_mod<PI>(u, v);
    }
}

// Straight-line radix-2 DIF/DIT networks with hoisted twiddle loads.
template <uint PI, int S>
inline void dif1(thread uint *x, device const uint2 *tw, uint lo) {
    if (S == 0) {
        dif_bf_id<PI>(x[0], x[1]);
    } else {
        dif_bf_tw<PI>(x[0], x[1], tw[(1u << S) + lo]);
    }
}

template <uint PI, int S>
inline void dif2(thread uint *x, device const uint2 *tw, uint lo) {
    uint2 w21 = tw[(2u << S) + (1u << S) + lo];
    if (S == 0) {
        dif_bf_id<PI>(x[0], x[2]);
        dif_bf_tw<PI>(x[1], x[3], w21);
        dif_bf_id<PI>(x[0], x[1]);
        dif_bf_id<PI>(x[2], x[3]);
    } else {
        uint2 w20 = tw[(2u << S) + lo];
        dif_bf_tw<PI>(x[0], x[2], w20);
        dif_bf_tw<PI>(x[1], x[3], w21);
        uint2 w10 = tw[(1u << S) + lo];
        dif_bf_tw<PI>(x[0], x[1], w10);
        dif_bf_tw<PI>(x[2], x[3], w10);
    }
}

template <uint PI, int S>
inline void dif3(thread uint *x, device const uint2 *tw, uint lo) {
    uint2 w41 = tw[(4u << S) + (1u << S) + lo];
    uint2 w42 = tw[(4u << S) + (2u << S) + lo];
    uint2 w43 = tw[(4u << S) + (3u << S) + lo];
    if (S == 0) {
        dif_bf_id<PI>(x[0], x[4]);
    } else {
        dif_bf_tw<PI>(x[0], x[4], tw[(4u << S) + lo]);
    }
    dif_bf_tw<PI>(x[1], x[5], w41);
    dif_bf_tw<PI>(x[2], x[6], w42);
    dif_bf_tw<PI>(x[3], x[7], w43);
    uint2 w21 = tw[(2u << S) + (1u << S) + lo];
    if (S == 0) {
        dif_bf_id<PI>(x[0], x[2]);
        dif_bf_tw<PI>(x[1], x[3], w21);
        dif_bf_id<PI>(x[4], x[6]);
        dif_bf_tw<PI>(x[5], x[7], w21);
        dif_bf_id<PI>(x[0], x[1]);
        dif_bf_id<PI>(x[2], x[3]);
        dif_bf_id<PI>(x[4], x[5]);
        dif_bf_id<PI>(x[6], x[7]);
    } else {
        uint2 w20 = tw[(2u << S) + lo];
        dif_bf_tw<PI>(x[0], x[2], w20);
        dif_bf_tw<PI>(x[1], x[3], w21);
        dif_bf_tw<PI>(x[4], x[6], w20);
        dif_bf_tw<PI>(x[5], x[7], w21);
        uint2 w10 = tw[(1u << S) + lo];
        dif_bf_tw<PI>(x[0], x[1], w10);
        dif_bf_tw<PI>(x[2], x[3], w10);
        dif_bf_tw<PI>(x[4], x[5], w10);
        dif_bf_tw<PI>(x[6], x[7], w10);
    }
}

template <uint PI, int S>
inline void dif4(thread uint *x, device const uint2 *tw, uint lo) {
    if (S == 0) {
        dif_bf_id<PI>(x[0], x[8]);
    } else {
        dif_bf_tw<PI>(x[0], x[8], tw[(8u << S) + lo]);
    }
    dif_bf_tw<PI>(x[1], x[9], tw[(8u << S) + (1u << S) + lo]);
    dif_bf_tw<PI>(x[2], x[10], tw[(8u << S) + (2u << S) + lo]);
    dif_bf_tw<PI>(x[3], x[11], tw[(8u << S) + (3u << S) + lo]);
    dif_bf_tw<PI>(x[4], x[12], tw[(8u << S) + (4u << S) + lo]);
    dif_bf_tw<PI>(x[5], x[13], tw[(8u << S) + (5u << S) + lo]);
    dif_bf_tw<PI>(x[6], x[14], tw[(8u << S) + (6u << S) + lo]);
    dif_bf_tw<PI>(x[7], x[15], tw[(8u << S) + (7u << S) + lo]);

    uint2 w41 = tw[(4u << S) + (1u << S) + lo];
    uint2 w42 = tw[(4u << S) + (2u << S) + lo];
    uint2 w43 = tw[(4u << S) + (3u << S) + lo];
    if (S == 0) {
        dif_bf_id<PI>(x[0], x[4]);
        dif_bf_id<PI>(x[8], x[12]);
    } else {
        uint2 w40 = tw[(4u << S) + lo];
        dif_bf_tw<PI>(x[0], x[4], w40);
        dif_bf_tw<PI>(x[8], x[12], w40);
    }
    dif_bf_tw<PI>(x[1], x[5], w41);
    dif_bf_tw<PI>(x[2], x[6], w42);
    dif_bf_tw<PI>(x[3], x[7], w43);
    dif_bf_tw<PI>(x[9], x[13], w41);
    dif_bf_tw<PI>(x[10], x[14], w42);
    dif_bf_tw<PI>(x[11], x[15], w43);

    uint2 w21 = tw[(2u << S) + (1u << S) + lo];
    if (S == 0) {
        dif_bf_id<PI>(x[0], x[2]);
        dif_bf_tw<PI>(x[1], x[3], w21);
        dif_bf_id<PI>(x[4], x[6]);
        dif_bf_tw<PI>(x[5], x[7], w21);
        dif_bf_id<PI>(x[8], x[10]);
        dif_bf_tw<PI>(x[9], x[11], w21);
        dif_bf_id<PI>(x[12], x[14]);
        dif_bf_tw<PI>(x[13], x[15], w21);
        dif_bf_id<PI>(x[0], x[1]);
        dif_bf_id<PI>(x[2], x[3]);
        dif_bf_id<PI>(x[4], x[5]);
        dif_bf_id<PI>(x[6], x[7]);
        dif_bf_id<PI>(x[8], x[9]);
        dif_bf_id<PI>(x[10], x[11]);
        dif_bf_id<PI>(x[12], x[13]);
        dif_bf_id<PI>(x[14], x[15]);
    } else {
        uint2 w20 = tw[(2u << S) + lo];
        dif_bf_tw<PI>(x[0], x[2], w20);
        dif_bf_tw<PI>(x[1], x[3], w21);
        dif_bf_tw<PI>(x[4], x[6], w20);
        dif_bf_tw<PI>(x[5], x[7], w21);
        dif_bf_tw<PI>(x[8], x[10], w20);
        dif_bf_tw<PI>(x[9], x[11], w21);
        dif_bf_tw<PI>(x[12], x[14], w20);
        dif_bf_tw<PI>(x[13], x[15], w21);
        uint2 w10 = tw[(1u << S) + lo];
        dif_bf_tw<PI>(x[0], x[1], w10);
        dif_bf_tw<PI>(x[2], x[3], w10);
        dif_bf_tw<PI>(x[4], x[5], w10);
        dif_bf_tw<PI>(x[6], x[7], w10);
        dif_bf_tw<PI>(x[8], x[9], w10);
        dif_bf_tw<PI>(x[10], x[11], w10);
        dif_bf_tw<PI>(x[12], x[13], w10);
        dif_bf_tw<PI>(x[14], x[15], w10);
    }
}

template <uint PI, int S>
inline void dit1(thread uint *x, device const uint2 *tw, uint lo) {
    if (S == 0) {
        dit_bf_id<PI>(x[0], x[1]);
    } else {
        dit_bf_tw<PI>(x[0], x[1], tw[(1u << S) + lo]);
    }
}

template <uint PI, int S>
inline void dit2(thread uint *x, device const uint2 *tw, uint lo) {
    uint2 w21 = tw[(2u << S) + (1u << S) + lo];
    if (S == 0) {
        dit_bf_id<PI>(x[0], x[1]);
        dit_bf_id<PI>(x[2], x[3]);
        dit_bf_id<PI>(x[0], x[2]);
        dit_bf_tw<PI>(x[1], x[3], w21);
    } else {
        uint2 w10 = tw[(1u << S) + lo];
        dit_bf_tw<PI>(x[0], x[1], w10);
        dit_bf_tw<PI>(x[2], x[3], w10);
        uint2 w20 = tw[(2u << S) + lo];
        dit_bf_tw<PI>(x[0], x[2], w20);
        dit_bf_tw<PI>(x[1], x[3], w21);
    }
}

template <uint PI, int S>
inline void dit3(thread uint *x, device const uint2 *tw, uint lo) {
    uint2 w21 = tw[(2u << S) + (1u << S) + lo];
    if (S == 0) {
        dit_bf_id<PI>(x[0], x[1]);
        dit_bf_id<PI>(x[2], x[3]);
        dit_bf_id<PI>(x[4], x[5]);
        dit_bf_id<PI>(x[6], x[7]);
        dit_bf_id<PI>(x[0], x[2]);
        dit_bf_tw<PI>(x[1], x[3], w21);
        dit_bf_id<PI>(x[4], x[6]);
        dit_bf_tw<PI>(x[5], x[7], w21);
    } else {
        uint2 w10 = tw[(1u << S) + lo];
        dit_bf_tw<PI>(x[0], x[1], w10);
        dit_bf_tw<PI>(x[2], x[3], w10);
        dit_bf_tw<PI>(x[4], x[5], w10);
        dit_bf_tw<PI>(x[6], x[7], w10);
        uint2 w20 = tw[(2u << S) + lo];
        dit_bf_tw<PI>(x[0], x[2], w20);
        dit_bf_tw<PI>(x[1], x[3], w21);
        dit_bf_tw<PI>(x[4], x[6], w20);
        dit_bf_tw<PI>(x[5], x[7], w21);
    }
    if (S == 0) {
        dit_bf_id<PI>(x[0], x[4]);
    } else {
        dit_bf_tw<PI>(x[0], x[4], tw[(4u << S) + lo]);
    }
    dit_bf_tw<PI>(x[1], x[5], tw[(4u << S) + (1u << S) + lo]);
    dit_bf_tw<PI>(x[2], x[6], tw[(4u << S) + (2u << S) + lo]);
    dit_bf_tw<PI>(x[3], x[7], tw[(4u << S) + (3u << S) + lo]);
}

template <uint PI, int S>
inline void dit4(thread uint *x, device const uint2 *tw, uint lo) {
    uint2 w21 = tw[(2u << S) + (1u << S) + lo];
    if (S == 0) {
        dit_bf_id<PI>(x[0], x[1]);
        dit_bf_id<PI>(x[2], x[3]);
        dit_bf_id<PI>(x[4], x[5]);
        dit_bf_id<PI>(x[6], x[7]);
        dit_bf_id<PI>(x[8], x[9]);
        dit_bf_id<PI>(x[10], x[11]);
        dit_bf_id<PI>(x[12], x[13]);
        dit_bf_id<PI>(x[14], x[15]);
        dit_bf_id<PI>(x[0], x[2]);
        dit_bf_tw<PI>(x[1], x[3], w21);
        dit_bf_id<PI>(x[4], x[6]);
        dit_bf_tw<PI>(x[5], x[7], w21);
        dit_bf_id<PI>(x[8], x[10]);
        dit_bf_tw<PI>(x[9], x[11], w21);
        dit_bf_id<PI>(x[12], x[14]);
        dit_bf_tw<PI>(x[13], x[15], w21);
    } else {
        uint2 w10 = tw[(1u << S) + lo];
        dit_bf_tw<PI>(x[0], x[1], w10);
        dit_bf_tw<PI>(x[2], x[3], w10);
        dit_bf_tw<PI>(x[4], x[5], w10);
        dit_bf_tw<PI>(x[6], x[7], w10);
        dit_bf_tw<PI>(x[8], x[9], w10);
        dit_bf_tw<PI>(x[10], x[11], w10);
        dit_bf_tw<PI>(x[12], x[13], w10);
        dit_bf_tw<PI>(x[14], x[15], w10);
        uint2 w20 = tw[(2u << S) + lo];
        dit_bf_tw<PI>(x[0], x[2], w20);
        dit_bf_tw<PI>(x[1], x[3], w21);
        dit_bf_tw<PI>(x[4], x[6], w20);
        dit_bf_tw<PI>(x[5], x[7], w21);
        dit_bf_tw<PI>(x[8], x[10], w20);
        dit_bf_tw<PI>(x[9], x[11], w21);
        dit_bf_tw<PI>(x[12], x[14], w20);
        dit_bf_tw<PI>(x[13], x[15], w21);
    }

    uint2 w41 = tw[(4u << S) + (1u << S) + lo];
    uint2 w42 = tw[(4u << S) + (2u << S) + lo];
    uint2 w43 = tw[(4u << S) + (3u << S) + lo];
    if (S == 0) {
        dit_bf_id<PI>(x[0], x[4]);
        dit_bf_id<PI>(x[8], x[12]);
    } else {
        uint2 w40 = tw[(4u << S) + lo];
        dit_bf_tw<PI>(x[0], x[4], w40);
        dit_bf_tw<PI>(x[8], x[12], w40);
    }
    dit_bf_tw<PI>(x[1], x[5], w41);
    dit_bf_tw<PI>(x[2], x[6], w42);
    dit_bf_tw<PI>(x[3], x[7], w43);
    dit_bf_tw<PI>(x[9], x[13], w41);
    dit_bf_tw<PI>(x[10], x[14], w42);
    dit_bf_tw<PI>(x[11], x[15], w43);

    if (S == 0) {
        dit_bf_id<PI>(x[0], x[8]);
    } else {
        dit_bf_tw<PI>(x[0], x[8], tw[(8u << S) + lo]);
    }
    dit_bf_tw<PI>(x[1], x[9], tw[(8u << S) + (1u << S) + lo]);
    dit_bf_tw<PI>(x[2], x[10], tw[(8u << S) + (2u << S) + lo]);
    dit_bf_tw<PI>(x[3], x[11], tw[(8u << S) + (3u << S) + lo]);
    dit_bf_tw<PI>(x[4], x[12], tw[(8u << S) + (4u << S) + lo]);
    dit_bf_tw<PI>(x[5], x[13], tw[(8u << S) + (5u << S) + lo]);
    dit_bf_tw<PI>(x[6], x[14], tw[(8u << S) + (6u << S) + lo]);
    dit_bf_tw<PI>(x[7], x[15], tw[(8u << S) + (7u << S) + lo]);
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

template <uint PI, int N>
inline void norm_vec(thread uint *x) {
    if (prime_lazy(PI)) {
#pragma unroll
        for (int q = 0; q < N; q++) {
            x[q] = reduce_p<PI>(x[q]);
        }
    }
}

// Word `idx` of `input << (32 * sw + sb)`, where `input` has `rw` 32-bit words.
inline uint raw_word(device const uint *input, uint idx, uint rw, uint sw, uint sb) {
    if ((sw | sb) == 0u) {
        return input[idx];
    }
    if (idx < sw) {
        return 0u;
    }
    uint k = idx - sw;
    if (sb == 0u) {
        return k < rw ? input[k] : 0u;
    }
    uint hi = k < rw ? (input[k] << sb) : 0u;
    uint lo = (k > 0u && k - 1u < rw) ? (input[k - 1u] >> (32u - sb)) : 0u;
    return hi | lo;
}

template <uint PI>
inline uint load_point(device const uint *d, device const uint *input, uint idx, bool from_input,
                       thread const Params &pp) {
    if (from_input) {
        if (idx >= pp.in_words) {
            return 0u;
        }
        uint v = reduce32<PI>(raw_word(input, idx, pp.raw_words, pp.shift_words, pp.shift_bits));
        uint idx2 = idx + pp.stride;
        return idx2 < pp.in_words
                   ? add_mod<PI>(v, reduce32<PI>(raw_word(input, idx2, pp.raw_words,
                                                          pp.shift_words, pp.shift_bits)))
                   : v;
    }
    return d[idx];
}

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

template <uint PI, int K2>
inline void apply_twiddle_tree(thread uint *x, uint a, uint step) {
    if (K2 == 1) twiddle_tree1<PI>(x, a, step);
    if (K2 == 2) twiddle_tree2<PI>(x, a, step);
    if (K2 == 3) twiddle_tree3<PI>(x, a, step);
    if (K2 == 4) twiddle_tree4<PI>(x, a, step);
}

// Strided radix-2^RB forward/inverse passes (M = 1).
template <uint PI, int RB>
inline void fwd_strided_body(device uint *data, device const uint *input,
                             device const uint *tables, thread const Params &pp, uint tgx, uint tid,
                             threadgroup uint *sh) {
    constexpr int K1 = RB > 4 ? RB - 4 : 0;
    constexpr int K2 = RB > 4 ? 4 : RB;
    device const uint *t = tables + PI * TBL_STRIDE;
    device const uint2 *tw = (device const uint2 *)(t + FWD_SMALL);
    device uint *d = data + PI * pp.stride;
    uint s_bits = pp.s_bits;
    uint tiles_bits = s_bits - 5;
    uint block = tgx >> tiles_bits;
    uint col0 = (tgx & ((1u << tiles_bits) - 1)) << 5;
    uint base = block * pp.nq + col0;
    bool from_input = (pp.flags & FLAG_INPUT) != 0;
    uint c = tid & (COLS - 1);
    uint x[16];
    if (K1 > 0) {
        for (uint gi = tid; gi < 512; gi += 2u << RB) {
            uint lo = gi >> 5;
            uint cc = gi & (COLS - 1);
#pragma unroll
            for (uint q = 0; q < (1u << K1); q++) {
                uint r = q * 16 + lo;
                x[q] = load_point<PI>(d, input, base + (r << s_bits) + cc, from_input, pp);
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
                      : load_point<PI>(d, input, base + (r << s_bits) + c, from_input, pp);
    }
    dif_reg<PI, K2, 0>(x, tw, 0);
    norm_vec<PI, 1 << K2>(x);
    uint col = col0 + c;
    uint gr = RB > 4 ? reverse_bits(g) >> (32 - (RB - 4)) : 0u;
    uint a = big_twiddle<PI>(t, FWD_LO, FWD_HI, gr * col * pp.exp_step);
    uint step = big_twiddle<PI>(t, FWD_LO, FWD_HI, (col << (RB - K2)) * pp.exp_step);
    apply_twiddle_tree<PI, K2>(x, a, step);
#pragma unroll
    for (uint q = 0; q < (1u << K2); q++) {
        uint r = g * (1u << K2) + q;
        d[base + (r << s_bits) + c] = x[q];
    }
}

template <uint PI, int RB>
inline void inv_strided_body(device uint *data, device const uint *tables, thread const Params &pp,
                             uint tgx, uint tid, threadgroup uint *sh) {
    constexpr int K1 = RB > 4 ? RB - 4 : 0;
    constexpr int K2 = RB > 4 ? 4 : RB;
    device const uint *t = tables + PI * TBL_STRIDE;
    device const uint2 *tw = (device const uint2 *)(t + INV_SMALL);
    device uint *d = data + PI * pp.stride;
    uint s_bits = pp.s_bits;
    uint tiles_bits = s_bits - 5;
    uint block = tgx >> tiles_bits;
    uint col0 = (tgx & ((1u << tiles_bits) - 1)) << 5;
    uint base = block * pp.nq + col0;
    uint c = tid & (COLS - 1);
    uint x[16];
    uint g = tid >> 5;
#pragma unroll
    for (uint q = 0; q < (1u << K2); q++) {
        uint r = g * (1u << K2) + q;
        x[q] = d[base + (r << s_bits) + c];
    }
    uint col = col0 + c;
    uint gr = RB > 4 ? reverse_bits(g) >> (32 - (RB - 4)) : 0u;
    uint a = big_twiddle<PI>(t, INV_LO, INV_HI, gr * col * pp.exp_step);
    if ((pp.flags & FLAG_SCALE) != 0) {
        a = mont<PI>(a, pp.scale[PI]);
    }
    uint step = big_twiddle<PI>(t, INV_LO, INV_HI, (col << (RB - K2)) * pp.exp_step);
    apply_twiddle_tree<PI, K2>(x, a, step);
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
            norm_vec<PI, 1 << K1>(x);
#pragma unroll
            for (uint q = 0; q < (1u << K1); q++) {
                d[base + ((q * 16 + lo) << s_bits) + cc] = x[q];
            }
        }
    } else {
        norm_vec<PI, 1 << K2>(x);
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
                        device const BatchItem *batch [[buffer(6)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 tpos [[thread_position_in_threadgroup]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[tg.z];
        data += bi.data_off;
        input += bi.in_off;
        lp.in_words = bi.in_words;
        lp.raw_words = bi.raw_words;
        lp.shift_words = bi.shift_words;
        lp.shift_bits = bi.shift_bits;
        lp.flags |= bi.flags_or;
    }
    threadgroup uint sh[RB > 4 ? (COLS << RB) : 1];
    switch (tg.y) {
    case 0: fwd_strided_body<0, RB>(data, input, tables, lp, tg.x, tpos.x, sh); break;
    case 1: fwd_strided_body<1, RB>(data, input, tables, lp, tg.x, tpos.x, sh); break;
    default: fwd_strided_body<2, RB>(data, input, tables, lp, tg.x, tpos.x, sh); break;
    }
}

template <int RB>
kernel void inv_strided(device uint *data [[buffer(0)]],
                        device const uint *tables [[buffer(2)]],
                        constant Params &pp [[buffer(3)]],
                        device const BatchItem *batch [[buffer(6)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 tpos [[thread_position_in_threadgroup]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[tg.z];
        data += bi.data_off;
        lp.flags |= bi.flags_or;
    }
    threadgroup uint sh[RB > 4 ? (COLS << RB) : 1];
    switch (tg.y) {
    case 0: inv_strided_body<0, RB>(data, tables, lp, tg.x, tpos.x, sh); break;
    case 1: inv_strided_body<1, RB>(data, tables, lp, tg.x, tpos.x, sh); break;
    default: inv_strided_body<2, RB>(data, tables, lp, tg.x, tpos.x, sh); break;
    }
}

#define STRIDED(RB)                                                                            \
    template [[host_name("fwd_strided_" #RB)]] kernel void fwd_strided<RB>(                    \
        device uint *, device const uint *, device const uint *, constant Params &,            \
        device const BatchItem *, uint3, uint3);                                               \
    template [[host_name("inv_strided_" #RB)]] kernel void inv_strided<RB>(                    \
        device uint *, device const uint *, constant Params &, device const BatchItem *,       \
        uint3, uint3);
STRIDED(1)
STRIDED(2)
STRIDED(3)
STRIDED(4)
STRIDED(5)
STRIDED(6)
STRIDED(7)
STRIDED(8)

// 3-point and 5-point Winograd DFTs (exact in [0, p)).
template <uint PI, bool INV>
inline void dft3(thread uint *y) {
    uint a0 = y[0], a1 = y[1], a2 = y[2];
    uint s = add_mod<PI>(a1, a2);
    uint d = sub_mod<PI>(a1, a2);
    y[0] = add_mod<PI>(a0, s);
    uint t1 = add_mod<PI>(a0, shoup<PI>(s, dft3_c1(PI), dft3_c1s(PI)));
    uint t2 = shoup<PI>(d, dft3_c2(PI), dft3_c2s(PI));
    if (!INV) {
        y[1] = add_mod<PI>(t1, t2);
        y[2] = sub_mod<PI>(t1, t2);
    } else {
        y[1] = sub_mod<PI>(t1, t2);
        y[2] = add_mod<PI>(t1, t2);
    }
}

template <uint PI, bool INV>
inline void dft5(thread uint *y) {
    uint a0 = y[0], a1 = y[1], a2 = y[2], a3 = y[3], a4 = y[4];
    uint s1 = add_mod<PI>(a1, a4), d1 = sub_mod<PI>(a1, a4);
    uint s2 = add_mod<PI>(a2, a3), d2 = sub_mod<PI>(a2, a3);
    uint s3 = add_mod<PI>(s1, s2), d3 = sub_mod<PI>(s1, s2);
    y[0] = add_mod<PI>(a0, s3);
    uint t1 = add_mod<PI>(a0, shoup<PI>(s3, dft5_c1(PI), dft5_c1s(PI)));
    uint m2 = shoup<PI>(d3, dft5_c2(PI), dft5_c2s(PI));
    uint r1 = add_mod<PI>(t1, m2);
    uint r2 = sub_mod<PI>(t1, m2);
    uint i1 = add_mod<PI>(shoup<PI>(d1, dft5_u1(PI), dft5_u1s(PI)),
                          shoup<PI>(d2, dft5_u2(PI), dft5_u2s(PI)));
    uint i2 = sub_mod<PI>(shoup<PI>(d1, dft5_u2(PI), dft5_u2s(PI)),
                          shoup<PI>(d2, dft5_u1(PI), dft5_u1s(PI)));
    if (!INV) {
        y[1] = add_mod<PI>(r1, i1);
        y[4] = sub_mod<PI>(r1, i1);
        y[2] = add_mod<PI>(r2, i2);
        y[3] = sub_mod<PI>(r2, i2);
    } else {
        y[1] = sub_mod<PI>(r1, i1);
        y[4] = add_mod<PI>(r1, i1);
        y[2] = sub_mod<PI>(r2, i2);
        y[3] = add_mod<PI>(r2, i2);
    }
}

// Mixed-radix strided pass handling M * 2^RB rows per block, M in {3, 5}, RB in 0..4.
// For RB == 0: 128 threads process 4 adjacent 32-column tiles with zero shmem.
// For RB > 0: M * 32 threads process 1 32-column tile via (M << RB) * 32 shmem.
template <uint PI, int M, int RB>
inline void fwd_strided_m_body(device uint *data, device const uint *input,
                               device const uint *tables, thread const Params &pp, uint tgx, uint tid,
                               threadgroup uint *sh) {
    device const uint *t = tables + PI * TBL_STRIDE;
    device const uint2 *tw = (device const uint2 *)(t + FWD_SMALL);
    device uint *d = data + PI * pp.stride;
    uint inner_s = pp.inner_s;
    bool from_input = (pp.flags & FLAG_INPUT) != 0;

    if (RB == 0) {
        uint tile = (tgx << 2) + (tid >> 5);
        uint c = tid & 31u;
        uint col0, base;
        if (pp.s_bits != 0u) {
            uint tiles_bits = pp.s_bits - 5u;
            uint block = tile >> tiles_bits;
            col0 = (tile & ((1u << tiles_bits) - 1u)) << 5;
            base = block * pp.nq + col0;
        } else {
            col0 = tile << 5;
            base = col0;
        }
        uint col = col0 + c;
        uint y[M];
#pragma unroll
        for (int m = 0; m < M; m++) {
            y[m] = load_point<PI>(d, input, base + uint(m) * inner_s + c, from_input, pp);
        }
        if (M == 3) {
            dft3<PI, false>(y);
        } else {
            dft5<PI, false>(y);
        }
        uint step = big_twiddle<PI>(t, FWD_LO, FWD_HI, col * pp.exp_step);
        uint twm = step;
        y[1] = mont<PI>(y[1], twm);
        twm = mont<PI>(twm, step);
        y[2] = mont<PI>(y[2], twm);
        if (M == 5) {
            twm = mont<PI>(twm, step);
            y[3] = mont<PI>(y[3], twm);
            twm = mont<PI>(twm, step);
            y[4] = mont<PI>(y[4], twm);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            d[base + uint(m) * inner_s + c] = y[m];
        }
        return;
    }

    uint col0, base;
    if (pp.s_bits != 0u) {
        uint tiles_bits = pp.s_bits - 5u;
        uint block = tgx >> tiles_bits;
        col0 = (tgx & ((1u << tiles_bits) - 1u)) << 5;
        base = block * pp.nq + col0;
    } else {
        col0 = tgx << 5;
        base = col0;
    }

    constexpr uint n_lo = 1u << RB;
    constexpr uint total_pairs = COLS << RB;
    constexpr uint n_threads = uint(M) * COLS;
    for (uint gi = tid; gi < total_pairs; gi += n_threads) {
        uint lo = gi >> 5;
        uint cc = gi & 31u;
        uint y[M];
#pragma unroll
        for (uint m = 0; m < uint(M); m++) {
            uint r = (m << RB) + lo;
            y[m] = load_point<PI>(d, input, base + r * inner_s + cc, from_input, pp);
        }
        if (M == 3) {
            dft3<PI, false>(y);
        } else {
            dft5<PI, false>(y);
        }
        if (lo != 0u) {
            uint w1 = big_twiddle<PI>(t, FWD_LO, FWD_HI, lo * pp.r_exp_step);
            uint wk = w1;
            y[1] = mont<PI>(y[1], wk);
            wk = mont<PI>(wk, w1);
            y[2] = mont<PI>(y[2], wk);
            if (M == 5) {
                wk = mont<PI>(wk, w1);
                y[3] = mont<PI>(y[3], wk);
                wk = mont<PI>(wk, w1);
                y[4] = mont<PI>(y[4], wk);
            }
        }
#pragma unroll
        for (uint k = 0; k < uint(M); k++) {
            sh[((k << RB) + lo) * COLS + cc] = y[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k = tid >> 5;
    uint c = tid & 31u;
    uint x[16];
#pragma unroll
    for (uint q = 0; q < n_lo; q++) {
        x[q] = sh[((k << RB) + q) * COLS + c];
    }
    dif_reg<PI, RB, 0>(x, tw, 0);
    norm_vec<PI, 1 << RB>(x);
    uint col = col0 + c;
    uint a = big_twiddle<PI>(t, FWD_LO, FWD_HI, k * col * pp.exp_step);
    uint step = big_twiddle<PI>(t, FWD_LO, FWD_HI, uint(M) * col * pp.exp_step);
    apply_twiddle_tree<PI, RB>(x, a, step);
#pragma unroll
    for (uint q = 0; q < n_lo; q++) {
        uint r = (k << RB) + q;
        d[base + r * inner_s + c] = x[q];
    }
}

template <uint PI, int M, int RB>
inline void inv_strided_m_body(device uint *data, device const uint *tables, thread const Params &pp,
                               uint tgx, uint tid, threadgroup uint *sh) {
    device const uint *t = tables + PI * TBL_STRIDE;
    device const uint2 *tw = (device const uint2 *)(t + INV_SMALL);
    device uint *d = data + PI * pp.stride;
    uint inner_s = pp.inner_s;
    bool do_scale = (pp.flags & FLAG_SCALE) != 0;

    if (RB == 0) {
        uint tile = (tgx << 2) + (tid >> 5);
        uint c = tid & 31u;
        uint col0, base;
        if (pp.s_bits != 0u) {
            uint tiles_bits = pp.s_bits - 5u;
            uint block = tile >> tiles_bits;
            col0 = (tile & ((1u << tiles_bits) - 1u)) << 5;
            base = block * pp.nq + col0;
        } else {
            col0 = tile << 5;
            base = col0;
        }
        uint col = col0 + c;
        uint y[M];
#pragma unroll
        for (int m = 0; m < M; m++) {
            y[m] = d[base + uint(m) * inner_s + c];
        }
        uint a = t[INV_LO]; // 1 * R mod p
        if (do_scale) {
            a = mont<PI>(a, pp.scale[PI]);
        }
        uint step = big_twiddle<PI>(t, INV_LO, INV_HI, col * pp.exp_step);
        uint twm = a;
        y[0] = do_scale ? mont<PI>(y[0], twm) : y[0];
        twm = mont<PI>(twm, step);
        y[1] = mont<PI>(y[1], twm);
        twm = mont<PI>(twm, step);
        y[2] = mont<PI>(y[2], twm);
        if (M == 5) {
            twm = mont<PI>(twm, step);
            y[3] = mont<PI>(y[3], twm);
            twm = mont<PI>(twm, step);
            y[4] = mont<PI>(y[4], twm);
        }
        if (M == 3) {
            dft3<PI, true>(y);
        } else {
            dft5<PI, true>(y);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            d[base + uint(m) * inner_s + c] = y[m];
        }
        return;
    }

    uint col0, base;
    if (pp.s_bits != 0u) {
        uint tiles_bits = pp.s_bits - 5u;
        uint block = tgx >> tiles_bits;
        col0 = (tgx & ((1u << tiles_bits) - 1u)) << 5;
        base = block * pp.nq + col0;
    } else {
        col0 = tgx << 5;
        base = col0;
    }

    constexpr uint n_lo = 1u << RB;
    constexpr uint total_pairs = COLS << RB;
    constexpr uint n_threads = uint(M) * COLS;
    uint k = tid >> 5;
    uint c = tid & 31u;
    uint x[16];
#pragma unroll
    for (uint q = 0; q < n_lo; q++) {
        uint r = (k << RB) + q;
        x[q] = d[base + r * inner_s + c];
    }
    uint col = col0 + c;
    uint a = big_twiddle<PI>(t, INV_LO, INV_HI, k * col * pp.exp_step);
    if (do_scale) {
        a = mont<PI>(a, pp.scale[PI]);
    }
    uint step = big_twiddle<PI>(t, INV_LO, INV_HI, uint(M) * col * pp.exp_step);
    apply_twiddle_tree<PI, RB>(x, a, step);
    dit_reg<PI, RB, 0>(x, tw, 0);
    norm_vec<PI, 1 << RB>(x);
#pragma unroll
    for (uint q = 0; q < n_lo; q++) {
        sh[((k << RB) + q) * COLS + c] = x[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint gi = tid; gi < total_pairs; gi += n_threads) {
        uint lo = gi >> 5;
        uint cc = gi & 31u;
        uint y[M];
#pragma unroll
        for (uint mk = 0; mk < uint(M); mk++) {
            y[mk] = sh[((mk << RB) + lo) * COLS + cc];
        }
        if (lo != 0u) {
            uint w1 = big_twiddle<PI>(t, INV_LO, INV_HI, lo * pp.r_exp_step);
            uint wk = w1;
            y[1] = mont<PI>(y[1], wk);
            wk = mont<PI>(wk, w1);
            y[2] = mont<PI>(y[2], wk);
            if (M == 5) {
                wk = mont<PI>(wk, w1);
                y[3] = mont<PI>(y[3], wk);
                wk = mont<PI>(wk, w1);
                y[4] = mont<PI>(y[4], wk);
            }
        }
        if (M == 3) {
            dft3<PI, true>(y);
        } else {
            dft5<PI, true>(y);
        }
#pragma unroll
        for (uint m = 0; m < uint(M); m++) {
            uint r = (m << RB) + lo;
            d[base + r * inner_s + cc] = y[m];
        }
    }
}

template <int M, int RB>
kernel void fwd_strided_m(device uint *data [[buffer(0)]],
                          device const uint *input [[buffer(1)]],
                          device const uint *tables [[buffer(2)]],
                          constant Params &pp [[buffer(3)]],
                          device const BatchItem *batch [[buffer(6)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint3 tpos [[thread_position_in_threadgroup]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[tg.z];
        data += bi.data_off;
        input += bi.in_off;
        lp.in_words = bi.in_words;
        lp.raw_words = bi.raw_words;
        lp.shift_words = bi.shift_words;
        lp.shift_bits = bi.shift_bits;
        lp.flags |= bi.flags_or;
    }
    threadgroup uint sh[RB > 0 ? ((M << RB) * COLS) : 1];
    switch (tg.y) {
    case 0: fwd_strided_m_body<0, M, RB>(data, input, tables, lp, tg.x, tpos.x, sh); break;
    case 1: fwd_strided_m_body<1, M, RB>(data, input, tables, lp, tg.x, tpos.x, sh); break;
    default: fwd_strided_m_body<2, M, RB>(data, input, tables, lp, tg.x, tpos.x, sh); break;
    }
}

template <int M, int RB>
kernel void inv_strided_m(device uint *data [[buffer(0)]],
                          device const uint *tables [[buffer(2)]],
                          constant Params &pp [[buffer(3)]],
                          device const BatchItem *batch [[buffer(6)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint3 tpos [[thread_position_in_threadgroup]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[tg.z];
        data += bi.data_off;
        lp.flags |= bi.flags_or;
    }
    threadgroup uint sh[RB > 0 ? ((M << RB) * COLS) : 1];
    switch (tg.y) {
    case 0: inv_strided_m_body<0, M, RB>(data, tables, lp, tg.x, tpos.x, sh); break;
    case 1: inv_strided_m_body<1, M, RB>(data, tables, lp, tg.x, tpos.x, sh); break;
    default: inv_strided_m_body<2, M, RB>(data, tables, lp, tg.x, tpos.x, sh); break;
    }
}

#define STRIDED_M(M, RB)                                                                       \
    template [[host_name("fwd_strided_m" #M "_" #RB)]] kernel void fwd_strided_m<M, RB>(       \
        device uint *, device const uint *, device const uint *, constant Params &,            \
        device const BatchItem *, uint3, uint3);                                               \
    template [[host_name("inv_strided_m" #M "_" #RB)]] kernel void inv_strided_m<M, RB>(       \
        device uint *, device const uint *, constant Params &, device const BatchItem *,       \
        uint3, uint3);
STRIDED_M(3, 0)
STRIDED_M(3, 1)
STRIDED_M(3, 2)
STRIDED_M(3, 3)
STRIDED_M(3, 4)
STRIDED_M(5, 0)
STRIDED_M(5, 1)
STRIDED_M(5, 2)
STRIDED_M(5, 3)
STRIDED_M(5, 4)

// Bank-conflict-free XOR swizzle on 0..CONTIG-1 (16 KB, two TGs per 32 KB core).
inline uint pad(uint i) {
    return i ^ ((i >> 4) & 16u) ^ ((i >> 5) & 15u);
}

// The 4096-point DIF in three register rounds, 256 threads. On return,
// thread t holds normalized points t * 16 + q in x[q] (in [0, p)).
template <uint PI>
inline void contig_dif(thread uint *x, threadgroup uint *sh, device const uint *d,
                       device const uint *input, bool from_input, thread const Params &pp,
                       uint base, device const uint2 *tw, uint tid) {
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        x[q] = load_point<PI>(d, input, base + q * 256 + tid, from_input, pp);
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
    // Round 2 -> Round 3 exchanges only within 16 adjacent threads (same SIMD group).
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        x[q] = sh[pad(tid * 16 + q)];
    }
    dif_reg<PI, 4, 0>(x, tw, 0);
    norm_vec<PI, 16>(x);
}

template <uint PI>
inline void fwd_contig_body(device uint *data, device const uint *input,
                            device const uint *tables, thread const Params &pp, uint tgx, uint tid,
                            threadgroup uint *sh) {
    device const uint *t = tables + PI * TBL_STRIDE;
    device uint *d = data + PI * pp.stride;
    uint base = tgx << CONTIG_BITS;
    uint x[16];
    contig_dif<PI>(x, sh, d, input, (pp.flags & FLAG_INPUT) != 0, pp, base,
                   (device const uint2 *)(t + FWD_SMALL), tid);
    device uint4 *out = (device uint4 *)(d + base + tid * 16);
#pragma unroll
    for (uint v = 0; v < 4; v++) {
        out[v] = uint4(x[4 * v], x[4 * v + 1], x[4 * v + 2], x[4 * v + 3]);
    }
}

template <uint PI>
inline void prod_contig_body(device uint *data, device const uint *input,
                             device const uint *tables, thread const Params &pp,
                             device const uint *other, uint tgx, uint tid,
                             threadgroup uint *sh) {
    device const uint *t = tables + PI * TBL_STRIDE;
    device uint *d = data + PI * pp.stride;
    uint base = tgx << CONTIG_BITS;
    uint x[16];
    contig_dif<PI>(x, sh, d, input, (pp.flags & FLAG_INPUT) != 0, pp, base,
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

template <uint PI>
inline void mul_contig_body(device uint *data, device const uint *input,
                            device const uint *tables, thread const Params &pp,
                            device const uint *other, device const uint *acc, uint tgx,
                            uint tid, threadgroup uint *sh) {
    device const uint *t = tables + PI * TBL_STRIDE;
    device uint *d = data + PI * pp.stride;
    uint base = tgx << CONTIG_BITS;
    uint x[16];
    contig_dif<PI>(x, sh, d, input, (pp.flags & FLAG_INPUT) != 0, pp, base,
                   (device const uint2 *)(t + FWD_SMALL), tid);
    uint scale = pp.scale[PI];
    bool do_scale = (pp.flags & FLAG_SCALE) != 0;
    if ((pp.flags & FLAG_SQUARE) != 0) {
#pragma unroll
        for (uint q = 0; q < 16; q++) {
            uint v = mont<PI>(x[q], x[q]);
            x[q] = do_scale ? mont<PI>(v, scale) : v;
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
        if (do_scale) {
#pragma unroll
            for (uint q = 0; q < 16; q++) {
                x[q] = mont<PI>(x[q], scale);
            }
        }
    }
    device const uint2 *itw = (device const uint2 *)(t + INV_SMALL);
    dit_reg<PI, 4, 0>(x, itw, 0);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        sh[pad(tid * 16 + q)] = x[q];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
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
    norm_vec<PI, 16>(x);
#pragma unroll
    for (uint q = 0; q < 16; q++) {
        d[base + q * 256 + tid] = x[q];
    }
}

kernel void fwd_contig(device uint *data [[buffer(0)]],
                       device const uint *input [[buffer(1)]],
                       device const uint *tables [[buffer(2)]],
                       constant Params &pp [[buffer(3)]],
                       device const BatchItem *batch [[buffer(6)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 tpos [[thread_position_in_threadgroup]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[tg.z];
        data += bi.data_off;
        input += bi.in_off;
        lp.in_words = bi.in_words;
        lp.raw_words = bi.raw_words;
        lp.shift_words = bi.shift_words;
        lp.shift_bits = bi.shift_bits;
        lp.flags |= bi.flags_or;
    }
    threadgroup uint sh[CONTIG];
    switch (tg.y) {
    case 0: fwd_contig_body<0>(data, input, tables, lp, tg.x, tpos.x, sh); break;
    case 1: fwd_contig_body<1>(data, input, tables, lp, tg.x, tpos.x, sh); break;
    default: fwd_contig_body<2>(data, input, tables, lp, tg.x, tpos.x, sh); break;
    }
}

kernel void mul_contig(device uint *data [[buffer(0)]],
                       device const uint *input [[buffer(1)]],
                       device const uint *tables [[buffer(2)]],
                       constant Params &pp [[buffer(3)]],
                       device const uint *other [[buffer(4)]],
                       device const uint *acc [[buffer(5)]],
                       device const BatchItem *batch [[buffer(6)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 tpos [[thread_position_in_threadgroup]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[tg.z];
        data += bi.data_off;
        input += bi.in_off;
        other += bi.aux1_off;
        acc += bi.aux2_off;
        lp.in_words = bi.in_words;
        lp.raw_words = bi.raw_words;
        lp.shift_words = bi.shift_words;
        lp.shift_bits = bi.shift_bits;
        lp.flags |= bi.flags_or;
    }
    threadgroup uint sh[CONTIG];
    switch (tg.y) {
    case 0: mul_contig_body<0>(data, input, tables, lp, other, acc, tg.x, tpos.x, sh); break;
    case 1: mul_contig_body<1>(data, input, tables, lp, other, acc, tg.x, tpos.x, sh); break;
    default: mul_contig_body<2>(data, input, tables, lp, other, acc, tg.x, tpos.x, sh); break;
    }
}

kernel void prod_contig(device uint *data [[buffer(0)]],
                        device const uint *input [[buffer(1)]],
                        device const uint *tables [[buffer(2)]],
                        constant Params &pp [[buffer(3)]],
                        device const uint *other [[buffer(4)]],
                        device const BatchItem *batch [[buffer(6)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 tpos [[thread_position_in_threadgroup]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[tg.z];
        data += bi.data_off;
        input += bi.in_off;
        other += bi.aux1_off;
        lp.in_words = bi.in_words;
        lp.raw_words = bi.raw_words;
        lp.shift_words = bi.shift_words;
        lp.shift_bits = bi.shift_bits;
        lp.flags |= bi.flags_or;
    }
    threadgroup uint sh[CONTIG];
    switch (tg.y) {
    case 0: prod_contig_body<0>(data, input, tables, lp, other, tg.x, tpos.x, sh); break;
    case 1: prod_contig_body<1>(data, input, tables, lp, other, tg.x, tpos.x, sh); break;
    default: prod_contig_body<2>(data, input, tables, lp, other, tg.x, tpos.x, sh); break;
    }
}

struct U96 {
    uint w0, w1, w2;
};

inline U96 garner(uint r0, uint r1, uint r2) {
    const uint p0 = 754974721u, p1 = 880803841u, p2 = 2013265921u;
    // Garner: x = r0 + p0 * y1 + p0 * p1 * y2.
    const uint inv01 = 7u;           // p0^-1 mod p1
    const uint inv01s = (uint)(((ulong)inv01 << 32) / p1);
    const uint p0m2 = 754974721u;    // p0 mod p2
    const uint p0m2s = (uint)(((ulong)p0m2 << 32) / p2);
    const uint inv012 = 984263342u;  // (p0 * p1)^-1 mod p2
    const uint inv012s = (uint)(((ulong)inv012 << 32) / p2);
    uint y1 = shoup<1>(sub_mod<1>(r1, r0), inv01, inv01s);
    uint t2 = sub_mod<2>(sub_mod<2>(r2, r0), shoup<2>(y1, p0m2, p0m2s));
    uint y2 = shoup<2>(t2, inv012, inv012s);
    const ulong p01 = 664984634114703361ul;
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

inline U96 crt_signed(device const uint *d, uint i, uint L, bool is_signed,
                      thread bool &negative) {
    U96 x = garner(d[i], d[L + i], d[2 * L + i]);
    // M / 2 and 2^96 - M, low word first, for M = 754974721 * 880803841 * 2013265921.
    const uint h0 = 0x6cc00000u, h1 = 0x1b774000u, h2 = 0x0229b600u;
    const uint c0 = 0x267fffffu, c1 = 0xc9117fffu, c2 = 0xfbac93ffu;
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

constant int CARRY_STATES = 5;
constant uint IDENTITY_MAP = 0u | (1u << 3) | (2u << 6) | (3u << 9) | (4u << 12);

inline uint compose(uint g, uint f) {
    uint r = 0;
    for (int c = 0; c < CARRY_STATES; c++) {
        r |= ((g >> (3 * ((f >> (3 * c)) & 7u))) & 7u) << (3 * c);
    }
    return r;
}

kernel void crt_carry(device const uint *data [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      device uint *carry [[buffer(2)]],
                      constant Params &pp [[buffer(3)]],
                      device const BatchItem *batch [[buffer(6)]],
                      uint3 gid3 [[thread_position_in_grid]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[gid3.z];
        data += bi.data_off;
        out += bi.in_off;
        carry += bi.aux1_off;
        lp.nw = bi.in_words;
        lp.nblocks = bi.raw_words;
        lp.flags |= bi.flags_or;
    }
    uint gid = gid3.x;
    uint blk = gid >> 5;
    if (blk >= lp.nblocks) {
        return;
    }
    uint lane = gid & 31u;
    uint j = gid;
    uint L = lp.stride;
    bool is_signed = (lp.flags & FLAG_SIGNED) != 0;
    U96 zero = {0, 0, 0};

    bool n0 = false;
    U96 c0 = (j < lp.nw && j < L) ? crt_signed(data, j, L, is_signed, n0) : zero;

    uint start = blk << 5;
    U96 halo = zero;
    bool halo_n = false;
    if (lane < 3 && start > lane && start - 1u - lane < L) {
        halo = crt_signed(data, start - 1u - lane, L, is_signed, halo_n);
    }
    uint h1_w1 = simd_broadcast(halo.w1, 0);
    uint h1_w2 = simd_broadcast(halo.w2, 0);
    uint h1_n = simd_broadcast((uint)halo_n, 0);
    uint h2_w2 = simd_broadcast(halo.w2, 1);
    uint h2_n = simd_broadcast((uint)halo_n, 1);
    uint h3_n = simd_broadcast((uint)halo_n, 2);

    uint prev1_w1 = simd_shuffle_up(c0.w1, 1);
    uint prev2_w2 = simd_shuffle_up(c0.w2, 2);
    uint prev3_n = simd_shuffle_up((uint)n0, 3);

    uint c1_w1 = (lane == 0) ? h1_w1 : prev1_w1;
    uint c2_w2 = (lane == 0) ? h2_w2 : ((lane == 1) ? h1_w2 : prev2_w2);
    uint n3 = (lane == 0) ? h3_n : ((lane == 1) ? h2_n : ((lane == 2) ? h1_n : prev3_n));

    uint map = IDENTITY_MAP;
    uint w = 0;
    if (j < lp.nw) {
        long s = (long)c0.w0 + (long)c1_w1 + (long)c2_w2 - (n3 ? 1 : 0);
        w = (uint)s;
        int cout = (int)(s >> 32);
        map = 0;
        for (int c = -1; c <= 3; c++) {
            int r = cout;
            if (c > 0 && w >= 0u - (uint)c) {
                r += 1;
            } else if (c < 0 && w == 0u) {
                r -= 1;
            }
            map |= (uint)(r + 1) << (3 * (c + 1));
        }
    }

    uint scan = map;
    uint p1 = simd_shuffle_up(scan, 1);
    if (lane >= 1) scan = compose(scan, p1);
    uint p2 = simd_shuffle_up(scan, 2);
    if (lane >= 2) scan = compose(scan, p2);
    uint p4 = simd_shuffle_up(scan, 4);
    if (lane >= 4) scan = compose(scan, p4);
    uint p8 = simd_shuffle_up(scan, 8);
    if (lane >= 8) scan = compose(scan, p8);
    uint p16 = simd_shuffle_up(scan, 16);
    if (lane >= 16) scan = compose(scan, p16);

    uint prev_scan = simd_shuffle_up(scan, 1);
    int cin = (lane == 0) ? 0 : ((int)((prev_scan >> 3) & 7u) - 1);
    if (j < lp.nw) {
        out[j] = w + (uint)cin;
    }
    if (lane == 31) {
        carry[blk] = scan;
    }
}

constant uint SCAN_GROUP = 1024;

kernel void carry_scan(device uint *carry [[buffer(2)]],
                       constant Params &pp [[buffer(3)]],
                       device uint *totals [[buffer(4)]],
                       device const BatchItem *batch [[buffer(6)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 tpos [[thread_position_in_threadgroup]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[tg.z];
        carry += bi.aux1_off;
        totals += bi.aux2_off;
        lp.nblocks = bi.raw_words;
    }
    uint groups = (lp.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
    if (tg.x >= groups) {
        return;
    }
    threadgroup uint sh[SCAN_GROUP];
    uint tid = tpos.x;
    uint j = tg.x * SCAN_GROUP + tid;
    uint v = j < lp.nblocks ? carry[j] : IDENTITY_MAP;
    sh[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 1; off < SCAN_GROUP; off <<= 1) {
        uint prev = tid >= off ? sh[tid - off] : IDENTITY_MAP;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = compose(v, prev);
        sh[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (j < lp.nblocks) {
        carry[j] = v;
    }
    if (tid == SCAN_GROUP - 1) {
        if (lp.nblocks <= SCAN_GROUP) {
            totals[0] = 1u;
            totals[1] = (v >> 3) & 7u;
        } else {
            totals[tg.x] = v;
        }
    }
}

kernel void carry_groups(constant Params &pp [[buffer(3)]],
                         device uint *totals [[buffer(4)]],
                         device const BatchItem *batch [[buffer(6)]],
                         uint3 gid3 [[thread_position_in_grid]]) {
    if (gid3.x != 0) {
        return;
    }
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[gid3.z];
        totals += bi.aux2_off;
        lp.nblocks = bi.raw_words;
    }
    if (lp.nblocks <= SCAN_GROUP) {
        return;
    }
    uint groups = (lp.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
    uint cin = 1;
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
                          device const BatchItem *batch [[buffer(6)]],
                          uint3 gid3 [[thread_position_in_grid]]) {
    Params lp = pp;
    if ((pp.flags & FLAG_BATCH) != 0) {
        BatchItem bi = batch[gid3.z];
        out += bi.in_off;
        carry += bi.aux1_off;
        totals += bi.aux2_off;
        lp.nw = bi.in_words;
        lp.nblocks = bi.raw_words;
    }
    uint gid = gid3.x;
    uint blk = gid >> 5;
    if (blk == 0 || blk >= lp.nblocks) {
        return;
    }
    uint lane = gid & 31u;
    int cin = 0;
    if (lane == 0) {
        uint state = totals[blk / SCAN_GROUP];
        if (blk % SCAN_GROUP != 0) {
            state = (carry[blk - 1] >> (3 * state)) & 7u;
        }
        cin = (int)state - 1;
    }
    cin = simd_broadcast_first(cin);
    if (cin == 0) {
        return;
    }
    uint j = gid;
    uint w = j < lp.nw ? out[j] : 0u;
    if (cin > 0) {
        uint ov0 = simd_broadcast_first((uint)(w >= 0u - (uint)cin));
        if (!ov0) {
            if (lane == 0 && j < lp.nw) {
                out[j] = w + (uint)cin;
            }
            return;
        }
        uint ones = (uint)(uint64_t)simd_ballot(w == 0xffffffffu);
        uint stop = 1u + ctz(~(ones >> 1));
        if (j < lp.nw) {
            if (lane == 0) {
                out[j] = w + (uint)cin;
            } else if (lane <= stop) {
                out[j] = w + 1u;
            }
        }
    } else {
        uint br0 = simd_broadcast_first((uint)(w == 0u));
        if (!br0) {
            if (lane == 0 && j < lp.nw) {
                out[j] = w - 1u;
            }
            return;
        }
        uint zeros = (uint)(uint64_t)simd_ballot(w == 0u);
        uint stop = 1u + ctz(~(zeros >> 1));
        if (j < lp.nw) {
            if (lane <= stop) {
                out[j] = w - 1u;
            }
        }
    }
}
