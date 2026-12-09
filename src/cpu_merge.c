// One binary-splitting merge on the CPU with shared transforms:
//
//     t = (t1 << shift) q2 +- p1 t2,   p = p1 p2,   q = q1 q2
//
// Separate products would transform eight operands and invert four results.
// Here q2 and p1 are transformed once, and the two parts of t are summed
// before their single inverse transform: six forward and three inverse
// transforms instead of eight and four.
//
// The transforms, the splitting of operands into coefficients and the CRT
// constants come from FLINT's small-prime FFT (fft_small.h), the same code
// behind FLINT's own large products; the pointwise products and the CRT
// recombination are written here. Only four-prime profiles are handled,
// which covers every product below the GPU threshold; anything larger falls
// back to separate products.

#include <string.h>

#include <gmp.h>
#include <flint/flint.h>

#if FLINT_HAVE_FFT_SMALL

#include <flint/fft_small.h>
#include <flint/nmod.h>

#define PRIMES 4
// Limbs of a CRT sum: four 50-bit primes multiply to about 2^200, and a sum
// of four cofactor products stays below four times that.
#define CRT_LIMBS 4

typedef unsigned __int128 u128;

struct pi_merge {
    const ulong *t1;
    ulong t1n;
    ulong shift;
    const ulong *q2;
    ulong q2n;
    const ulong *p1;
    ulong p1n;
    const ulong *t2;
    ulong t2n;
    const ulong *p2; // NULL when p is not wanted
    ulong p2n;
    const ulong *q1;
    ulong q1n;
    int subtract;
};

struct layout {
    mpn_ctx_struct *ctx;
    to_ffts_func to_ffts;
    ulong bits;
    ulong depth;
    ulong ztrunc;
    ulong stride;
};

static inline unsigned char add_carry(unsigned char carry, ulong a, ulong b, ulong *out) {
    u128 sum = (u128)a + b + carry;
    *out = (ulong)sum;
    return (unsigned char)(sum >> 64);
}

static ulong coefficients(ulong limbs, ulong bits) {
    return n_cdiv(FLINT_BITS * limbs, bits);
}

// Splits `a` into coefficients of `bits` bits, reduces them modulo each
// prime and transforms them.
static void forward(const struct layout *L, double *buf, const ulong *a, ulong an) {
    ulong bits = L->bits;
    ulong atrunc = n_round_up(coefficients(an, bits), BLK_SZ);
    ulong rounding = (bits % 8 == 0) ? 4 : (bits % 4 == 0) ? 8 : 16;
    // Coefficients before stop_easy read only limbs inside `a`.
    ulong stop_easy = n_min(atrunc, (FLINT_BITS * an - 33) / bits) & -rounding;
    ulong stop_hard = n_min(atrunc, (FLINT_BITS * an + bits - 1) / bits);
    L->to_ffts(L->ctx->ffts, buf, L->stride, a, an, atrunc, L->ctx->vec_two_pow_tab[0], 0,
               stop_easy, stop_easy, stop_hard);
    for (ulong l = 0; l < PRIMES; l++)
        sd_fft_trunc(L->ctx->ffts + l, buf + l * L->stride, L->depth, atrunc, L->ztrunc);
}

// Adds r << (bit % 64) at limb bit / 64 of z, dropping limbs past zn, which
// are zero in an exact product.
static void add_shifted(ulong *z, ulong zn, const ulong r[CRT_LIMBS], ulong bit) {
    ulong off = bit / FLINT_BITS;
    unsigned shift = bit % FLINT_BITS;
    ulong s[CRT_LIMBS + 1];
    if (shift == 0) {
        for (int k = 0; k < CRT_LIMBS; k++)
            s[k] = r[k];
        s[CRT_LIMBS] = 0;
    } else {
        s[0] = r[0] << shift;
        for (int k = 1; k < CRT_LIMBS; k++)
            s[k] = (r[k] << shift) | (r[k - 1] >> (FLINT_BITS - shift));
        s[CRT_LIMBS] = r[CRT_LIMBS - 1] >> (FLINT_BITS - shift);
    }
    if (off + CRT_LIMBS + 1 <= zn) {
        unsigned char carry = 0;
        for (int k = 0; k <= CRT_LIMBS; k++)
            carry = add_carry(carry, z[off + k], s[k], &z[off + k]);
        for (ulong k = off + CRT_LIMBS + 1; carry && k < zn; k++)
            carry = (++z[k] == 0);
        return;
    }
    unsigned char carry = 0;
    for (ulong k = 0; off + k < zn; k++) {
        ulong add = k <= CRT_LIMBS ? s[k] : 0;
        if (k > CRT_LIMBS && !carry)
            break;
        carry = add_carry(carry, z[off + k], add, &z[off + k]);
    }
}

// A bound on the top limb of a CRT sum, which stays below PRIMES times the
// product of the primes, about 2^202.
#define TOP_LIMIT 2048

struct crt {
    sd_fft_ctx_struct *ffts;
    ulong cofactor[PRIMES][CRT_LIMBS - 1];
    ulong product[CRT_LIMBS];
    ulong half[CRT_LIMBS];
    // multiple[k] = k * product.
    ulong multiple[PRIMES + 1][CRT_LIMBS];
    // quotient[v] is the largest k with k * product <= v * 2^192, so a sum
    // whose top limb is v is reduced by multiple[quotient[v]] and then at
    // most one more product.
    unsigned char quotient[TOP_LIMIT];
};

static int geq(const ulong a[CRT_LIMBS], const ulong b[CRT_LIMBS]) {
    for (int k = CRT_LIMBS - 1; k >= 0; k--)
        if (a[k] != b[k])
            return a[k] > b[k];
    return 1;
}

static void sub_in_place(ulong a[CRT_LIMBS], const ulong b[CRT_LIMBS]) {
    ulong borrow = 0;
    for (int k = 0; k < CRT_LIMBS; k++) {
        u128 d = (u128)a[k] - b[k] - borrow;
        a[k] = (ulong)d;
        borrow = (ulong)(d >> 64) & 1;
    }
}

static int crt_init(struct crt *C, mpn_ctx_struct *R) {
    const crt_data_struct *data = R->crts + PRIMES - 1;
    C->ffts = R->ffts;
    for (int l = 0; l < PRIMES; l++) {
        const ulong *cofactor = crt_data_co_prime(data, l);
        if (cofactor[CRT_LIMBS - 1] != 0)
            return 0;
        memcpy(C->cofactor[l], cofactor, sizeof C->cofactor[l]);
    }
    memcpy(C->product, crt_data_prod_primes(data), sizeof C->product);
    mpn_rshift(C->half, C->product, CRT_LIMBS, 1);
    memset(C->multiple[0], 0, sizeof C->multiple[0]);
    for (int k = 1; k <= PRIMES; k++)
        if (mpn_add_n(C->multiple[k], C->multiple[k - 1], C->product, CRT_LIMBS))
            return 0;
    if (C->multiple[PRIMES][CRT_LIMBS - 1] >= TOP_LIMIT)
        return 0;
    int k = 0;
    for (ulong v = 0; v <= C->multiple[PRIMES][CRT_LIMBS - 1]; v++) {
        ulong bound[CRT_LIMBS] = {0, 0, 0, v};
        while (k < PRIMES && geq(bound, C->multiple[k + 1]))
            k++;
        C->quotient[v] = (unsigned char)k;
    }
    return 1;
}

// Recombines the coefficients in buf (one array per prime) and adds each at
// its bit offset into pos, or into neg when signed and the coefficient is
// negative.
static void recombine(const struct crt *C, double *buf, ulong stride, ulong zlen, ulong bits,
                      ulong *pos, ulong *neg, ulong zn) {
    ulong xs[PRIMES * BLK_SZ];
    for (ulong block = 0; block * BLK_SZ < zlen; block++) {
        _convert_block(xs, C->ffts, buf, stride, PRIMES, block);
        ulong count = n_min(BLK_SZ, zlen - block * BLK_SZ);
        for (ulong j = 0; j < count; j++) {
            ulong bit = (block * BLK_SZ + j) * bits;
            if (bit / FLINT_BITS >= zn)
                return;
            // Each cofactor limb times a residue is below 2^114, so four of
            // them sum in 128 bits without carries between limbs.
            u128 a0 = 0, a1 = 0, a2 = 0;
            for (int l = 0; l < PRIMES; l++) {
                ulong x = xs[l * BLK_SZ + j];
                a0 += (u128)C->cofactor[l][0] * x;
                a1 += (u128)C->cofactor[l][1] * x;
                a2 += (u128)C->cofactor[l][2] * x;
            }
            ulong r[CRT_LIMBS];
            r[0] = (ulong)a0;
            u128 c = (a0 >> 64) + (ulong)a1;
            r[1] = (ulong)c;
            c = (c >> 64) + (ulong)(a1 >> 64) + (ulong)a2;
            r[2] = (ulong)c;
            r[3] = (ulong)(c >> 64) + (ulong)(a2 >> 64);
            sub_in_place(r, C->multiple[C->quotient[r[3]]]);
            if (geq(r, C->product))
                sub_in_place(r, C->product);
            if (neg != NULL && !geq(C->half, r)) {
                ulong m[CRT_LIMBS];
                memcpy(m, C->product, sizeof m);
                sub_in_place(m, r);
                add_shifted(neg, zn, m, bit);
            } else {
                add_shifted(pos, zn, r, bit);
            }
        }
    }
}

// Returns 1 with the products written, or 0 when the operands are too large
// for a four-prime transform; t, p and q are then untouched. *flipped is set
// when the signed t came out negative and was negated.
int pi_cpu_merge(const struct pi_merge *m, ulong *t, ulong t_len, ulong *p, ulong p_len, ulong *q,
                 ulong q_len, int *flipped) {
    mpn_ctx_struct *R = get_default_mpn_ctx();
    const crt_data_struct *crt_data = R->crts + PRIMES - 1;
    // The context is per thread and never changes once built, so neither do
    // the CRT constants derived from it.
    static _Thread_local struct crt C;
    static _Thread_local int crt_state; // 0 unset, 1 ready, 2 unusable
    if (crt_state == 0)
        crt_state = crt_data->coeff_len == CRT_LIMBS && crt_init(&C, R) ? 1 : 2;
    if (crt_state != 1)
        return 0;
    C.ffts = R->ffts;

    ulong s_words = m->shift / FLINT_BITS;
    ulong t1sn = m->t1n + s_words + 1;

    // Take the most bits per coefficient that the CRT range allows. A
    // product's coefficients stay below its shorter operand's coefficient
    // count times 2^(2 bits); each part of t must also stay below half the
    // range, so that their sum or signed difference is recovered exactly.
    ulong bits = 0;
    to_ffts_func to_ffts = NULL;
    for (ulong i = 0; i < R->profiles_size; i++) {
        const profile_entry_struct *P = R->profiles + i;
        if (P->np != PRIMES || P->to_ffts == NULL)
            continue;
        ulong b = P->bits;
        ulong tu = n_min(coefficients(t1sn, b), coefficients(m->q2n, b));
        ulong tv = n_min(coefficients(m->p1n, b), coefficients(m->t2n, b));
        ulong qq = n_min(coefficients(m->q1n, b), coefficients(m->q2n, b));
        ulong pp = m->p2 ? n_min(coefficients(m->p1n, b), coefficients(m->p2n, b)) : 0;
        ulong worst = n_max(2 * n_max(tu, tv), n_max(qq, pp));
        if (b > bits &&
            flint_mpn_cmp_ui_2exp(crt_data_prod_primes(crt_data), CRT_LIMBS, worst, 2 * b) >= 0) {
            bits = b;
            to_ffts = P->to_ffts;
        }
    }
    if (to_ffts == NULL)
        return 0;

    ulong *t1s = flint_malloc(t1sn * sizeof(ulong));
    memset(t1s, 0, s_words * sizeof(ulong));
    if (m->shift % FLINT_BITS)
        t1s[t1sn - 1] = mpn_lshift(t1s + s_words, m->t1, m->t1n, m->shift % FLINT_BITS);
    else {
        memcpy(t1s + s_words, m->t1, m->t1n * sizeof(ulong));
        t1s[t1sn - 1] = 0;
    }
    while (t1sn > 1 && t1s[t1sn - 1] == 0)
        t1sn--;

    ulong zlen_t = n_max(coefficients(t1sn, bits) + coefficients(m->q2n, bits),
                         coefficients(m->p1n, bits) + coefficients(m->t2n, bits)) - 1;
    ulong zlen_q = coefficients(m->q1n, bits) + coefficients(m->q2n, bits) - 1;
    ulong zlen_p = m->p2 ? coefficients(m->p1n, bits) + coefficients(m->p2n, bits) - 1 : 0;
    ulong ztrunc = n_round_up(n_max(zlen_t, n_max(zlen_q, zlen_p)), BLK_SZ);
    struct layout L = {
        .ctx = R,
        .to_ffts = to_ffts,
        .bits = bits,
        .depth = n_max(LG_BLK_SZ, n_clog2(ztrunc)),
        .ztrunc = ztrunc,
    };
    L.stride = n_round_up(sd_fft_ctx_data_size(L.depth), 128);

    ulong block = PRIMES * L.stride;
    ulong operands = m->p2 ? 6 : 5;
    double *buf = mpn_ctx_fit_buffer(R, operands * block * sizeof(double));
    double *bt1 = buf, *bq2 = buf + block, *bp1 = buf + 2 * block, *bt2 = buf + 3 * block,
           *bq1 = buf + 4 * block, *bp2 = m->p2 ? buf + 5 * block : NULL;
    forward(&L, bt1, t1s, t1sn);
    forward(&L, bq2, m->q2, m->q2n);
    forward(&L, bp1, m->p1, m->p1n);
    forward(&L, bt2, m->t2, m->t2n);
    forward(&L, bq1, m->q1, m->q1n);
    if (m->p2)
        forward(&L, bp2, m->p2, m->p2n);
    flint_free(t1s);

    for (ulong l = 0; l < PRIMES; l++) {
        sd_fft_ctx_struct *Q = R->ffts + l;
        // Scale by 1 / (2^depth cofactor mod p): the inverse transform's
        // missing division and the CRT cofactor's inverse in one factor.
        ulong cop = *crt_data_co_prime_red(crt_data, l), scale;
        NMOD_RED2(scale, cop >> (FLINT_BITS - L.depth), cop << L.depth, Q->mod);
        scale = nmod_inv(scale, Q->mod);
        vec4d s = vec4d_set_d(vec1d_reduce_0n_to_pmhn((slong)scale, Q->p));
        vec4d n = vec4d_set_d(Q->p);
        vec4d ninv = vec4d_set_d(Q->pinv);
        double *xt1 = bt1 + l * L.stride, *xq2 = bq2 + l * L.stride, *xp1 = bp1 + l * L.stride,
               *xt2 = bt2 + l * L.stride, *xq1 = bq1 + l * L.stride;
        double *xp2 = bp2 ? bp2 + l * L.stride : NULL;
        for (ulong j = 0; j < ztrunc; j += 4) {
            vec4d a1 = vec4d_load(xt1 + j), b2 = vec4d_load(xq2 + j);
            vec4d c1 = vec4d_load(xp1 + j), d2 = vec4d_load(xt2 + j);
            vec4d b2s = vec4d_mulmod(b2, s, n, ninv);
            vec4d c1s = vec4d_mulmod(c1, s, n, ninv);
            vec4d u = vec4d_mulmod(a1, b2s, n, ninv);
            vec4d v = vec4d_mulmod(c1s, d2, n, ninv);
            u = m->subtract ? vec4d_sub(u, v) : vec4d_add(u, v);
            vec4d_store(xt1 + j, vec4d_reduce_to_pm1n(u, n, ninv));
            vec4d e1 = vec4d_load(xq1 + j);
            vec4d_store(xq1 + j, vec4d_mulmod(e1, b2s, n, ninv));
            if (xp2) {
                vec4d f2 = vec4d_load(xp2 + j);
                vec4d_store(xp2 + j, vec4d_mulmod(f2, c1s, n, ninv));
            }
        }
        sd_ifft_trunc(Q, xt1, L.depth, ztrunc);
        sd_ifft_trunc(Q, xq1, L.depth, ztrunc);
        if (xp2)
            sd_ifft_trunc(Q, xp2, L.depth, ztrunc);
    }

    memset(q, 0, q_len * sizeof(ulong));
    recombine(&C, bq1, L.stride, zlen_q, bits, q, NULL, q_len);
    if (m->p2) {
        memset(p, 0, p_len * sizeof(ulong));
        recombine(&C, bp2, L.stride, zlen_p, bits, p, NULL, p_len);
    }
    memset(t, 0, t_len * sizeof(ulong));
    *flipped = 0;
    if (m->subtract) {
        ulong *neg = flint_calloc(t_len, sizeof(ulong));
        recombine(&C, bt1, L.stride, zlen_t, bits, t, neg, t_len);
        if (mpn_sub_n(t, t, neg, t_len)) {
            mpn_neg(t, t, t_len);
            *flipped = 1;
        }
        flint_free(neg);
    } else {
        recombine(&C, bt1, L.stride, zlen_t, bits, t, NULL, t_len);
    }
    return 1;
}

#else

int pi_cpu_merge(const void *m, ulong *t, ulong t_len, ulong *p, ulong p_len, ulong *q, ulong q_len,
                 int *flipped) {
    (void)m, (void)t, (void)t_len, (void)p, (void)p_len, (void)q, (void)q_len, (void)flipped;
    return 0;
}

#endif
